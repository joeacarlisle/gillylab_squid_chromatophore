"""Datasets tab for the dashboard: everything that builds CHROMAS data, in one place.

Used by chromatophore_holoviews.py (one line: a tab).  At the top, the form that runs CHROMAS on a video
(chromas_view.run_form).  Below, every CHROMAS dataset it can find and what has been done with it, with the two
import steps of chromas_bridge.py:

    Import from CHROMAS   read a finished CHROMAS dataset (<name>.zarr) with chromas_export.py in the CHROMAS Python,
                          write processed/chromas_export/<name>/, and load it into processed/gl_chromas.duckdb
    Load exported         load processed/chromas_export/<name>/ into the database again (no CHROMAS needed),
                          e.g. for results exported on another computer

A dataset imported before positions were exported (no centroids.csv) cannot be analysed in the Activation tab;
importing it again from its .zarr adds them.  Runs in a background thread, one job at a time.
"""
import json
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import panel as pn

import chromas_activation as ca
import chromas_bridge as cb
import dataset_state
import params_store as ps
import share_datasets as sd
from chromas_view import run_form
from ppm_control import PpmControl
import section_card as sc
import territory_suggest as tsug

pn.extension('tabulator')

METHOD_KEEP = '(keep / unknown)'
_job = {'running': False, 'log': [], 'status': '', 'finished': 0, 'started': 0.0, 'stopping': False}
_job_lock = threading.Lock()


def _log(text):
    with _job_lock:
        _job['log'].extend(line for line in str(text).splitlines() if line.strip())


def _start(fn, label):
    with _job_lock:
        if _job['running']:
            return False
        _job.update(running=True, log=[], status=f'{label} ...', started=time.time(), stopping=False)
    cb.clear_stop()

    def work():
        try:
            status = f'Done: {fn()}'
        except cb.Stopped as exc:
            status = f'Stopped: {exc}'
        except Exception as exc:          # shown in the status box
            status = f'Failed: {exc}'
        with _job_lock:
            _job.update(running=False, status=status, finished=_job['finished'] + 1)

    threading.Thread(target=work, daemon=True).start()
    return True


def _zarrs(extra_dir=None):
    """{dataset name: .zarr path} in the CHROMAS output folder (and one more folder, if given)."""
    found = {}
    dirs = []
    try:
        dirs.append(cb.settings()['output_dir'])
    except Exception:
        pass
    if extra_dir:
        dirs.append(Path(extra_dir))
    for d in dirs:
        if d.is_dir():
            for z in sorted(d.glob('*.zarr')):
                found.setdefault(z.stem, z)
    return found


def _mtime(path):
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _slash(values):
    return ' / '.join(str(v) for v in values)


def run_summary(exp, db=None):
    """What the Datasets table says about how good a run is.  The counts of measured chromatophores, median areas and
    focus rows come from the database (`db`: this dataset's entry of chromas_bridge.area_summary(), None when the
    dataset is not loaded); the rest from small files of the export folder (info.json, run_info.json,
    extras/extras.json).  The areas and focus CSV files are not read."""
    out = {}
    try:
        info = json.loads((exp / 'info.json').read_text(encoding='utf-8'))
        chunks = info.get('chunks', [])
        numbered = [int(c['n_chromatophores']) for c in chunks]
        out['numbered'] = int(info.get('n_chromatophores', max(numbered, default=0)))
        out['fps'] = info.get('fps')
        out['in focus'] = f"{info.get('n_frames', '')}"
        out['ranges'] = ' | '.join(f"{c['start_frame']}-{c['start_frame'] + c['n_frames'] - 1}" for c in chunks)
        out['agree'] = ('yes' if len(set(numbered)) <= 1 else 'NO: numbered ' + _slash(numbered)) if numbered else ''
        if db is not None:
            if db.get('focus_rows') is not None:            # the whole video: every frame has a focus row
                out['in focus'] = f"{info.get('n_frames', '')} of {db['focus_rows']}"
            out['measured'] = db['measured']
            per_chunk = [db['chunks'].get(int(c['chunk']), (0, 0.0)) for c in chunks]
            out['measured per chunk'] = _slash(n for n, _ in per_chunk)
            out['median area'] = _slash(int(round(m)) if n else 0 for n, m in per_chunk)
    except (OSError, ValueError, KeyError):
        pass
    try:
        ri = json.loads((exp / 'run_info.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        ri = {}
    found = {}
    try:
        found = json.loads((exp / 'extras' / 'extras.json').read_text(encoding='utf-8')).get('found', {})
    except (OSError, ValueError):
        pass
    stale = False                                           # steps made before the areas were last measured no longer match
    try:
        stale = datetime.fromisoformat(ri['areas_utc']).timestamp() > _mtime(exp / 'extras' / 'extras.json') > 0
    except (KeyError, ValueError):
        pass
    for key, name in (('slices', 'slice step'), ('clusters', 'grouping'), ('motor_units', 'motor units')):
        out[name] = ('stale' if stale else 'yes') if found.get(key) else 'no'
    out['colours'] = (exp / 'lookup_table.npz').exists()
    return out


def _yn(flag):
    """'yes' or 'no', like the other columns of the table."""
    return 'yes' if flag else 'no'


def inventory(extra_dir=None):
    """One row per dataset found anywhere: CHROMAS output, export folders, database, activation results."""
    zarrs = _zarrs(extra_dir)
    exported = {d.name: d for d in ca.EXPORT_DIR.iterdir() if (d / 'info.json').exists()} if ca.EXPORT_DIR.exists() else {}
    in_db = {r[0]: r for r in cb.list_datasets()}
    stats = cb.area_summary()
    names = sorted(set(zarrs) | set(exported) | set(in_db))
    rows = []
    for n in names:
        exp = exported.get(n)
        has_pos = bool(exp and (exp / 'centroids.csv').exists())
        analysed = (ca.OUT_DIR / n / 'summary.json').exists()
        if not exp:
            todo = 'Import from CHROMAS' if n in zarrs else 'Exported files missing: needs its .zarr'
        elif not has_pos:
            todo = ('Import from CHROMAS again (adds positions)' if n in zarrs else
                    'No positions (CHROMAS tab only); the Activation tab needs its .zarr')
        elif n not in in_db:
            todo = 'Load exported'
        elif not analysed:
            todo = 'Ready: analyse in the Activation tab'
        else:
            todo = 'Done'
        db = in_db.get(n)
        sm = run_summary(exp, stats.get(n)) if exp else {}
        method = (db[4] or '') if db else ''
        measured = sm.get('measured')
        rows.append({'dataset': n, 'CHROMAS result (.zarr)': str(zarrs[n]) if n in zarrs else '',
                     'exported': _yn(exp), 'positions': _yn(has_pos), 'in database': _yn(n in in_db),
                     'method': method,
                     'measured / numbered': (f"{measured} of {sm['numbered']}" if measured is not None else
                                             (str(int(db[1])) if db else '')),
                     'chunks agree': sm.get('agree', ''),
                     'measured per chunk': sm.get('measured per chunk', ''),
                     'median area per chunk (px)': sm.get('median area', ''),
                     'frames in focus': sm.get('in focus', ''),
                     'chunk frames (video)': sm.get('ranges', ''),
                     'fps': sm.get('fps'),
                     'lookup table kept': ('yes' if sm.get('colours') else 'no') if method == 'lookup' else '',
                     'imported (UTC)': str(db[6])[:16].replace('T', ' ') if db else '',
                     'analysed (Activation)': _yn(analysed),
                     'slice step': sm.get('slice step', ''), 'grouping': sm.get('grouping', ''),
                     'motor units': sm.get('motor units', ''),
                     'quality checks': _yn(exp and (exp / 'extras' / 'extras.json').exists()), 'next step': todo})
    return pd.DataFrame(rows), zarrs, exported


def datasets_panel(dataset_sel=None):
    """The Datasets tab.  dataset_sel is the sidebar selector: a dataset that is open there cannot be removed or have its
    result deleted while other datasets exist (the other tabs are showing it)."""
    st = cb.settings()
    problems = cb.check_install(st)
    extra_in = pn.widgets.TextInput(name='Also look for .zarr results in this folder (optional)', width=420,
                                    placeholder=r'e.g. C:\data\chromas_runs')
    refresh_btn = pn.widgets.Button(name='Refresh', width=90)
    untick_btn = pn.widgets.Button(name='Untick all', width=100)
    table = pn.widgets.Tabulator(pd.DataFrame(), show_index=False, disabled=True, theme='midnight',
                                 selectable='checkbox', height=320, sizing_mode='stretch_width')
    method_sel = pn.widgets.Select(name='Segmentation method used (recorded with the data)',
                                   options=[METHOD_KEEP] + list(cb.METHODS), value=METHOD_KEEP, width=300)
    extras_btn = pn.widgets.Button(name='Export quality checks', disabled=bool(problems))
    slice_btn = pn.widgets.Button(name='Run slice step', button_type='primary', disabled=bool(problems))
    cluster_btn = pn.widgets.Button(name='Run CHROMAS grouping', disabled=bool(problems))
    units_btn = pn.widgets.Button(name='Run motor-unit analysis', disabled=bool(problems))
    area_btn = pn.widgets.Button(name='Measure areas again', button_type='primary', disabled=bool(problems))
    AREA_DEFAULTS = dict(st['area'])            # project defaults (config.defaults.toml); a video's saved values win
    area_min = pn.widgets.IntInput(name=f'Minimum territory area (px; default {AREA_DEFAULTS["min_territory_area"]})',
                                   value=AREA_DEFAULTS['min_territory_area'], start=1, step=10, width=230)
    area_border = pn.widgets.IntInput(name=f'Border to remove (px; default {AREA_DEFAULTS["border"]})',
                                      value=AREA_DEFAULTS['border'], start=0, step=5, width=200)
    area_dil = pn.widgets.IntInput(name=f'Mask widening (passes; default {AREA_DEFAULTS["mask_widening"]})',
                                   value=AREA_DEFAULTS['mask_widening'], start=1, step=1, width=210)
    area_note = pn.pane.Markdown('', sizing_mode='stretch_width', max_width=sc.HELP_WIDTH, margin=(0, 10))
    # Suggest: a minimum territory area worked out from the ticked dataset's own territories and pigment
    suggest_btn = pn.widgets.Button(name='Suggest a minimum', width=160)
    suggest_out = pn.pane.Markdown('', sizing_mode='stretch_width', max_width=sc.HELP_WIDTH, margin=(0, 10))

    def _suggest(_):
        names = [n for n in _selected() if (ps.EXPORT_DIR / str(n) / 'centroids.csv').exists()]
        if not names:
            suggest_out.object = '*Tick a dataset in the table (card 2) first.*'
            return
        try:
            value, text, rows = tsug.suggest_min_area(ps.EXPORT_DIR / names[0], current=int(area_min.value))
        except Exception as exc:
            suggest_out.object = f'*No suggestion for {names[0]}: {exc}*'
            return
        area_min.value = int(value)
        table = ['| minimum (px) | left out | of them holding pigment | kept |', '|---:|---:|---:|---:|']
        table += [f"| {'**' if r['minimum'] == value else ''}{r['minimum']:,}{'**' if r['minimum'] == value else ''} | "
                  f"{r['left out']} | {r['of them holding pigment']} | {r['kept']} |" for r in rows]
        suggest_out.object = (f'*For **{names[0]}**, from its current territories (filled in above; press **Measure '
                              f'areas again** to use it):*\n\n' + text + '\n\n' + '\n'.join(table))
    suggest_btn.on_click(_suggest)

    def _area_load(*_):
        # the area settings saved for the first ticked dataset's video (else CHROMAS's defaults)
        names = _selected()
        rec = ps.recording_of(names[0]) if names else None
        saved = ps.run_settings(rec['recording'])[0] if rec else {}
        vals = {k: saved.get(k, d) for k, d in AREA_DEFAULTS.items()}
        area_min.value, area_border.value, area_dil.value = (int(vals['min_territory_area']), int(vals['border']),
                                                             int(vals['mask_widening']))
        if not names:
            area_note.object = ''
        elif any(k in saved for k in AREA_DEFAULTS):
            area_note.object = f'*Saved for **{rec["recording"]}**, filled in (change them if needed).*'
        else:
            area_note.object = ('*Project defaults (nothing saved for this video yet; the values you use here are '
                                'kept for it).*')
    slice_chunks = pn.widgets.TextInput(name='Chunk numbers for slice and grouping (empty = all)',
                                   placeholder='chunks 0 and 2: type 0,2', width=260)
    # motion-marker limits of the slice step (chromas_bridge.SLICE_OPTIONS), saved per dataset
    slice_labels = {'max_ecc': 'Max. eccentricity (0 = circle)', 'max_area': 'Max. marker area (px)',
                    'max_cv': 'Max. area variation (CV)', 'zero_proportion': 'Max. share of frames missing',
                    'zero_consecutive': 'Max. frames missing in a row', 'min_num_motion_markers': 'Min. number of markers',
                    'area_cutoff': 'Ignore chromatophores above (px)'}
    slice_defaults = {k: d for k, (_, d, _) in cb.SLICE_OPTIONS.items()}
    slice_in = {}
    for _k, (_flag, _d, _help) in cb.SLICE_OPTIONS.items():
        if isinstance(_d, int):
            slice_in[_k] = pn.widgets.IntInput(name=slice_labels[_k], value=_d, start=0, step=10 if _d >= 100 else 1,
                                               width=200)
        else:
            slice_in[_k] = pn.widgets.FloatInput(name=slice_labels[_k], value=_d, start=0, step=0.05, width=200)
    slice_help = pn.pane.Markdown('**What the motion-marker limits do**\n\n' + '\n'.join(
        f'- **{slice_labels[_k]}**: {_help}' for _k, (_f, _d, _help) in cb.SLICE_OPTIONS.items()),
        sizing_mode='stretch_width')
    # pixels per mm: entered only here (the other tabs show it read-only); one value per original video
    # one value per ORIGINAL video: choose the video (also one with no dataset yet, e.g. a new recording)
    ppm_ds = pn.widgets.Select(name='Original video', options={}, width=420)
    ppm = PpmControl(ppm_ds, 'Datasets tab', width=320, help_text=False, by_recording=True)   # the card explains it
    slice_reset = pn.widgets.Button(name='Reset to CHROMAS defaults', width=210)
    slice_note = pn.pane.Markdown('', sizing_mode='stretch_width')
    slice_state = {'loading': False, 'dataset': None}

    def _slice_values():
        return {k: w.value for k, w in slice_in.items()}

    def _slice_load(*_):
        # the limits saved for the first ticked dataset (or CHROMAS's defaults)
        names = [n for n in _selected() if n in state['zarrs']]
        ds = names[0] if names else None
        slice_state['dataset'] = ds
        values, saved = ps.load_settings(ds, 'slice', slice_defaults) if ds else (slice_defaults, None)
        slice_state['loading'] = True
        try:
            for k, w in slice_in.items():
                w.value = values[k]
        finally:
            slice_state['loading'] = False
        slice_note.object = ((f'*Motion-marker limits saved for **{ds}**.*' if saved else
                              f'*CHROMAS\'s defaults (nothing saved for **{ds}** yet).*') if ds else
                             '*Tick a dataset to see or change its limits.*')

    def _slice_save(*_):
        if not slice_state['loading'] and slice_state['dataset']:
            ps.save_settings(slice_state['dataset'], 'slice', _slice_values())

    def _slice_reset(_):
        for k, w in slice_in.items():
            w.value = slice_defaults[k]
    chunk_info = pn.pane.Markdown('', sizing_mode='stretch_width')
    video_kind = pn.widgets.Select(name='Quality-control video', options=list(cb.VIDEO_KINDS), width=170,
                                   value='segmentation')
    video_chunk = pn.widgets.IntInput(name='Chunk', value=0, start=0, width=70)
    video_secs = pn.widgets.IntInput(name='Seconds (0 = whole chunk)', value=20, start=0, width=170)
    video_btn = pn.widgets.Button(name='Make video', button_type='primary', disabled=bool(problems))
    import_btn = pn.widgets.Button(name='Import from CHROMAS (.zarr)', button_type='primary',
                                   disabled=bool(problems))
    load_btn = pn.widgets.Button(name='Load exported results')
    share_mode = pn.widgets.RadioButtonGroup(name='Share as', options=['One zip per dataset', 'One zip for all ticked'],
                                             value='One zip per dataset', button_type='primary', button_style='outline',
                                             width=330)
    share_btn = pn.widgets.Button(name='Share datasets (CSV)', button_type='primary', width=190)
    remove_btn = pn.widgets.Button(name='Remove from dashboard', button_type='warning')
    zarr_btn = pn.widgets.Button(name='Delete CHROMAS result (.zarr)', button_type='danger')
    confirm_text = pn.pane.Markdown('', sizing_mode='stretch_width')
    lookup_chk = pn.widgets.Checkbox(name='Also remove the saved lookup table of each', value=False)
    typed_in = pn.widgets.TextInput(name='Type the dataset name to confirm', width=320, visible=False)
    confirm_btn = pn.widgets.Button(name='Yes', button_type='danger', width=190)
    cancel_btn = pn.widgets.Button(name='Cancel', width=90)
    confirm_box = pn.Column(confirm_text, lookup_chk, typed_in, pn.Row(confirm_btn, cancel_btn), visible=False,
                            sizing_mode='stretch_width',
                            styles={'border': '2px solid #c0392b', 'border-radius': '6px', 'padding': '6px 14px'})
    pend = {'kind': None, 'names': []}
    status = pn.pane.Alert('', alert_type='info', visible=False, sizing_mode='stretch_width')
    # a busy bar and a clock next to the buttons, so a running job (a CHROMAS run, the slice step, a video) is seen
    # without scrolling to the output box
    job_bar = pn.indicators.Progress(name='job', active=False, value=None, bar_color='primary', visible=False,
                                     sizing_mode='stretch_width', height=18)
    job_text = pn.pane.Markdown('', visible=False, sizing_mode='stretch_width')
    stop_btn = pn.widgets.Button(name='Stop', button_type='danger', visible=False, width=90)
    log_view = pn.widgets.TextAreaInput(value='', disabled=True, height=160, sizing_mode='stretch_width',
                                        name='Output (newest first)')
    state = {'zarrs': {}, 'exported': {}, 'finished': 0, 'version': dataset_state.version(), 'n_log': 0, 't_log': 0.0}

    def _refresh(*_):
        df, state['zarrs'], state['exported'] = inventory(extra_in.value.strip() or None)
        table.value = df
        table.selection = []
        _show_chunks()
        _ppm_options()

    def _show_chunks(*_):
        # the chunks of the first ticked dataset with a result, and which ones the slice step can take together
        names = [n for n in _selected() if n in state['zarrs']]
        if not names:
            chunk_info.object = ''
            return
        rows, suggestion = cb.chunk_summary(state['zarrs'][names[0]])
        if not rows:
            chunk_info.object = ''
            return
        lines = ['| chunk | frames | chromatophores numbered |', '|---|---|---|']
        lines += [f"| {r['chunk']} | {r['frames']} | {r['chromatophores']} |" for r in rows]
        if suggestion:
            note = (f'**{names[0]}**: the chunks do not all have the same number of chromatophores, so the slice step '
                    f'cannot take them all. Type **{suggestion}** in the Chunks box (the largest group with the same number).')
        else:
            note = f'**{names[0]}**: every chunk has the same number of chromatophores, so leave the Chunks box empty.'
        chunk_info.object = note + '\n\n' + '\n'.join(lines)

    def _ppm_options(*_):
        # every original video: those in the CHROMAS data folder (copies map to their original), those with a value
        # and those of the datasets; labelled with their value and how many datasets use it
        recs = ps.known_recordings(cb.source_video_names(st))
        opts = {}
        for r in recs:
            v = ps.px_per_mm_of_recording(r)[0]
            n = len(ps.datasets_of_recording(r))
            opts[f'{r}  ({f"{v:.10g} px/mm" if v else "no value yet"}; {n} dataset{"s" if n != 1 else ""})'] = r
        cur = ps.recording_of(dataset_sel.value) if dataset_sel is not None and dataset_sel.value else None
        keep = (ppm_ds.value if ppm_ds.value in recs else
                cur['recording'] if cur and cur['recording'] in recs else (recs[0] if recs else None))
        ppm_ds.options = opts
        ppm_ds.value = keep

    def _ppm_follow_tick(*_):
        # ticking a dataset chooses its original video here
        for n in _selected():
            rec = ps.recording_of(n)
            if rec and rec['recording'] in ppm_ds.options.values():
                ppm_ds.value = rec['recording']
                return

    def _selected():
        df = table.value
        return [df.iloc[i]['dataset'] for i in (table.selection or []) if i < len(df)]

    def _method():
        return None if method_sel.value == METHOD_KEEP else method_sel.value

    def _say(msg):
        with _job_lock:
            _job['status'] = msg
        _poll()                                   # no job runs, so nothing else would show it

    def _extra(step):
        # quality checks / slice / grouping for the ticked datasets that have a CHROMAS result (.zarr)
        def handler(_):
            names = _selected()
            todo = [n for n in names if n in state['zarrs']]
            if not todo:
                _say('Failed: tick one or more datasets that have a CHROMAS result (.zarr) in the table.')
                return
            zarrs = dict(state['zarrs'])
            sv = _slice_values()
            try:
                chunks = cb.parse_chunk_list(slice_chunks.value)
            except ValueError as exc:
                _say(f'Failed: {exc}')
                return

            def run():
                for n in todo:
                    if step == 'extras':
                        cb.export_extras(zarrs[n], n, log=_log)
                    elif step == 'slice':
                        # each ticked dataset with its own saved limits (the boxes show the first one's)
                        vals = ps.load_settings(n, 'slice', slice_defaults)[0] if n != slice_state['dataset'] else sv
                        cb.run_extra_step(zarrs[n], n, step, log=_log, chunks=chunks, slice_values=vals)
                        try:
                            ex = cb.EXPORT_DIR / n / 'extras'
                            files = {f: (ex / f).read_text(encoding='utf-8') for f in
                                     ('motion_markers.csv', 'slices_summary.csv') if (ex / f).exists()}
                            files['command.txt'] = 'chromas slice <zarr> -n 1 -t 2 ' + ' '.join(cb.slice_args(vals)) + \
                                (f' --chunk-selection {chunks}' if chunks else '')
                            folder = ps.snapshot(n, 'slice', {**vals, 'chunks': chunks}, files,
                                                 {k: h for k, (_, _, h) in cb.SLICE_OPTIONS.items()})
                            _log(f'Settings and motion markers saved in {folder}')
                        except Exception as exc:
                            _log(f'The snapshot could not be saved: {exc}')
                    else:
                        cb.run_extra_step(zarrs[n], n, step, log=_log, chunks=chunks if step == 'cluster' else '')
                dataset_state.bump(select=todo[-1])
                tab = 'Chromatophores' if step == 'extras' else 'CHROMAS Reports'
                return f'{", ".join(todo)}: done. See the {tab} tab.'
            label = {'extras': 'Exporting quality checks', 'slice': 'Running the slice step (can take a while)',
                     'cluster': 'Running CHROMAS grouping',
                     'motor_units': 'Running the motor-unit analysis (PCA, ICA, clustering)'}[step]
            poller()
            _start(run, f'{label} for {", ".join(todo)}')
        return handler

    def _remeasure(_):
        # the area step again on the ticked datasets, with another minimum territory size, border and mask widening (project defaults 200, 20 and 20; a video's saved values win)
        todo = [n for n in _selected() if n in state['zarrs']]
        if not todo:
            _say('Failed: tick one or more datasets that have a CHROMAS result (.zarr) in the table.')
            return
        zarrs, mn, bd, dl = dict(state['zarrs']), int(area_min.value), int(area_border.value), int(area_dil.value)
        for n in todo:                       # keep these for the video (also used by its next CHROMAS run)
            rec = ps.recording_of(n)
            if rec:
                ps.save_run_settings(rec['recording'], {'min_territory_area': mn, 'border': bd, 'mask_widening': dl},
                                     by='Measure areas again')

        def run():
            for n in todo:
                cb.rerun_areas(zarrs[n], n, mn, bd, log=_log, dilation=dl)
            dataset_state.bump(select=todo[-1])
            return (f'{", ".join(todo)}: areas measured again (minimum territory {mn} px, border {bd} px, mask widening {dl}). Territory numbers can '
                    'change: run the slice, grouping and motor-unit steps again if you had run them.')
        poller()
        _start(run, f'Measuring areas again for {", ".join(todo)} (minimum territory {mn} px, border {bd} px, mask widening {dl})')

    def _video(_):
        # a quality-control video of one chunk, for the ticked datasets that have a CHROMAS result (.zarr)
        todo = [n for n in _selected() if n in state['zarrs']]
        if not todo:
            _say('Failed: tick one or more datasets that have a CHROMAS result (.zarr) in the table.')
            return
        zarrs, kind, chunk, secs = dict(state['zarrs']), video_kind.value, int(video_chunk.value), int(video_secs.value)

        def run():
            for n in todo:
                cb.make_video(zarrs[n], n, kind, chunk, secs, log=_log)
            dataset_state.bump(select=todo[-1])
            return f'{", ".join(todo)}: {kind} video of chunk {chunk} done. Play it in the Chromatophores tab (Quality checks).'
        poller()
        _start(run, f'Making the {kind} video of chunk {chunk} for {", ".join(todo)} (needs the CHROMAS Python; '
                    f'about as long as the video)')

    def _import(_):
        names = _selected()
        todo = [n for n in names if n in state['zarrs']]
        if not todo:
            _say('Failed: tick one or more datasets that have a CHROMAS result (.zarr) in the table.')
            return
        zarrs, method = dict(state['zarrs']), _method()
        known = dict(zip(table.value['dataset'], table.value['method']))

        def run():
            for n in todo:
                cb.import_dataset(zarrs[n], n, method=method or known.get(n) or None, log=_log)
            dataset_state.bump(select=todo[-1])
            skipped = [n for n in names if n not in todo]
            extra = f' Skipped (no .zarr found): {", ".join(skipped)}.' if skipped else ''
            return f'imported {", ".join(todo)}.{extra}'
        poller()
        _start(run, f'Importing {", ".join(todo)}')

    def _load(_):
        names = _selected()
        todo = [n for n in names if n in state['exported']]
        if not todo:
            _say('Failed: tick one or more datasets that are exported (the "exported" column).')
            return
        method = _method()
        def run():
            done = cb.load_exports(todo, method, log=_log)
            dataset_state.bump(select=done[-1] if done else None)
            return f'loaded {", ".join(done)}.'
        poller()
        _start(run, f'Loading {", ".join(todo)}')

    def _share(_):
        names = _selected()
        todo = [n for n in names if n in state['exported']]
        if not todo:
            _say('Failed: tick one or more exported datasets in the table (the "exported" column); the tick box in the '
                 'header ticks them all.')
            return
        combined = share_mode.value == 'One zip for all ticked'

        def run():
            paths = sd.share(todo, combined=combined, log=_log)
            if os.name == 'nt':
                os.startfile(str(paths[0].parent))                 # the dashboard runs on this computer
            skipped = [n for n in names if n not in todo]
            extra = f' Skipped (not exported): {", ".join(skipped)}.' if skipped else ''
            return (f'shared {len(todo)} dataset(s) as {len(paths)} zip file(s) in {paths[0].parent}.{extra}')
        poller()
        _start(run, f'Packing {", ".join(todo)} as CSV')

    def _close_confirm(*_):
        pend.update(kind=None, names=[], switch_to=None)
        confirm_box.visible = False
        typed_in.value = ''
        lookup_chk.value = False

    def _open_in_sidebar(names):
        """(refusal text or '', note for the confirm box): a dataset chosen in the sidebar is in use by the other tabs."""
        cur = getattr(dataset_sel, 'value', None) if dataset_sel is not None else None
        used = [n for n in names if n == cur]
        if not used:
            return '', ''
        others = [o for o in (dataset_sel.options.values() if isinstance(dataset_sel.options, dict)
                              else dataset_sel.options) if o not in names]
        if others:
            # the other tabs are showing it: they switch to another dataset when the removal is confirmed
            pend['switch_to'] = others[0]
            return '', (f'  \n**{used[0]} is the dataset the other tabs are showing; they will switch to '
                        f'{others[0]}.**')
        return '', (f'  \n**{used[0]} is open in the sidebar and is the only dataset. Reload the page (F5) after it is '
                    'gone.**')

    def _ask_remove(_):
        names = _selected()
        if not names:
            _say('Failed: tick one or more datasets in the table.')
            return
        pend['switch_to'] = None
        refusal, use_note = _open_in_sidebar(names)
        if refusal:
            _say(refusal)
            return
        protected = [n for n in names if n in cb.protected_names()]
        if protected:
            _say(f'Failed: {", ".join(protected)} are example datasets (named after a folder in examples/) and '
                 'cannot be removed here. Untick them.')
            return
        lines = []
        for n in names:
            plan = cb.removal_plan(n)
            what = '; '.join(f'{w}' + (f' ({f:,} files, {cb._human(b)})' if p is not None else '') for w, p, f, b in plan)
            kept = ('Kept: its CHROMAS result (.zarr), so **Import from CHROMAS** brings it back.' if n in state['zarrs']
                    else '**Warning: there is no .zarr for it here, so it cannot be brought back after this.**')
            lines.append(f'- **{n}**: removes {what or "nothing (already gone)"}. {kept}')
        confirm_text.object = ('**Remove from the dashboard?**  \n' + '\n'.join(lines) +
                               '  \nVideos, lookup tables and CHROMAS results are not touched unless you tick the box.' + use_note)
        pend.update(kind='remove', names=names)       # (switch_to set above when needed)
        lookup_chk.visible, typed_in.visible = True, False
        confirm_btn.name = 'Yes, remove from dashboard'
        confirm_box.visible = True

    def _ask_zarr(_):
        names = _selected()
        if len(names) != 1:
            _say('Failed: tick exactly one dataset to delete its CHROMAS result (.zarr).')
            return
        n = names[0]
        if n not in state['zarrs']:
            _say(f'Failed: {n} has no CHROMAS result (.zarr) in the list.')
            return
        use_note = ''                    # the other tabs read the exported files, not the .zarr: nothing to switch
        z = state['zarrs'][n]
        files, size = cb._tree_size(z)
        confirm_text.object = (
            f'**Delete the CHROMAS result of "{n}"?**  \nThe folder `{z}` ({files:,} files, {cb._human(size)}) is moved '
            f'into a `_deleted` folder beside it, not erased: move it back to restore it. The dashboard copies of the '
            f'dataset stay. Making the result again means running CHROMAS again, which takes hours for a long video.  \n'
            f'Type the dataset name below to confirm.' + use_note)
        pend.update(kind='zarr', names=[n])
        lookup_chk.visible, typed_in.visible = False, True
        typed_in.value = ''
        confirm_btn.name = 'Yes, delete the .zarr'
        confirm_box.visible = True

    def _confirm(_):
        kind, names = pend['kind'], list(pend['names'])
        if not kind or not names:
            return
        if kind == 'zarr':
            if typed_in.value.strip() != names[0]:
                _say(f'Nothing deleted: the name typed does not match "{names[0]}".')
                return
            z = state['zarrs'].get(names[0])

            def run():
                dest = cb.trash_zarr(z, log=_log)
                dataset_state.bump()
                return f'{names[0]}.zarr moved to {dest}. Move it back to restore it.'
            label = f'Moving the CHROMAS result of {names[0]} to _deleted'
        else:
            also = bool(lookup_chk.value)

            def run():
                for n in names:
                    cb.remove_dataset(n, also, log=_log)
                dataset_state.bump()
                return f'removed {", ".join(names)} from the dashboard (CHROMAS results kept).'
            label = f'Removing {", ".join(names)} from the dashboard'
        switch_to = pend.get('switch_to') if kind == 'remove' else None
        _close_confirm()
        if switch_to and dataset_sel is not None:
            dataset_sel.value = switch_to             # the other tabs leave the dataset before it goes
        poller()
        _start(run, label)

    def _stop(_):
        with _job_lock:
            if not _job['running']:
                return
            _job['stopping'] = True
        cb.request_stop()
        _poll()

    # each card shows the messages of its own buttons next to them (the status line at the top of the tab is out of
    # sight when you are down at card 8)
    card_msgs = {c: pn.pane.Alert('', alert_type='info', visible=False, sizing_mode='stretch_width', max_width=sc.HELP_WIDTH)
                 for c in (2, 4, 5, 6, 7, 8)}
    msg_where = {'card': None}
    # the progress of a job (bar, clock, Stop) is shown in the card whose button started it.  Each card has its OWN
    # progress widgets, fixed in place and only shown or hidden: moving one set of widgets between cards (an earlier
    # version) could leave a closed card drawn empty when opened
    card_jobs = {}
    for _c in card_msgs:
        _t = pn.pane.Markdown('', visible=False, sizing_mode='stretch_width')
        _s = pn.widgets.Button(name='Stop', button_type='danger', visible=False, width=90)
        _b = pn.indicators.Progress(name='job', active=False, value=None, bar_color='primary', visible=False,
                                    sizing_mode='stretch_width', height=18)
        card_jobs[_c] = (_t, _s, _b)
    card_slots = {c: pn.Column(pn.Row(card_jobs[c][0], card_jobs[c][1], sizing_mode='stretch_width', align='center'),
                               card_jobs[c][2], card_msgs[c], sizing_mode='stretch_width', margin=0)
                  for c in card_msgs}

    def _place(card):
        msg_where['card'] = card                    # (nothing is moved: _poll shows the progress in this card)

    def _at(card, fn):
        def handler(event):
            if not _job['running']:                  # a running job's progress stays where it is
                msg_where['card'] = card
                _place(card)
            for c, m in card_msgs.items():          # an older message of another card goes away
                if c != card:
                    m.visible = False
            return fn(event)
        return handler

    def _poll():
        with _job_lock:
            lines, msg, running, finished = list(_job['log'][-60:]), _job['status'], _job['running'], _job['finished']
            started, stopping, n_log = _job['started'], _job['stopping'], len(_job['log'])
        if n_log != state['n_log'] or not state['t_log']:          # new output: note when it came
            state['n_log'], state['t_log'] = n_log, time.time()
        log_view.value = '\n'.join(reversed(lines))
        status.visible = bool(msg)
        status.object = msg
        status.alert_type = ('info' if running else 'danger' if msg.startswith('Failed')
                             else 'warning' if msg.startswith('Stopped') else 'success')
        here = card_msgs.get(msg_where['card'])
        if here is not None:
            here.object, here.alert_type, here.visible = msg, status.alert_type, bool(msg)
        for c, (t_, s_, b_) in card_jobs.items():     # only the card that started the job shows its progress
            on = running and c == (msg_where['card'] or 2)
            if t_.visible != on:
                t_.visible = s_.visible = b_.visible = on
                b_.active = on
            s_.disabled = stopping
        job_text, stop_btn, job_bar = card_jobs[msg_where['card'] or 2]
        if running:
            secs = int(time.time() - started)
            stage = next((l for l in reversed(lines) if l.startswith('> ')), '')
            what = ('converting the video for the browser' if 'ffmpeg' in stage.lower() or 'libx264' in stage else
                    'CHROMAS is working' if stage else 'starting')
            pct = None                                  # chromas prints "(37.50%)" or a tqdm bar for the step it is on
            for l in reversed(lines[-3:]):
                m = re.search(r'(\d+(?:\.\d+)?)\s*%', l)
                if m:
                    pct = min(100.0, float(m.group(1)))
                    break
            job_bar.value = int(pct) if pct is not None else None   # None: a moving bar, progress unknown
            idle = int(time.time() - state['t_log'])
            text = f'**Working: {msg.rstrip(" .")}** - {what} - {secs // 60}:{secs % 60:02d} elapsed'
            if pct is not None:
                text += f' - this step {pct:.0f}%'
            if stopping:
                text = '**Stopping ...** the process is being ended'
            elif idle >= 30:
                text += f' - no new output for {idle // 60}:{idle % 60:02d} (press Stop if this is too long)'
            job_text.object = text
        for b in (import_btn, extras_btn, slice_btn, cluster_btn, units_btn, area_btn, video_btn):
            b.disabled = running or bool(problems)
        load_btn.disabled = running
        for b in (remove_btn, zarr_btn, confirm_btn):
            b.disabled = running
        if finished != state['finished'] or dataset_state.version() != state['version']:
            state['finished'], state['version'] = finished, dataset_state.version()
            _refresh()

    poller = dataset_state.poll_while_running(_poll, lambda: _job['running'], period=1500)

    # card headers name the ticked dataset(s) their buttons act on
    ticked_panes = [sc.ticked_label() for _ in range(5)]          # cards 4 to 8
    ppm_label = sc.ticked_label()

    def _ticked(*_):
        sc.set_ticked(ticked_panes, _selected())
    ppm_label_update = lambda *_: setattr(ppm_label, 'object', f'Video: <b>{ppm_ds.value}</b>' if ppm_ds.value else '')
    table.param.watch(_ticked, 'selection')
    ppm_ds.param.watch(ppm_label_update, 'value')
    ppm.param.watch(lambda *_: _ppm_options(), 'value')      # the list shows each video's value: keep it current

    class _PpmListFollow:                 # a value set anywhere (card 1, another window): relabel the list
        def changed(self, dataset, recording, value):
            doc = pn.state.curdoc
            if doc is not None:
                doc.add_next_tick_callback(_ppm_options)
            else:
                _ppm_options()
    ppm_ds._follow = _PpmListFollow()     # kept alive with the page (params_store holds it weakly)
    ps.subscribe(ppm_ds._follow.changed)
    table.param.watch(_show_chunks, 'selection')
    table.param.watch(_slice_load, 'selection')
    table.param.watch(_ppm_follow_tick, 'selection')
    table.param.watch(_area_load, 'selection')
    for _w in slice_in.values():
        _w.param.watch(_slice_save, 'value')
    slice_reset.on_click(_slice_reset)
    refresh_btn.on_click(_refresh)
    untick_btn.on_click(lambda _: setattr(table, 'selection', []))
    import_btn.on_click(_at(2, _import))
    extras_btn.on_click(_at(4, _extra('extras')))
    slice_btn.on_click(_at(4, _extra('slice')))
    cluster_btn.on_click(_at(4, _extra('cluster')))
    area_btn.on_click(_at(5, _remeasure))
    units_btn.on_click(_at(4, _extra('motor_units')))
    video_btn.on_click(_at(6, _video))
    for _t, _s, _b in card_jobs.values():
        _s.on_click(_stop)
    load_btn.on_click(_at(2, _load))
    remove_btn.on_click(_at(8, _ask_remove))
    share_btn.on_click(_at(7, _share))
    zarr_btn.on_click(_at(8, _ask_zarr))
    confirm_btn.on_click(_confirm)
    cancel_btn.on_click(_close_confirm)
    extra_in.param.watch(_refresh, 'value')
    if pn.state.curdoc is not None:
        pn.state.onload(lambda: (_poll(), poller() if _job['running'] else None))   # show a job already going
    _refresh()
    _ticked()
    ppm_label_update()

    setup = (pn.pane.Alert('CHROMAS is not set up, so results cannot be read from .zarr folders (exported results can '
                           'still be loaded): ' + '; '.join(problems), alert_type='warning', sizing_mode='stretch_width')
             if problems else pn.pane.Markdown(f'CHROMAS results are looked for in `{st["output_dir"]}`.'))
    intro = pn.pane.Markdown(
        'Brings CHROMAS results into the dashboard. **Import from CHROMAS** reads a finished CHROMAS dataset '
        '(`<name>.zarr`, using the CHROMAS Python), saves areas, positions and the territory picture to '
        '`processed/chromas_export/<name>/`, and loads them into the database for the CHROMAS tab. **Load exported '
        'results** only does the last part, for results exported earlier or on another computer. Runs started in the '
        'card 1 are imported automatically. Tick datasets in the table, then press a button. The dataset you work on in '
        'the other tabs is chosen in the sidebar; a new import is chosen there by itself.',
        sizing_mode='stretch_width', max_width=sc.HELP_WIDTH)
    H = sc.help_text
    card2 = sc.card(2, 'Import results', 'Bring finished CHROMAS results into the dashboard.', intro, setup,
                    pn.Row(extra_in, pn.Column(pn.Spacer(height=22), pn.Row(refresh_btn, untick_btn))), table,
                    pn.Row(method_sel, pn.Column(pn.Spacer(height=22), pn.Row(import_btn, load_btn))), card_slots[2], kind='setup')
    card3 = sc.card(3, 'Pixels per mm', 'Scale of the original video, used by every tab.',
                    H('One value per **original video**, used by every tab (areas in mm², rates, distances and speeds) '
                      'for every dataset made from it, now and later. A crop keeps the pixel size, so cropped copies '
                      'use their original\'s value.\n\n'
                      '- **A new video:** choose it in the list (every video in the CHROMAS data folder is there, with '
                      'or without datasets), type the value and press **Set**. Or type it in card 1 before its first '
                      'run.\n'
                      '- **Changing a value** changes it for every dataset of that video: the confirmation says how '
                      'many before anything changes. CHROMAS\'s results stay in pixels; only the mm values are worked '
                      'out again.\n'
                      '- Ticking a dataset in the table chooses its video here.'),
                    pn.Row(ppm_ds, ppm.panel()), kind='setup', extra=ppm_label)
    card4a = sc.card('4a', 'Motion-marker limits', 'The limits CHROMAS uses to choose motion markers for the slice step.',
                     H('CHROMAS follows the skin with *motion markers*: small, steady, round chromatophores that pass '
                       'every limit below. It slices only chromatophores whose centre lies inside a triangle of markers, '
                       'so markers spread over the whole frame let it slice more (see the map\'s **Motion markers and '
                       'slice coverage** on the Chromatophores tab). The shape limit excludes the most: a higher **max. '
                       'eccentricity** (for example 0.8) admits slightly elongated chromatophores. The limits are saved '
                       'for the ticked dataset and recorded with each run in `processed/exports/<dataset>/`.'),
                     pn.Row(*[slice_in[k] for k in ('max_ecc', 'max_area', 'max_cv', 'area_cutoff')]),
                     pn.Row(*[slice_in[k] for k in ('zero_proportion', 'zero_consecutive', 'min_num_motion_markers')],
                            pn.Column(pn.Spacer(height=22), slice_reset)),
                     pn.Column(slice_note, sizing_mode='stretch_width', margin=0), H(slice_help.object),
                     kind='process', collapsed=True, nested=True)
    card4 = sc.card(4, 'Extra CHROMAS steps', 'Quality checks, slicing for the flower plots, grouping and motor units '
                    '(they need the `.zarr`).',
                    pn.Row(extras_btn, slice_btn, cluster_btn, units_btn, slice_chunks),
                    card_slots[4],
                    H('**Export quality checks** saves pigment coverage, segmentation samples, registration between '
                      'chunks and motion markers for the Chromatophores tab (an import does this too). **Run slice step** '
                      'cuts each chromatophore into 36 wedges for the flower plots (minutes to an hour; the Chunks box '
                      'limits it to some chunks, for example 0,2, which a dataset needs when its chunks have different '
                      'numbers of chromatophores). **Run CHROMAS grouping** runs `chromas analyse cluster areas` on each '
                      'chunk of the Chunks box (empty: the chunks that match). **Run motor-unit analysis** (after the '
                      'slice step) runs the CHROMAS papers\' own method, `chromas ica` and `chromas analyse cluster ics`, '
                      'for the CHROMAS Reports tab.'),
                    chunk_info, card4a, kind='process', extra=ticked_panes[0])
    card5 = sc.card(5, 'Measure areas again', "Re-run CHROMAS's area step with another minimum area, border or mask "
                    'widening.',
                    pn.Row(area_min, pn.Column(pn.Spacer(height=22), suggest_btn), area_border, area_dil,
                           pn.Column(pn.Spacer(height=22), area_btn)),
                    pn.Column(suggest_out, sizing_mode='stretch_width', margin=0),
                    pn.Column(area_note, sizing_mode='stretch_width', margin=0),   # wrapped: a closed card keeps it hidden
                    card_slots[5],
                    H("Runs CHROMAS's area step (`chromas area`) on the ticked dataset again, then loads the result. "
                      'It uses three settings:\n\n'
                      '- **Minimum territory area** (px): territories smaller than this are left out. A smaller value '
                      'measures more, smaller territories, which are often debris.\n'
                      '- **Border** (px): territories this close to the edge of the frame are left out. 0 keeps them '
                      'all, including chromatophores cut off by the edge (their areas read too small).\n'
                      '- **Mask widening** (passes): CHROMAS measures only the chromatophores in the largest connected '
                      'patch of pigment, which it takes as the skin. Before looking for that patch it grows the pigment '
                      'by about 4.5 px per pass on every side, so two spots join when the gap between them is less than '
                      'about 9 px per pass: about 90 px at 10 passes, about 540 px at 60. More passes join '
                      'chromatophores that lie further apart; they also widen the outer territories into the gaps.\n\n'
                      'The values you use are kept for the video and filled in for its next run. Measuring again can '
                      'renumber the territories, so run the slice, grouping and motor-unit steps again afterwards.'),
                    kind='process', collapsed=False, extra=ticked_panes[1])   # open: it is used often
    card6 = sc.card(6, 'Quality-control video', "Draw CHROMAS's segmentation or territories on the footage.",
                    pn.Row(video_kind, video_chunk, video_secs, pn.Column(pn.Spacer(height=22), video_btn)),
                    card_slots[6],
                    H('`chromas generate` draws what it found on the footage - the **segmentation** (what it took for '
                      'pigment) or each chromatophore\'s **territory** - for one chunk, from its start. Play it in the '
                      'Chromatophores tab, Quality checks. The best way to see pigment it missed, or debris it took for '
                      'pigment.'),
                    kind='process', collapsed=True, extra=ticked_panes[2])
    card7 = sc.card(7, 'Share datasets (CSV)', 'A zip of CSV files, pictures, `settings.csv` and a README for a student '
                    'or collaborator.',
                    pn.Row(share_btn, share_mode),
                    card_slots[7],
                    H('Tick one, several or all (the tick box in the table header), then **Share datasets (CSV)**. Each '
                      'zip holds the dataset\'s CSV files (areas, positions, focus, quality checks and, if analysed, the '
                      'activation results), the outline pictures, `dataset_info.csv` (how it was made), `settings.csv` '
                      '(the dashboard settings, including pixels per mm) and a README explaining every file and column. '
                      'They open in Excel, R, Python or MATLAB with no CHROMAS or dashboard. **One zip for all ticked** '
                      'puts them in one file, a folder each, with `datasets.csv` listing them. The zips go to '
                      '`processed\\shared`, which opens when they are ready.'),
                    kind='output', extra=ticked_panes[3])
    card8 = sc.card(8, 'Remove datasets', 'Take datasets out of the dashboard, or delete a CHROMAS result.',
                    pn.Row(remove_btn, zarr_btn),
                    card_slots[8], confirm_box,
                    H('**Remove from dashboard** deletes the dataset\'s database rows, exported files and Activation '
                      'results; its CHROMAS result (.zarr) is kept, so it can be imported again. **Delete CHROMAS result '
                      '(.zarr)** moves one result folder into a `_deleted` folder (recoverable) and asks you to type its '
                      'name. Example datasets (named after a folder in `examples/`) are never removed.',
                      styles={'color': '#a32d2d'}),
                    kind='danger', extra=ticked_panes[4])
    _place(msg_where['card'] or 2)
    return pn.Column(
        run_form(), card2, card3, card4, card5, card6, card7, card8,
        log_view,
        sizing_mode='stretch_width')
