"""Datasets tab for the dashboard: everything that builds CHROMAS data, in one place.

Used by chromatophore_holoviews.py (one line: a tab).  At the top, the form that runs CHROMAS on a video
(chromas_view.run_form).  Below, every dataset found anywhere, with its two parts:

    CHROMAS result   <name>.zarr, in the CHROMAS output folder or the archive folder (its path is in the table)
    dashboard tables processed/chromas_export/<name>/ (Parquet) + its rows in processed/gl_chromas.duckdb

Under the table, three buttons act on the ticked datasets: Remove from Dashboard (chromas_bridge.remove_dataset),
Archive CHROMAS result (archive_result) and Restore CHROMAS result (restore_dataset: back from the archive, and
loaded again if it was removed).  Runs in a background thread, one job at a time.
"""
import json
import os
from pathlib import Path
import re
import threading
import time
from datetime import datetime

import numpy as np
import pandas as pd
import table_files as tables   # Parquet tables (table_files.py; not PyTables)
import panel as pn

import chromas_activation as ca
import chromas_bridge as cb
import dataset_state
import params_store as ps
import share_datasets as sd
import dataset_packages as dp
from chromas_view import run_form
from ppm_control import PpmControl
import section_card as sc
import territory_suggest as tsug

pn.extension('tabulator')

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
    out['method'] = ri.get('method', '')
    for key, name in (('slices', 'slice step'), ('clusters', 'grouping'), ('motor_units', 'motor units')):
        out[name] = ('stale' if stale else 'yes') if found.get(key) else 'no'
    out['colours'] = (exp / 'lookup_table.npz').exists()
    rs = dict(ri.get('run_settings') or {})
    if len(rs) < 5:                                         # older result: the settings from the run log
        for k, v in _settings_from_log().get(exp.name, {}).items():
            rs.setdefault(k, v)
    try:                                                    # focus and min chunk are also in the result itself
        attrs = json.loads((exp / 'info.json').read_text(encoding='utf-8')).get('attrs', {})
        rs.setdefault('focus_threshold', attrs.get('focus_threshold'))
        rs.setdefault('min_chunk_frames', attrs.get('min_chunk_duration'))
    except (OSError, ValueError):
        pass
    out['run_settings'] = rs
    out['table'] = _table_info(exp) if out['colours'] else ('', '', '')
    return out


_LOG_SETTINGS = {'mtime': None, 'by_dataset': {}}
_RUN_FLAGS = {'--focus-threshold': ('focus_threshold', float), '--min-chunk-duration': ('min_chunk_frames', int),
              '--cleanqueen-dilation-iterations': ('mask_widening', int), '--remove-border': ('border', int),
              '--cleanqueen-min-area': ('min_territory_area', int),
              '-cqd': ('mask_widening', int), '-rb': ('border', int), '-cma': ('min_territory_area', int)}


_CHROMAS_AREA_DEFAULTS = {'mask_widening': 10, 'border': 40, 'min_territory_area': 200}   # chromas run / area defaults


def _settings_from_log():
    """{dataset: settings} from the commands in processed/chromas_last_run.log (`chromas run` and `chromas area`, the
    later ones winning), for results made before the settings were recorded with them (run_info.json).  Read again only
    when the log changes."""
    log = cb.PROCESSED_DIR / 'chromas_last_run.log'
    m = _mtime(log)
    if m == _LOG_SETTINGS['mtime']:
        return _LOG_SETTINGS['by_dataset']
    out = {}
    try:
        with open(log, encoding='utf-8', errors='replace') as fh:
            for line in fh:
                if not line.startswith('> ') or ('chromas.exe run ' not in line and 'chromas.exe area ' not in line):
                    continue
                parts = line[2:].split()
                if 'run' in parts[1:2]:
                    zarr = parts[parts.index('--output-name') + 1] if '--output-name' in parts else None
                else:
                    zarr = parts[2] if len(parts) > 2 else None
                if not zarr or not zarr.endswith('.zarr'):
                    continue
                ds = re.split(r'[\\/]', zarr)[-1][:-5]
                rec = out.setdefault(ds, {})
                rec.update(_CHROMAS_AREA_DEFAULTS)              # a flag left out: CHROMAS's own default was used
                for i, tok in enumerate(parts[:-1]):
                    if tok in _RUN_FLAGS:
                        key, kind = _RUN_FLAGS[tok]
                        try:
                            rec[key] = kind(parts[i + 1])
                        except ValueError:
                            pass
    except OSError:
        pass
    _LOG_SETTINGS.update(mtime=m, by_dataset=out)
    return out


def _table_info(exp):
    """(colours counted, Yellow edges setting, warmth of the pale colours) from the lookup table kept with a result.
    Tables from before Yellow edges (9 Dec 2026) say only whether pale colours were added."""
    try:
        with np.load(exp / 'lookup_table.npz', allow_pickle=False) as d:
            n = int((d['weights'] > 0).sum())
            pale = 'pale_edges' in d.files and bool(d['pale_edges'])
            warmth = float(d['pale_warmth']) if pale else ''
            steps = round(float(d['weights'].size) ** (1 / 3))
            if 'edge_fit' in d.files:
                s = str(d['edge_fit'])
                if s == 'On' and 'edge_point' in d.files:
                    s += f' ({round(100 * float(d["edge_point"]))}%)'
                return n, f'Edge fit {s}, {steps} steps', warmth
            if 'yellow_edges' in d.files:
                s = str(d['yellow_edges'])
                if s != 'Off' and 'edge_point' in d.files:
                    s += f' ({round(100 * float(d["edge_point"]))}%)'
                return n, f'Yellow edges {s}', warmth
            if 'pale_edges' not in d.files:
                return n, 'not recorded', ''
            return n, ('pale colours only' if pale else 'Off'), warmth
    except (OSError, ValueError, KeyError):
        return '', '', ''


def _scale_and_roi(dataset):
    """The last columns of the table: pixels per mm of the dataset's recording (params_store, the one value per
    original video), and the ROI: the crop of the copy
    CHROMAS ran on, from its Video-tab record, as x_y_width_height in the original's pixels ('full frame' for an
    uncropped copy, '' when the video has no Video-tab record)."""
    try:
        ppm = float(ps.px_per_mm(dataset)[0] or 0)
    except Exception:
        ppm = 0.0
    try:
        rec = ps.recording_of(dataset) or {}
    except Exception:
        rec = {}
    crop = rec.get('copy_crop')
    roi = '' if crop is None else ('full frame' if crop == 'none' else '_'.join(str(crop).split()))
    return {'px/mm': round(ppm, 4) if ppm else '', 'ROI': roi}


def _blank(v):
    """A setting for the table: '' when not known."""
    return '' if v is None else v


def _yn(flag):
    """'yes' or 'no', like the other columns of the table."""
    return 'yes' if flag else 'no'


def inventory():
    """One row per dataset found anywhere: its CHROMAS result (output or archive folder), its dashboard tables
    (exported files + database), Activation results.  Returns (table, usable results {name: .zarr}, exported
    folders, cb.locate_results())."""
    found = cb.locate_results()
    zarrs = {n: r['path'] for n, r in found.items() if r['where'] in ('here', 'archived')}
    exported = {d.name: d for d in ca.EXPORT_DIR.iterdir() if (d / 'info.json').exists()} if ca.EXPORT_DIR.exists() else {}
    in_db = {r[0]: r for r in cb.list_datasets()}
    stats = cb.area_summary()
    # a dataset whose only trace is a trashed result (older Delete or Move to trash) is not listed
    names = sorted(n for n in set(found) | set(exported) | set(in_db)
                   if n in exported or n in in_db or found[n]['where'] != 'trash')
    rows = []
    for n in names:
        exp = exported.get(n)
        has_pos = bool(exp and tables.exists(exp / 'centroids.csv'))
        analysed = (ca.OUT_DIR / n / 'summary.json').exists()
        loaded = bool(exp) and n in in_db
        if not loaded:
            todo = ('Restore CHROMAS result to load it' if (n in zarrs or exp) else
                    'Nothing to load: run CHROMAS on the video again')
        elif not has_pos:
            todo = ('No positions: Remove from Dashboard, then Restore CHROMAS result' if n in zarrs else
                    'No positions (Chromatophores tab only)')
        elif not analysed:
            todo = 'Ready: analyse in the Activation tab'
        else:
            todo = 'Done'
        db = in_db.get(n)
        sm = run_summary(exp, stats.get(n)) if exp else {}
        method = (db[4] or '') if db else ''
        if method and exp and not sm.get('method'):
            cb.update_run_info(n, method=method)     # recorded with the files, so it survives an unload
        method = method or sm.get('method', '')
        measured = sm.get('measured')
        rows.append({'_loaded': loaded, 'dataset': n, 'CHROMAS result (.zarr)': str(zarrs[n]) if n in zarrs else '',
                     'next step': todo, 'positions': _yn(has_pos),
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
                     'quality checks': _yn(exp and (exp / 'extras' / 'extras.json').exists()),
                     # how the result was made (run settings; Measure areas again changes the last three)
                     'focus threshold': _blank(sm.get('run_settings', {}).get('focus_threshold')),
                     'min chunk (frames)': _blank(sm.get('run_settings', {}).get('min_chunk_frames')),
                     'mask widening': _blank(sm.get('run_settings', {}).get('mask_widening')),
                     'border (px)': _blank(sm.get('run_settings', {}).get('border')),
                     'min territory area (px)': _blank(sm.get('run_settings', {}).get('min_territory_area')),
                     'colours counted': sm.get('table', ('', '', ''))[0] if method == 'lookup' else '',
                     'edge fit': sm.get('table', ('', '', ''))[1] if method == 'lookup' else '',
                     'pale warmth (b*)': sm.get('table', ('', '', ''))[2] if method == 'lookup' else '',
                     **_scale_and_roi(n)})
    return pd.DataFrame(rows), zarrs, exported, found


def datasets_panel(dataset_sel=None):
    """The Datasets tab.  dataset_sel is the sidebar selector: a dataset that is open there cannot be removed or have its
    result deleted while other datasets exist (the other tabs are showing it)."""
    st = cb.settings()
    problems = cb.check_install(st)
    # the archive folder: CHROMAS results moved there (Archive, under the table) are found, loaded and used by the extra steps
    archive_in = pn.widgets.TextInput(name='Archive folder for CHROMAS results (remembered)', width=420,
                                      value=cb.archive_dir(), placeholder=r'e.g. E:\chromas_archive')
    refresh_btn = pn.widgets.Button(name='Refresh', width=90)
    show_removed = pn.widgets.Checkbox(name='Also show datasets not in the dashboard (removed, or not loaded yet)',
                                       value=False, margin=(14, 10, 0, 10))
    untick_btn = pn.widgets.Button(name='Untick all', width=100)
    table = pn.widgets.Tabulator(pd.DataFrame(), show_index=False, disabled=True, theme='midnight',
                                 selectable='checkbox', height=320, sizing_mode='stretch_width')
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
        names = [n for n in _selected() if tables.exists(ps.EXPORT_DIR / str(n) / 'centroids.csv')]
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
    share_mode = pn.widgets.RadioButtonGroup(name='Share as', options=['One zip per dataset', 'One zip for all ticked'],
                                             value='One zip per dataset', button_type='primary', button_style='outline',
                                             width=330)
    share_btn = pn.widgets.Button(name='Share datasets (CSV)', button_type='primary', width=190)
    remove_btn = pn.widgets.Button(name='Remove from Dashboard', button_type='warning', width=200)
    archive_btn = pn.widgets.Button(name='Archive CHROMAS result (.zarr)', button_type='primary', width=250)
    restore_btn = pn.widgets.Button(name='Restore CHROMAS result', button_type='success', width=220)
    # packages for another computer (dataset_packages.py)
    send_btn = pn.widgets.Button(name='Send to another computer', button_type='primary', width=220)
    send_zarr = pn.widgets.Checkbox(name='include the CHROMAS result (.zarr; large, needed only for the extra steps)',
                                    value=False, margin=(14, 10, 0, 10))
    add_path = pn.widgets.TextInput(name='Package from another computer (.zip, or a folder of them)', width=480,
                                    placeholder=r'e.g. C:\Users\joeac\Downloads\FASTEC-..._20261204_1730.zip')
    add_btn = pn.widgets.Button(name='Add from another computer', button_type='primary', width=220)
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
    log_view = pn.widgets.TextAreaInput(value='', disabled=True, height=160, sizing_mode='stretch_width',
                                        name='Output (newest first)')
    state = {'zarrs': {}, 'exported': {}, 'found': {}, 'finished': 0, 'version': dataset_state.version(), 'n_log': 0,
             't_log': 0.0}

    def _refresh(*_):
        df, state['zarrs'], state['exported'], state['found'] = inventory()
        if len(df):
            hidden = int((~df['_loaded']).sum())
            show_removed.name = (f'Also show the {hidden} dataset(s) not in the dashboard (removed, or not loaded yet)'
                                 if hidden else 'Also show datasets not in the dashboard (none now)')
            if not show_removed.value:
                df = df[df['_loaded']]
            df = df.drop(columns=['_loaded'])
            # newest import first ('YYYY-MM-DD HH:MM' text sorts as time; datasets never imported, '', go last);
            # the same name order breaks ties.  A click on a column header still sorts by that column.
            df = df.sort_values(['imported (UTC)', 'dataset'], ascending=[False, True], kind='stable').reset_index(drop=True)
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
                            files = {f: tables.csv_text(ex / f, bom=False) for f in
                                     ('motion_markers.csv', 'slices_summary.csv') if tables.exists(ex / f)}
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

    def _restore_ds(_):
        # Restore CHROMAS result: an archived result comes back to this PC, and the dataset is loaded into the
        # dashboard if it is not (from its saved files, else from the result; nothing is rerun)
        names = _selected()
        if not names:
            _say('Failed: tick one or more datasets in the table.')
            return
        known = dict(zip(table.value['dataset'], table.value['method']))

        def run():
            done, failed = [], []
            for n in names:
                try:
                    done.append(f'{n}: {cb.restore_dataset(n, method=known.get(n) or None, log=_log)}')
                except ValueError as exc:
                    failed.append(str(exc))
            dataset_state.bump(select=names[-1] if not failed else None)
            return '; '.join(done) + ('. Not restored: ' + ' '.join(failed) if failed else '.')
        poller()
        _start(run, f'Restoring {", ".join(names)}')

    def _send(_):
        names = [n for n in _selected() if n in state['exported']]
        if not names:
            _say('Failed: tick one or more datasets in the table.')
            return
        include = bool(send_zarr.value)

        def run():
            paths = dp.make_packages(names, include_result=include, log=_log)
            if os.name == 'nt':
                os.startfile(str(paths[0].parent))                 # the dashboard runs on this computer
            return (f'{len(paths)} package(s) in {paths[0].parent}: copy them to the other computer (USB drive, Drive, '
                    f'server) and use Add from another computer there.')
        poller()
        _start(run, f'Packing {", ".join(names)} for another computer')

    def _add(_):
        where = add_path.value.strip().strip('"')
        if not where:
            _say('Failed: type the path of the package (.zip) or of a folder of packages.')
            return

        def run():
            added, problems = dp.add_packages(where, log=_log)
            if added:
                dataset_state.bump(select=added[-1])
            msg = f'added {", ".join(added)}.' if added else 'nothing added.'
            return msg + (' Not added: ' + ' '.join(problems) if problems else '')
        poller()
        _start(run, 'Adding from another computer')

    def _share(_):
        names = _selected()
        todo = [n for n in names if n in state['exported']]
        if not todo:
            _say('Failed: tick one or more datasets whose dashboard copy is there (the "dashboard copy" column); the '
                 'tick box in the header ticks them all.')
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
            kept = ('Kept: its CHROMAS result and settings, so **Restore CHROMAS result** brings it back.'
                    if n in state['zarrs'] else
                    '**Warning: it has no CHROMAS result, so it cannot be brought back after this.**')
            lines.append(f'- **{n}**: removes {what or "nothing (already gone)"}. {kept}')
        confirm_text.object = ('**Remove from the Dashboard?**  \n' + '\n'.join(lines) +
                               '  \nVideos, lookup tables and CHROMAS results are not touched unless you tick the box.' + use_note)
        pend.update(kind='remove', names=names)       # (switch_to set above when needed)
        lookup_chk.visible, typed_in.visible = True, False
        confirm_btn.name = 'Yes, remove'
        confirm_box.visible = True

    def _where(n):
        return state['found'].get(n, {}).get('where')

    def _ask(kind, names, title, lines, button, note='', typed=False):
        """Show the confirmation box for one of the actions under the table."""
        confirm_text.object = f'**{title}**  \n' + '\n'.join(lines) + (f'  \n{note}' if note else '')
        pend.update(kind=kind, names=names)
        lookup_chk.visible, typed_in.visible = kind == 'remove', typed
        typed_in.value = ''
        typed_in.name = 'Type empty to confirm' if typed else typed_in.name
        confirm_btn.name = button
        confirm_box.visible = True

    def _size(path):
        return cb._human(cb._tree_size(path)[1])

    def _ask_archive(_):
        if not archive_in.value.strip():
            _say('Failed: type the archive folder first (for example a folder on an external drive or the lab server).')
            return
        names = [n for n in _selected() if _where(n) == 'here']
        if not names:
            _say('Failed: tick datasets whose CHROMAS result is in the CHROMAS output folder (not archived).')
            return
        _ask('archive', names, f'Move {len(names)} CHROMAS result(s) to the archive?',
             [f'- {n} ({_size(state["found"][n]["path"])})' for n in names], 'Yes, archive',
             f'To `{archive_in.value.strip()}`. On another drive or a server each one is copied, checked, and only then '
             'removed here. Every tab keeps working; **Restore CHROMAS result** brings it back.')

    def _confirm(_):
        kind, names = pend['kind'], list(pend['names'])
        if not kind or not names:
            return
        if kind == 'archive':
            def run():
                for n in names:
                    cb.archive_result(n, log=_log)
                    dataset_state.bump()
                return f'archived {", ".join(names)} to {cb.archive_dir()}.'
            label = f'Archiving {", ".join(names)}'
        else:
            also = bool(lookup_chk.value)

            def run():
                for n in names:
                    cb.remove_dataset(n, also, log=_log)
                cb.compact_db(log=_log)                # give back the removed rows' space in gl_chromas.duckdb
                dataset_state.bump()
                return (f'removed {", ".join(names)} from the dashboard (CHROMAS results and settings kept; '
                        f'Restore CHROMAS result brings them back).')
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
    # sight when you are down at card 7)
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
        for b in (extras_btn, slice_btn, cluster_btn, units_btn, area_btn, video_btn):
            b.disabled = running or bool(problems)
        for b in (remove_btn, archive_btn, restore_btn, send_btn, add_btn, confirm_btn):
            b.disabled = running
        if finished != state['finished'] or dataset_state.version() != state['version']:
            state['finished'], state['version'] = finished, dataset_state.version()
            _refresh()

    poller = dataset_state.poll_while_running(_poll, lambda: _job['running'], period=1500)

    # card headers name the ticked dataset(s) their buttons act on
    ticked_panes = [sc.ticked_label() for _ in range(5)]          # cards 4 to 7 (the last one is unused)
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
    extras_btn.on_click(_at(4, _extra('extras')))
    slice_btn.on_click(_at(4, _extra('slice')))
    cluster_btn.on_click(_at(4, _extra('cluster')))
    area_btn.on_click(_at(5, _remeasure))
    units_btn.on_click(_at(4, _extra('motor_units')))
    video_btn.on_click(_at(6, _video))
    for _t, _s, _b in card_jobs.values():
        _s.on_click(_stop)
    remove_btn.on_click(_at(2, _ask_remove))
    share_btn.on_click(_at(7, _share))
    archive_btn.on_click(_at(2, _ask_archive))
    restore_btn.on_click(_at(2, _restore_ds))
    send_btn.on_click(_at(2, _send))
    add_btn.on_click(_at(2, _add))
    show_removed.param.watch(_refresh, 'value')

    def _set_archive(e):
        cb.set_archive_dir(e.new)
        _refresh()
    archive_in.param.watch(_set_archive, 'value')
    confirm_btn.on_click(_confirm)
    cancel_btn.on_click(_close_confirm)
    if pn.state.curdoc is not None:
        pn.state.onload(lambda: (_poll(), poller() if _job['running'] else None))   # show a job already going
    _refresh()
    _ticked()
    ppm_label_update()

    def _where_text():
        arch = cb.archive_dir()
        note = ''
        if arch and not Path(arch).is_dir():
            note = (' **This archive folder does not exist** (check the spelling, or connect the drive); Archive '
                    'creates it if the drive is there.')
        return (f'CHROMAS results are looked for in `{st["output_dir"]}`'
                + (f' and in the archive folder `{arch}`.' if arch else '.') + note)
    setup = (pn.pane.Alert('CHROMAS is not set up, so CHROMAS results cannot be read (datasets with a dashboard copy '
                           'can still be loaded): ' + '; '.join(problems), alert_type='warning', sizing_mode='stretch_width')
             if problems else pn.pane.Markdown(_where_text()))
    if not problems:
        archive_in.param.watch(lambda *_: setattr(setup, 'object', _where_text()), 'value')
    intro = pn.pane.Markdown(
        'The table lists every dataset. **CHROMAS result (.zarr)** shows where its CHROMAS result is: the CHROMAS '
        'output folder, the archive folder, or empty when there is none. The tabs work from the dashboard\'s own '
        'tables, with or without it; the extra steps (cards 4 to 6) need it. **Next step** says what to do. Runs '
        'started in card 1 appear here by themselves. The dataset name is the `.zarr` folder\'s name: never rename one. '
        'The dataset the other tabs show is chosen in the sidebar.',
        sizing_mode='stretch_width', max_width=sc.HELP_WIDTH)
    H = sc.help_text
    card2 = sc.card(2, 'Datasets', 'Every dataset, where its CHROMAS result is, and how good the run is.', intro,
                    setup, pn.Row(refresh_btn, untick_btn, show_removed), table,
                    pn.pane.Markdown('**With the ticked datasets:**', margin=(10, 10, 0, 10)),
                    pn.Row(remove_btn, archive_btn, restore_btn),
                    pn.Row(send_btn, send_zarr),
                    pn.Row(add_path, pn.Column(pn.Spacer(height=22), add_btn)),
                    card_slots[2], confirm_box,
                    H('- **Remove from Dashboard**: takes the dataset out of the dashboard (its tables and Activation '
                      'results) and out of this table. Its CHROMAS result and settings are kept: tick **Also show '
                      'datasets not in the dashboard** to see it again and restore it.\n'
                      '- **Archive CHROMAS result (.zarr)**: moves the CHROMAS result to the archive folder below '
                      '(another drive or a server: copied, checked, then removed here). Every tab keeps working.\n'
                      '- **Restore CHROMAS result**: brings an archived result back to this PC, and puts the dataset back '
                      'into the dashboard if it was removed (from its saved tables, else from the result; nothing is '
                      'rerun).\n'
                      '- **Send to another computer**: one zip per ticked dataset in `processed\\packages` (opens when '
                      'ready), with its tables, Activation results, settings and the pixels per mm of its video; tick '
                      '**include the CHROMAS result** only if the other computer needs the extra steps.\n'
                      '- **Add from another computer**: type the path of a package (or a folder of packages) copied '
                      'here, then press it: the dataset arrives ready in every tab. One that already exists here is not '
                      'overwritten. (**Share datasets (CSV)** in card 7 is different: CSV files for people, not for a '
                      'dashboard.)'),
                    archive_in, kind='setup')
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
    _place(msg_where['card'] or 2)
    return pn.Column(
        run_form(), card2, card3, card4, card5, card6, card7,
        log_view,
        sizing_mode='stretch_width')
