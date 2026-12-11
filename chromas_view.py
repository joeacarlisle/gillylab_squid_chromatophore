"""CHROMAS parts of the dashboard: the run form (in the Datasets tab) and the Chromatophores tab, which shows the
chromatophore areas of the dataset chosen in the sidebar (dataset_state.py).

Used by chromatophore_holoviews.py and import_view.py.  Reads processed/gl_chromas.duckdb, which chromas_bridge.py
writes.  The database is opened read-only for each query and closed again, so a run that is importing results is
not blocked by the dashboard (and the other way round).

What CHROMAS measures: for every chromatophore it follows through the video, the area in pixels of its pigment
sac.  A chromatophore expands when the muscles pull its sac open and contracts when they relax, so the area
over time is the direct record of that cell's activity.  Brightness-in-a-box (the other tabs) is the sum of many.
"""
import re
import threading
import time
import weakref
from pathlib import Path

import duckdb
import holoviews as hv
import numpy as np
import pandas as pd
import table_files as tables   # Parquet tables (table_files.py; not PyTables)
import panel as pn

import chromas_bridge as cb
import lookup_picker as lp
import chromatophore_views as cv
import params_store as ps
from ppm_control import PpmControl
import section_card as sc
from replay_view import cell_colour
import dataset_state

hv.extension('bokeh')            # also loaded by the dashboard; repeating it is harmless
import plot_tools  # noqa: E402
plot_tools.enable()                  # a full-screen button on every plot
pn.extension('tabulator')

HEATMAP_MAX_COLUMNS = 1500          # the heat map averages frames together beyond this many columns
TOP_N = 10                     # chromatophores the Plot top button chooses (the first of the list's order)
cv.TOP_N_DEFAULT = TOP_N
_job = {'running': False, 'log': [], 'status': '', 'started': 0.0, 'stopping': False}     # one run at a time; shared by all browser sessions
_job_lock = threading.Lock()


def _q(sql, params=()):
    """Run a query on gl_chromas.duckdb (read-only, opened per call).  None if the database does not exist yet."""
    if not cb.CHROMAS_DB_PATH.exists():
        return None
    con = duckdb.connect(str(cb.CHROMAS_DB_PATH), read_only=True)
    try:
        return con.execute(sql, params).df()
    finally:
        con.close()


def _timing(label):
    return plot_tools.timing('chromatophores tab', label)


_cache = {}


def _db_stamp():
    """Changes whenever the database does: an import, a slice step, ... (the dashboard bumps dataset_state's version
    after each, and the files' times catch a change made elsewhere)."""
    out = [dataset_state.version()]
    for suffix in ('', '.wal'):
        f = Path(str(cb.CHROMAS_DB_PATH) + suffix)
        out.append(f.stat().st_mtime_ns if f.exists() else 0)
    return tuple(out)


def _cached(key, compute):
    """compute() once per database state: the same query is needed by several parts of the tab."""
    stamp = _db_stamp()
    hit = _cache.get(key)
    if hit is None or hit[0] != stamp:
        with _timing(f'query {key[0]}'):
            hit = _cache[key] = (stamp, compute())
    return hit[1]


def _datasets():
    df = _cached(('runs',), lambda: _q('SELECT * FROM chromas_runs ORDER BY imported_utc DESC'))
    return df.copy() if df is not None else pd.DataFrame()


SORTS = ('Hand picked', 'Biggest change (px)', 'Biggest change for its size', 'Largest at rest')
SORT_NOTES = {
    SORTS[0]: 'click chromatophores on the map to list and plot them, in number order; kept for this dataset. Tick '
              'or untick one in the list, or click it on the map, to plot it or take it off the graph; **Clear graph** '
              'empties the list (the default)',
    SORTS[1]: 'range of its area (95th minus 5th percentile), in pixels: large chromatophores first. Your picks stay '
              f'chosen; **Plot top {TOP_N}** chooses the top {TOP_N} instead',
    SORTS[2]: 'that range divided by its median area: small ones that swell a lot first. Your picks stay chosen; '
              f'**Plot top {TOP_N}** chooses the top {TOP_N} instead',
    SORTS[3]: 'its area at rest (10th percentile, the resting size the Activation tab uses), in pixels. Your picks '
              f'stay chosen; **Plot top {TOP_N}** chooses the top {TOP_N} instead',
}


def _cell_order(dataset_id, sort):
    """Chromatophore numbers in the order of `sort` (largest value first; never measured ones last), or in number
    order for Hand picked."""
    expr = {SORTS[1]: 'quantile_cont(area, 0.95) - quantile_cont(area, 0.05)',
            SORTS[2]: '(quantile_cont(area, 0.95) - quantile_cont(area, 0.05)) / nullif(median(area), 0)',
            SORTS[3]: 'quantile_cont(area, 0.10)'}.get(sort, 'NULL')
    rows = _cached(('cell order', dataset_id, sort), lambda: _q(f"""
        SELECT chromatophore, CASE WHEN max(area) > 0 THEN {expr} END AS value FROM chromas_areas
        WHERE dataset_id = ? GROUP BY chromatophore ORDER BY value DESC NULLS LAST, chromatophore""", (dataset_id,)))
    return [int(c) for c in rows['chromatophore']]


def _cell_stats(dataset_id):
    """Per chromatophore: mean area, and how much it moves (5th-95th percentile range relative to the median)."""
    return _cached(('cell stats', dataset_id), lambda: _q("""SELECT chromatophore, avg(area) AS mean_area,
                        stddev(area) AS sd_area,
                        (quantile_cont(area, 0.95) - quantile_cont(area, 0.05)) / nullif(median(area), 0) AS rel_range
                 FROM chromas_areas WHERE dataset_id = ? GROUP BY chromatophore ORDER BY rel_range DESC""",
                                                                   (dataset_id,))).copy()


# The Run CHROMAS form of each browser session, so the Training tab can put a trained model in it (step 8).  Keyed by
# the session's Bokeh document; None (no server, e.g. a test) has its own slot.
_RUN_FORMS = weakref.WeakKeyDictionary()
_RUN_FORM_NO_DOC = {}


def run_form_widgets():
    """(method_in, weights_in) of the Run CHROMAS form of this session, or None if it has not been built yet."""
    doc = pn.state.curdoc
    return _RUN_FORM_NO_DOC.get('form') if doc is None else _RUN_FORMS.get(doc)


def run_form():
    """The "Run CHROMAS on a video" form (part of the Datasets tab)."""
    st = cb.settings()
    problems = cb.check_install(st)

    # ── Run form ─────────────────────────────────────────────────────────────────
    # a drop-down of the videos in the CHROMAS data folder; any other file name or full path can still be typed
    video_in = pn.widgets.AutocompleteInput(name='Video (file name or full path)', options=cb.source_video_names(st), restrict=False,
                                            case_sensitive=False, min_characters=0, placeholder='example.mp4', width=420)
    refresh_videos_btn = pn.widgets.Button(name='Refresh', width=80)
    refresh_videos_btn.on_click(lambda _: (setattr(video_in, 'options', cb.source_video_names(st)), _model_options()))   # a video added to the data folder
    name_in = pn.widgets.TextInput(name='Dataset name (empty = the video name)', value='', width=240,
                                   placeholder='e.g. chromas_example')
    method_in = pn.widgets.Select(name='Segmentation', options={cb.METHOD_LABELS[m]: m for m in cb.METHODS},
                                  value=st['method'], width=420)
    focus_in = pn.widgets.FloatInput(name='Focus threshold', value=st['focus_threshold'], step=0.005, width=140)
    minchunk_in = pn.widgets.IntInput(name='Min chunk (frames)', value=st['min_chunk_frames'], step=10, start=10, width=140)
    # the area step of the run (territories): shown and changeable before the run; project defaults, or the video's
    # saved values (the same three as card 5, Measure areas again)
    a0 = st['area']
    minarea_in = pn.widgets.IntInput(name=f'Min. territory area (px; default {a0["min_territory_area"]})',
                                     value=a0['min_territory_area'], start=1, step=10, width=220)
    border_in = pn.widgets.IntInput(name=f'Border (px; default {a0["border"]})', value=a0['border'], start=0, step=5,
                                    width=160)
    widen_in = pn.widgets.IntInput(name=f'Mask widening (passes; default {a0["mask_widening"]})',
                                   value=a0['mask_widening'], start=1, step=1, width=210)
    AREA_IN = {'min_territory_area': minarea_in, 'border': border_in, 'mask_widening': widen_in}
    # pixels per mm of the chosen video's ORIGINAL: shown read-only when the video already has one (changing it is
    # done in card 3, which says how many datasets it affects); a box to type it when the video has none yet, saved
    # when the run starts
    px_note = pn.pane.Markdown('', sizing_mode='stretch_width', max_width=sc.HELP_WIDTH, margin=(8, 10, 0, 10))
    px_in = pn.widgets.FloatInput(name='Pixels per mm (of the original video; optional)', value=0.0, start=0.0,
                                  step=1.0, width=260, visible=False)

    def _px_show(*_):
        video = video_in.value.strip()
        rec = ps.recording_of_video(video) if video else None
        v = ps.px_per_mm_of_recording(rec)[0] if rec else 0.0
        if not rec:
            px_note.object, px_in.visible = '', False
        elif v:
            n = len(ps.datasets_of_recording(rec))
            px_note.object = (f'**Pixels per mm:** {v:.10g} (of `{rec}`; used by {n} dataset{"s" if n != 1 else ""}; '
                              'change it in card 3).')
            px_in.visible = False
        else:
            px_note.object = (f'**Pixels per mm:** not set for `{rec}` yet. Type it here to save it when the run '
                              'starts (optional: until it is set, areas and distances stay in pixels).')
            px_in.value, px_in.visible = 0.0, True

    class _PxFollow:                       # card 3 (or another window) changed a value: show the new one
        def changed(self, dataset, recording, value):
            doc = pn.state.curdoc
            if doc is not None:
                doc.add_next_tick_callback(_px_show)
            else:
                _px_show()
    px_note._follow = _PxFollow()          # kept alive with the page (params_store holds it weakly)
    ps.subscribe(px_note._follow.changed)
    gpu_in = pn.widgets.Checkbox(name='Use GPU', value=False)
    # focus threshold and minimum chunk that work for a video are kept per original recording (params_store) and
    # filled in when the video is chosen; a run saves the values it used
    run_note = pn.pane.Markdown('', sizing_mode='stretch_width', max_width=sc.HELP_WIDTH, margin=(0, 10))

    def _video_settings(*_):
        saved, rec = ps.run_settings(video_in.value.strip()) if video_in.value.strip() else ({}, None)
        for k, w in AREA_IN.items():                  # the video's saved value, else the project default
            w.value = int(saved.get(k, st['area'][k]))
        if saved:
            focus_in.value = float(saved.get('focus_threshold', focus_in.value))
            minchunk_in.value = int(saved.get('min_chunk_frames', minchunk_in.value))
            run_note.object = (f'*Saved for **{rec}**, filled in: focus threshold, min chunk and the area settings '
                               '(change them if needed; the values a run uses are kept for the video).*')
        else:
            focus_in.value, minchunk_in.value = st['focus_threshold'], st['min_chunk_frames']
            run_note.object = (f'*Project defaults (nothing saved for **{rec}** yet; the values of its first run '
                               'are kept for next time).*' if rec else '')
    video_in.param.watch(_video_settings, 'value')
    video_in.param.watch(_px_show, 'value')
    _torch = cb.torch_build(st)
    _gpu = {'checked': True, 'found': None}
    if _torch is not None and not _torch['cuda']:
        # --gpu switches CHROMAS to a GPU-only path with no CPU fallback: with a CPU-only PyTorch the run would fail
        gpu_in.disabled = True
        gpu_in.name = f'Use GPU (off: PyTorch {_torch["version"]} in CHROMAS is CPU-only)'
    elif _torch is not None:
        # a GPU build of PyTorch: check in the background that it can reach an NVIDIA GPU (a few seconds, once)
        gpu_in.disabled = True
        gpu_in.name = 'Use GPU (checking for an NVIDIA GPU ...)'
        _gpu['checked'] = False

        def _check_gpu():
            _gpu['found'] = cb.gpu_available(st)
            _gpu['checked'] = True
        threading.Thread(target=_check_gpu, daemon=True).start()

    def _show_gpu():
        if not _gpu['checked'] or _torch is None or not _torch['cuda']:
            return
        if _gpu['found'] is True:
            gpu_in.disabled = False
            gpu_in.name = 'Use GPU (NVIDIA GPU found)'
        elif _gpu['found'] is False:
            gpu_in.value = False
            gpu_in.disabled = True
            gpu_in.name = 'Use GPU (off: no NVIDIA GPU found; check the board and its driver)'
        else:
            gpu_in.disabled = False
            gpu_in.name = 'Use GPU (could not check for a GPU)'
    gpu_poller = dataset_state.poll_while_running(_show_gpu, lambda: not _gpu['checked'], period=1000)
    # a drop-down of the trained models for the chosen method; any other path can still be typed
    weights_in = pn.widgets.AutocompleteInput(
        name='Model file (choose from the list, or type a path; neuralnet: empty = the supplied network)', options={},
        restrict=False, case_sensitive=False, min_characters=0, placeholder='click to see the models', width=520)

    def _model_options(*_):
        """The models for the chosen method: random forests in <CHROMAS>/training_runs/; networks there, in
        models/ of this project and the supplied one."""
        opts = {}
        if method_in.value in ('randomforest', cb.RF_KEEP_SMALL):
            runs = cb.training_runs_dir(st)
            for p in sorted(runs.glob(f'*/{cb.RF_MODEL_NAME}')) if runs.is_dir() else []:
                opts[f'{p.parent.name}  (random forest, {p.stat().st_size / 1e6:.0f} MB)'] = str(p)
        elif method_in.value == 'neuralnet':
            for p in sorted((cb.BASE_DIR / 'models').glob('*.pth')) if (cb.BASE_DIR / 'models').is_dir() else []:
                opts[f'models: {p.name}'] = str(p)
            opts.update(cb.network_models(st))
        weights_in.options = opts
    if pn.state.curdoc is None:
        _RUN_FORM_NO_DOC['form'] = (method_in, weights_in)
    else:
        _RUN_FORMS[pn.state.curdoc] = (method_in, weights_in)
    run_btn = pn.widgets.Button(name='Run CHROMAS', button_type='primary', disabled=bool(problems))
    # replace a dataset of the same name, as the colour picker's box under its run button does (off by default;
    # unticks itself after each run): the dashboard copy is removed and the CHROMAS result goes to the trash, so
    # Restore CHROMAS result brings it back
    overwrite_box = pn.widgets.Checkbox(name='Overwrite a dataset of the same name (old CHROMAS result goes to the '
                                        'trash)', value=False, width=540)
    status = pn.pane.Alert('', alert_type='info', visible=False, sizing_mode='stretch_width')
    # a busy bar, a clock and a Stop button next to Run CHROMAS, like the ones under the extra CHROMAS results
    job_bar = pn.indicators.Progress(name='job', active=False, value=None, bar_color='primary', visible=False,
                                     sizing_mode='stretch_width', height=18)
    job_text = pn.pane.Markdown('', visible=False, sizing_mode='stretch_width')
    stop_btn = pn.widgets.Button(name='Stop', button_type='danger', visible=False, width=90)
    log_view = pn.widgets.TextAreaInput(value='', disabled=True, height=200, sizing_mode='stretch_width',
                                        name='CHROMAS output (last 40 lines, newest first)')
    progress = pn.Column(pn.Row(job_text, stop_btn, sizing_mode='stretch_width', align='center'), job_bar, status,
                         sizing_mode='stretch_width', margin=0)

    def _weights_visible(*_):
        weights_in.visible = method_in.value != 'lookup'       # lookup takes its colours from the colour picker below
        _model_options()

    method_in.param.watch(_weights_visible, 'value')
    _weights_visible()

    def _work(video, method, focus, gpu, weights, new_lookup, name, minchunk=None, area=None):
        def log(line):
            with _job_lock:
                _job['log'].append(line)
                if line.startswith('> '):
                    _job['cmd'] = line                   # the step running now, even after many output lines
        try:
            name = cb.run_and_import(video, name=name or None, method=method, focus_threshold=focus, gpu=gpu,
                                     weights=weights or None, log=log, new_lookup=new_lookup, min_chunk_frames=minchunk,
                                     area=area)
            _job['status'] = (f'Done: dataset "{name}" is loaded and chosen in the sidebar. See it in the '
                              'Chromatophores tab; the Activation tab analyses its events, neighbour coupling and waves.')
            dataset_state.bump(select=name)
        except cb.Stopped as exc:
            _job['status'] = f'Stopped: {exc}'
        except Exception as exc:
            _job['status'] = f'Failed: {exc}'
        finally:
            _job['running'] = False

    # the run's progress (bar, clock, Stop, result) is shown under the button that started it: 1a or 1b
    run_slots = {'1a': pn.Column(sizing_mode='stretch_width', margin=0),
                  '1b': pn.Column(sizing_mode='stretch_width', margin=0)}
    started_from = {'where': '1b'}

    def _place_progress(where):
        started_from['where'] = where
        for k, slot in run_slots.items():
            slot.objects = [progress] if k == where else []

    def _start(_):
        if _job['running']:
            return
        if _ is not None:                     # the 1b button (the colour picker calls _start(None) for 1a)
            _place_progress('1b')
        if not video_in.value.strip():
            with _job_lock:
                _job['status'] = 'Failed: enter a video first.'
            _poll()
            return
        weights = weights_in.value.strip()
        # Run CHROMAS with lookup always opens CHROMAS's own clicking window: no saved table is reused.  The colour
        # picker passes its table in the model file box, so a run started from the picker uses those colours.
        new_lookup = method_in.value == 'lookup' and not weights
        with _job_lock:
            _job.update(running=True, log=[], status='Running CHROMAS. A long video can take hours; this page stays usable.',
                        started=time.time(), stopping=False, cmd='')
        cb.clear_stop()
        if px_in.visible and float(px_in.value or 0) > 0:     # a new video's scale, typed in card 1
            ps.set_px_per_mm_recording(ps.recording_of_video(video_in.value.strip()), float(px_in.value),
                                       by='Run CHROMAS form (card 1)')
        ps.save_run_settings(video_in.value.strip(), {**{k: int(w.value) for k, w in AREA_IN.items()},
                                                      'focus_threshold': float(focus_in.value),
                                                      'min_chunk_frames': int(minchunk_in.value or 100)})
        poller()
        threading.Thread(target=_work, daemon=True,
                         args=(video_in.value.strip(), method_in.value, float(focus_in.value), gpu_in.value,
                             weights, new_lookup, name_in.value.strip(), int(minchunk_in.value or 100),
                             {k: int(w.value) for k, w in AREA_IN.items()})).start()   # the area settings shown

    def _run_1b(event):
        """Run CHROMAS in card 1b; with Overwrite ticked, a dataset of the same name is removed first (dashboard copy;
        CHROMAS result to the trash)."""
        if _job['running']:
            return
        if not overwrite_box.value:
            _start(event)
            return
        overwrite_box.value = False                 # one run only: never carried over to the next
        _place_progress('1b')
        ok, replaced = _replace_existing()
        if not ok:
            return
        _start(event)
        _note_replaced(replaced)

    def _replace_existing():
        """(ok, name replaced or ''): take a dataset of the run's name out of the dashboard and move its CHROMAS result
        to the trash (Restore CHROMAS result brings it back).  ok False (with the reason shown) when that failed."""
        try:
            name = name_in.value.strip() or cb.find_video(video_in.value.strip()).stem
        except Exception as exc:
            with _job_lock:
                _job['status'] = f'Failed: {exc}'
            _poll()
            return False, ''
        if not cb.dataset_in_use(name):
            return True, ''
        try:
            cb.remove_dataset(name, also_lookup=False, log=lambda *_: None)
            if cb.locate_results().get(name, {}).get('where') in ('here', 'archived'):
                cb.trash_result(name, log=lambda *_: None)
        except Exception as exc:
            with _job_lock:
                _job['status'] = f'Failed: could not overwrite "{name}": {exc}'
            _poll()
            return False, ''
        return True, name

    def _note_replaced(replaced):
        if replaced:
            with _job_lock:
                _job['log'].append(f'The old "{replaced}" was taken out of the dashboard and its CHROMAS result moved '
                                   'to the trash (Datasets table: Restore CHROMAS result brings it back).')

    run_btn.on_click(_run_1b)

    def _stop(_):
        with _job_lock:
            if not _job['running']:
                return
            _job['stopping'] = True
        cb.request_stop()
        _poll()

    stop_btn.on_click(_stop)

    def _run_with_table(table_path):
        """Start a run with a table made in the colour picker (the model file box is only used for this call)."""
        if _job['running']:
            return 'A CHROMAS run is already going. Wait for it to finish.'
        _place_progress('1a')
        method_in.value = 'lookup'
        weights_in.value = str(table_path)
        _start(None)                            # reads the form at once
        weights_in.value = ''
        return None

    def _fill_run_settings(rs):
        """Card 1's run settings from a saved colour table's run (the colour picker's drop-down)."""
        if rs.get('focus_threshold') is not None:
            focus_in.value = float(rs['focus_threshold'])
        if rs.get('min_chunk_frames') is not None:
            minchunk_in.value = int(rs['min_chunk_frames'])
        for k, w in AREA_IN.items():
            if rs.get(k) is not None:
                w.value = int(rs[k])

    picker = lp.ColourPicker(video_in, on_run=_run_with_table, name_in=name_in, on_settings=_fill_run_settings)
    # 1a: the new method (colours chosen in the dashboard, with a preview); 1b: the original (CHROMAS's own window)
    picker_card = sc.card('1a', 'Run CHROMAS on a video',
                          'Choose the lookup colours here on any frame, with a live preview, then press **Use these '
                          'colours and run CHROMAS**. Every background click counts as background.',
                          picker.panel, run_slots['1a'], kind='new', nested=True,
                          tag=('new method · recommended', '#E6F1FB', '#0C447C'))
    window_note = sc.help_text(
        'CHROMAS opens its own window on the **first frame** of the video, as it does by itself (this project no longer '
        'changes the frame). Click the **background first, then at least one chromatophore**, then press Q. Only the '
        'first click is background: any later click is a chromatophore class. **Run CHROMAS** with lookup works as `chromas run` '
        'does: it opens this window every time (a table saved earlier is not reused), and CHROMAS saves the clicked table '
        'as lookup_table.npz in its output folder (replaced by the next run) and inside the dataset; this project keeps a '
        'copy with the dataset\'s export (processed/chromas_export/<name>/lookup_table.npz). A run '
        'never replaces an existing dataset unless **Overwrite a dataset of the same name** is ticked: if the name is '
        'taken, it stops before the window opens and suggests a free name. **Neuralnet** and **randomforest** runs start here too (they need no colours; give the model file above '
        'the button).')
    window_card = sc.card('1b', 'Run CHROMAS', 'Same as running `chromas run` yourself: CHROMAS opens its own '
                          'clicking window for lookup.', window_note, pn.Row(weights_in), pn.Row(run_btn), overwrite_box, run_slots['1b'],
                          kind='plain', nested=True, collapsed=True,
                          tag=('original method', '#F1EFE8', '#444441'))

    train_card = sc.help_text(
        'To train a **random forest** or fine-tune the **neural network** on your own painted frames, use the '
        '**7 Training** tab: its last step puts the trained model in the *Model file* box in 1b and chooses the method.')

    def _cards_visibility(*_):
        lookup = method_in.value == 'lookup'
        picker_card.visible = lookup                  # the colour picker is for lookup only
        sc.set_open(window_card, not lookup)          # 1b: closed under lookup, open for neuralnet / randomforest
        if not _job['running']:                       # the progress goes with the run button that is shown
            _place_progress('1a' if lookup else '1b')
        train_card.visible = method_in.value in ('randomforest', cb.RF_KEEP_SMALL, 'neuralnet')
    method_in.param.watch(_cards_visibility, 'value')
    _cards_visibility()

    def _poll():
        with _job_lock:
            lines, msg, running = list(_job['log'][-40:]), _job['status'], _job['running']
        log_view.value = '\n'.join(reversed(lines))      # newest first: the box does not scroll to the end by itself
        status.visible = bool(msg)
        status.object = msg
        status.alert_type = ('info' if running else 'danger' if msg.startswith('Failed')
                             else 'warning' if msg.startswith('Stopped') else 'success')
        run_btn.disabled = running or bool(problems)
        job_bar.visible = job_bar.active = running
        job_text.visible = running
        stop_btn.visible = running
        stop_btn.disabled = _job['stopping']
        if running:
            secs = int(time.time() - _job['started'])
            step = _job.get('cmd', '')
            pct = None                                  # chromas prints "(37.50%)" or a tqdm bar for the step it is on
            for l in reversed(lines[-3:]):
                m = re.search(r'(\d+(?:\.\d+)?)\s*%', l)
                if m:
                    pct = min(100.0, float(m.group(1)))
                    break
            seg = None                                  # frames segmented so far, counted in the dataset being written
            m = re.search(r'--output-name (.+?\.zarr)', step) if re.search(r'chromas(\.exe)? run ', step) else None
            if m:
                seg = cb.segmentation_progress(m.group(1))
            elapsed = f'{secs // 3600}:{secs // 60 % 60:02d}:{secs % 60:02d}'
            what = ''
            if seg and seg[0] < seg[1]:
                pct = 100.0 * seg[0] / seg[1]
                what = f' - segmenting: {seg[0]} of {seg[1]} frames'
                if seg[0] > 5:
                    left = secs * (seg[1] - seg[0]) / seg[0]   # rough: includes the time before segmentation started
                    what += f', about {int(left // 60)} min left for this step'
            elif seg:
                what = ' - segmentation done; registering, stitching and measuring areas'
                pct = None
            elif step:
                what = ' - ' + Path(step[2:].split(' ')[0]).stem + ' ' + ' '.join(step[2:].split(' ')[1:2])
            job_bar.value = int(pct) if pct is not None else None   # None: a moving bar, progress unknown
            text = f'**Working: running CHROMAS** - {elapsed} elapsed' + (what if step else ' - starting')
            if pct is not None and not seg:
                text += f' - this step {pct:.0f}%'
            job_text.object = '**Stopping ...** the process is being ended' if _job['stopping'] else text
        if not running:
            video_in.options = cb.source_video_names(st)        # and a video may have been added to the folders

    poller = dataset_state.poll_while_running(_poll, lambda: _job['running'], period=2000)

    if pn.state.curdoc is not None:               # periodic updates only exist inside a running server
        pn.state.onload(lambda: (_poll(), poller() if _job['running'] else None))   # show a run already going
        pn.state.onload(lambda: (_show_gpu(), gpu_poller() if not _gpu['checked'] else None))

    setup_note = (pn.pane.Alert('CHROMAS is not set up: ' + '; '.join(problems), alert_type='warning',
                                sizing_mode='stretch_width') if problems else
                  pn.pane.Markdown(f'CHROMAS found in `{st["home"]}`. Videos go in `{st["data_dir"]}`.'))
    shared_help = sc.help_text(
        'These settings apply to both ways of running, **1a** and **1b**.\n\n'
        '**Video**\n'
        '- A file name is looked for in the CHROMAS data folder, `videos/` and `examples/<name>/`; `.mp4` may be left off.\n'
        '- The values saved for a video (focus threshold, min chunk and the three area settings) are filled in when '
        'it is chosen.\n\n'
        '**Segmentation methods**\n'
        '- **Lookup** labels pixels by colour, so it needs colours from this video: choose them in **1a** (with a '
        'preview), or **1b** opens CHROMAS\'s own window: click the **background first**, then at least one '
        '**chromatophore**, then press Q (every run, as `chromas run` does).\n'
        '- **Neuralnet** needs no clicks: it uses the supplied network, or one you fine-tuned, given in the model '
        'file box in 1b.\n'
        '- **Randomforest (CHROMAS clean-up)** is CHROMAS as it is; it needs the model file you trained.\n'
        '- **Randomforest, keep small chromatophores** is a **squid-project modification**: the same run, but the '
        'clean-up after the forest removes only specks under 4 px instead of everything narrower than about 5 px, so '
        'relaxed chromatophores are kept (recorded with the dataset).\n\n'
        'The forest and the network are trained in the **7 Training** tab.')
    output_card = sc.add_arrow(pn.Card(log_view, title='CHROMAS output (last 40 lines, newest first)', collapsed=True,
                                       sizing_mode='stretch_width', header_background='#f6f6f4', margin=(8, 0)))
    return sc.card(1, 'Run CHROMAS', 'Segment, track and measure a new video.', setup_note,
                   pn.Row(video_in, pn.Column(pn.Spacer(height=22), refresh_videos_btn), name_in, method_in, focus_in,
                          minchunk_in, pn.Column(pn.Spacer(height=22), gpu_in)),
                   px_note, pn.Row(px_in),
                   pn.Row(minarea_in, border_in, widen_in,
                          pn.pane.Markdown('*Area step (territories): mask widening joins spread-out chromatophores '
                                           'into the skin CHROMAS measures; see card 5.*', margin=(28, 10, 0, 10),
                                           styles={'color': '#5f5e5a'})),
                   run_note, shared_help, picker_card, window_card, train_card, output_card, kind='setup')


def _in_db(dataset_id):
    ds = _datasets()
    return bool(dataset_id) and len(ds) and dataset_id in set(ds['dataset_id'])


TIME_UNITS = ('seconds', 'frames')     # x axis of the area graph: time in the video, or frame number in the video


def chromas_panel(dataset_sel):
    """The Chromatophores tab: areas of the dataset chosen in the sidebar selector `dataset_sel`."""
    # tick boxes, not a multi-select list: a click turns a chromatophore on, a second click turns it off (no Ctrl)
    cells_sel = pn.widgets.CheckBoxGroup(name='Chromatophores', options=[], value=[], inline=False, width=170)
    cells_box = pn.Column(pn.pane.Markdown('**Chromatophores** (click to plot, click again to remove)',
                                           margin=(8, 5, 0, 10), width=200),
                          pn.Column(cells_sel, height=220, scroll=True, width=200,
                                    styles={'border': '1px solid #c0392b', 'border-radius': '4px'}), width=210)
    sort_in = pn.widgets.Select(name='Sort the list by', options=list(SORTS), value=SORTS[0], width=200)
    sort_note = pn.pane.Markdown('', width=200, margin=(0, 5, 0, 10), styles={'font-size': '12px'})
    units = pn.widgets.RadioButtonGroup(name='Area in', options=list(cv.AREA_UNITS), value=cv.AREA_UNITS[0],
                                        button_type='primary', button_style='outline', width=200)
    ppm = PpmControl(dataset_sel, 'Chromatophores tab', width=200, editable=False)   # read-only here: set on the Datasets tab
    ppm_state = {'loading': False}
    time_units = pn.widgets.RadioButtonGroup(name='Time in', options=list(TIME_UNITS), value=TIME_UNITS[0],
                                             button_type='primary', button_style='outline', width=200)
    area_reset = pn.widgets.Button(name='Reset to defaults', width=200)
    # the area graph's choices are saved per dataset (params_store: processed/settings/<dataset>/chromatophores.json)
    area_widgets = {'area_unit': units, 'time_unit': time_units, 'sort': sort_in}
    AREA_DEFAULTS = {'area_unit': cv.AREA_UNITS[1], 'time_unit': TIME_UNITS[0], 'sort': SORTS[0], 'picks': []}
    picks = {'list': [], 'auto': False}     # the hand-picked chromatophores; auto: the list is being changed by code

    def _area_apply(values):
        ppm_state['loading'] = True
        try:
            picks['list'] = [int(c) for c in values.get('picks') or []]
            for k, w in area_widgets.items():
                v = values.get(k, AREA_DEFAULTS[k])
                w.value = v if (not hasattr(w, 'options') or v in w.options) else AREA_DEFAULTS[k]
        finally:
            ppm_state['loading'] = False

    def _area_save(*_):
        if not ppm_state['loading'] and _in_db(dataset_sel.value):
            ps.save_settings(dataset_sel.value, 'chromatophores',
                             {**{k: w.value for k, w in area_widgets.items()}, 'picks': picks['list']})

    def _load_area_settings(*_):
        _area_apply(ps.load_settings(dataset_sel.value, 'chromatophores', AREA_DEFAULTS)[0])
    for _w in area_widgets.values():
        _w.param.watch(_area_save, 'value')

    def _area_reset_click(_):
        _area_apply({**AREA_DEFAULTS, 'picks': picks['list']})     # the hand-picked chromatophores are kept
        _area_save()
    area_reset.on_click(_area_reset_click)
    dataset_sel.param.watch(_load_area_settings, 'value')
    _load_area_settings()

    def _sort_list(keep=None):
        """Fill the list in the chosen order.  Hand picked lists your picks (in number order); another order lists
        every chromatophore.  keep: the chromatophores to leave highlighted (plotted); none when a dataset opens, so
        nothing is highlighted until you pick it in the list or on the map."""
        ds = dataset_sel.value
        sort_note.object = f'*{SORT_NOTES[sort_in.value]}*'
        picks['auto'] = True
        try:
            if not _in_db(ds):
                cells_sel.options, cells_sel.value = [], []
                return
            ids = _cell_order(ds, SORTS[0] if sort_in.value == SORTS[0] else sort_in.value)
            picks['list'] = [c for c in picks['list'] if c in set(ids)]
            if sort_in.value == SORTS[0]:
                cells_sel.options = sorted(set(picks['list']) | set(keep or []))
            else:
                cells_sel.options = ids
            cells_sel.value = [c for c in (keep or []) if c in set(cells_sel.options)]
        finally:
            picks['auto'] = False

    def _remember(new):
        """Chromatophores highlighted by hand join the picks (kept for the dataset, listed under Hand picked)."""
        added = [c for c in new if c not in picks['list']]
        if added:
            picks['list'] = picks['list'] + added
            _area_save()

    def _on_pick(e):
        """A choice made by hand, in the list or on the map.  Taking one out only un-highlights it: it stays listed."""
        if picks['auto'] or ppm_state['loading'] or not _in_db(dataset_sel.value):
            return
        _remember([int(c) for c in (e.new or [])])

    def _choose(new):
        """A choice from the map (click, box, or a group on the groups map).  Hand picked: the list grows to hold it."""
        if sort_in.value == SORTS[0]:
            picks['auto'] = True
            try:
                cells_sel.options = sorted(set(picks['list']) | set(cells_sel.value or []) | set(new))
            finally:
                picks['auto'] = False
        cells_sel.value = list(new)

    def _clear():
        """Clear graph: nothing highlighted; under Hand picked the list is emptied too."""
        if sort_in.value == SORTS[0]:
            picks['list'] = []
            picks['auto'] = True
            try:
                cells_sel.value, cells_sel.options = [], []
            finally:
                picks['auto'] = False
            _area_save()
        else:
            cells_sel.value = []

    def _all_ids():
        ds = dataset_sel.value
        return _cell_order(ds, SORTS[0]) if _in_db(ds) else []

    # the map's Plot top button is hidden while the list is Hand picked
    cv.set_choice_hooks(cells_sel, all=_all_ids, choose=_choose, clear=_clear,
                        top_shown=lambda: sort_in.value != SORTS[0],
                        on_mode=lambda fn: sort_in.param.watch(lambda *_: fn(), 'value'))

    dataset_sel.param.watch(lambda *_: _sort_list(), 'value')
    sort_in.param.watch(lambda *_: _sort_list(keep=list(cells_sel.value or [])), 'value')
    cells_sel.param.watch(_on_pick, 'value')
    _sort_list()

    def _banner(dataset_id):
        if not dataset_id:
            return pn.pane.Markdown('*No CHROMAS dataset yet. Add one in the **Datasets** tab.*')
        if not _in_db(dataset_id):
            return pn.pane.Alert(f'**{dataset_id}** is not loaded in the database yet. Load it in the **Datasets** tab '
                                 '(tick it, then **Load into dashboard**).',
                                 alert_type='warning', sizing_mode='stretch_width')
        r = _datasets().query('dataset_id == @dataset_id').iloc[0]
        try:                                   # CHROMAS numbers more chromatophores than it measures: say how many it did
            d = cv.load(dataset_id)
            measured = int(d['areas'].replace(0, np.nan).notna().any().sum())
            count = (f'{measured} chromatophores measured (CHROMAS numbered {int(r.n_chromatophores)}; it leaves out '
                     f'territories outside its body mask, within 40 px of the edge or under 200 px)')
        except Exception:
            count = f'{int(r.n_chromatophores)} chromatophore numbers'
        txt = (f'**{dataset_id}**: {count}, {int(r.n_chunks)} in-focus chunk(s), '
               f'{int(r.n_frames)} frames at {r.fps:g} fps (from {r.fps_source}); method: {r.method or "unknown"}; '
               f'imported {r.imported_utc}.')
        if r.synthetic:
            return pn.Column(pn.pane.Alert('**Synthetic data.** This dataset was generated to test the pipeline '
                                           '(make_fake_chromas.py). It is not a recording of an animal.',
                                           alert_type='warning', sizing_mode='stretch_width'), pn.pane.Markdown(txt))
        return pn.pane.Markdown(txt)

    def _areas(dataset_id, cells, rel, unit, ppm, tunit=None):
        if not _in_db(dataset_id) or not cells:
            return pn.pane.Markdown('*Select a dataset and chromatophores.*')
        with _timing('areas plot'):
            plot = _areas_plot(dataset_id, cells, rel, unit, ppm, tunit or TIME_UNITS[0])
        if unit == cv.AREA_UNITS[1] and not ppm and not rel:
            return pn.Column(pn.pane.Alert('Set the **pixels per mm** on the **2 Datasets** tab to show the areas in mm²; until '
                                           'then they are in pixels.', alert_type='warning', sizing_mode='stretch_width'), plot,
                             sizing_mode='stretch_width')
        return plot

    def _areas_plot(dataset_id, cells, rel, unit=cv.AREA_UNITS[0], ppm=0.0, tunit=None):
        in_frames = tunit == TIME_UNITS[1]
        df = _q(f'SELECT chunk, t_s, orig_frame, chromatophore, area FROM chromas_areas WHERE dataset_id = ? '
                f'AND chromatophore IN ({",".join("?" * len(cells))}) ORDER BY chromatophore, t_s', (dataset_id, *cells))
        in_mm2 = unit == cv.AREA_UNITS[1] and bool(ppm)
        if in_mm2:
            df['area_mm2'] = df['area'] / ppm ** 2
        df['value'] = (df['area'] / df.groupby('chromatophore')['area'].transform('median') - 1 if rel
                       else (df['area_mm2'] if in_mm2 else df['area']))
        hover = ['chromatophore', hv.Dimension('area', label='area (px)')] + (
            [hv.Dimension('area_mm2', label='area (mm²)')] if in_mm2 else []) + (
            [hv.Dimension('t_s', label='time (s)')] if in_frames else [hv.Dimension('orig_frame', label='frame')])
        ylab = 'relative area change' if rel else ('area (mm²)' if in_mm2 else 'area (pixels)')
        curves = []
        for c, d in df.groupby('chromatophore'):
            # a gap (out-of-focus part) is drawn as a break, not a straight line across it
            for _, seg in d.groupby('chunk'):
                xdim = (hv.Dimension('orig_frame', label='frame') if in_frames else hv.Dimension('t_s', label='time (s)'))
                curves.append(hv.Curve(seg, xdim,
                                       [hv.Dimension('value', label='relative change' if rel else
                                                     ('area (mm²)' if in_mm2 else 'area (px)'))] + hover,
                                       label=f'#{c}').opts(
                    line_width=1.5, color=cell_colour(cells, c), tools=['hover'], hover_mode='vline'))   # colours as in the flowers and the replay
        if not curves:
            # none of the chosen chromatophores is in this dataset: happens for a moment when the sidebar switches to
            # another dataset (its saved settings redraw the plot before the list holds its chromatophores); an empty
            # overlay would raise "could not plot any Elements"
            return pn.pane.Markdown('*Choose chromatophores of this dataset in the list or on the map.*')
        plot = hv.Overlay(curves).opts(height=340, responsive=True, tools=['hover'],
                                       xlabel='frame in the video' if in_frames else 'time in the video (s)',
                                       ylabel=ylab, legend_position='right',
                                       title='Area of each selected chromatophore')
        return pn.pane.HoloViews(plot, sizing_mode='stretch_width', linked_axes=False)

    def _heatmap(dataset_id):
        if not _in_db(dataset_id):
            return pn.pane.Markdown('')
        with _timing('heat map'):
            return _heatmap_plot(dataset_id)

    def _heatmap_plot(dataset_id):
        df = _q('SELECT t_s, chromatophore, area FROM chromas_areas WHERE dataset_id = ?', (dataset_id,))
        order = list(_cell_stats(dataset_id)['chromatophore'])
        wide = df.groupby(['chromatophore', 't_s'])['area'].mean().unstack().reindex(order)     # much faster than pivot_table
        if wide.shape[1] > HEATMAP_MAX_COLUMNS:           # more frames than the screen has pixels: average neighbours
            k = -(-wide.shape[1] // HEATMAP_MAX_COLUMNS)
            grp = np.arange(wide.shape[1]) // k
            times = wide.columns.values.astype(float)
            t_mean = pd.Series(times).groupby(grp).mean().values
            wide = wide.T.groupby(grp).mean().T
            wide.columns = t_mean
        # a chromatophore with no area in half the frames has median 0: leave its row blank instead of dividing by 0
        rel = wide.div(wide.median(axis=1).replace(0, np.nan), axis=0) - 1
        finite = np.abs(rel.values)[np.isfinite(rel.values)]
        lim = float(np.percentile(finite, 98)) if finite.size else 0.0
        lim = lim if np.isfinite(lim) and lim > 0 else 1.0
        t = rel.columns.values
        img = hv.Image(np.flipud(rel.values), bounds=(float(t.min()), 0, float(t.max()), len(order)),
                       kdims=['time (s)', 'chromatophores, most active at the top'], vdims=['relative area change'])
        return pn.pane.HoloViews(img.opts(cmap='RdBu_r', clim=(-lim, lim), colorbar=True, height=360, responsive=True,
                                          tools=['hover'], yaxis=None, title='All chromatophores (rows sorted by activity)'),
                                 sizing_mode='stretch_width', linked_axes=False)

    def _table(dataset_id):
        if not _in_db(dataset_id):
            return pn.pane.Markdown('')
        s = _cell_stats(dataset_id).round(3)
        s.columns = ['chromatophore', 'mean area (px)', 'sd of area (px)', 'relative range (5-95%)']
        return pn.widgets.Tabulator(s, theme='midnight', show_index=False, disabled=True, height=320, width=560)

    def _overlay(dataset_id):
        if not _in_db(dataset_id):
            return pn.pane.Markdown('')
        p = _datasets().query('dataset_id == @dataset_id')['overlay_path'].iloc[0]
        if not p or not Path(p).exists():
            return pn.pane.Markdown('*(no outline picture for this dataset)*')
        return pn.Column(pn.pane.Markdown('### Chromatophore territories'), pn.pane.PNG(str(p), width=440))

    def _section(build, *args, needs_positions=True):
        # a view of the export folder; says what is missing instead of failing
        def f(dataset_id):
            if not dataset_id:
                return pn.pane.Markdown('')
            exp = cv.export_dir(dataset_id)
            if not tables.exists(exp / 'areas.csv') or (needs_positions and not tables.exists(exp / 'centroids.csv')):
                return pn.pane.Markdown('*Needs the exported files with chromatophore positions: import the dataset '
                                        'again in the **Datasets** tab.*')
            try:
                with _timing(build.__name__):
                    return build(dataset_id, *args)
            except Exception as exc:              # one broken view must not take the tab down
                return pn.pane.Alert(f'Could not draw this view: {exc}', alert_type='warning')
        return pn.bind(f, dataset_sel)

    def _lazy(title, make):
        """A collapsed panel that builds its content the first time it is opened (make() returns the content, which then
        follows the dataset selector).  Panels that stay closed cost nothing."""
        card = sc.add_arrow(pn.Card(pn.pane.Markdown('*Open this panel to draw it.*'), title=title, collapsed=True,
                                    sizing_mode='stretch_width'))
        built = []

        def _open(opened):
            if opened and not built:
                built.append(True)
                sc.set_content(card, [make()])
        sc.watch_open(card, _open)
        return card

    view = pn.Column(
        pn.bind(_banner, dataset_sel),
        pn.pane.Markdown('### Map'), _section(cv.map_view, cells_sel, units, ppm.param.value),
        pn.pane.Markdown('### Chromatophore areas'),
        pn.Row(pn.Column(sort_in, sort_note, cells_box, pn.pane.Markdown('**Area in**', margin=(10, 5, 0, 10)), units, ppm.panel(),
                         pn.pane.Markdown('**Time in**', margin=(10, 5, 0, 10)), time_units, area_reset,
                         width=220),
               pn.Column(pn.bind(lambda ds, cells, unit, ppm_, tunit: _areas(ds, cells, False, unit, ppm_, tunit),
                                 dataset_sel, cells_sel, units, ppm.param.value, time_units),
                         sizing_mode='stretch_width'),
               sizing_mode='stretch_width'),
        _lazy('All chromatophores (heat map)', lambda: pn.bind(_heatmap, dataset_sel)),
        _lazy('Sizes and activity', lambda: _section(cv.distributions_view)),
        _lazy('Groups that move together', lambda: _section(cv.groups_view, cells_sel)),
        _lazy('Slices (flower plots)', lambda: _section(cv.slices_view, cells_sel)),
        _lazy('Activity per chromatophore and territories',
              lambda: pn.Row(pn.Column(pn.bind(_table, dataset_sel)), pn.bind(_overlay, dataset_sel))),
        pn.pane.Markdown('## Quality checks'),
        _lazy('Focus', lambda: _section(cv.focus_view, needs_positions=False)),
        _lazy('Pigment coverage', lambda: _section(cv.coverage_view, needs_positions=False)),
        _lazy('Registration between chunks', lambda: _section(cv.registration_view, needs_positions=False)),
        _lazy('Segmentation check', lambda: _section(cv.segmentation_view, needs_positions=False)),
        _lazy('Overlay video', lambda: _section(cv.video_view, needs_positions=False)),
        sizing_mode='stretch_width')
    return view
