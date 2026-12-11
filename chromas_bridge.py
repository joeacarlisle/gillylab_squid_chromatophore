"""Bridge between this project and CHROMAS (runs in its own environment, see gillylab_chromas).

CHROMAS needs a different Python (3.12) and OpenCV than this project, so it is never imported here.  This module
starts it as a separate process and moves its results into DuckDB:

    run     start `chromas run` on a video         ->  <chromas home>/output/<name>.zarr
    export  start chromas_export.py in the CHROMAS Python  ->  processed/chromas_export/<name>/*.parquet
    load    read those files into processed/gl_chromas.duckdb

The CHROMAS results go to their own database file, not to gl_chromatophore.duckdb: the dashboard keeps that one
open read-only, and DuckDB does not let another process write to a file that is open.

Command line (run in this project's environment):
    python chromas_bridge.py check                        # are the CHROMAS paths right?
    python chromas_bridge.py run data/clip.mp4 [--method lookup] [--name clip] [--weights file.pth] [--gpu]
    python chromas_bridge.py import output/clip.zarr [--name clip]   # export + load an existing dataset
    python chromas_bridge.py load [name ...] [--method lookup]   # (re)load exported folders; no names = all of them
    python chromas_bridge.py list
    python chromas_bridge.py compact                      # give back removed datasets' space (dashboard closed)
    python chromas_bridge.py pale-table <dataset>         # its colour table plus the pale yellow/orange edges it missed

Settings: [chromas] in config.defaults.toml (home folder of the CHROMAS project; environment variable
GL_CHROMAS_HOME overrides it).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import table_files as tables   # Parquet tables (table_files.py; not PyTables)

import duckdb

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / 'processed'
EXPORT_DIR = PROCESSED_DIR / 'chromas_export'
CHROMAS_DB_PATH = PROCESSED_DIR / 'gl_chromas.duckdb'
EXPORT_SCRIPT = BASE_DIR / 'chromas_export.py'
# 'randomforest-keep-small' is a SQUID-PROJECT MODIFICATION, not a CHROMAS method: CHROMAS's own random-forest run
# (chromas run --method randomforest) with its clean-up after the forest (erosion x2, dilation x2, closing) replaced by
# one that keeps small chromatophores (rf_keep_small.py).  CHROMAS's files are not changed.
RF_KEEP_SMALL = 'randomforest-keep-small'
KEEP_SMALL_SCRIPT = BASE_DIR / 'rf_keep_small.py'
# Edge fit and finer colour tables (yellow_edges.py), also a SQUID-PROJECT MODIFICATION: a lookup run whose table has
# the edge fit on, or is not 16 steps per channel (the colour picker makes 32), is the same `chromas run`, started
# through yellow_edges.py in the CHROMAS Python, which replaces only the lookup step.  CHROMAS's files are not changed.
YELLOW_EDGES_SCRIPT = BASE_DIR / 'yellow_edges.py'
METHODS = ['lookup', 'neuralnet', 'randomforest', RF_KEEP_SMALL]
METHOD_LABELS = {'lookup': 'lookup', 'neuralnet': 'neuralnet', 'randomforest': 'randomforest (CHROMAS clean-up)',
                 RF_KEEP_SMALL: 'randomforest, keep small chromatophores (squid modification)'}
# `chromas run` prints a screenful of harmless click warnings (options it declares twice) that would bury real errors.
_NOISE = re.compile(r'UserWarning: The parameter .* is used more than once|^\s+(self\.|parser = |pieces = )|'
                    r'SyntaxWarning|^\s+weights = |'
                    # chromas generate overlay-video also tries to write a registered copy and cannot (see make_video):
                    # a warning for every frame, which does not affect the video this dashboard plays
                    r'cap_ffmpeg\.cpp:\d+ write FFmpeg: Failed to write frame')

# Python warnings ("...py:173: RuntimeWarning: ...", "UserWarning: ..."): a forest run prints thousands of them
_WARNING = re.compile(r'^\S.*\.py:\d+: \w*Warning: |^\s*warnings\.warn\(')


def segmentation_progress(zarr_path):
    """(frames segmented, frames in total, chunk number being segmented) of a CHROMAS run still writing zarr_path,
    counted from its segmentation files; None when there is nothing to count yet."""
    done = total = 0
    current = None
    try:
        chunks = sorted(Path(zarr_path).glob('chunk_*/segmentation/.zarray'),
                        key=lambda p: int(p.parent.parent.name.split('_')[-1]))
        for meta in chunks:
            n = json.loads(meta.read_text(encoding='utf-8'))['shape'][0]
            got = sum(1 for f in os.scandir(meta.parent) if not f.name.startswith('.'))
            done, total = done + min(got, n), total + n
            if got < n and current is None:
                current = int(meta.parent.parent.name.split('_')[-1])
    except (OSError, ValueError, KeyError):
        return None
    return (done, total, current) if total else None


# The lookup method labels pixels by colour from a few clicked points.  CHROMAS treats the FIRST clicked colour as
# background and every later one as chromatophore.  Clicking a chromatophore first (or background again later) labels
# almost the whole frame as chromatophore (89-99.7% in the failed runs), and the tracking step then finds none.
# How much of a frame is really chromatophore depends on the skin: about 3% on the Gilly lab's squid skin, about a
# third on the CHROMAS cuttlefish example.  `chromas run` still prints "completed successfully" after that,
# so the run is stopped as soon as the coverage is known to be too high.
LOOKUP_COVERAGE_LIMIT = 75.0
LOOKUP_SANE_LIMIT = 60.0      # after a failed run: above this share the clicked table is the likely cause
_TOO_FEW = re.compile(r'Not enough chromatophores detected \((\d+) < (\d+)\)')

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS chromas_runs (
        dataset_id VARCHAR PRIMARY KEY, video_path VARCHAR, zarr_path VARCHAR, method VARCHAR,
        fps DOUBLE, fps_source VARCHAR, n_chunks INTEGER, n_chromatophores INTEGER, n_frames INTEGER,
        synthetic BOOLEAN, overlay_path VARCHAR, imported_utc VARCHAR, info_json VARCHAR)""",
    """CREATE TABLE IF NOT EXISTS chromas_areas (
        dataset_id VARCHAR, chunk INTEGER, frame INTEGER, orig_frame INTEGER, t_s DOUBLE,
        chromatophore INTEGER, area DOUBLE)""",
    """CREATE TABLE IF NOT EXISTS chromas_focus (
        dataset_id VARCHAR, frame INTEGER, t_s DOUBLE, in_focus BOOLEAN, statistic DOUBLE)""",
]


# ── Settings ─────────────────────────────────────────────────────────────────────
def _is_real_weights(path):
    """True for a weights file that is really there: not missing, and not a Git LFS pointer (a small text file that
    stands in for the real file when the repository was cloned without Git LFS)."""
    try:
        return path.is_file() and path.stat().st_size > 1_000_000
    except OSError:
        return False


def settings():
    """Paths of the CHROMAS project: home folder, its chromas and python executables, data and output folders."""
    cfg = tomllib.loads((BASE_DIR / 'config.defaults.toml').read_text(encoding='utf-8')).get('chromas', {})
    home = Path(os.environ.get('GL_CHROMAS_HOME') or cfg.get('home', '../gillylab_chromas'))
    if not home.is_absolute():
        home = (BASE_DIR / home).resolve()
    scripts = home / '.venv' / ('Scripts' if os.name == 'nt' else 'bin')
    ext = '.exe' if os.name == 'nt' else ''
    # Network weights: [chromas] weights in the config (relative to this project), by default the copy in models/;
    # if that file is missing (e.g. a clone without Git LFS), the copy in the CHROMAS folder.
    weights = Path(cfg.get('weights', 'models/sepia_2classes_fcn_resnet50.pth'))
    if not weights.is_absolute():
        weights = BASE_DIR / weights
    if not _is_real_weights(weights):
        weights = home / 'model_weights' / 'sepia_2classes_fcn_resnet50.pth'
    return {'home': home, 'chromas_exe': scripts / f'chromas{ext}', 'python_exe': scripts / f'python{ext}',
            'data_dir': home / 'data', 'output_dir': home / 'output',
            'weights': weights,
            'method': cfg.get('method', 'lookup'), 'focus_threshold': float(cfg.get('focus_threshold', 0.01)),
            'min_chunk_frames': int(cfg.get('min_chunk_frames', 100)),
            'n_workers': int(cfg.get('n_workers', 2)),
            'pale_margin': float(cfg.get('pale_margin', 8)),     # Yellow edges Strong: pale colours this much warmer than the skin
            'min_registration_points': int(cfg.get('min_registration_points', 40)),
            # the area step (project defaults; a video's saved values win): see config.defaults.toml
            'area': {'min_territory_area': int(cfg.get('min_territory_area', 1000)), 'border': int(cfg.get('border', 0)),
                     'mask_widening': int(cfg.get('mask_widening', 60))}}


def check_install(st=None):
    """List of problems with the CHROMAS setup (empty list = ready)."""
    st = st or settings()
    problems = []
    if not st['home'].is_dir():
        problems.append(f"CHROMAS folder not found: {st['home']} (set [chromas] home in config.defaults.toml)")
    elif not st['python_exe'].exists():
        problems.append(f"No virtual environment at {st['home'] / '.venv'}: run setup.bat in that folder")
    elif not st['chromas_exe'].exists():
        problems.append(f"chromas is not installed in {st['home'] / '.venv'}: run setup.bat in that folder")
    elif not any((d / 'pyarrow').is_dir() for d in (st['python_exe'].parent.parent / 'Lib' / 'site-packages',
                                                     *st['python_exe'].parent.parent.glob('lib/python3*/site-packages'))):
        # checked before a run, not after it: the exporter needs pyarrow to write the Parquet tables
        problems.append(f"pyarrow is not installed in {st['home'] / '.venv'} (the exporter writes Parquet with it): "
                        f"run setup.bat in that folder, or there: .venv\\Scripts\\pip install pyarrow==25.0.1")
    return problems


# ── Run CHROMAS and export ───────────────────────────────────────────────────────
def _kill_tree(proc):
    """Stop a process and the worker processes it started."""
    if os.name == 'nt':
        subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'], capture_output=True)
    else:
        proc.kill()


def lookup_run_problem(line, limit=LOOKUP_COVERAGE_LIMIT):
    """A message when this line of `chromas run` output shows the lookup segmentation has failed, else None."""
    m = re.search(r'has ([\d.]+)% segmentation coverage', line)
    if m and float(m.group(1)) > limit:
        return (f'The lookup table labelled {float(m.group(1)):g}% of the frame as chromatophore (a usable table gives '
                f'well under half), so no individual chromatophores can be tracked. CHROMAS treats the FIRST point '
                f'you click as background and every later point as chromatophore. Run it again: click the background '
                f'first, then one or two chromatophores, then press Q. Or use the neuralnet method, which needs no '
                f'clicking. The run was stopped here; the output folder holds a partial dataset that can be ignored.')
    if 'marked as failed because' in line and 'segment_frames' in line:
        return ('CHROMAS ran out of memory while segmenting the video: its Dask workers were killed one after another. '
                'The frames it was working on were not saved, so the next step would find an empty frame. Each Dask worker gets '
                'the computer\'s memory divided by the number of workers. Set n_workers = 1 under [chromas] in '
                'config.defaults.toml (this project) so one worker gets all of it (the default is 2), close other programs and orphaned python.exe '
                'processes (Task Manager), or crop the video in the Video tab. The run was stopped here.')
    if 'low segmentation coverage (less than 5%)' in line:
        return ('CHROMAS registration found the first frame almost empty (under 1% chromatophore; with the sparse-skin '
                'patch it only skips frames below that). Look earlier in the output (the whole run is in '
                'processed/chromas_last_run.log) for segmentation errors such as "exceeded 95% memory budget" or "marked '
                'as failed": a segmentation that did not finish looks like this. If there were none, the colours are the '
                'cause: check that the first click was the background and that chromatophores were clicked in their dark '
                'centres. The run was stopped here.')
    m = _TOO_FEW.search(line)
    if m:
        return (f'Only {m.group(1)} chromatophores were found to track (at least {m.group(2)} are needed). The '
                f'segmentation (lookup table) is probably poor: run it again with different clicks, or use the '
                f'neuralnet method. The run was stopped here.')
    return None


class Stopped(RuntimeError):
    """The person pressed Stop in the dashboard."""


_stop = {'flag': False, 'proc': None}
_stop_lock = threading.Lock()
STOPPED_TEXT = ('stopped by you. What it printed so far is in the output box; a partial result may be left in the '
                'CHROMAS output folder and can be ignored or run again.')


def request_stop():
    """Stop the CHROMAS process that is running now (and the steps still waiting behind it)."""
    with _stop_lock:
        _stop['flag'] = True
        proc = _stop['proc']
    if proc is not None and proc.poll() is None:
        _kill_tree(proc)


def clear_stop():
    """Call when a new job starts, so an earlier Stop does not stop it."""
    with _stop_lock:
        _stop['flag'] = False


def _stream(cmd, cwd, log, stop_on=None, extra_env=None):
    """Run cmd, send each output line to log, raise if it fails.

    ``stop_on(line)`` may return a message: the process is then stopped and that message is raised.
    request_stop() stops it from outside: Stopped is raised.
    """
    with _stop_lock:
        if _stop['flag']:
            raise Stopped(STOPPED_TEXT)
    env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8', **(extra_env or {}))
    log('> ' + ' '.join(str(c) for c in cmd))
    proc = subprocess.Popen([str(c) for c in cmd], cwd=str(cwd), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
    with _stop_lock:
        _stop['proc'] = proc
        already = _stop['flag']
    if already:                                           # Stop was pressed while the process was starting
        _kill_tree(proc)
    full = PROCESSED_DIR / 'chromas_last_run.log'      # the output, for troubleshooting (repeated warnings once)
    seen, repeats, after_warning = set(), 0, None     # after_warning: None, or whether that warning was a repeat
    try:
        with open(full, 'a', encoding='utf-8') as fh:
            fh.write('\n> ' + ' '.join(str(c) for c in cmd) + '\n')
            for line in proc.stdout:
                line = line.rstrip()
                if _WARNING.search(line):
                    # a Python warning: its text line, then the indented source line it points at.  Shown nowhere
                    # in the dashboard; written to the log file the first time only
                    after_warning = line in seen
                    if after_warning:
                        repeats += 1
                    else:
                        seen.add(line)
                        fh.write(line + '\n')
                    continue
                if after_warning is not None and line[:1].isspace():
                    if not after_warning:
                        fh.write(line + '\n')
                    after_warning = None
                    continue
                after_warning = None
                fh.write(line + '\n')
                if line and not _NOISE.search(line):
                    log(line)
                problem = stop_on(line) if stop_on else None
                if problem:
                    fh.write('STOPPED: ' + problem + '\n')
                    _kill_tree(proc)
                    proc.wait()
                    raise RuntimeError(problem)
            code = proc.wait()
            if repeats:
                fh.write(f'({repeats} repeated warnings not written again)\n')
            with _stop_lock:
                stopped = _stop['flag']
            if stopped:
                fh.write('STOPPED by the person\n')
    finally:
        with _stop_lock:
            _stop['proc'] = None
    if stopped:
        raise Stopped(STOPPED_TEXT)
    if code != 0:
        raise RuntimeError(f'{Path(str(cmd[0])).name} stopped with exit code {proc.returncode}')


VIDEO_EXTS = ('.mp4', '.avi', '.mov', '.mkv', '.m4v')


def source_video_names(st=None):
    """File names of the videos in the CHROMAS data folder, for the Video box of the Datasets tab.  The videos/ folder
    is left out on purpose: those videos are for the Signal tab only (find_video still finds a name typed from there)."""
    st = st or settings()
    folder = st['data_dir']
    if not folder.is_dir():
        return []
    return sorted(f.name for f in folder.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXTS)


def find_video(video, st=None):
    """The video file for a name typed in the dashboard or on the command line.  A name without a folder is looked
    for in the CHROMAS data folder, then in this project's videos/ and examples/<name>/ folders, then in the folder the
    command was started from; a name without an extension also tries .mp4, .avi, .mov, .mkv and .m4v.  Raises FileNotFoundError naming
    every place it looked and the videos the data folder has."""
    st = st or settings()
    p = Path(str(video).strip().strip('"'))
    names = [p] if p.suffix.lower() in VIDEO_EXTS else [p] + [p.with_name(p.name + e) for e in VIDEO_EXTS]
    examples = sorted(d for d in (BASE_DIR / 'examples').iterdir() if d.is_dir()) if (BASE_DIR / 'examples').is_dir() else []
    folders = [None] if p.is_absolute() else [st['data_dir'], BASE_DIR / 'videos', *examples, Path.cwd()]
    tried = []
    for folder in folders:
        for n in names:
            cand = n if folder is None else folder / n
            tried.append(cand)
            if cand.is_file():
                return cand.resolve()
    have = sorted(q.name for q in st['data_dir'].iterdir() if q.suffix.lower() in VIDEO_EXTS) \
        if st['data_dir'].is_dir() else []
    where = ', '.join(dict.fromkeys(str(c.parent) for c in tried))
    raise FileNotFoundError(f'Video not found: "{video}". Looked in {where}. '
                            + (f'Videos in the CHROMAS data folder: {", ".join(have)}.' if have else
                               f'The CHROMAS data folder ({st["data_dir"]}) has no videos.'))


def dataset_in_use(dataset_id, st=None):
    """Where a dataset of this name already exists: its .zarr in the CHROMAS output folder, its export folder, its rows
    in gl_chromas.duckdb.  An empty list means the name is free, so a run under it replaces nothing."""
    st = st or settings()
    found = []
    if (st['output_dir'] / f'{dataset_id}.zarr').exists():
        found.append(f'CHROMAS result {dataset_id}.zarr')
    if (EXPORT_DIR / dataset_id).exists():
        found.append(f'export folder processed/chromas_export/{dataset_id}')
    if CHROMAS_DB_PATH.exists():
        try:
            con = connect(read_only=True)
            try:
                n = con.execute('SELECT count(*) FROM chromas_runs WHERE dataset_id = ?', (dataset_id,)).fetchone()[0]
            finally:
                con.close()
            if n:
                found.append('rows in gl_chromas.duckdb')
        except duckdb.Error:
            pass                    # the database cannot be read just now: the two checks above still apply
    return found


def free_dataset_name(dataset_id, st=None):
    """The first of <id>_2, <id>_3, ... that no dataset uses yet (a suggestion for the Dataset name box)."""
    st = st or settings()
    k = 2
    while dataset_in_use(f'{dataset_id}_{k}', st):
        k += 1
    return f'{dataset_id}_{k}'


def saved_lookup_table(dataset_id, st=None):
    """A lookup table already made for this video: examples/<id>/lookup_table.npz (made by hand for the examples),
    else <CHROMAS output>/<id>.lookup_table.npz (kept after an earlier run whose clicks worked), else None."""
    st = st or settings()
    for p in (BASE_DIR / 'examples' / dataset_id / 'lookup_table.npz', st['output_dir'] / f'{dataset_id}.lookup_table.npz'):
        if p.is_file():
            return p
    return None


def lookup_coverage(table, video, frame=None):
    """Percent of the video's first frame (or of the given frame) that a CHROMAS lookup table labels as chromatophore (labels above 0), the
    way the run applies it (16 steps: RGB divided by 16 indexes the table, as CHROMAS does; 32 steps: divided by 8),
    or None if it cannot be computed."""
    try:
        import cv2
        import numpy as np
        with np.load(table, allow_pickle=False) as d:
            w = d['weights']
        cap = cv2.VideoCapture(str(video))
        if frame:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
        ok, img = cap.read()
        cap.release()
        if not ok:
            return None
        import yellow_edges as ye
        return 100.0 * float((ye.apply_table(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), w) > 0).mean())
    except Exception:
        return None


def lookup_table_problem(table, video, frame=None):
    """A message when a clicked lookup table cannot work on this video, else None."""
    cov = lookup_coverage(table, video, frame)
    if cov is None:
        return None
    clicks = 'In the window, click the BACKGROUND first, then one or more CHROMATOPHORES, then press Q.'
    if cov < 0.2:
        return (f'The lookup table from your clicks labels only {cov:.1f}% of the frame as chromatophore, so CHROMAS '
                f'finds none. Usually only background was clicked, or the chromatophore click was on a pale spot. {clicks}')
    if cov > LOOKUP_SANE_LIMIT:
        return (f'The lookup table from your clicks labels {cov:.0f}% of the frame as chromatophore, so the pigment '
                'merges into a few huge patches and CHROMAS finds no separate chromatophores. Usually the second click '
                'landed on background (or a chromatophore was clicked first, which CHROMAS takes as background). '
                + clicks)
    return None


AREA_FLAGS = {'mask_widening': '--cleanqueen-dilation-iterations', 'border': '--remove-border',
              'min_territory_area': '--cleanqueen-min-area'}     # chromas run's names for the area step's -cqd, -rb, -cma


def run_pipeline(video, name=None, method=None, focus_threshold=None, gpu=False, weights=None, log=print,
                 new_lookup=False, min_chunk_frames=None, area=None):
    """Run `chromas run` on a video.  Returns the dataset (.zarr folder), its id, the video path used and the lookup
    table that made it (None for the other methods).

    Lookup method: with new_lookup (the dashboard's Run CHROMAS) it works as `chromas run` does by itself: CHROMAS opens
    its clicking window and saves the table as lookup_table.npz in its output folder (and inside the dataset), and
    nothing else is written there.  Without new_lookup (the command line of this file) a table saved for this video
    (saved_lookup_table) is used without clicking, and after clicking the table is also kept as <id>.lookup_table.npz
    for the next run.  When a run with clicked colours fails, the table is checked on the first frame and a message
    says if the clicks were the cause."""
    st = settings()
    bad = check_install(st)
    if bad:
        raise RuntimeError('; '.join(bad))
    video = find_video(video, st)
    method = method or st['method']
    if name and not re.fullmatch(r'[A-Za-z0-9_.-]+', name):
        raise RuntimeError(f'The dataset name "{name}" may use only letters, digits, "_", "-" and "." (no spaces: they '
                           'break ffmpeg and CHROMAS).')
    dataset_id = name or video.stem
    used = dataset_in_use(dataset_id, st)
    if used:                        # checked before CHROMAS starts (and before its clicking window opens)
        raise RuntimeError(f'A dataset named "{dataset_id}" already exists ({"; ".join(used)}). This run would replace '
                           f'it, so it was not started. Type a new name in the Dataset name box, for example '
                           f'"{free_dataset_name(dataset_id, st)}", tick Overwrite a dataset of the same name under the '
                           'run button, or delete the old dataset in the Datasets table first.')
    weights_file = None
    if method == 'neuralnet':
        # The chromas package ships without trained weights (its default path points to a file that is not installed).
        weights_file = Path(weights) if weights else st['weights']
        if not weights_file.exists():
            raise RuntimeError(f'The neuralnet method needs a weights file, not found: {weights_file}. Copy '
                               'model_weights/sepia_2classes_fcn_resnet50.pth from Chromas2025.zip (Edmond, '
                               'doi 10.17617/3.MJI3HA) to that place, or use the lookup method (interactive).')
    elif method in ('randomforest', RF_KEEP_SMALL):
        # A random forest has no supplied model: it is trained on the lab's own painted frames
        # (`chromas train ... -m rf`, or the training form in the Datasets tab) and saved as rf_segmentation_model_wrapper.pkl.
        if not weights:
            raise RuntimeError('The randomforest method needs the model file you trained (rf_segmentation_model_wrapper.pkl); '
                               'there is no supplied one. Give it in the weights field, or train one first '
                               '(the training form in the Datasets tab).')
        weights_file = Path(weights)
        if not weights_file.exists():
            raise RuntimeError(f'Random forest model not found: {weights_file}')
    elif method == 'lookup' and weights:
        weights_file = Path(weights)       # a lookup table saved by an earlier calibration (lookup_table.npz)
        if not weights_file.exists():
            raise RuntimeError(f'Lookup table not found: {weights_file}')
    elif method == 'lookup' and not new_lookup and (saved_lookup_table(name or video.stem, st)
                                                    or saved_lookup_table(video.stem, st)):
        # the table saved for this dataset name, else the one saved for the video (a new name alone does not mean new colours)
        weights_file = saved_lookup_table(name or video.stem, st) or saved_lookup_table(video.stem, st)
        log(f'Using the lookup table saved for this video ({weights_file}), so no clicking is needed. To click new '
            'colours, use the colour picker in the Datasets tab.')
    elif method == 'lookup':
        log('NOTE: the lookup method without a saved lookup table opens a WINDOW on your screen (look in the taskbar '
            "for 'Figure 1'). Click the BACKGROUND FIRST, then one or two chromatophores, then press Q. More windows "
            'follow; close each one. The run waits until you do. The table is saved as lookup_table.npz next to the '
            'dataset; pass it as the weights file to skip this next time.')
    st['output_dir'].mkdir(parents=True, exist_ok=True)
    zarr_path = st['output_dir'] / f'{dataset_id}.zarr'     # a new name: dataset_in_use() was checked above
    # In `chromas run` the flags of the single steps become options that take a value, so a bare
    # `--force-overwrite` swallows the next argument and fails with exit code 2: they need `true`.
    # randomforest-keep-small: the same `chromas run`, started through rf_keep_small.py in the CHROMAS Python, which
    # swaps only the clean-up after the forest (a squid-project modification; see that file)
    fit = None                                  # (mode, edge point, steps) when the run goes through yellow_edges.py
    if method == 'lookup' and weights_file is not None:
        import yellow_edges as ye
        if ye.needs_runner(weights_file):
            fit = ye.table_settings(weights_file)
    start = ([st['python_exe'], KEEP_SMALL_SCRIPT] if method == RF_KEEP_SMALL else
             [st['python_exe'], YELLOW_EDGES_SCRIPT] if fit else [st['chromas_exe']])
    cmd = start + ['run', video, '--output-name', zarr_path, '--force-overwrite', 'true',
           '--method', 'randomforest' if method == RF_KEEP_SMALL else method,
           '--focus-threshold', focus_threshold if focus_threshold is not None else st['focus_threshold'],
           '--min-chunk-duration', min_chunk_frames if min_chunk_frames is not None else st['min_chunk_frames']]
    if weights_file:
        cmd += ['--weights', weights_file]
    for k, flag in AREA_FLAGS.items():          # area step: the video's saved values, else the project defaults
        v = (area or {}).get(k)
        cmd += [flag, int(v if v is not None else st['area'][k])]
    if st['n_workers'] > 0:
        # Dask gives each worker (total memory / n_workers). CHROMAS's own default of 4 leaves ~4 GB each, too little to segment
        # 150 frames of 1920x1080 at once (frames fail silently and registration then sees an empty frame).
        cmd += ['--n-workers', st['n_workers']]
    # registration needs this many round spots (10-1000 px) to line the frames up; CHROMAS's own default is 40
    cmd += ['--min-num-points-to-detect', max(1, st['min_registration_points'])]
    if gpu:
        cmd += ['--gpu', 'true']
    if method == RF_KEEP_SMALL:
        log('NOTE: randomforest, keep small chromatophores is a squid-project MODIFICATION of CHROMAS: CHROMAS runs as '
            'usual, but after the forest, regions under 4 px are removed and holes under 20 px filled instead of '
            "CHROMAS's clean-up (erosion x2, dilation x2, closing), which erases chromatophores narrower than about 5 px.")
    if fit:
        log('NOTE: (saved with the colour table) ' + ye.description(fit[1], fit[0], fit[2]) + ' (yellow_edges.py).')
    clicked = method == 'lookup' and weights_file is None
    table = st['output_dir'] / 'lookup_table.npz'           # where CHROMAS saves the clicked table
    started = datetime.now().timestamp()
    try:
        _stream(cmd, st['home'], log, stop_on=lookup_run_problem if method == 'lookup' else None)
    except RuntimeError:
        if clicked and table.exists() and table.stat().st_mtime >= started - 1:
            problem = lookup_table_problem(table, video)
            if problem:
                raise RuntimeError(problem) from None
        raise
    used_table = weights_file if method == 'lookup' else None
    if clicked and table.exists() and table.stat().st_mtime >= started - 1:
        used_table = table                                  # the table CHROMAS saved from this run's clicks
        if not new_lookup:                                  # command line only: keep it for the next run of this video
            keep = st['output_dir'] / f'{dataset_id}.lookup_table.npz'
            shutil.copy2(table, keep)
            log(f'Lookup table kept as {keep.name}: the next command-line run of this video uses it without clicking.')
    # `chromas run` can print an error from one of its steps and still exit normally, so check what it wrote.
    if not zarr_path.exists():
        raise RuntimeError(f'CHROMAS finished but wrote no dataset ({zarr_path.name}). Read its output above for the '
                           'step that failed. Typical causes: no in-focus stretch of at least 100 frames in the video '
                           '(lower the Focus threshold or the Min chunk box), or video too distant or low in contrast.')
    return zarr_path, dataset_id, video, used_table


def export_dataset(zarr_path, dataset_id, log=print):
    """Run chromas_export.py in the CHROMAS Python.  Returns the folder holding the exported files."""
    st = settings()
    bad = check_install(st)
    if bad:
        raise RuntimeError('; '.join(bad))
    out = EXPORT_DIR / dataset_id
    try:
        _stream([st['python_exe'], EXPORT_SCRIPT, zarr_path, out], st['home'], log)
    except Stopped:
        raise
    except RuntimeError as exc:
        raise RuntimeError(f'Reading the CHROMAS results failed ({exc}). The line above this message says why. If it says '
                           "No chunk has 'areas', CHROMAS stopped before its area step and found no chromatophores "
                           'to measure.') from None
    return out


def update_run_info(dataset_id, **values):
    """Keep when a result's areas were last measured in processed/chromas_export/<id>/run_info.json, so the Datasets
    table can tell that slice, grouping and motor-unit results made before that are stale.  Never fails a run."""
    path = EXPORT_DIR / dataset_id / 'run_info.json'
    try:
        data = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
        data.update(values)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding='utf-8')
    except (OSError, ValueError):
        pass


def export_extras(zarr_path, dataset_id, log=print):
    """Write processed/chromas_export/<dataset_id>/extras/ (quality checks, motion markers, slices, CHROMAS groups)
    without touching the other exported files.  Runs chromas_export.py --extras-only in the CHROMAS Python."""
    st = settings()
    bad = check_install(st)
    if bad:
        raise RuntimeError('; '.join(bad))
    out = EXPORT_DIR / dataset_id
    _stream([st['python_exe'], EXPORT_SCRIPT, zarr_path, out, '--extras-only'], st['home'], log)
    return out


EXTRA_STEPS = {
    # name: (what it does, chromas command after the executable)
    'slice': ('cut each chromatophore into 36 wedges and follow the area of each (for the flower plots)',
              ['slice', '{zarr}', '-n', '1', '-t', '2']),
    'cluster': ('group chromatophores whose areas change together (CHROMAS\'s own grouping)',
                ['analyse', 'cluster', 'areas', '{zarr}']),
    # The CHROMAS papers' motor-unit analysis.  Run once per chunk that has wedge data: PCA then ICA on the 36 wedge
    # traces of each chromatophore (each independent component is a putative motor neuron), then clustering of the
    # components of all chromatophores (each cluster is a putative motor unit).
    'motor_units': ('find putative motor units from the wedges (PCA, ICA, clustering of components); needs the slice step',
                    [['ica', '{zarr}', '-c', '{chunk}'], ['analyse', 'cluster', 'ics', '{zarr}', '-c', '{chunk}']]),
}


# settings tried in turn for `chromas analyse cluster ics` (the first is CHROMAS's default)
ICS_CLUSTER_SETTINGS = [[], ['--damping', '0.9', '--max-iter', '1000', '--convergence-iter', '50'], ['-m', 'hdbscan']]


def sliced_chunks(zarr_path):
    """Numbers of the chunks of a dataset that have wedge data (the slice step has run on them)."""
    out = []
    for p in Path(zarr_path).glob('chunk_*'):
        n = p.name.split('_')[1]
        if n.isdigit() and (p / 'slice_areas').exists():
            out.append(int(n))
    return sorted(out)


def chunk_summary(zarr_path):
    """[{'chunk', 'frames', 'chromatophores'}] for each chunk of a CHROMAS result, read from the shape of its `areas`
    array (no zarr package needed), and the chunk numbers the slice step can take together: the biggest group of chunks
    with the same number of chromatophores ('' when they all match or nothing could be read)."""
    rows = []
    for p in Path(zarr_path).glob('chunk_*'):
        n = p.name.split('_')[1]
        try:
            shape = json.loads((p / 'areas' / '.zarray').read_text())['shape']
            rows.append({'chunk': int(n), 'frames': int(shape[0]), 'chromatophores': int(shape[1])})
        except (ValueError, KeyError, IndexError, OSError):
            continue
    rows.sort(key=lambda r: r['chunk'])
    groups = {}
    for r in rows:
        groups.setdefault(r['chromatophores'], []).append(r['chunk'])
    suggestion = ''
    if len(groups) > 1:
        best = max(groups.values(), key=len)                 # ties: the group that contains the lowest chunk number
        ties = [g for g in groups.values() if len(g) == len(best)]
        best = min(ties, key=lambda g: g[0])
        suggestion = ','.join(str(c) for c in best)
    return rows, suggestion


def parse_chunk_list(text):
    """'0,2' -> '0,2' (CHROMAS's --chunk-selection); empty -> ''.  Raises ValueError for anything but numbers and commas."""
    t = (text or '').replace(' ', '')
    if t and not all(p.isdigit() for p in t.split(',')):
        raise ValueError('Chunks: type chunk numbers separated by commas, for example 0,2 (or leave it empty for all).')
    return t


# Motion-marker limits of `chromas slice` (CHROMAS 0.1.1 defaults).  A chromatophore is a motion marker (a fixed point
# for following the skin) when it passes all of them; the slice step then cuts only chromatophores whose centre lies inside
# a triangle of motion markers.  Option name, default, what it limits.
SLICE_OPTIONS = {
    'max_ecc': ('--max-ecc', 0.6, 'largest eccentricity (shape: 0 = circle); higher admits more elongated markers'),
    'max_area': ('--max-area', 500, 'largest area a marker may reach (px)'),
    'max_cv': ('--max-cv', 0.25, 'largest variation of its area over the clip (standard deviation / mean)'),
    'zero_proportion': ('--zero-proportion', 0.5, 'largest share of frames it may be missing'),
    'zero_consecutive': ('--zero-consecutive', 10, 'most frames in a row it may be missing'),
    'min_num_motion_markers': ('--min-num-motion-markers', 4, 'fewest markers for slicing to go ahead'),
    'area_cutoff': ('--area-cutoff', 10_000, 'chromatophores larger than this (px) are ignored'),
}


def slice_args(values):
    """`chromas slice` options for the motion-marker limits in `values` ({key of SLICE_OPTIONS: value}); a value equal
    to CHROMAS's default is still passed, so the command shows exactly what was used."""
    out = []
    for key, (flag, default, _) in SLICE_OPTIONS.items():
        v = values.get(key, default) if values else default
        out += [flag, str(int(v)) if isinstance(default, int) else f'{float(v):g}']
    return out


def run_extra_step(zarr_path, dataset_id, step, log=print, chunks='', slice_values=None):
    """Run an optional CHROMAS step on a finished dataset, then export the extras again.  `chunks` (slice and grouping steps,
    e.g. '0,2') limits the step to those chunks: `chromas slice --chunk-selection`, or one `chromas analyse cluster areas -c N` per chunk.
    `slice_values` (slice step): the motion-marker limits, see SLICE_OPTIONS."""
    st = settings()
    chunks = parse_chunk_list(chunks)
    bad = check_install(st)
    if bad:
        raise RuntimeError('; '.join(bad))
    if step == 'motor_units':
        chunks = sliced_chunks(zarr_path)
        if not chunks:
            raise RuntimeError('This dataset has no wedge data yet. Run the slice step on it first (Datasets tab, '
                               '"Run slice step"), then the motor-unit analysis.')
        commands = [[a.replace('{zarr}', str(zarr_path)).replace('{chunk}', str(c)) for a in cmd]
                    for c in chunks for cmd in EXTRA_STEPS[step][1]]
    elif step == 'cluster':
        # chromas analyse cluster areas takes ONE chunk (-c N) or the whole dataset, which fails when the chunks have
        # different numbers of chromatophores.  So: the chunks typed in the Chunks box, else the biggest group of chunks
        # that match, else (all match) the whole dataset.
        suggested = chunk_summary(zarr_path)[1]
        todo = chunks.split(',') if chunks else (suggested.split(',') if suggested else [])
        base = [a.replace('{zarr}', str(zarr_path)) for a in EXTRA_STEPS[step][1]]
        commands = [base + ['-c', c] for c in todo] if todo else [base]
    else:
        commands = [[a.replace('{zarr}', str(zarr_path)) for a in EXTRA_STEPS[step][1]]]
        if chunks and step == 'slice':
            commands[0] += ['--chunk-selection', chunks]
        if step == 'slice':
            commands[0] += slice_args(slice_values)
    # chromas prints "Slicing failed!" but still exits with code 0, so the output is watched
    seen = {'cross': False}

    def stop_on(line):
        if '3-dimensional vectors' in line:
            seen['cross'] = True
        return 'chromas reported a failure' if line.strip().lower().endswith('failed!') else None
    try:
        for args in commands:
            # Agg: these steps can draw figures; without a display backend no window opens and waits
            if step == 'motor_units' and 'ics' in args:
                # affinity propagation can fail to converge on the independent components, and CHROMAS's 10 tries all use
                # the same settings; so retry with a stronger damping and more iterations, then with HDBSCAN
                for i, extra in enumerate(ICS_CLUSTER_SETTINGS):
                    try:
                        _stream([st['chromas_exe'], *args, *extra], st['home'], log, stop_on=stop_on,
                                extra_env={'MPLBACKEND': 'Agg'})
                        break
                    except RuntimeError:
                        if i == len(ICS_CLUSTER_SETTINGS) - 1:
                            raise
                        log(f'Clustering the components did not converge; trying again with: {" ".join(ICS_CLUSTER_SETTINGS[i + 1])}')
                continue
            _stream([st['chromas_exe'], *args], st['home'], log, stop_on=stop_on, extra_env={'MPLBACKEND': 'Agg'})
    except Stopped:
        raise
    except RuntimeError as exc:
        hint = ''
        if seen['cross']:
            hint = (' This is the NumPy 2 problem: run extras\\apply_patches.py in the CHROMAS folder again '
                    '(setup.bat does it), then try again.')
        elif step == 'slice':
            hint = (' If the output above says too few motion markers were found, the skin has too few small, steady '
                    'chromatophores to slice. If it says "conflicting dimension sizes", the chunks have different numbers '
                    'of chromatophore labels: type the chunks to slice in the Chunks box (for example 0,2) and try again.')
        raise RuntimeError(f'chromas {step} failed ({exc}).{hint}') from None
    return export_extras(zarr_path, dataset_id, log)


# ── Random forest training ───────────────────────────────────────────────────────
RF_MODEL_NAME = 'rf_segmentation_model_wrapper.pkl'


def training_runs_dir(st=None):
    return (st or settings())['home'] / 'training_runs'


# Quick forest: CHROMAS's own training function with its settings search off (one forest of 32 trees, depth 32), run in
# the CHROMAS Python.  `chromas train -m rf` always searches 144 settings 3 times (432 fits), which takes hours.
QUICK_FOREST_SCRIPT = BASE_DIR / 'rf_quick_train.py'   # runs in the CHROMAS Python: one forest, no settings search


def train_forest(input_dir, name, log=print, quick=False, trees=32, depth=32, min_speck=4):
    """Train a random forest segmentation model on a folder with images/ and masks/: with `chromas train -m rf`
    (searches the best settings: hours), or, when `quick`, with rf_quick_train.py in the CHROMAS Python: one forest
    of `trees` trees at most `depth` deep (0 = no limit), CHROMAS's own training functions, painted specks under
    `min_speck` pixels left out (minutes).  Both write the same kind of model file.

    The model is saved in <CHROMAS folder>/training_runs/<name>/; returns the path of the .pkl file."""
    st = settings()
    bad = check_install(st)
    if bad:
        raise RuntimeError('; '.join(bad))
    input_dir = Path(input_dir)
    for sub in ('images', 'masks'):
        if not any((input_dir / sub).glob('*.png')):
            raise RuntimeError(f'No images in {input_dir / sub}.')
    out = training_runs_dir(st) / name
    if (out / RF_MODEL_NAME).exists():
        raise RuntimeError(f'A model called "{name}" already exists. Choose another name.')
    if quick:
        out.mkdir(parents=True, exist_ok=True)
        _stream([st['python_exe'], QUICK_FOREST_SCRIPT, input_dir, out, '--trees', int(trees), '--depth', int(depth),
                 '--min-speck', int(min_speck)], st['home'], log, extra_env={'MPLBACKEND': 'Agg'})
    else:
        _stream([st['chromas_exe'], 'train', input_dir, '-m', 'rf', '-o', out], st['home'], log,
                extra_env={'MPLBACKEND': 'Agg'})
    if not (out / RF_MODEL_NAME).exists():
        raise RuntimeError('the training finished but did not write the model file; see the output above.')
    return out / RF_MODEL_NAME


def score_models(folder, lookup=None, forests=(), log=print, networks=(), out=None):
    """Score a lookup table, random forest models and/or networks (.pth, 2 classes) on a folder of painted frames
    (images/ and masks/).  out: also write the scores to this CSV file."""
    st = settings()
    bad = check_install(st)
    if bad:
        raise RuntimeError('; '.join(bad))
    if not lookup and not forests and not networks:
        raise RuntimeError('Choose a model or a lookup table to score.')
    cmd = [st['python_exe'], BASE_DIR / 'chromas_score_segmentation.py', folder]
    if lookup:
        cmd += ['--lookup', lookup]
    if forests:
        cmd += ['--forest', *forests]
    if networks:
        cmd += ['--weights', *networks, '--classes', '2']
    if out:
        cmd += ['--out', out]
    _stream(cmd, st['home'], log)


# ── Neural network training (docs/TRAINING_THE_NETWORK.md, step 4) ───────────────────────────────────────────────
NETWORK_ARCH = 'fcn_resnet50'       # the architecture of the supplied model, so it can be fine-tuned


def network_models(st=None):
    """Networks to start from or to score: {label: path}: the supplied model, then those trained in training_runs/."""
    st = st or settings()
    out = {}
    if _is_real_weights(st['weights']):
        out[f'supplied: {st["weights"].name}'] = str(st['weights'])
    runs = training_runs_dir(st)
    for p in sorted(runs.glob(f'*/{NETWORK_ARCH}_*_best_model.pth')) if runs.is_dir() else []:
        out[f'trained: {p.parent.name}/{p.name}'] = str(p)
    return out


def torch_build(st=None):
    """The PyTorch installed in the CHROMAS environment, read from its torch/version.py without starting Python:
    {'version': '2.15.0+cpu', 'cuda': None} (None = the CPU-only build, which can never use a GPU), or None when no
    PyTorch is found there."""
    st = st or settings()
    venv = st['home'] / '.venv'
    for f in [venv / 'Lib' / 'site-packages' / 'torch' / 'version.py',
              *sorted(venv.glob('lib/python*/site-packages/torch/version.py'))]:
        try:
            text = f.read_text(encoding='utf-8')
        except OSError:
            continue
        ver = re.search(r"^__version__\s*=\s*'([^']*)'", text, re.M)
        cuda = re.search(r"^cuda(?::[^=]*)?=\s*(None|'[^']*')", text, re.M)
        return {'version': ver.group(1) if ver else '',
                'cuda': None if not cuda or cuda.group(1) == 'None' else cuda.group(1).strip("'")}
    return None


_GPU_CHECK = {}
_GPU_LOCK = threading.Lock()


def gpu_available(st=None):
    """True if the CHROMAS PyTorch can use an NVIDIA GPU on this computer, False if not, None if the check failed.
    Asks the CHROMAS Python (a few seconds: it imports torch); the answer is kept until the dashboard restarts, since
    the board and driver do not change while it runs."""
    st = st or settings()
    key = str(st['python_exe'])
    with _GPU_LOCK:
        if key in _GPU_CHECK:
            return _GPU_CHECK[key]
    code = 'import torch; print(torch.cuda.is_available())'
    try:
        r = subprocess.run([key, '-c', code], cwd=str(st['home']), capture_output=True, text=True, timeout=180,
                           encoding='utf-8', errors='replace')
        last = (r.stdout.strip().splitlines() or [''])[-1]
        ok = True if last == 'True' else False if last == 'False' else None
    except Exception:
        ok = None
    with _GPU_LOCK:
        if ok is not None:
            _GPU_CHECK[key] = ok
    return ok


def training_readiness(st=None):
    """What training the network needs on this computer, asked of the CHROMAS Python: a dict with torch (version),
    gpu (name or ''), patched (the training patch of extras/apply_patches.py is in), weights (the supplied model
    exists) and problems (a list of plain-language problems; empty = ready).  Takes a few seconds (imports torch)."""
    st = st or settings()
    problems = list(check_install(st))
    info = {'torch': '', 'cuda': None, 'gpu': '', 'patched': False, 'weights': _is_real_weights(st['weights']),
            'problems': problems}
    if not info['weights']:
        problems.append(f'the supplied network was not found ({st["weights"]}): copy model_weights/'
                        'sepia_2classes_fcn_resnet50.pth from Chromas2025.zip there (only needed to fine-tune it)')
    if problems:
        return info
    code = ('import importlib.util, json, pathlib, torch\n'
            'spec = importlib.util.find_spec("chromas")\n'
            'f = pathlib.Path(spec.origin).parent / "source" / "training" / "neural_net_training.py"\n'
            'gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""\n'
            'print(json.dumps({"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": gpu, '
            '"patched": "# training patch" in f.read_text(encoding="utf-8")}))')
    try:
        r = subprocess.run([str(st['python_exe']), '-c', code], cwd=str(st['home']), capture_output=True, text=True,
                           timeout=180, encoding='utf-8', errors='replace')
        if r.returncode != 0:
            raise RuntimeError((r.stderr.strip().splitlines() or ['no output'])[-1])
        info.update(json.loads(r.stdout.strip().splitlines()[-1]))
    except Exception as exc:                                    # no torch, or the check itself failed
        problems.append(f'could not ask the CHROMAS Python about PyTorch: {exc}')
        return info
    if not info['patched']:
        problems.append('the CHROMAS training patch is not applied: run gillylab_chromas\\.venv\\Scripts\\python '
                        'gillylab_chromas\\extras\\apply_patches.py once (without it chromas train stops at once)')
    return info


def network_command(input_dir, name, epochs=50, val_every=5, start_weights=None, st=None):
    """The `chromas train` command that fine-tunes (or, without start_weights, trains) the network, as a list."""
    st = st or settings()
    cmd = [st['chromas_exe'], 'train', input_dir, '-m', NETWORK_ARCH, '-c', '2', '-e', int(epochs),
           '-v', int(val_every), '-o', training_runs_dir(st) / name]
    if start_weights:
        cmd += ['--weights', start_weights]
    return cmd


def train_network(input_dir, name, epochs=50, val_every=5, start_weights=None, log=print):
    """Fine-tune the CHROMAS network on a folder with images/ and masks/ (0/1 masks, two classes).

    The run goes to <CHROMAS folder>/training_runs/<name>/ (created here: chromas train needs it to exist) and must not
    exist yet.  MPLBACKEND=Agg keeps the two preview windows CHROMAS shows at the start from opening and waiting.
    Returns the path of the trained .pth file."""
    st = settings()
    bad = check_install(st)
    if bad:
        raise RuntimeError('; '.join(bad))
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', name or ''):
        raise RuntimeError('the run name may contain only letters, digits, _ . and -.')
    input_dir = Path(input_dir)
    for sub in ('images', 'masks'):
        if not any((input_dir / sub).glob('*.png')):
            raise RuntimeError(f'No images in {input_dir / sub}: make the masks first.')
    if start_weights and not Path(start_weights).is_file():
        raise RuntimeError(f'Starting network not found: {start_weights}')
    out = training_runs_dir(st) / name
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f'A training run called "{name}" already exists. Choose another name.')
    out.mkdir(parents=True, exist_ok=True)
    _stream(network_command(input_dir, name, epochs, val_every, start_weights, st), st['home'], log,
            extra_env={'MPLBACKEND': 'Agg'})
    model = out / f'{NETWORK_ARCH}_{int(epochs)}_best_model.pth'
    if not model.exists():
        raise RuntimeError('chromas finished but did not write the trained network; see the output above.')
    return model


# ── Quality-control videos ───────────────────────────────────────────────────────
VIDEO_KINDS = {
    # name: (what it shows, chromas command after "generate")
    'segmentation': ('Segmentation overlay: what CHROMAS took for pigment, drawn on the footage', 'overlay-video'),
    'territories': ('Territories: each chromatophore\'s territory drawn on the footage', 'cleanqueen-video'),
}
VIDEO_MAX_WIDTH = 960          # pixels; the dashboard plays the file in the page, so it is shrunk
# What each video needs in the dataset's chunk group (a folder in the .zarr); CHROMAS draws both in the registered frame,
# so a dataset whose run stopped before registration cannot make them.
VIDEO_NEEDS = {'segmentation': ('pullbacks', 'registration'), 'territories': ('warped_cleanqueen', 'registration')}


def list_videos(dataset_id):
    """Quality-control videos made for a dataset: processed/chromas_export/<dataset>/extras/video_<kind>_chunk<n>.mp4."""
    d = EXPORT_DIR / dataset_id / 'extras'
    return sorted(d.glob('video_*.mp4')) if d.is_dir() else []


def _chunk_seconds(dataset_id, chunk):
    """Length of a chunk in seconds from the export's info.json, or None."""
    try:
        info = json.loads((EXPORT_DIR / dataset_id / 'info.json').read_text(encoding='utf-8'))
        c = next(c for c in info['chunks'] if int(c['chunk']) == int(chunk))
        return float(c['n_frames']) / float(info['fps'])
    except (OSError, ValueError, KeyError, StopIteration, TypeError, ZeroDivisionError):
        return None


def make_video(zarr_path, dataset_id, kind='segmentation', chunk=0, seconds=20, log=print):
    """Make a quality-control video of one chunk with `chromas generate`, then convert it to a small H.264 file the
    dashboard (and any browser) can play.  seconds: how much of the chunk to draw, from its start (0 = all of it).
    Returns the path of the video."""
    st = settings()
    bad = check_install(st)
    if bad:
        raise RuntimeError('; '.join(bad))
    if kind not in VIDEO_KINDS:
        raise ValueError(f'unknown video kind {kind!r} (use one of {", ".join(VIDEO_KINDS)})')
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(f'the bundled ffmpeg (imageio-ffmpeg) is needed to convert the video: {exc}') from None
    out_dir = EXPORT_DIR / dataset_id / 'extras'
    out_dir.mkdir(parents=True, exist_ok=True)
    need, step = VIDEO_NEEDS[kind]
    group = Path(zarr_path) / f'chunk_{int(chunk)}'
    if group.is_dir() and not (group / need).exists():
        raise RuntimeError(
            f'{Path(zarr_path).name} has no {step} for chunk {int(chunk)} (its "{need}" is missing), so CHROMAS cannot '
            f'draw this video. The run that made it stopped before the {step} step (a partial result, for example '
            f'after the lookup segmentation failed). Run CHROMAS on the video again, in full, then make the video.')
    raw = PROCESSED_DIR / f'_raw_{dataset_id}_{kind}_{int(chunk)}.mp4'
    reg = raw.with_suffix('.registered.mp4')      # `overlay-video` also writes a second, registered copy
    raw.unlink(missing_ok=True)                  # chromas refuses to overwrite a file
    reg.unlink(missing_ok=True)
    cmd = [st['chromas_exe'], 'generate', VIDEO_KINDS[kind][1], zarr_path, '-c', int(chunk), '-o', raw]
    length = _chunk_seconds(dataset_id, chunk)
    if seconds and int(seconds) > 0 and (length is None or int(seconds) < int(length)):
        cmd += ['-e', int(seconds)]
    PROCESSED_DIR.mkdir(exist_ok=True)
    seen = {'missing': None}

    def stop_on(line):
        # chromas prints "... failed!" with the Python error above it, but still exits with code 0
        m = re.search(r"object has no attribute '(\w+)'", line)
        if m:
            seen['missing'] = m.group(1)
        return 'chromas reported a failure' if line.strip().lower().endswith('failed!') else None
    try:
        try:
            _stream(cmd, st['home'], log, stop_on=stop_on)
        except Stopped:
            raise
        except RuntimeError as exc:
            miss = seen['missing']
            why = (f' The dataset has no "{miss}" (the registration step did not finish for it): run CHROMAS on the '
                   f'video again, in full.' if miss else ' Read the CHROMAS output above for the error.')
            raise RuntimeError(f'chromas could not make the {kind} video ({exc}).{why}') from None
        if not raw.exists() or raw.stat().st_size < 1000:
            raise RuntimeError(f'chromas finished but wrote no video; read its output above. (Chunk {chunk} may not '
                               f'exist in this dataset.)')
        return _finish_video(raw, ffmpeg, out_dir / f'video_{kind}_chunk{int(chunk)}.mp4', log)
    finally:
        raw.unlink(missing_ok=True)
        reg.unlink(missing_ok=True)


def _finish_video(raw, ffmpeg, out, log):
    """Convert chromas' mp4v file to a small H.264 file the browser can play."""
    _stream([ffmpeg, '-y', '-loglevel', 'error', '-i', raw, '-an', '-c:v', 'libx264', '-preset', 'veryfast',
             '-crf', '26', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
             '-vf', f"scale='min({VIDEO_MAX_WIDTH},iw)':-2,setsar=1", out], BASE_DIR, log)
    log(f'Video saved: {out.name} ({out.stat().st_size / 1e6:.1f} MB)')
    return out


# ── DuckDB ───────────────────────────────────────────────────────────────────────
def connect(read_only=False):
    PROCESSED_DIR.mkdir(exist_ok=True)
    con = duckdb.connect(str(CHROMAS_DB_PATH), read_only=read_only)
    if not read_only:
        for stmt in SCHEMA:
            con.execute(stmt)
    return con


def recorded_method(dataset_id, zarr_path=None):
    """The segmentation method a dataset was made with: as recorded when it was run or loaded (run_info.json of its
    export), else 'lookup' when its CHROMAS result holds a lookup table, else ''.  (CHROMAS itself does not record the
    method; only the lookup method leaves a trace in the result.)"""
    try:
        m = json.loads((EXPORT_DIR / dataset_id / 'run_info.json').read_text(encoding='utf-8')).get('method')
        if m:
            return m
    except (OSError, ValueError):
        pass
    if zarr_path and any(Path(zarr_path).glob('chunk_*/lookup_table')):
        return 'lookup'
    return ''


def load_into_duckdb(dataset_id, export_dir, video_path=None, zarr_path=None, method=None):
    """Replace this dataset's rows in gl_chromas.duckdb with the exported files (one transaction).  The segmentation
    method is the one given (a run from the dashboard), else the one recorded for the dataset (recorded_method); it is
    kept in run_info.json so loading the dataset again later knows it."""
    export_dir = Path(export_dir)
    info = json.loads((export_dir / 'info.json').read_text(encoding='utf-8'))
    method = method or recorded_method(dataset_id, zarr_path or info.get('dataset'))
    if method:
        update_run_info(dataset_id, method=method)
    overlay = export_dir / info['overlay'] if info.get('overlay') else None
    con = connect()
    try:
        con.execute('BEGIN')
        for table in ('chromas_runs', 'chromas_areas', 'chromas_focus'):
            con.execute(f'DELETE FROM {table} WHERE dataset_id = ?', (dataset_id,))
        areas_f, focus_f = tables.find(export_dir / 'areas.csv'), tables.find(export_dir / 'focus.csv')
        if areas_f is None or focus_f is None:
            raise FileNotFoundError(f'{export_dir} has no areas or focus table: import the dataset from its .zarr')
        con.execute(
            'INSERT INTO chromas_areas SELECT ?, CAST(chunk AS INTEGER), CAST(frame AS INTEGER), '
            'CAST(orig_frame AS INTEGER), CAST(t_s AS DOUBLE), CAST(chromatophore AS INTEGER), CAST(area AS DOUBLE) '
            'FROM read_parquet(?)', (dataset_id, str(areas_f)))
        con.execute(
            'INSERT INTO chromas_focus SELECT ?, CAST(frame AS INTEGER), CAST(t_s AS DOUBLE), CAST(in_focus AS BOOLEAN), '
            'CAST(statistic AS DOUBLE) FROM read_parquet(?)', (dataset_id, str(focus_f)))
        con.execute('INSERT INTO chromas_runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)', (
            dataset_id, str(video_path or info['attrs'].get('original_video', '')), str(zarr_path or info['dataset']),
            method or '', info['fps'], info['fps_source'], info['n_chunks'], info['n_chromatophores'], info['n_frames'],
            info['synthetic'], str(overlay) if overlay else None, datetime.now(timezone.utc).isoformat(timespec='seconds'),
            json.dumps(info)))
        con.execute('COMMIT')
        n = con.execute('SELECT count(*) FROM chromas_areas WHERE dataset_id = ?', (dataset_id,)).fetchone()[0]
    except Exception:
        con.execute('ROLLBACK')
        raise
    finally:
        con.close()
    return n


def keep_small_dataset(zarr_path):
    """The squid modification's note if the dataset was made with rf_keep_small.py (its attribute
    segmentation_postprocess), else ''."""
    try:
        return json.loads((Path(zarr_path) / '.zattrs').read_text(encoding='utf-8')).get('segmentation_postprocess', '')
    except (OSError, ValueError, AttributeError):
        return ''


def import_dataset(zarr_path, dataset_id=None, video_path=None, method=None, log=print):
    """Export a finished CHROMAS dataset and load it into DuckDB."""
    zarr_path = Path(zarr_path)
    dataset_id = dataset_id or zarr_path.stem
    if 'randomforest' in keep_small_dataset(zarr_path) and method in (None, 'randomforest'):
        method = RF_KEEP_SMALL                  # made with rf_keep_small.py: record the modification, whoever imports it
    out = export_dataset(zarr_path, dataset_id, log)
    n = load_into_duckdb(dataset_id, out, video_path=video_path, zarr_path=zarr_path, method=method)
    log(f'Loaded {n} area values of "{dataset_id}" into {CHROMAS_DB_PATH.name}')
    return dataset_id


def rerun_areas(zarr_path, dataset_id, min_area=200, border=40, log=print, dilation=10):
    """Measure the areas of a finished dataset again with another minimum territory size (`chromas area -cma`, CHROMAS's
    default is 200 px), another border (`-rb`, default 40 px) and another mask widening (`-cqd`, default 10: how far
    the group of pigmented regions that CHROMAS treats as the body is widened before the largest connected piece is kept), then export and load the result.  CHROMAS removes the
    old areas and territories first and numbers the territories again, so wedge, grouping and motor-unit results made
    before no longer match: run those steps again."""
    st = settings()
    bad = check_install(st)
    if bad:
        raise RuntimeError('; '.join(bad))
    cmd = [st['chromas_exe'], 'area', str(zarr_path), '-n', str(st['n_workers'] if st['n_workers'] > 0 else 1), '-t', '2',
           '-cma', str(int(min_area)), '-rb', str(int(border)), '-cqd', str(int(dilation))]
    log(f'Measuring areas again: minimum territory {int(min_area)} px, border {int(border)} px, mask widening {int(dilation)}')
    _stream(cmd, st['home'], log, stop_on=lambda line: 'chromas reported a failure' if line.strip().lower().endswith('failed!') else None,
            extra_env={'MPLBACKEND': 'Agg'})
    method = None
    try:
        con = connect()
        try:
            row = con.execute('SELECT method FROM chromas_runs WHERE dataset_id = ?', (dataset_id,)).fetchone()
        finally:
            con.close()
        method = row[0] if row else None
    except Exception:
        pass
    done = import_dataset(zarr_path, dataset_id, method=method, log=log)
    path = EXPORT_DIR / dataset_id / 'run_info.json'
    try:
        rs = json.loads(path.read_text(encoding='utf-8')).get('run_settings', {}) if path.is_file() else {}
    except (OSError, ValueError):
        rs = {}
    rs.update(mask_widening=int(dilation), border=int(border), min_territory_area=int(min_area))
    update_run_info(dataset_id, areas_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), run_settings=rs)
    return done


def run_settings(focus_threshold=None, min_chunk_frames=None, area=None):
    """The settings a `chromas run` gets (as run_pipeline fills them in), recorded with the result (run_info.json) for
    the Datasets table."""
    st = settings()
    out = {'focus_threshold': float(focus_threshold if focus_threshold is not None else st['focus_threshold']),
           'min_chunk_frames': int(min_chunk_frames if min_chunk_frames is not None else st['min_chunk_frames'])}
    for k in AREA_FLAGS:
        v = (area or {}).get(k)
        out[k] = int(v if v is not None else st['area'][k])
    return out


def run_and_import(video, name=None, method=None, focus_threshold=None, gpu=False, weights=None, log=print,
                   new_lookup=False, min_chunk_frames=None, area=None):
    """The whole chain: chromas run, export, load.  Returns the dataset id."""
    st = settings()
    zarr_path, dataset_id, video, used_table = run_pipeline(video, name, method, focus_threshold, gpu, weights, log,
                                                            new_lookup, min_chunk_frames, area)
    done = import_dataset(zarr_path, dataset_id, video_path=video, method=method or st['method'], log=log)
    update_run_info(dataset_id, areas_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                    run_settings=run_settings(focus_threshold, min_chunk_frames, area))
    note = keep_small_dataset(zarr_path)
    if note:
        update_run_info(dataset_id, segmentation_postprocess=note)
        log(f'Recorded with the dataset: {note}.')
    if (method or st['method']) == 'lookup':
        # keep the colours that made this result with the result (in this project's export folder, not in CHROMAS's
        # output folder), so it can be told later which colours were used
        src = used_table
        if src and Path(src).is_file():
            try:
                shutil.copy2(src, EXPORT_DIR / dataset_id / 'lookup_table.npz')
                log(f'The lookup table used (colours) is kept with the result: processed/chromas_export/{dataset_id}/lookup_table.npz')
            except OSError as exc:
                log(f'NOTE: could not keep a copy of the lookup table with the result ({exc}).')
    return done


def load_exports(names=None, method=None, log=print):
    """(Re)load export folders (processed/chromas_export/<name>/) into gl_chromas.duckdb without running CHROMAS.
    names: folder names; None = every folder that has an info.json.  The segmentation method already recorded
    for a dataset is kept unless method is given.  Returns the dataset ids loaded."""
    if names:
        dirs = [EXPORT_DIR / n for n in names]
        missing = [d.name for d in dirs if not (d / 'info.json').exists()]
        if missing:
            raise FileNotFoundError(f'No exported dataset (info.json) in processed/chromas_export/ for: {", ".join(missing)}')
    else:
        dirs = sorted(d for d in EXPORT_DIR.iterdir() if (d / 'info.json').exists()) if EXPORT_DIR.exists() else []
    known = {}
    if CHROMAS_DB_PATH.exists():
        con = connect(read_only=True)
        try:
            known = dict(con.execute('SELECT dataset_id, method FROM chromas_runs').fetchall())
        finally:
            con.close()
    loaded = []
    for d in dirs:
        n = load_into_duckdb(d.name, d, method=method or known.get(d.name) or None)
        log(f'Loaded {n} area values of "{d.name}" into {CHROMAS_DB_PATH.name}')
        loaded.append(d.name)
    if not loaded:
        log('No exported datasets found in processed/chromas_export/.')
    return loaded


# ── Removing datasets ────────────────────────────────────────────────────────────
def protected_names():
    """Datasets named after a folder in examples/ (the example datasets): never removed from the table."""
    d = BASE_DIR / 'examples'
    return {x.name for x in d.iterdir() if x.is_dir()} if d.is_dir() else set()


def _tree_size(path):
    """(files, bytes) under a file or folder; (0, 0) when it is missing."""
    path = Path(path)
    if path.is_file():
        return 1, path.stat().st_size
    n = size = 0
    if path.is_dir():
        for r, _dirs, files in os.walk(path):
            for f in files:
                n += 1
                try:
                    size += os.path.getsize(os.path.join(r, f))
                except OSError:
                    pass
    return n, size


def _human(n):
    for unit in ('bytes', 'KB', 'MB', 'GB'):
        if n < 1024 or unit == 'GB':
            return f'{n:.0f} {unit}' if unit == 'bytes' else f'{n:.1f} {unit}'
        n /= 1024


def removal_plan(dataset_id, also_lookup=False, st=None):
    """What 'remove from dashboard' would delete for one dataset: a list of (what, path or None, files, bytes)."""
    from chromas_activation import OUT_DIR
    items = []
    con_rows = 0
    if CHROMAS_DB_PATH.exists():
        con = connect(read_only=True)
        try:
            con_rows = con.execute('SELECT count(*) FROM chromas_areas WHERE dataset_id = ?', (dataset_id,)).fetchone()[0]
            in_db = con.execute('SELECT count(*) FROM chromas_runs WHERE dataset_id = ?', (dataset_id,)).fetchone()[0]
        finally:
            con.close()
        if in_db or con_rows:
            items.append((f'database rows ({con_rows:,} area values)', None, 0, 0))
    for what, p in (('exported files', EXPORT_DIR / dataset_id), ('Activation results', OUT_DIR / dataset_id)):
        if p.exists():
            n, b = _tree_size(p)
            items.append((what, p, n, b))
    if also_lookup:
        st = st or settings()
        t = st['output_dir'] / f'{dataset_id}.lookup_table.npz'
        if t.is_file():
            items.append(('saved lookup table', t, 1, t.stat().st_size))
    return items


COMPACT_FREE_SHARE = 0.2      # rewrite gl_chromas.duckdb when at least this share of it is free space


def compact_db(min_free=COMPACT_FREE_SHARE, log=print):
    """Give back the space of removed datasets: DuckDB keeps deleted rows' space inside its file (it never shrinks on
    its own), so when at least `min_free` of the file is free, the database is copied table by table into a fresh file
    (COPY FROM DATABASE), the row counts are checked, and the fresh file replaces the old one.  Every connection to
    this database is opened per query and closed at once, so this runs between queries; if the file is in use at that
    moment (Windows will not replace an open file), nothing changes and the next removal tries again.
    Returns (MB before, MB after), or None when nothing was done."""
    if not CHROMAS_DB_PATH.exists():
        return None
    con = connect()
    try:
        con.execute('CHECKPOINT')                     # write everything to the file before measuring it
        total, free = con.execute('SELECT total_blocks, free_blocks FROM pragma_database_size()').fetchone()
    finally:
        con.close()
    if not total or free / total < min_free:
        return None
    before = CHROMAS_DB_PATH.stat().st_size
    tmp = CHROMAS_DB_PATH.with_name(CHROMAS_DB_PATH.stem + '.compact.duckdb')
    for f in (tmp, tmp.with_name(tmp.name + '.wal')):
        if f.exists():
            f.unlink()

    def quoted(path):
        return "'" + str(path).replace("'", "''") + "'"
    con = duckdb.connect()
    try:
        con.execute(f'ATTACH {quoted(CHROMAS_DB_PATH)} AS old (READ_ONLY)')
        con.execute(f'ATTACH {quoted(tmp)} AS new')
        con.execute('COPY FROM DATABASE old TO new')
        for (table,) in con.execute("SELECT table_name FROM duckdb_tables() WHERE database_name = 'old'").fetchall():
            a = con.execute(f'SELECT count(*) FROM old.{table}').fetchone()[0]
            b = con.execute(f'SELECT count(*) FROM new.{table}').fetchone()[0]
            if a != b:
                raise RuntimeError(f'{table}: {b} rows copied of {a}')
        con.execute('DETACH new')
        con.execute('DETACH old')
    except Exception as exc:
        log(f'NOTE: the database was not compacted ({exc}); it works as before.')
        con.close()
        tmp.unlink(missing_ok=True)
        return None
    con.close()
    try:
        os.replace(tmp, CHROMAS_DB_PATH)
    except OSError as exc:
        log(f'NOTE: the database was not compacted now ({exc}); the next removal tries again.')
        tmp.unlink(missing_ok=True)
        return None
    after = CHROMAS_DB_PATH.stat().st_size
    log(f'{CHROMAS_DB_PATH.name} compacted: {before / 1e6:.1f} MB -> {after / 1e6:.1f} MB')
    return before / 1e6, after / 1e6


def pale_table_for_dataset(dataset_id, log=print):
    """Make <CHROMAS output>/<dataset>_pale.lookup_table.npz: the colour table a lookup dataset was made with, plus the
    pale edge colours of yellow and orange chromatophores that it missed (lookup_picker.pale_edge_bins).  The dataset
    itself is not changed; run CHROMAS with the new table under a new name to measure the video again.
    Returns (table path, report, video path)."""
    import lookup_picker as lp                                  # here, not at the top: it imports chromas_bridge
    import numpy as np
    folder = EXPORT_DIR / dataset_id
    src = folder / 'lookup_table.npz'
    if not src.is_file():
        raise FileNotFoundError(f'{dataset_id} has no colour table (processed/chromas_export/{dataset_id}/lookup_table.npz): '
                                'only lookup datasets have one')
    info = json.loads((folder / 'info.json').read_text(encoding='utf-8'))
    name = (info.get('attrs') or {}).get('original_video') or str(info.get('fps_source', '')).replace('video ', '', 1)
    video = find_video(Path(str(name).replace('\\', '/')).name)
    with np.load(src, allow_pickle=False) as d:
        table = d['weights']
    log(f'Looking through {video.name} for pale chromatophore edges that the table of {dataset_id} misses...')
    import yellow_edges as ye
    if ye.table_steps(table) != 16:
        raise RuntimeError(f'{dataset_id} was made with a {ye.table_steps(table)}-step colour table; the pale colour '
                           'search works on 16-step tables only (finer tables and the edge fit already count pale rims)')
    bins, rep = lp.pale_edge_bins(video, table)
    out = settings()['output_dir'] / f'{dataset_id}_pale.lookup_table.npz'
    lp.save_table(out, lp.with_pale_edges(table, bins))
    log(f'{rep["colours_added"]} colours added ({rep["frames"]} frames checked): {rep["edge_px_gained"]:,} pale-edge pixels now '
        f'counted, {rep["background_share_pct"]:g}% of the clear background covered by the added colours. Saved {out}')
    return out, rep, video


def remove_dataset(dataset_id, also_lookup=False, log=print):
    """Remove a dataset from the dashboard: its database rows, processed/chromas_export/<name>/ and
    processed/chromas_activation/<name>/ (and, if asked, its saved lookup table).  The CHROMAS result (.zarr) is
    NOT touched, so Load into dashboard brings the dataset back.  Examples' datasets are refused."""
    if dataset_id in protected_names():
        raise ValueError(f'"{dataset_id}" belongs to examples/ and is not removed here')
    if not dataset_id or '/' in dataset_id or '\\' in dataset_id or dataset_id in ('.', '..'):
        raise ValueError(f'not a dataset name: {dataset_id!r}')
    if CHROMAS_DB_PATH.exists():
        con = connect()
        try:
            con.execute('BEGIN')
            for table in ('chromas_runs', 'chromas_areas', 'chromas_focus'):
                con.execute(f'DELETE FROM {table} WHERE dataset_id = ?', (dataset_id,))
            con.execute('COMMIT')
        except Exception:
            con.execute('ROLLBACK')
            raise
        finally:
            con.close()
        log(f'{dataset_id}: database rows removed')
    problems = []
    for what, p, _n, _b in removal_plan(dataset_id, also_lookup):
        if p is None:
            continue
        try:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
            log(f'{dataset_id}: {what} removed ({p})')
        except OSError as exc:
            problems.append(f'{what}: {exc}')
    if problems:
        raise RuntimeError(f'{dataset_id}: removed what it could, but ' + '; '.join(problems) +
                           ' (a file may be open: close the video or stop the dashboard page using it, then try again)')


# ── Where each CHROMAS result is: on this PC, archived, in the trash ──────────────────────────────────────────────
ARCHIVE_SETTING = PROCESSED_DIR / 'settings' / 'archive.json'   # {"archive_dir": "..."}
TRASH = '_trash'                     # beside the results: <output or archive folder>/_trash/<name>__<date>_<time>.zarr
_OLD_TRASH = '_deleted'              # the older Delete button's folder (<name>_<date>_<time>.zarr): also shown as trash
_STAMPED = re.compile(r'^(?P<name>.+?)_{1,2}(?P<stamp>\d{8}_\d{6})$')
WHERE_LABELS = {'here': 'on this PC', 'archived': 'archived', 'trash': 'in trash', None: 'missing'}


def archive_dir():
    """The saved archive folder for CHROMAS results ('' when none is set)."""
    try:
        return str(json.loads(ARCHIVE_SETTING.read_text(encoding='utf-8')).get('archive_dir') or '')
    except Exception:
        return ''


def set_archive_dir(folder):
    """Remember the archive folder (results there are found, imported and used by the extra steps)."""
    ARCHIVE_SETTING.parent.mkdir(parents=True, exist_ok=True)
    tmp = ARCHIVE_SETTING.with_name(ARCHIVE_SETTING.name + '.tmp')
    tmp.write_text(json.dumps({'archive_dir': str(folder or '').strip().strip('"'),
                               'set_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}, indent=2),
                   encoding='utf-8')
    os.replace(tmp, ARCHIVE_SETTING)


def _archive_path():
    a = archive_dir()
    return Path(a) if a else None


def locate_results():
    """{dataset name: {'where': 'here' | 'archived' | 'trash', 'path': .zarr folder, 'trash': [trashed copies]}} for
    every CHROMAS result in the output folder, the archive folder and their trash folders.  A usable copy (here, then
    archived) wins; trashed copies are listed so they can be restored."""
    out = {}
    try:
        output = settings()['output_dir']
    except Exception:
        output = None
    archive = _archive_path()
    for where, folder in (('here', output), ('archived', archive)):
        if folder is not None and Path(folder).is_dir():
            for z in sorted(Path(folder).glob('*.zarr')):
                out.setdefault(z.stem, {'where': where, 'path': z, 'trash': []})
    for folder in (output, archive):
        for tname in (TRASH, _OLD_TRASH):
            t = Path(folder) / tname if folder is not None else None
            if t is None or not t.is_dir():
                continue
            for z in sorted(t.glob('*.zarr')):
                m = _STAMPED.match(z.stem)
                name = m.group('name') if m else z.stem
                entry = out.setdefault(name, {'where': 'trash', 'path': z, 'trash': []})
                entry['trash'].append(z)
    return out


def _move_folder(src, dest, log=print):
    """Move a .zarr folder to dest (a path that must not exist yet).  On the same drive an instant rename; to another
    drive or a server it is copied, checked (same number of files and bytes) and only then removed, so an
    interrupted copy never loses it.  Stop (request_stop) ends a copy and keeps the original."""
    src, dest = Path(src), Path(dest)
    if dest.exists():
        raise ValueError(f'{dest} already exists: rename or remove it first')
    dest.parent.mkdir(parents=True, exist_ok=True)
    same_drive = os.path.splitdrive(str(src.resolve()))[0].lower() == os.path.splitdrive(str(dest.parent.resolve()))[0].lower()
    if same_drive:
        os.replace(src, dest)
        return dest
    files, size = _tree_size(src)
    log(f'Copying {src.name} ({files:,} files, {_human(size)}) to {dest.parent} ...')
    tmp = dest.with_name(dest.name + '.partial')
    if tmp.exists():
        shutil.rmtree(tmp)
    done = {'n': 0}

    def _copy(a, b):
        if _stop['flag']:
            raise Stopped('stopped by you; the result is still where it was')
        shutil.copy2(a, b)
        done['n'] += 1
        if done['n'] % 500 == 0:
            log(f'  {done["n"]:,} of {files:,} files copied')
    try:
        shutil.copytree(src, tmp, copy_function=_copy)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if _tree_size(tmp) != (files, size):
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError(f'copy check failed for {src.name}; nothing was removed')
    os.replace(tmp, dest)
    shutil.rmtree(src)
    return dest


def archive_result(name, log=print):
    """Move a dataset's CHROMAS result from the output folder to the archive folder.  Returns the new path."""
    archive = _archive_path()
    if archive is None:
        raise ValueError('set the archive folder first (under the Datasets table)')
    r = locate_results().get(name)
    if not r or r['where'] != 'here':
        raise ValueError(f'{name} has no CHROMAS result in the output folder')
    if not archive.is_dir():
        if archive.parent.is_dir():
            archive.mkdir()
        else:
            raise ValueError(f'archive folder not found: {archive} (is the drive connected?)')
    dest = _move_folder(r['path'], archive / r['path'].name, log)
    log(f'{name}: archived to {dest}')
    return dest


def unarchive_result(name, log=print):
    """Move a dataset's CHROMAS result back from the archive folder to the output folder."""
    r = locate_results().get(name)
    if not r or r['where'] != 'archived':
        raise ValueError(f'{name} has no CHROMAS result in the archive folder')
    dest = _move_folder(r['path'], settings()['output_dir'] / r['path'].name, log)
    log(f'{name}: brought back to {dest}')
    return dest


def trash_result(name, log=print):
    """Move a dataset's CHROMAS result (on this PC or archived) into the _trash folder beside it, under a dated name.
    Instant (same folder), and Restore puts it back.  The dashboard copy is not touched."""
    r = locate_results().get(name)
    if not r or r['where'] not in ('here', 'archived'):
        raise ValueError(f'{name} has no CHROMAS result to move to the trash')
    z = r['path']
    dest = z.parent / TRASH / f'{name}__{datetime.now().strftime("%Y%m%d_%H%M%S")}.zarr'
    dest.parent.mkdir(exist_ok=True)
    os.replace(z, dest)
    log(f'{name}: moved to the trash ({dest})')
    return dest


def restore_result(name, path=None, log=print):
    """Put a trashed CHROMAS result back where it was (output or archive folder), under its own name: `path`, or the
    dataset's newest trashed copy.  Refused when a usable result of that name already exists."""
    r = locate_results().get(name)
    if not r or not r['trash']:
        raise ValueError(f'{name} has nothing in the trash')
    if r['where'] in ('here', 'archived'):
        raise ValueError(f'{name} already has a CHROMAS result ({r["path"]}); move that one to the trash first')
    z = Path(path) if path else sorted(r['trash'], key=lambda p: p.stat().st_mtime)[-1]
    dest = z.parent.parent / f'{name}.zarr'
    if dest.exists():
        raise ValueError(f'{dest} already exists')
    os.replace(z, dest)
    log(f'{name}: restored to {dest}')
    return dest


def trash_contents():
    """[(dataset name, trashed .zarr folder)] in every trash folder (output and archive)."""
    return [(n, z) for n, r in sorted(locate_results().items()) for z in r['trash']]


def empty_trash(paths=None, log=print):
    """Delete trashed results for good: `paths`, or everything in the trash.  Returns (folders deleted, bytes freed)."""
    n = freed = 0
    keep = {str(p) for p in paths} if paths is not None else None
    for name, z in trash_contents():
        if keep is not None and str(z) not in keep:
            continue
        size = _tree_size(z)[1]
        shutil.rmtree(z)
        n += 1
        freed += size
        log(f'{name}: deleted for good ({z.name}, {_human(size)})')
    return n, freed


def restore_dataset(name, method=None, log=print):
    """Restore CHROMAS result: bring an archived result back to the output folder, then load the dataset into the
    dashboard if it is not loaded (from its saved files when they exist, else from the result).  Returns a short
    description of what was done."""
    done = []
    r = locate_results().get(name)
    if r and r['where'] == 'archived':
        unarchive_result(name, log=log)
        done.append('brought back from the archive')
    loaded = any(row[0] == name for row in list_datasets()) and (EXPORT_DIR / name / 'info.json').exists()
    if not loaded:
        how = load_dataset(name, method=method, log=log)
        done.append('loaded into the dashboard' + (' from its saved files' if how == 'files' else
                                                    ' from its CHROMAS result'))
    return ', '.join(done) or 'already on this PC and loaded'


def load_dataset(name, method=None, log=print):
    """Load into dashboard: from the dataset's exported files when they exist (seconds), else from its CHROMAS result
    (on this PC or archived: export, then load).  Returns 'files' or 'result'."""
    exp = EXPORT_DIR / name
    r = locate_results().get(name)
    usable = bool(r and r['where'] in ('here', 'archived'))
    files = (exp / 'info.json').exists() and tables.exists(exp / 'areas.csv')
    # an old export without positions is made again from the result when there is one (it adds them)
    if files and (tables.exists(exp / 'centroids.csv') or not usable):
        load_exports([name], method, log=log)
        return 'files'
    if usable:
        import_dataset(r['path'], name, method=method, log=log)
        return 'result'
    if r and r['where'] == 'trash':
        raise ValueError(f'{name}: its CHROMAS result is in the trash: restore it from the Trash list first')
    raise ValueError(f'{name}: no exported files and no CHROMAS result found; run CHROMAS on its video again')


def list_datasets():
    if not CHROMAS_DB_PATH.exists():
        return []
    con = connect(read_only=True)
    try:
        return con.execute('SELECT dataset_id, n_chromatophores, n_frames, fps, method, synthetic, imported_utc '
                           'FROM chromas_runs ORDER BY imported_utc DESC').fetchall()
    finally:
        con.close()


AREA_SUMMARY_SQL = """
WITH pos AS (SELECT dataset_id, chunk, chromatophore, area FROM chromas_areas WHERE area > 0)
SELECT 'all' AS kind, dataset_id, NULL::INTEGER AS chunk, count(DISTINCT chromatophore) AS n, NULL::DOUBLE AS med
  FROM pos GROUP BY dataset_id
UNION ALL
SELECT 'chunk', dataset_id, chunk, count(DISTINCT chromatophore), median(area) FROM pos GROUP BY dataset_id, chunk
UNION ALL
SELECT 'focus', dataset_id, NULL, count(*), NULL FROM chromas_focus GROUP BY dataset_id
"""


def area_summary():
    """{dataset_id: {'measured': n, 'chunks': {chunk: (n measured, median area)}, 'focus_rows': n}} for every dataset in
    the database, from one query.  'Measured' means an area above 0 in at least one frame."""
    if not CHROMAS_DB_PATH.exists():
        return {}
    con = connect(read_only=True)
    try:
        rows = con.execute(AREA_SUMMARY_SQL).fetchall()
    finally:
        con.close()
    out = {}
    for kind, ds, chunk, n, med in rows:
        d = out.setdefault(ds, {'measured': 0, 'chunks': {}, 'focus_rows': None})
        if kind == 'all':
            d['measured'] = int(n)
        elif kind == 'chunk':
            d['chunks'][int(chunk)] = (int(n), float(med))
        else:
            d['focus_rows'] = int(n)
    return out


# ── Command line ─────────────────────────────────────────────────────────────────
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('check', help='check the CHROMAS paths')
    sub.add_parser('list', help='datasets already in the database')
    sub.add_parser('compact', help="give back the space of removed datasets in the database (close the dashboard first)")
    pt = sub.add_parser('pale-table', help="a dataset's colour table plus the pale yellow/orange chromatophore edges it missed")
    pt.add_argument('dataset')
    r = sub.add_parser('run', help='run CHROMAS on a video, then export and load the result')
    r.add_argument('video')
    r.add_argument('--name', help='dataset id (default: video file name)')
    r.add_argument('--method', choices=METHODS, help='segmentation method (default from config)')
    r.add_argument('--focus-threshold', type=float)
    r.add_argument('--min-chunk-frames', type=int, help='shortest in-focus stretch kept as a chunk (default 100)')
    r.add_argument('--weights', help='model file: .pth for neuralnet (default: models/ in this project, else model_weights/ in the CHROMAS folder), saved lookup_table.npz for lookup, rf_segmentation_model_wrapper.pkl for randomforest (required)')
    r.add_argument('--gpu', action='store_true')
    i = sub.add_parser('import', help='export and load an existing CHROMAS dataset (.zarr folder)')
    i.add_argument('zarr')
    i.add_argument('--name')
    ld = sub.add_parser('load', help='(re)load exported folders in processed/chromas_export into the database')
    ld.add_argument('names', nargs='*', help='folder names (default: all)')
    ld.add_argument('--method', choices=METHODS, help='record this segmentation method (default: keep what is recorded)')
    a = ap.parse_args(argv)

    if a.cmd == 'check':
        st = settings()
        for k in ('home', 'chromas_exe', 'python_exe', 'data_dir', 'output_dir'):
            print(f'{k:12} {st[k]}')
        bad = check_install(st)
        print('\n'.join(['Problems:'] + bad) if bad else 'CHROMAS setup looks complete.')
        return 1 if bad else 0
    if a.cmd == 'list':
        for row in list_datasets():
            print(*row, sep='  ')
        return 0
    if a.cmd == 'pale-table':
        import params_store as ps
        try:
            out, rep, video = pale_table_for_dataset(a.dataset)
        except (RuntimeError, FileNotFoundError, ValueError) as exc:
            print(f'ERROR: {exc}', file=sys.stderr)
            return 1
        if not rep['colours_added']:
            print('Nothing was missing: the table already counts the pale edges (or the video has none). No new run needed.')
            return 0
        saved, _ = ps.run_settings(video.name)
        st = settings()
        cmd = (f'python chromas_bridge.py run "{video}" --name {a.dataset}_pale --method lookup --weights "{out}" '
               f'--focus-threshold {saved.get("focus_threshold", st["focus_threshold"])} '
               f'--min-chunk-frames {saved.get("min_chunk_frames", st["min_chunk_frames"])}')
        print('\nTo measure the video again with it (a new dataset; the old one stays):\n    ' + cmd)
        differ = {k: (saved[k], st['area'][k]) for k in ('mask_widening', 'border', 'min_territory_area')
                  if k in saved and saved[k] != st['area'][k]}
        if differ:
            print('NOTE: this command uses the project area settings, not the ones saved for this video '
                  + ', '.join(f'{k} {v[0]} (project {v[1]})' for k, v in differ.items())
                  + '. To use the saved ones, run it from the Run CHROMAS card with this table instead.')
        return 0
    if a.cmd == 'compact':
        done = compact_db(min_free=0.0)
        print(f'{CHROMAS_DB_PATH.name}: ' + (f'{done[0]:.1f} MB -> {done[1]:.1f} MB' if done else 'nothing to compact'))
        return 0
    try:
        if a.cmd == 'load':
            load_exports(a.names or None, a.method)
        elif a.cmd == 'run':
            run_and_import(a.video, a.name, a.method, a.focus_threshold, a.gpu, a.weights, min_chunk_frames=a.min_chunk_frames)
        else:
            import_dataset(a.zarr, a.name)
    except (RuntimeError, FileNotFoundError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
