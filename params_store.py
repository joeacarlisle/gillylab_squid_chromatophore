"""Saved parameters: per recording, per dataset and tab, and a snapshot with every export.

Three kinds of parameters, each stored with what it describes (all JSON, readable and comparable in Git):

1. The recording (processed/recordings/<original video file name>.json)
   Facts about the camera set-up of one original video, shared by every dataset made from it (crops, re-runs):
   pixels per mm.  A crop keeps the pixel size, so a cropped copy uses its original's value; the dashboard finds the
   original through the copy's record in processed/video_prep/.  Changing the value keeps the earlier ones in
   "history", so a past result can still be traced to the scale it used.

2. The current settings of a tab for a dataset (processed/settings/<dataset>/<tab>.json)
   What you last set on that tab (thresholds, method, units...), saved as you change them, so the tab opens as you
   left it.  Keys missing from an old file get the tab's defaults; keys the tab no longer has are ignored.

3. Snapshots (processed/exports/<dataset>/<date-time>_<tab>/)
   Written whenever results leave the dashboard (a download) or an analysis is run: settings.json with the exact
   values, the definitions in force (e.g. how duration is measured), pixels per mm and where it came from, and the
   code version, next to a copy of the files.  Never changed afterwards.

Every file has "version" (the layout of the file, SCHEMA_VERSION) so later dashboards can read older ones.
"""
import json
import os
import re
import threading
import weakref
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROCESSED = BASE_DIR / 'processed'
RECORDINGS_DIR = PROCESSED / 'recordings'
SETTINGS_DIR = PROCESSED / 'settings'
EXPORTS_DIR = PROCESSED / 'exports'
EXPORT_DIR = PROCESSED / 'chromas_export'          # CHROMAS results as the dashboard exports them (chromas_export.py)
VIDEO_PREP_DIR = PROCESSED / 'video_prep'           # records of the copies made in the Video tab (video_prep.py)
SCHEMA_VERSION = 1


# ── small helpers ───────────────────────────────────────────────────────────────
def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _read(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except Exception:
        return None


def _write(path, data):
    """Write JSON through a temporary file, so a crash never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding='utf-8')
    os.replace(tmp, path)


def _safe(name):
    """A file or folder name made from a dataset or video name (Windows forbids <>:"/\\|?*)."""
    return re.sub(r'[<>:"/\\|?*]+', '_', str(name)).strip() or 'unnamed'


def code_version():
    """The Git commit of this project, with '+changes' when files differ from it, or '' when unknown."""
    try:
        head = (BASE_DIR / '.git' / 'HEAD').read_text().strip()
        if head.startswith('ref:'):
            ref = BASE_DIR / '.git' / head.split(' ', 1)[1]
            sha = ref.read_text().strip() if ref.exists() else ''
            if not sha:                                          # packed refs
                packed = (BASE_DIR / '.git' / 'packed-refs')
                for line in packed.read_text().splitlines() if packed.exists() else []:
                    if line.endswith(head.split(' ', 1)[1]):
                        sha = line.split()[0]
        else:
            sha = head
        return sha[:7]
    except Exception:
        return ''


# ── 1. the recording ────────────────────────────────────────────────────────────
def _video_of_dataset(dataset):
    """File name of the video CHROMAS analysed for a dataset (from its export's info.json), or None."""
    info = _read(EXPORT_DIR / str(dataset) / 'info.json') or {}
    path = (info.get('attrs') or {}).get('original_video')
    if not path:
        m = re.match(r'video (.+)$', str(info.get('fps_source', '')))
        path = m.group(1) if m else None
    return Path(str(path).replace('\\', '/')).name if path else None


_VIDEO_TEXT = re.compile(r'(?P<codec>[^,]+), (?P<width>\d+) x (?P<height>\d+), (?P<rate>[\d./]+) frames/s \((?P<fps>[\d.]+)\), '
                         r'(?P<frames>\d+) frames, (?P<seconds>[\d.]+) s, (?P<mb>[\d.]+) MB')


def _video_fields(text):
    """video_prep.describe() text back to its fields ({} when it does not match)."""
    m = _VIDEO_TEXT.match(text.strip())
    if not m:
        return {}
    d = m.groupdict()
    return {'codec': d['codec'].strip(), 'width': int(d['width']), 'height': int(d['height']), 'rate': d['rate'],
            'fps': float(d['fps']), 'frames': int(d['frames']), 'seconds': float(d['seconds']), 'mb': float(d['mb'])}


def parse_text_record(text):
    """An older video preparation record (the .txt written before the records became JSON) as the JSON record's
    fields, so old records and records in packages from another computer still link a copy to its original."""
    rec = {'version': SCHEMA_VERSION, 'made': None, 'original': {}, 'copy': {}, 'crop': None, 'trim': None,
           'crf': None, 'reversed': False, 'command': None, 'checks': [], 'checks_passed': None, 'notes': []}
    checks = False
    for line in text.splitlines():
        key, _, val = line.partition(':')
        val = val.strip()
        if checks and line.startswith('  '):
            m = re.match(r'\s*(pass|fail|info): (.*?) - (.*)$', line)
            if m:
                rec['checks'].append({'name': m.group(2), 'result': m.group(1), 'text': m.group(3)})
            continue
        checks = False
        if line.startswith('Video preparation record'):
            rec['made'] = line.split(' - ', 1)[-1].strip()
        elif key in ('Original', 'Copy'):
            part = rec['original' if key == 'Original' else 'copy']
            if re.search(r'\.(avi|mp4|mov|mkv|m4v)$', val, re.I) and 'path' not in part:
                part['path'] = val
            else:
                part['video'] = _video_fields(val)
        elif key.startswith('SHA-256'):
            rec['original']['sha256'] = val
        elif key.startswith('Crop'):
            nums = [int(v) for v in val.split()] if val != 'none' else []
            rec['crop'] = nums if len(nums) == 4 else None
        elif key == 'Trim':
            m = re.match(r'start ([\d.]+) s, length ([\d.]+) s', val)
            rec['trim'] = {'start_s': float(m.group(1)), 'length_s': float(m.group(2))} if m else None
        elif key == 'CRF':
            rec['crf'] = int(val) if val.isdigit() else val
        elif key == 'Reversed':
            rec['reversed'] = val.startswith('yes')
        elif key == 'Command':
            rec['command'] = val
        elif key == 'Checks':
            rec['checks_passed'], checks = val == 'all passed', True
        elif line.strip():
            rec['notes'].append(line.strip())
    return rec


def prep_record(video_name):
    """The Video-tab record of a copy (processed/video_prep/<copy>.json; an older <copy>.txt is read too), or None."""
    if not video_name:
        return None
    stem = Path(str(video_name).replace('\\', '/')).stem
    js, txt = VIDEO_PREP_DIR / (stem + '.json'), VIDEO_PREP_DIR / (stem + '.txt')
    if js.exists():
        return _read(js)
    if txt.exists():
        return parse_text_record(txt.read_text(encoding='utf-8', errors='replace'))
    return None


def _original_of_copy(video_name):
    """(original file name, crop text) for a copy made in the Video tab, from its record; (None, None) if none."""
    rec = prep_record(video_name)
    path = ((rec or {}).get('original') or {}).get('path')
    if not path:
        return None, None
    crop = rec.get('crop')
    return Path(str(path).replace('\\', '/')).name, ' '.join(map(str, crop)) if crop else 'none'


def recording_of(dataset):
    """{'recording': original video file name, 'analysed': the file CHROMAS ran on, 'copy_crop': the crop of the
    copy or None} for a dataset, or None when its video is unknown."""
    video = _video_of_dataset(dataset)
    if not video:
        return None
    original, crop = _original_of_copy(video)
    return {'recording': original or video, 'analysed': video, 'copy_crop': crop if original else None}


def datasets_of_recording(recording):
    """The exported datasets whose original video is `recording` (they share its pixels per mm)."""
    out = []
    if EXPORT_DIR.is_dir():
        for d in sorted(p.name for p in EXPORT_DIR.iterdir() if p.is_dir()):
            rec = recording_of(d)
            if rec and rec['recording'] == recording:
                out.append(d)
    return out


# Everything showing pixels per mm subscribes here, so a change made anywhere (any tab, any browser window of this
# dashboard) reaches every view at once.  Listeners are held weakly: a closed browser session drops out by itself.
_listeners = []
_listeners_lock = threading.Lock()


def subscribe(method):
    """Call `method(dataset, recording, value)` after every change of pixels per mm.  `method` must be a bound
    method (it is held through a weak reference)."""
    with _listeners_lock:
        _listeners.append(weakref.WeakMethod(method))


def _notify(dataset, recording, value):
    with _listeners_lock:
        alive = [r for r in _listeners if r() is not None]
        _listeners[:] = alive
        calls = [r() for r in alive]
    for fn in calls:
        try:
            fn(dataset, recording, value)
        except Exception:
            pass                                       # one broken view must not stop the others


def _recording_file(recording):
    return RECORDINGS_DIR / (_safe(recording) + '.json')


def px_per_mm(dataset):
    """(pixels per mm, where it came from) for a dataset; (0.0, '') when unknown.

    The ONLY place it is kept is the original recording's file, processed/recordings/<video>.json (one value per video,
    shared by every dataset made from it).  Older places - a dataset's calibration.json and the value inside an
    Activation summary - are no longer read: their values were checked and are already in the recording files (the
    summary still records the value its analysis used, which the Activation tab compares with this one)."""
    if not dataset:
        return 0.0, ''
    rec = recording_of(dataset)
    if rec:
        d = _read(_recording_file(rec['recording'])) or {}
        if d.get('px_per_mm'):
            return float(d['px_per_mm']), f"recording {rec['recording']}"
    return 0.0, ''


def px_per_mm_of_recording(recording):
    """(pixels per mm, where it came from) saved for an original video; (0.0, '') when unknown."""
    if not recording:
        return 0.0, ''
    d = _read(_recording_file(recording)) or {}
    return (float(d['px_per_mm']), f'recording {recording}') if d.get('px_per_mm') else (0.0, '')


def set_px_per_mm_recording(recording, value, by='dashboard', dataset=None):
    """Store pixels per mm for an original video (every dataset from it uses it, existing and future ones).  The
    earlier value stays in the file's history."""
    value = float(value or 0)
    if not recording:
        return False
    path = _recording_file(recording)
    old = _read(path) or {}
    if old.get('px_per_mm') is not None and float(old['px_per_mm']) == value:
        return True
    history = list(old.get('history', []))
    if old.get('px_per_mm') is not None:
        history.append({'px_per_mm': old['px_per_mm'], 'set_utc': old.get('set_utc'), 'set_from': old.get('set_from')})
    _write(path, {**old, 'version': SCHEMA_VERSION, 'recording': recording, 'px_per_mm': value, 'set_utc': now_utc(),
                  'set_from': f'{by}' + (f', dataset {dataset}' if dataset else ''),
                  'note': 'Pixels per mm of the original video. Crops keep the pixel size, so every cropped copy and '
                          'every CHROMAS dataset made from this video uses this value.',
                  'history': history})
    _notify(dataset, recording, value)
    return True


def set_px_per_mm(dataset, value, by='dashboard'):
    """Store pixels per mm for the dataset's recording (every dataset from that video then uses it).  Returns False
    (and stores nothing) when the dataset's video is unknown."""
    rec = recording_of(dataset)
    if not rec:
        return False
    return set_px_per_mm_recording(rec['recording'], value, by, dataset)


def known_recordings(video_names=()):
    """Original videos, for choosing one to set pixels per mm: the originals of `video_names` (e.g. the videos in the
    CHROMAS data folder), every video with a recording file, and every dataset's original.  Sorted by name."""
    names = {recording_of_video(v) for v in video_names if v}
    if RECORDINGS_DIR.is_dir():
        for f in RECORDINGS_DIR.glob('*.json'):
            d = _read(f) or {}
            if d.get('recording'):
                names.add(d['recording'])
    if EXPORT_DIR.is_dir():
        for p in EXPORT_DIR.iterdir():
            if p.is_dir():
                r = recording_of(p.name)
                if r:
                    names.add(r['recording'])
    return sorted(n for n in names if n)


# ── 2. current settings of a tab ────────────────────────────────────────────────
def load_settings(dataset, tab, defaults):
    """The tab's saved settings for the dataset, on top of `defaults` (missing keys get the default; unknown keys are
    dropped).  Returns (values, saved_utc or None)."""
    d = _read(SETTINGS_DIR / _safe(dataset) / f'{tab}.json') if dataset else None
    values = dict(defaults)
    if d and isinstance(d.get('values'), dict):
        values.update({k: v for k, v in d['values'].items() if k in defaults})
    return values, (d or {}).get('saved_utc')


def save_settings(dataset, tab, values):
    if not dataset:
        return
    _write(SETTINGS_DIR / _safe(dataset) / f'{tab}.json',
           {'version': SCHEMA_VERSION, 'tab': tab, 'dataset': dataset, 'saved_utc': now_utc(), 'values': values})


# ── 3. snapshots ────────────────────────────────────────────────────────────────
def snapshot_record(dataset, tab, values, definitions=None, extra=None):
    """The settings.json content of a snapshot (also offered for download)."""
    ppm, source = px_per_mm(dataset)
    return {'version': SCHEMA_VERSION, 'created_utc': now_utc(), 'dataset': dataset, 'tab': tab,
            'recording': recording_of(dataset), 'px_per_mm': ppm or None, 'px_per_mm_from': source or None,
            'code_version': code_version(), 'values': values, 'definitions': definitions or {}, **(extra or {})}


def snapshot(dataset, tab, values, files=None, definitions=None, extra=None):
    """Write processed/exports/<dataset>/<date-time>_<tab>/ with settings.json and `files` ({name: text}); returns
    the folder.  Never overwrites: a second snapshot in the same second gets a suffix."""
    stamp = datetime.now().strftime('%Y-%m-%d_%H%M%S')
    base = EXPORTS_DIR / _safe(dataset)
    folder = base / f'{stamp}_{tab}'
    n = 2
    while folder.exists():
        folder = base / f'{stamp}_{tab}_{n}'
        n += 1
    folder.mkdir(parents=True)
    record = snapshot_record(dataset, tab, values, definitions, extra)
    record['files'] = sorted((files or {}).keys())
    _write(folder / 'settings.json', record)
    for name, text in (files or {}).items():
        (folder / _safe(name)).write_text(text, encoding='utf-8')
    return folder


# ── CHROMAS run settings per original video ─────────────────────────────────────
# The focus threshold, minimum chunk and area-step settings that work for a video (a short clip needs a smaller
# minimum chunk; sparse skin needs more mask widening), kept in
# the original recording's file with pixels per mm, so its cropped copies get them too.  The Run CHROMAS form fills
# them in when the video is chosen and saves them when a run starts.
RUN_KEYS = ('focus_threshold', 'min_chunk_frames',
            # CHROMAS's area step (territories): mask widening = dilation passes (-cqd; 1 pass ~ 4.5 px), border (-rb, px),
            # minimum territory area (-cma, px)
            'mask_widening', 'border', 'min_territory_area')


def recording_of_video(video):
    """Original recording's file name for a video file name or path (a Video-tab copy maps to its original)."""
    if not video:
        return None
    name = Path(str(video).replace('\\', '/')).name
    original, _ = _original_of_copy(name)
    return original or name


def run_settings(video):
    """({focus_threshold, min_chunk_frames} saved for the video's recording, or {}, the recording name)."""
    rec = recording_of_video(video)
    if not rec:
        return {}, None
    d = (_read(_recording_file(rec)) or {}).get('chromas_run') or {}
    return {k: d[k] for k in RUN_KEYS if d.get(k) is not None}, rec


def save_run_settings(video, values, by='Run CHROMAS form'):
    rec = recording_of_video(video)
    if not rec:
        return
    path = _recording_file(rec)
    old = _read(path) or {}
    prev = old.get('chromas_run') or {}
    run = {**{k: prev[k] for k in RUN_KEYS if prev.get(k) is not None},
           **{k: values[k] for k in RUN_KEYS if values.get(k) is not None}}
    if {k: prev.get(k) for k in RUN_KEYS if k in run} == run:
        return
    _write(path, {**old, 'version': SCHEMA_VERSION, 'recording': rec,
                  'chromas_run': {**run, 'set_utc': now_utc(), 'set_from': by}})
