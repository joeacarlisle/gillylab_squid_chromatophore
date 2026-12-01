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
ACTIVATION_DIR = PROCESSED / 'chromas_activation'   # Activation tab results (chromas_activation.py)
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


def _original_of_copy(video_name):
    """(original file name, crop text) for a copy made in the Video tab, from its record; (None, None) if none."""
    if not video_name:
        return None, None
    rec = VIDEO_PREP_DIR / (Path(video_name).stem + '.txt')
    if not rec.exists():
        return None, None
    original = crop = None
    for line in rec.read_text(encoding='utf-8', errors='replace').splitlines():
        if line.startswith('Original:') and original is None:
            text = line.split(':', 1)[1].strip()
            if re.search(r'\.(avi|mp4|mov|mkv|m4v)$', text, re.I):     # the path line, not the description line
                original = Path(text.replace('\\', '/')).name
        elif line.startswith('Crop'):
            crop = line.split(':', 1)[1].strip()
    return original, crop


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
    """(pixels per mm, where it came from) for a dataset; (0.0, '') when unknown.  Looks in the recording's file,
    then in the dataset's own calibration.json (written by the dashboard before recordings were shared), then in its
    Activation analysis settings."""
    if not dataset:
        return 0.0, ''
    rec = recording_of(dataset)
    if rec:
        d = _read(_recording_file(rec['recording'])) or {}
        if d.get('px_per_mm'):
            return float(d['px_per_mm']), f"recording {rec['recording']}"
    d = _read(EXPORT_DIR / str(dataset) / 'calibration.json') or {}
    if d.get('px_per_mm'):
        return float(d['px_per_mm']), f'dataset {dataset} (calibration.json)'
    s = _read(ACTIVATION_DIR / str(dataset) / 'summary.json') or {}
    v = s.get('px_per_mm') or (s.get('settings') or {}).get('px_per_mm')
    if v:
        return float(v), f'Activation analysis of {dataset}'
    return 0.0, ''


def set_px_per_mm(dataset, value, by='dashboard'):
    """Store pixels per mm for the dataset's recording (every dataset from that video then uses it).  The earlier
    value stays in the file's history.  Falls back to the dataset's calibration.json when its video is unknown."""
    value = float(value or 0)
    rec = recording_of(dataset)
    if not rec:
        if dataset and (EXPORT_DIR / str(dataset)).is_dir():
            _write(EXPORT_DIR / str(dataset) / 'calibration.json',
                   {'version': SCHEMA_VERSION, 'px_per_mm': value, 'set_utc': now_utc()})
            _notify(dataset, None, value)
        return
    path = _recording_file(rec['recording'])
    old = _read(path) or {}
    if old.get('px_per_mm') is not None and float(old['px_per_mm']) == value:
        return
    history = list(old.get('history', []))
    if old.get('px_per_mm') is not None:
        history.append({'px_per_mm': old['px_per_mm'], 'set_utc': old.get('set_utc'), 'set_from': old.get('set_from')})
    _write(path, {'version': SCHEMA_VERSION, 'recording': rec['recording'], 'px_per_mm': value, 'set_utc': now_utc(),
                  'set_from': f'{by}, dataset {dataset}',
                  'note': 'Pixels per mm of the original video. Crops keep the pixel size, so every cropped copy and '
                          'every CHROMAS dataset made from this video uses this value.',
                  'history': history})
    _notify(dataset, rec['recording'], value)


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
