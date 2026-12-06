"""Share datasets as CSV packages: one zip per dataset, or one zip for several, that a student can open in any tool
(Excel, R, Python, MATLAB ...) without CHROMAS or this dashboard.

Each dataset in a package holds:
    export/        the CSV files of processed/chromas_export/<dataset>/ (areas, centroids, focus, and extras/*.csv)
    activation/    the CSV files of processed/chromas_activation/<dataset>/, when the dataset was analysed
    pictures/      overlay.png and the activation pathways map with every chromatophore's number on them (the
                   files on disk are not changed), territories_coloured.png (territories in colour, numbered, for viewing) and
                   territories.png (the same map as data: pixel value = chromatophore number)
    dataset_info.csv  how the dataset was made (video, frame rate, method, focus threshold, ...), as setting,value rows
    settings.csv   the dashboard settings saved for the dataset (pixels per mm of its video and every tab's settings), as
                   tab,setting,value,meaning,saved_utc rows
    README.md      what every file and column means, units and the traps (area 0 = not found, pixels not mm²)
A package of several datasets has a folder per dataset, plus datasets.csv (one row per dataset) and one README.md.
Only CSV, PNG and README files go in: no .zarr, lookup tables, videos or database.
"""
import csv
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import table_files as tables   # Parquet tables (table_files.py; not PyTables)

import chromas_activation as ca
import chromas_bridge as cb
import params_store as ps

SHARE_DIR = cb.PROCESSED_DIR / 'shared'
PICTURES = ('overlay.png', 'territories.png')
ACTIVATION_PICTURES = ('pathways.png',)

# What each CSV holds.  Files not listed here are still shared; the README then just names them.
FILES = {
    'export/areas.csv': ('Area of every chromatophore in every frame (one row per chromatophore per frame).', {
        'chunk': 'in-focus stretch of the video the frame belongs to (0, 1, ...)',
        'frame': 'frame number within the chunk, from 0',
        'orig_frame': 'frame number in the original video',
        't_s': 'time in the original video (seconds)',
        'chromatophore': 'chromatophore number (from this CHROMAS run only)',
        'area': 'pigmented area in pixels; 0 = not found in this frame (not "fully contracted")'}),
    'export/centroids.csv': ('Position and territory of every chromatophore.', {
        'chunk': 'chunk', 'chromatophore': 'chromatophore number',
        'x_px': 'centre, pixels from the left of the frame', 'y_px': 'centre, pixels from the top of the frame',
        'territory_px': 'size of the territory it can expand into (pixels)'}),
    'export/focus.csv': ('Focus score of every frame of the video; CHROMAS keeps the frames above its threshold.', {
        'frame': 'frame number in the video', 't_s': 'time (seconds)',
        'in_focus': 'True if CHROMAS counted the frame as in focus', 'statistic': 'focus score (higher = sharper)'}),
    'export/extras/coverage_by_frame.csv': ('Share of each frame CHROMAS marked as pigment (segmentation check).', {
        'chunk': 'chunk', 'frame': 'frame in the chunk',
        'coverage_pct': '% of the frame marked as pigment (above 75 % or below 5 % suggests segmentation problems)'}),
    'export/extras/tracking_points.csv': ('How well CHROMAS followed the skin within each chunk (registration).', {
        'n_points': 'tracking points kept', 'n_frames': 'frames', 'step_median_px': 'typical frame-to-frame step',
        'step_p99_px': '99th percentile step', 'step_max_px': 'largest step', 'drift_max_px': 'largest drift',
        'share_steps_over_5px': 'share of steps over 5 px'}),
    'export/extras/registration_error.csv': ('How well chunks were aligned to each other.', {
        'src_chunk': 'chunk aligned', 'trg_chunk': 'chunk it was aligned to', 'value': 'alignment error'}),
    'export/extras/motion_markers.csv': ('Chromatophores CHROMAS used to follow movement.', {
        'chromatophore': 'chromatophore number', 'source': 'how it was chosen'}),
    'export/extras/colour_classes.csv': ('Segmentation class that covers most of each chromatophore.', {
        'colour_class': 'class number of the segmentation (one per clicked colour)',
        'share': 'share of its pixels in that class', 'n_px': 'pixels counted'}),
    'export/extras/slices_summary.csv': ('Each chromatophore cut into wedges ("slices"): how much each wedge expands.', {
        'slice': 'wedge number (0 points right in the image)', 'rest_px': 'resting area of the wedge',
        'peak_px': 'peak area of the wedge', 'expansion': 'peak / rest'}),
    'export/extras/clusters_chromas.csv': ('Groups of chromatophores that move together (CHROMAS grouping).', {
        'cluster': 'group number'}),
    'export/extras/motor_unit_cells.csv': ('Motor-unit analysis: components per chromatophore.', {
        'n_components': 'independent components found'}),
    'export/extras/motor_unit_components.csv': ('Motor-unit analysis: the unit of each component.', {
        'component': 'component number', 'unit': 'motor unit'}),
    'export/extras/motor_unit_slices.csv': ('Motor-unit analysis: the unit driving each wedge.', {
        'slice': 'wedge', 'unit': 'motor unit'}),
    'activation/events.csv': ('Activation events: each time a chromatophore started to expand.', {
        'onset_s': 'start of the expansion (seconds)', 'peak_s': 'time of the peak', 'half_relax_s':
        'time it relaxed halfway back', 'rise_s': 'onset to peak (seconds)',
        'amplitude': 'growth, in multiples of its resting size', 'max_rate_per_s': 'fastest expansion rate',
        'noise_sigma_per_s': 'its noise level, which the onset threshold is a multiple of',
        'x_px': 'position', 'y_px': 'position', 'wave': 'wave number, -1 = not part of a wave'}),
    'activation/events_prominence.csv': ('Events found by a second, independent detector (peak prominence).', {
        'amplitude': 'growth, in multiples of its resting size'}),
    'activation/detector_agreement.csv': ('How far the two event detectors agree.', {
        'found_by_both': 'events found by both detectors'}),
    'activation/chromatophores.csv': ('One row per chromatophore of the activation analysis.', {
        'resting_px': 'resting size (pixels)', 'missing_frac': 'share of frames where it was not found',
        'used': 'True if analysed', 'left_out': 'why it was left out', 'n_events': 'activation events',
        'events_per_min': 'events per minute', 'n_neighbours': 'neighbours',
        'sync_with_patch': 'how closely it follows the patch average (correlation)',
        'phase_deg': 'phase relative to the patch rhythm (degrees)', 'colour_class': 'segmentation class'}),
    'activation/neighbour_pairs.csv': ('Every pair of neighbouring chromatophores.', {
        'a': 'first chromatophore', 'b': 'second chromatophore', 'distance_px': 'distance (pixels)',
        'distance_mm': 'distance (mm; empty without a scale)',
        'rate_correlation': 'correlation of their expansion rates (1 = move identically)',
        'event_coincidence': 'share of events that happen together'}),
    'activation/distance_profile.csv': ('Coupling against distance, in bands of typical spacings.', {
        'mean_rate_correlation': 'mean correlation in the band', 'mean_coincidence': 'mean coincidence in the band'}),
    'activation/coupling_tests.csv': ('Are neighbours more alike than chance? Test results.', {
        'neighbour_mean': 'mean for neighbours', 'other_mean': 'mean for other pairs', 'null_mean': 'chance level',
        'z': 'distance from chance in standard deviations', 'p_value': 'probability under chance'}),
    'activation/synchrony.csv': ('Does the whole patch move together, and with a rhythm?', {
        'mean_pair_correlation': 'mean correlation of all pairs', 'p_value': 'against chance',
        'rhythm_hz': 'dominant rhythm (Hz)', 'rhythm_clear': 'True if the rhythm is clear'}),
    'activation/waves.csv': ('Waves: groups of linked activations larger than chance (empty if none).', {
        'start_s': 'start', 'spread_s': 'duration of the spread', 'n_chromatophores': 'chromatophores in it',
        'speed_px_per_s': 'speed', 'direction_deg': 'direction (0 = right)'}),
    'activation/wave_links.csv': ('How each wave spread, link by link (empty if no waves).', {
        'from': 'chromatophore', 'to': 'next chromatophore', 'lag_s': 'delay (seconds)'}),
    'activation/areas_wide.csv': ('The areas of the analysed chromatophores, one column per chromatophore (C<number>).', {
        't_s': 'time (seconds)'}),
    'activation/centroids_wide.csv': ('Positions of the analysed chromatophores, one column per chromatophore.', {}),
}

TRAPS = """## Before you start

- **Areas are in pixels**, not mm²: CHROMAS does not know the scale. `pixels_per_mm` in `dataset_info.csv` (and in
  `settings.csv`) is the scale of the original video, the value the dashboard used on every tab; empty = unknown, and
  `pixels_per_mm_source` says where it came from. Area in mm² = pixels / (pixels per mm)².
- **An area of 0 means the chromatophore was not found in that frame**, not that it was fully contracted. Leave those
  out of averages (treat them as missing).
- **Chromatophore numbers belong to this dataset only.** Another CHROMAS run of the same video numbers them afresh.
- **Time:** `t_s` is seconds in the original video. Only in-focus stretches ("chunks") were measured, so time can
  jump between chunks.
- **Which chromatophore is which:** `pictures/overlay.png` shows the first frame with the territories outlined and each
  chromatophore's number at its centre (positions from `export/centroids.csv`, first chunk).
  `pictures/activation_pathways.png` (if the dataset was analysed) shows the neighbour links and activation pathways,
  numbered at the chromatophores the analysis used. `pictures/territories_coloured.png` shows each chromatophore's
  territory (the skin it can expand into) in its own colour, numbered. `pictures/territories.png` is the same map as
  data for code, not for viewing: each pixel's value is the chromatophore number (0 = none), so it looks black in a
  picture viewer. Read it keeping 16 bits, e.g. Python `cv2.imread(path, cv2.IMREAD_UNCHANGED)`.
"""


def _read_json(p):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def _db_rows(names):
    """method and import time of the datasets, from the database ({} when it cannot be read just now)."""
    try:
        con = cb.connect(read_only=True)
    except Exception:
        return {}
    try:
        q = f"SELECT dataset_id, method, imported_utc FROM chromas_runs WHERE dataset_id IN ({','.join('?' * len(names))})"
        return {r[0]: {'method': r[1], 'imported_utc': r[2]} for r in con.execute(q, list(names)).fetchall()}
    except Exception:
        return {}
    finally:
        con.close()


def dataset_info(name, db=None):
    """(setting, value) rows describing how a dataset was made, and a few counts."""
    exp, act = cb.EXPORT_DIR / name, ca.OUT_DIR / name
    info, run = _read_json(exp / 'info.json'), _read_json(exp / 'run_info.json')
    summ = _read_json(act / 'summary.json')
    attrs = info.get('attrs', {})
    db = (db or {}).get(name, {})
    measured = ''
    if tables.exists(exp / 'areas.csv'):
        a = tables.read(exp / 'areas.csv', columns=['chromatophore', 'area'])
        measured = int((a.groupby('chromatophore')['area'].max() > 0).sum())
    s = summ.get('settings', {})
    ppm, ppm_src = ps.px_per_mm(name)        # the original video's value (the one every tab uses)
    rows = [('dataset', name), ('original_video', attrs.get('original_video', '')),
            ('chromas_result', info.get('dataset', '')), ('segmentation_method', db.get('method') or 'unknown'),
            ('segmentation_postprocess', run.get('segmentation_postprocess', '') or 'as in CHROMAS (unmodified)'),
            ('fps', info.get('fps', '')), ('frames_measured', info.get('n_frames', '')),
            ('chunks', info.get('n_chunks', '')), ('chromatophores_numbered', info.get('n_chromatophores', '')),
            ('chromatophores_measured', measured), ('focus_threshold', attrs.get('focus_threshold', '')),
            ('min_chunk_frames', attrs.get('min_chunk_duration', '')),
            ('imported_utc', db.get('imported_utc') or ''), ('areas_measured_utc', run.get('areas_utc', '')),
            ('pixels_per_mm', ppm or ''), ('pixels_per_mm_source', ppm_src if ppm else 'unknown'),
            ('analysed', 'yes' if summ else 'no')]
    if summ:
        rows += [('activation_events', summ.get('events', '')),
                 ('chromatophores_with_events', summ.get('chromatophores_with_events', '')),
                 ('waves', summ.get('waves', '')),
                 ('activation_noise_from', s.get('noise_from', '')), ('activation_onset_sigmas', s.get('onset_z', '')),
                 ('activation_min_growth', s.get('min_amplitude', ''))]
    rows.append(('shared_utc', datetime.now(timezone.utc).replace(microsecond=0).isoformat()))
    return rows


# settings.csv: what each saved setting means (tab -> setting -> meaning)
SETTING_MEANINGS = {
    'video': {
        'pixels_per_mm': 'pixels per mm of the original video; every dataset made from that video uses it (a crop keeps '
                         'the pixel size). Area in mm2 = pixels / (pixels per mm)^2',
        'pixels_per_mm_source': 'where the value comes from (the recording file, or an older per-dataset value)',
        'recording': 'the original video', 'analysed_video': 'the file CHROMAS ran on (a cropped copy or the original)',
        'copy_crop': 'crop of the copy in the original video: x y width height (pixels)'},
    'chromatophores': {
        'relative': 'areas shown as relative change from rest (True) or as areas (False)',
        'area_unit': 'unit of the area plot', 'time_unit': 'x axis of the area plot (seconds or frames)'},
    'activation': {
        'config': 'settings file the values started from', 'roi': 'region analysed: x y width height in master-frame '
        'pixels (empty = whole frame)',
        'onset_z': 'an event starts when a chromatophore expands faster than this many times its own noise',
        'min_amplitude': 'an event counts only if it grows by at least this share of its resting size',
        'max_lag_s': 'longest delay (s) between neighbouring onsets for them to be linked into a wave',
        'coincidence_s': 'two onsets this close (s) count as happening together',
        'neighbour_factor': 'neighbour links longer than this many times the median link are dropped',
        'noise_from': 'where the noise for onset_z is measured: rest (quietest frames) or all frames',
        'px_per_mm': 'pixels per mm used by this analysis'},
    'customized': {
        'cells': 'chromatophores shown in the derivative report',
        'rate_unit': 'unit of the rate of area change', 'x_unit': 'x axis (frames or seconds)',
        'method': 'rate = central difference (A[f+1] - A[f-1]) / 2 (Igor Pro Differentiate), or forward difference '
                  'A[f+1] - A[f]',
        'smooth': 'areas averaged over this many frames before the rate (1 = none)',
        'markers': 'activation and end frames marked on the plot',
        'activation_threshold': 'Activation Threshold: the activation frame is the first frame whose rate is greater '
                                'than this',
        'retraction_threshold': 'Retraction Threshold (used as negative): the end frame is the frame after the last '
                                'frame whose rate is below minus this; duration = end frame - activation frame'},
    'slice': {k: f'motion-marker limit for the slice step ({flag}): {text}'
              for k, (flag, _d, text) in cb.SLICE_OPTIONS.items()},
}
SETTING_TABS = ('chromatophores', 'activation', 'customized', 'slice')
# the tab names people see in the dashboard (the saved files keep the internal names: customized.json, slice.json)
TAB_LABELS = {'video': 'Pixels per mm (Datasets tab)', 'chromatophores': 'Chromatophores',
              'activation': 'Activation', 'customized': 'Advanced Analytics',
              'slice': 'Datasets (motion-marker limits)'}


def _setting_text(v):
    if v is None:
        return ''
    if isinstance(v, (list, tuple)):
        return ' '.join(str(x) for x in v)
    return str(v)


def settings_rows(name):
    """(tab, setting, value, meaning, saved_utc) rows: pixels per mm of the dataset's video and the settings saved for
    the dataset on each tab (processed/settings/<dataset>/<tab>.json).  A tab with nothing saved has no rows; the
    Activation settings fall back to those of its last analysis."""
    rows = []
    mean = SETTING_MEANINGS
    ppm, src = ps.px_per_mm(name)
    rec = ps.recording_of(name) or {}
    rec_file = ps._read(ps._recording_file(rec['recording'])) if rec.get('recording') else None
    set_utc = (rec_file or {}).get('set_utc', '')
    rows.append((TAB_LABELS['video'], 'pixels_per_mm', ppm or '', mean['video']['pixels_per_mm'], set_utc))
    rows.append((TAB_LABELS['video'], 'pixels_per_mm_source', src or 'unknown', mean['video']['pixels_per_mm_source'], set_utc))
    for k, key in (('recording', 'recording'), ('analysed_video', 'analysed'), ('copy_crop', 'copy_crop')):
        if rec.get(key):
            rows.append((TAB_LABELS['video'], k, rec[key], mean['video'][k], ''))
    for tab in SETTING_TABS:
        d = ps._read(ps.SETTINGS_DIR / ps._safe(name) / f'{tab}.json') or {}
        values, saved = d.get('values') or {}, d.get('saved_utc', '')
        if not values and tab == 'activation':
            summ = _read_json(ca.OUT_DIR / name / 'summary.json')
            values = {k: v for k, v in (summ.get('settings') or {}).items() if k in mean['activation']}
            saved = summ.get('created_utc', '') or 'from the last analysis'
        for k, v in values.items():
            rows.append((TAB_LABELS[tab], k, _setting_text(v), mean.get(tab, {}).get(k, ''), saved))
    return rows


def _csv_text(rows, header):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(header)
    w.writerows(rows)
    return '\ufeff' + buf.getvalue()      # UTF-8 mark: Excel otherwise shows mm² as mmÂ²


def _numbered_png(picture, points, fade=0.0):
    """PNG bytes of `picture` (or a white page if it is missing) with each chromatophore's number written at its
    centre.  points: DataFrame with chromatophore, x_px, y_px.  The file on disk is not changed."""
    import cv2
    import numpy as np
    img = cv2.imread(str(picture)) if picture is not None and Path(picture).exists() else None
    if img is None:
        img = np.full((int(points['y_px'].max()) + 40, int(points['x_px'].max()) + 40, 3), 255, np.uint8)
    elif fade:
        img = (img * (1 - fade) + 255 * fade).astype(np.uint8)    # paler, so the numbers stand out
    return _numbered_image(img, points)


def _coloured_territories(picture, points):
    """PNG bytes of the territory map for viewing: each territory in its own colour (the same colour every time),
    outlines in dark grey, no territory in white, and each chromatophore's number at its centre."""
    import cv2
    import numpy as np
    lab = cv2.imread(str(picture), cv2.IMREAD_UNCHANGED)
    if lab is None:
        return None
    if lab.ndim == 3:
        lab = lab[..., 0]
    lab = lab.astype(np.int32)
    n = int(lab.max()) + 1
    k = np.arange(n)
    hue = (k * 0.61803398875) % 1.0                          # golden-ratio steps: neighbouring numbers differ a lot
    hsv = np.stack([(hue * 180).astype(np.uint8), np.full(n, 110, np.uint8),
                    (215 + (k % 3) * 20).astype(np.uint8)], 1).reshape(-1, 1, 3)
    lut = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).reshape(-1, 3)
    lut[0] = (255, 255, 255)
    img = lut[lab]
    edge = np.zeros(lab.shape, bool)
    edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    edge[1:, :] |= lab[1:, :] != lab[:-1, :]
    img[edge] = (80, 80, 80)
    return _numbered_image(np.ascontiguousarray(img), points)


def _numbered_image(img, points):
    """PNG bytes of a BGR image with each chromatophore's number written at its centre."""
    import cv2
    scale = max(0.35, img.shape[1] / 2500)
    thick = max(1, int(round(scale * 2)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    for r in points.itertuples():
        x, y, label = int(round(r.x_px)), int(round(r.y_px)), str(int(r.chromatophore))
        (w, h), _ = cv2.getTextSize(label, font, scale, thick)
        org = (x - w // 2, y + h // 2)
        cv2.putText(img, label, org, font, scale, (255, 255, 255), thick + 2, cv2.LINE_AA)   # white outline
        cv2.putText(img, label, org, font, scale, (0, 0, 0), thick, cv2.LINE_AA)
    ok, buf = cv2.imencode('.png', img)
    return buf.tobytes() if ok else None


def _first_chunk(df):
    return df[df['chunk'] == df['chunk'].min()] if 'chunk' in df.columns and len(df) else df


def _numbered_pictures(name):
    """{package path: PNG bytes} of the pictures with chromatophore numbers on them:
    overlay.png numbered at every chromatophore (centroids.csv, first chunk), and the activation pathways map
    numbered at the chromatophores it used (activation chromatophores.csv, first chunk, the chunk it shows), and
    territories_coloured.png, the territory map in colour and numbered, for viewing."""
    exp, act = cb.EXPORT_DIR / name, ca.OUT_DIR / name
    out = {}
    if tables.exists(exp / 'centroids.csv'):
        cent = _first_chunk(tables.read(exp / 'centroids.csv'))
        if len(cent):
            out['pictures/overlay.png'] = _numbered_png(exp / 'overlay.png', cent, fade=0.4)
            if (exp / 'territories.png').exists():
                out['pictures/territories_coloured.png'] = _coloured_territories(exp / 'territories.png', cent)
    if (act / 'pathways.png').exists() and tables.exists(act / 'chromatophores.csv'):
        tab = _first_chunk(tables.read(act / 'chromatophores.csv'))
        if 'used' in tab.columns:
            tab = tab[tab['used'].astype(str).str.lower() == 'true']
        if len(tab):
            out['pictures/activation_pathways.png'] = _numbered_png(act / 'pathways.png', tab)
    return {k: v for k, v in out.items() if v}


def _members(name):
    """(path in the package, file on disk) of everything shared for one dataset."""
    exp, act = cb.EXPORT_DIR / name, ca.OUT_DIR / name
    # the dashboard keeps its tables as Parquet; the package gets them as CSV (converted while the zip is written)
    out = [(f'export/{n}', p) for n, p in tables.list_tables(exp).items()]
    stored = {n: p for n, p in tables.list_tables(act, recursive=False).items() if n not in ca.WIDE_TABLES}
    out += [(f'activation/{n}', p) for n, p in stored.items()]
    if stored:                       # made from the areas while the zip is written (not stored; see chromas_activation)
        out += [(f'activation/{n}', None) for n in ca.WIDE_TABLES]
    out += [(f'pictures/{n}', exp / n) for n in PICTURES if (exp / n).exists()]
    out += [(f'pictures/activation_{n}', act / n) for n in ACTIVATION_PICTURES if (act / n).exists()]
    return out


def _dictionary(paths):
    """README section describing the CSV files in `paths` (package paths without the dataset folder)."""
    lines = ['## The files', '']
    for p in sorted(paths):
        if not p.endswith('.csv'):
            continue
        desc, cols = FILES.get(p, ('', {}))
        lines.append(f'### `{p}`')
        if desc:
            lines.append(desc)
        if cols:
            lines += [''] + [f'- `{c}`: {m}' for c, m in cols.items()]
        lines.append('')
    return lines


SETTINGS_README = [
    '### `settings.csv`',
    'The settings saved in the dashboard for this dataset, so the results can be reproduced. One row per setting.', '',
    '- `tab`: the dashboard tab the setting belongs to: `Pixels per mm (Datasets tab)` (the original video\'s scale, '
    'which every tab uses, and which video the dataset came from), `Chromatophores` (area plot), `Activation` (event and '
    'wave detection), `Advanced Analytics` (derivative report: Activation and Retraction Thresholds) or '
    '`Datasets (motion-marker limits)` (the slice step)',
    '- `setting`: the setting\'s name', '- `value`: its value (lists separated by spaces; empty = not set)',
    '- `meaning`: what it does, including how activation frame, end frame and duration are measured',
    '- `saved_utc`: when it was last saved (UTC)', '',
    'A tab that was never used for this dataset has no rows. The Activation rows come from its last analysis when no '
    'settings were saved on the tab.', '']


def _readme(title, intro, info_rows, paths):
    lines = [f'# {title}', '', intro, '', TRAPS]
    if info_rows:
        lines += ['## How this dataset was made', '', '| setting | value |', '|---|---|']
        lines += [f'| {k} | {v} |' for k, v in info_rows] + ['']
    lines += ['## Folders', '', '- `export/`: measurements made by CHROMAS (areas, positions, focus, quality checks)',
              '- `activation/`: results of the activation analysis (events, coupling, waves), if it was run',
              '- `pictures/`: where each chromatophore is (numbered)',
              '- `dataset_info.csv`: how the dataset was made (the table above, as CSV), including `pixels_per_mm` '
              '(the original video\'s scale) and `pixels_per_mm_source` (where it came from)',
              '- `settings.csv`: the dashboard settings saved for the dataset (see below)', '']
    if not any(p.startswith('activation/') for p in paths):
        lines += ['*This dataset was not analysed for activation, so there is no `activation/` folder. Its areas are '
                  'complete; events and coupling were not computed.*', '']
    lines += _dictionary(paths)
    lines += SETTINGS_README
    lines += ['---', 'Made by the Gilly Lab squid chromatophore dashboard from CHROMAS results '
              '(CHROMAS: Max Planck Institute for Brain Research).', '']
    return '\n'.join(lines)


def _write_dataset(zf, name, prefix, db):
    members = _members(name)
    info_rows = dataset_info(name, db)
    try:
        numbered = _numbered_pictures(name)
    except Exception as exc:                 # a picture problem must not stop the share; the plain picture goes in
        numbered = {}
        print(f'pictures not numbered for {name}: {exc}')
    wide, skipped = None, set()
    for arc, f in members:
        if arc in numbered:
            zf.writestr(prefix + arc, numbered[arc])
        elif f is None and arc.endswith('.csv'):        # a wide table, made now
            if wide is None:
                try:
                    wide = ca.wide_tables(name)
                except Exception as exc:
                    wide = {}
                    print(f'wide tables not made for {name}: {exc}')
            df = wide.get(arc.split('/', 1)[1])
            if df is not None:
                zf.writestr(prefix + arc, tables.frame_csv_text(df))
            else:
                skipped.add(arc)
        elif arc.endswith('.csv'):
            zf.writestr(prefix + arc, tables.csv_text(f))
        else:
            zf.write(f, prefix + arc)
    for arc, png in numbered.items():           # pictures made only for the package (territories_coloured.png)
        if arc not in dict(members):
            zf.writestr(prefix + arc, png)
            members.append((arc, None))
    zf.writestr(prefix + 'dataset_info.csv', _csv_text(info_rows, ['setting', 'value']))
    zf.writestr(prefix + 'settings.csv', _csv_text(settings_rows(name),
                                                   ['tab', 'setting', 'value', 'meaning', 'saved_utc']))
    rel = [a for a, _ in members if a not in skipped]
    return info_rows, rel


def share(names, combined=False, out_dir=None, log=print):
    """Write CSV packages for the datasets `names` into out_dir (processed/shared).  One zip per dataset, or one zip
    for all of them when `combined`.  Returns the zip paths."""
    names = [n for n in names if (cb.EXPORT_DIR / n / 'info.json').exists()]
    if not names:
        raise RuntimeError('none of the ticked datasets is exported (it needs its folder in processed/chromas_export).')
    out_dir = Path(out_dir or SHARE_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M')
    db = _db_rows(names)
    written = []
    if combined:
        path = out_dir / f'squid_datasets_{stamp}.zip'
        index, all_rel = [], set()
        with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as zf:
            for n in names:
                log(f'Adding {n} ...')
                info_rows, rel = _write_dataset(zf, n, f'{n}/', db)
                index.append(dict(info_rows))
                all_rel.update(rel)
            zf.writestr('datasets.csv', '\ufeff' + pd.DataFrame(index).to_csv(index=False, lineterminator='\n'))
            intro = (f'{len(names)} datasets, one folder each. `datasets.csv` lists them, one row per dataset (how each '
                     'was made, frames, chromatophores, events). Every folder has the same layout.')
            zf.writestr('README.md', _readme('Squid chromatophore datasets', intro, None, sorted(all_rel)))
        written.append(path)
    else:
        for n in names:
            log(f'Packing {n} ...')
            path = out_dir / f'{n}_{stamp}.zip'
            with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as zf:
                info_rows, rel = _write_dataset(zf, n, '', db)
                intro = 'Chromatophore measurements from one squid video, as CSV files for any tool.'
                zf.writestr('README.md', _readme(f'Squid chromatophore dataset: {n}', intro, info_rows, rel))
            written.append(path)
    for p in written:
        log(f'Wrote {p} ({p.stat().st_size / 1e6:.1f} MB)')
    return written
