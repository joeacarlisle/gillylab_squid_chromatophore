"""Packages for another computer: one zip per dataset that another squid dashboard can add as it is.

Not the same as Share datasets (CSV), which is for people reading the data in Excel, R or Python.  A package keeps
the dashboard's own files, so the dataset arrives ready in every tab:

    package.json                          what is inside (format, dataset, method, video, pixels per mm, ...)
    dashboard/chromas_export/<name>/      the dashboard tables (Parquet), pictures, info.json, run_info.json, extras/
    dashboard/chromas_activation/<name>/  the Activation results, when the dataset was analysed
    dashboard/settings/<name>/            each tab's saved settings for the dataset
    dashboard/recordings/<video>.json     pixels per mm and run settings of its original video
    dashboard/video_prep/<copy>.json      the record of the Video-tab copy CHROMAS ran on (links it to its original;
                                          .txt in packages made before the records became JSON)
    chromas_result/<name>.zarr/           the CHROMAS result, only when "include the CHROMAS result" is ticked
                                          (needed only for the extra steps: slice, grouping, motor units, QC videos)

make_packages() writes processed/packages/<name>_<date>.zip; add_package() puts every part in its place on this
computer and loads the dataset into the dashboard.  A dataset that already exists here is not overwritten.
"""
import json
import os
import platform
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import chromas_activation as ca
import chromas_bridge as cb
import params_store as ps

FORMAT = 'squid-dataset-package'
VERSION = 1
PACKAGES_DIR = cb.PROCESSED_DIR / 'packages'


def _now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _add_tree(zf, folder, arc_root, stored=False):
    """Add every file under folder to the zip below arc_root (Zarr chunks are compressed already: stored as they
    are)."""
    folder = Path(folder)
    for p in sorted(folder.rglob('*')):
        if p.is_file():
            zf.write(p, f'{arc_root}/{p.relative_to(folder).as_posix()}',
                     compress_type=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED)


def make_package(name, include_result=False, log=print):
    """Write one package for a dataset.  Returns its path."""
    exp = cb.EXPORT_DIR / name
    if not (exp / 'info.json').exists():
        raise ValueError(f'{name} is not in the dashboard (no tables to send); Restore CHROMAS result first')
    rec = ps.recording_of(name) or {}
    recording = rec.get('recording')
    ppm, _src = ps.px_per_mm(name)
    zarr = None
    if include_result:
        r = cb.locate_results().get(name)
        if not r or r['where'] not in ('here', 'archived'):
            raise ValueError(f'{name} has no CHROMAS result to include (leave "include the CHROMAS result" unticked)')
        zarr = r['path']
    PACKAGES_DIR.mkdir(parents=True, exist_ok=True)
    out = PACKAGES_DIR / f'{name}_{datetime.now().strftime("%Y%m%d_%H%M")}.zip'
    tmp = out.with_name(out.name + '.partial')
    manifest = {'format': FORMAT, 'version': VERSION, 'dataset': name, 'created_utc': _now(),
                'from_computer': platform.node(),
                'method': cb.recorded_method(name), 'recording': recording, 'analysed_video': rec.get('analysed'),
                'px_per_mm': ppm or None, 'includes_chromas_result': bool(zarr)}
    log(f'Packing {name}' + (' with its CHROMAS result' if zarr else '') + ' ...')
    try:
        with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
            _add_tree(zf, exp, f'dashboard/chromas_export/{name}')
            act = ca.OUT_DIR / name
            if act.is_dir():
                _add_tree(zf, act, f'dashboard/chromas_activation/{name}')
            sett = ps.SETTINGS_DIR / ps._safe(name)
            if sett.is_dir():
                _add_tree(zf, sett, f'dashboard/settings/{name}')
            if recording and ps._recording_file(recording).exists():
                f = ps._recording_file(recording)
                zf.write(f, f'dashboard/recordings/{f.name}')
            if rec.get('analysed'):
                for ext in ('.json', '.txt'):            # the record (JSON; .txt before the records became JSON)
                    vp = ps.VIDEO_PREP_DIR / (Path(rec['analysed']).stem + ext)
                    if vp.exists():
                        zf.write(vp, f'dashboard/video_prep/{vp.name}')
                        break
            if zarr:
                _add_tree(zf, zarr, f'chromas_result/{name}.zarr', stored=True)
            zf.writestr('package.json', json.dumps(manifest, indent=2))
        os.replace(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    log(f'{name}: package written ({out.stat().st_size / 1e6:.1f} MB): {out}')
    return out


def make_packages(names, include_result=False, log=print):
    return [make_package(n, include_result, log) for n in names]


def read_manifest(path):
    with zipfile.ZipFile(path) as zf:
        try:
            m = json.loads(zf.read('package.json'))
        except KeyError:
            raise ValueError(f'{Path(path).name} is not a dataset package (no package.json); a Share zip (CSV) '
                             'cannot be added to a dashboard') from None
    if m.get('format') != FORMAT:
        raise ValueError(f'{Path(path).name} is not a squid dataset package')
    if int(m.get('version', 0)) > VERSION:
        raise ValueError(f'{Path(path).name} was made by a newer dashboard (package version {m["version"]}): '
                         'update this one first')
    return m


def _safe_member(name):
    p = Path(name)
    return not p.is_absolute() and '..' not in p.parts


def add_package(path, log=print):
    """Put a package's parts in place on this computer and load the dataset into the dashboard.  Returns its name."""
    path = Path(str(path).strip().strip('"'))
    if not path.is_file():
        raise ValueError(f'file not found: {path}')
    m = read_manifest(path)
    name = m['dataset']
    exists = [w for w, p in (('dashboard tables', cb.EXPORT_DIR / name), ('Activation results', ca.OUT_DIR / name))
              if p.exists()]
    r = cb.locate_results().get(name)
    if r and r['where'] in ('here', 'archived') and m.get('includes_chromas_result'):
        exists.append(f'CHROMAS result ({r["path"]})')
    if exists:
        raise ValueError(f'{name} already exists on this computer ({", ".join(exists)}); Remove from Dashboard first '
                         'if this package should replace it')
    st = cb.settings()
    targets = {'dashboard/chromas_export/': cb.EXPORT_DIR, 'dashboard/chromas_activation/': ca.OUT_DIR,
               'dashboard/settings/': ps.SETTINGS_DIR, 'dashboard/recordings/': ps.RECORDINGS_DIR,
               'dashboard/video_prep/': ps.VIDEO_PREP_DIR, 'chromas_result/': Path(st['output_dir'])}
    notes = []
    with zipfile.ZipFile(path) as zf:
        members = [i for i in zf.infolist() if not i.is_dir() and _safe_member(i.filename)]
        log(f'Adding {name} from {path.name} ({len(members)} files) ...')
        for i in members:
            for prefix, root in targets.items():
                if i.filename.startswith(prefix):
                    rel = i.filename[len(prefix):]
                    if prefix == 'dashboard/settings/':                  # folder name made safe for this computer
                        parts = rel.split('/', 1)
                        rel = ps._safe(parts[0]) + ('/' + parts[1] if len(parts) > 1 else '')
                    dest = Path(root) / rel
                    if prefix in ('dashboard/recordings/', 'dashboard/video_prep/') and dest.exists():
                        if dest.read_bytes() != zf.read(i):
                            notes.append(f'kept this computer\'s {dest.name} (the package\'s differs)')
                        break
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(i) as src, open(dest, 'wb') as out:
                        shutil.copyfileobj(src, out, 1024 * 1024)
                    break
    zarr = Path(st['output_dir']) / f'{name}.zarr' if m.get('includes_chromas_result') else None
    cb.load_into_duckdb(name, cb.EXPORT_DIR / name, zarr_path=zarr if zarr and zarr.exists() else None,
                        method=m.get('method') or None)
    for n in notes:
        log(f'{name}: {n}')
    ppm_here, _ = ps.px_per_mm(name)
    if m.get('px_per_mm') and ppm_here and abs(float(ppm_here) - float(m['px_per_mm'])) > 1e-6:
        log(f'{name}: pixels per mm differs: {m["px_per_mm"]} on the computer it came from, {ppm_here} here '
            '(this computer\'s value is used; set it in card 3 if needed)')
    log(f'{name}: added and loaded' + (' with its CHROMAS result' if zarr else ' (without its CHROMAS result: the '
                                         'extra steps need it)'))
    return name


def add_packages(path, log=print):
    """Add one package, or every package (*.zip) in a folder.  Returns (added names, problems)."""
    path = Path(str(path).strip().strip('"'))
    files = sorted(path.glob('*.zip')) if path.is_dir() else [path]
    added, problems = [], []
    for f in files:
        try:
            added.append(add_package(f, log))
        except ValueError as exc:
            problems.append(f'{f.name}: {exc}')
    return added, problems
