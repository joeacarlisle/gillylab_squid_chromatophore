"""Correct training paint in Microsoft Paint (or any editor that saves PNG) from the Training tab.

Paint has no layers, so the tab gives it one flat picture per frame, edit/<name>.png in the set's folder:

    the frame, with the current paint (draft or earlier corrections) shown as a red checkerboard: every other pixel of a
    painted area is red, so the chromatophore underneath still shows through.

In Paint:
    add chromatophore    paint over it in red (any strong red: Paint's own red works)
    remove paint         paint over the checkerboard with anything else: the Eraser (white) is easiest

paint_back() compares the saved picture with the paint it was made from and writes painted/<name>.png (red on
transparent), the paint layer chromas_training.convert_masks reads:
    - a checkerboard pixel that is no longer red means the user painted over it: that pixel and its neighbours are
      removed;
    - any red pixel counts as paint (solid red strokes the user added, and the checkerboard left as it was).
So that the frame itself is never read as paint, frame pixels that would pass as red are toned down when the picture is
written.  The picture must be saved as PNG under the same name (JPEG changes the colours).
"""
import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np

FOLDER = 'edit'
MADE = '.made.json'                 # in edit/: modification time of each picture when the dashboard wrote it
RED_BGR = (0, 0, 255)


def is_red(img):
    """Pixels that count as red paint: strong red, little green and blue (Paint's red is 237, 28, 36)."""
    b, g, r = img[..., 0].astype(int), img[..., 1].astype(int), img[..., 2].astype(int)
    return (r >= 190) & (g <= 90) & (b <= 90) & (r - np.maximum(g, b) >= 120)


def painted(layer):
    """Boolean image: pixels of a paint layer that count as painted (same rule as chromas_training.convert_masks)."""
    if layer.ndim == 2:
        return layer > 0
    if layer.shape[2] == 4:
        return (layer[..., 3] > 127) & (layer[..., :3].max(axis=2) > 0)
    return layer.max(axis=2) > 0


def _checker(shape):
    yy, xx = np.indices(shape[:2])
    return (yy + xx) % 2 == 0


def _old_paint(set_dir, name, shape):
    p = Path(set_dir) / 'painted' / name
    layer = cv2.imread(str(p), cv2.IMREAD_UNCHANGED) if p.exists() else None
    if layer is None or layer.shape[:2] != shape[:2]:
        return np.zeros(shape[:2], bool)
    return painted(layer)


def _made(set_dir):
    try:
        return json.loads((Path(set_dir) / FOLDER / MADE).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def _save_made(set_dir, made):
    (Path(set_dir) / FOLDER / MADE).write_text(json.dumps(made, indent=1), encoding='utf-8')


def write_picture(set_dir, name):
    """Write edit/<name>: the frame with its paint as a red checkerboard.  Returns the path."""
    set_dir = Path(set_dir)
    frame = cv2.imread(str(set_dir / 'images' / name))
    if frame is None:
        raise RuntimeError(f'frame not found: {set_dir / "images" / name}')
    img = frame.copy()
    red_like = is_red(img)
    img[red_like, 0] = np.maximum(img[red_like, 0], 110)       # frame pixels never pass as red paint
    img[red_like, 1] = np.maximum(img[red_like, 1], 110)
    on = _old_paint(set_dir, name, img.shape) & _checker(img.shape)
    img[on] = RED_BGR
    out = set_dir / FOLDER / name
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), img)
    made = _made(set_dir)
    made[name] = out.stat().st_mtime
    _save_made(set_dir, made)
    return out


def read_picture(set_dir, name):
    """The paint in the saved edit/<name>, as a boolean image (see the module text for the rule)."""
    set_dir = Path(set_dir)
    img = cv2.imread(str(set_dir / FOLDER / name))
    if img is None:
        raise RuntimeError('cannot read it (save it as PNG under the same name)')
    old = _old_paint(set_dir, name, img.shape)
    red = is_red(img)
    hatch = old & _checker(img.shape)
    changed = (hatch & ~red).astype(np.uint8)
    removed = cv2.dilate(changed, np.ones((3, 3), np.uint8)).astype(bool)
    return (old & ~removed) | red


def paint_back(set_dir, log=print):
    """Copy every edit picture saved since the dashboard wrote it into painted/<name>.  Returns the names updated."""
    set_dir = Path(set_dir)
    made = _made(set_dir)
    done = []
    for pic in sorted((set_dir / FOLDER).glob('*.png')):
        name = pic.name
        if pic.stat().st_mtime <= made.get(name, 0) + 1 or not (set_dir / 'images' / name).exists():
            continue                                            # not saved in Paint since it was written
        try:
            on = read_picture(set_dir, name)
        except Exception as exc:
            log(f'{name}: {exc}; skipped')
            continue
        layer = np.zeros((*on.shape, 4), np.uint8)
        layer[on] = (0, 0, 255, 255)
        (set_dir / 'painted').mkdir(exist_ok=True)
        cv2.imwrite(str(set_dir / 'painted' / name), layer)
        made[name] = pic.stat().st_mtime
        log(f'{name}: paint from Paint, {100 * on.mean():.1f} % chromatophore')
        done.append(name)
    if done:
        _save_made(set_dir, made)
    return done


def open_in_paint(set_dir, name):
    """Open the frame's edit picture in Microsoft Paint, writing it first (or again when painted/ is newer, e.g. a new
    draft).  Paint saved earlier and not brought back is brought back first, so it is never lost.  Returns the path."""
    set_dir = Path(set_dir)
    pic = set_dir / FOLDER / name
    paint_back(set_dir, log=lambda *_: None)
    p = set_dir / 'painted' / name
    if not pic.exists() or (p.exists() and p.stat().st_mtime > pic.stat().st_mtime + 1):
        write_picture(set_dir, name)
    if os.name != 'nt':
        raise RuntimeError(f'Microsoft Paint is only on Windows. Edit {pic} in any editor that saves PNG.')
    subprocess.Popen(['mspaint.exe', str(pic)], creationflags=0x00000008)      # DETACHED_PROCESS
    return pic
