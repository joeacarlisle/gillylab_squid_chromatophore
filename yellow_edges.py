"""SQUID-PROJECT MODIFICATION of CHROMAS's lookup segmentation: Edge fit (and finer colour tables).

CHROMAS itself is not changed.  Two things a colour table alone cannot do, used by the colour picker and by the run:

1. Finer colour tables.  CHROMAS splits each colour channel into 16 steps (RGB >> 4, a 16x16x16 table).  At that size
   the pale rim of a very pale yellow shares its colour step with skin: on FASTEC 000160 (frame 181) 38% of the outer
   3 px of the pale yellow did, so no clicks could separate them.  The colour picker now makes 32x32x32 tables (32 KB
   instead of 4 KB); none of that rim shared a 32-step colour with the skin.  table_index() reads a table of any size
   (16, 32 or 64 steps), and a run with a table that is not 16 steps goes through this file, because CHROMAS's own
   lookup only knows 16.

2. Edge fit, for every chromatophore.  A blurred chromatophore fades into the skin; the colour table cuts that fade
   wherever its colour steps happen to fall (on FASTEC 000026 about 3 px inside the halfway point, areas 0.80x those of
   the lab's Unified tracker).  For each chromatophore the table counts (MIN_PX or more), the edge fit measures the
   skin in a ring around it and the chromatophore's own inside colour (Lab), and grows it out to EDGE_POINT (50%, the
   halfway point) of the way from the skin to its inside colour.  Halfway is the best estimate of a blurred edge (the
   blur spreads it evenly both ways).  Because it measures each chromatophore against the skin right next to it, it
   works the same for pale yellow, orange, red and dark chromatophores and under uneven lighting:
     - growth only through pixels joined to the chromatophore, at most REACH px, CLEAR_PX px clear of every other
       counted chromatophore (neighbours are not joined), and not for regions within BORDER_PX of the frame's edge
       (vignetting, and the electrode, which usually enters from the edge);
     - holes completely enclosed by a chromatophore (up to HOLE_SHARE of its area, never one touching another
       chromatophore of MIN_PX or more) are filled, as the Unified tracker does by filling its outlines: near-white spots
       inside a very pale chromatophore have the skin's colour, so no colour can count them;
     - nothing the table counts is taken away.  (A trim to the halfway point was tried in December 2026: it cut real
       pale pigment from a large pink chromatophore by 28% and lost a small one, so the fit only grows.)

The colour picker saves the setting in the .lookup_table.npz: `edge_fit` ('On' or 'Off') and `edge_point`.  Tables saved
with the earlier Yellow edges (`yellow_edges` 'Standard' or 'Strong', yellow/orange chromatophores only) still run as
they did.

Run as a script, this file is `chromas run` in the CHROMAS Python with CHROMAS's lookup step replaced (the dashboard
does this by itself when the table needs it):

    <CHROMAS folder>\\.venv\\Scripts\\python yellow_edges.py run VIDEO --output-name OUT.zarr --method lookup
        --weights TABLE.lookup_table.npz [any other `chromas run` option]

The dataset records it in its attributes (segmentation_postprocess), like rf_keep_small.py.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

SETTINGS = ('Off', 'On')
DEFAULT = 'On'
STEPS = 32             # colour steps per channel of the tables the picker makes (CHROMAS's own: 16)
EDGE_POINT = 0.50      # grow out to this fraction of the way from the skin (0) to the chromatophore's inside (1)
REACH = 10             # px: at most this far beyond what the table counts
MIN_PX = 30            # counted regions smaller than this are not grown
MIN_DIFF = 5.0         # Lab: a region whose inside differs less than this from the skin around it is left alone
WARM_DB = 6.0          # (old Yellow edges tables) Lab b*: the inside this much warmer than the skin around it
CLEAR_PX = 3           # px kept clear of every other counted chromatophore
BORDER_PX = 4          # regions this close to the frame's edge are left alone
HOLE_SHARE = 0.5       # enclosed holes up to this share of the chromatophore's area are filled
PALE_MARGIN = 8.0      # (old Strong tables) pale colours this much warmer (Lab b*) than the video's own skin
_K3 = np.ones((3, 3), np.uint8)


def table_steps(table):
    """Colour steps per channel of a lookup table (16x16x16 -> 16), from its size."""
    n = int(round(np.asarray(table).size ** (1 / 3)))
    if n ** 3 != np.asarray(table).size or n not in (16, 32, 64, 128, 256):
        raise ValueError(f'not a lookup table: {np.asarray(table).size} entries')
    return n


def table_index(rgb, steps):
    """Flat index into a steps x steps x steps table of every pixel of an RGB uint8 image (as CHROMAS indexes its
    16-step table: (R >> 4) * 256 + (G >> 4) * 16 + (B >> 4))."""
    s = 8 - int(steps).bit_length() + 1
    q = (np.asarray(rgb) >> s).astype(np.int32)
    return (q[..., 0] * steps + q[..., 1]) * steps + q[..., 2]


def apply_table(rgb, table):
    """The class of every pixel (0 = background) under a lookup table of any size."""
    t = np.asarray(table).reshape(-1)
    return t[table_index(rgb, table_steps(t))]


def description(edge_point=EDGE_POINT, mode='fit', steps=16):
    if mode == 'off':
        return f'squid-project lookup with a {steps}-step colour table (CHROMAS uses 16), no edge fit'
    what = 'yellow/orange chromatophores' if mode == 'yellow' else 'every chromatophore'
    return (f'squid-project modification of CHROMAS lookup ({steps}-step colour table): {what} grown out to '
            f'{round(100 * edge_point)}% of the way from the skin around it to its inside colour (at most {REACH} px, '
            f'only through joined pixels, {CLEAR_PX} px clear of other chromatophores; enclosed holes filled)')


def extend(rgb, counted, edge_point=EDGE_POINT, reach=REACH, warm_only=False):
    """(added, n_changed): the pixels the edge fit adds to `counted` (bool, H x W) on an RGB frame (grown edges and
    filled holes), and how many chromatophores gained pixels.  warm_only: only yellow/orange chromatophores (the
    Yellow edges of 9 Dec 2026, kept so tables saved with it run as they did)."""
    counted = np.asarray(counted, bool)
    H, W = counted.shape
    owner = np.zeros((H, W), np.int32)              # which chromatophore each added pixel belongs to (-1: two claim it)
    n, cl, st, _ = cv2.connectedComponentsWithStats(counted.astype(np.uint8), connectivity=8)
    pad = reach + 25
    big_ring, small_ring = np.ones((2 * reach + 21,) * 2, np.uint8), np.ones((2 * reach + 9,) * 2, np.uint8)
    near_k, clear_k = np.ones((2 * reach + 1,) * 2, np.uint8), np.ones((2 * CLEAR_PX + 1,) * 2, np.uint8)
    grown = 0
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < MIN_PX or x < BORDER_PX or y < BORDER_PX or x + w > W - BORDER_PX or y + h > H - BORDER_PX:
            continue
        X0, Y0, X1, Y1 = max(x - pad, 0), max(y - pad, 0), min(x + w + pad, W), min(y + h + pad, H)
        obj = (cl[Y0:Y1, X0:X1] == i).astype(np.uint8)
        others = counted[Y0:Y1, X0:X1] & (obj == 0)
        ring = ((cv2.dilate(obj, big_ring) > 0) & ~(cv2.dilate(obj, small_ring) > 0)
                & ~(cv2.dilate(others.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0))
        if ring.sum() < 20:
            continue
        L = cv2.cvtColor(np.ascontiguousarray(rgb[Y0:Y1, X0:X1]), cv2.COLOR_RGB2Lab).astype(np.float32)
        bg = np.median(L[ring], axis=0)
        inside = cv2.erode(obj, np.ones((5, 5), np.uint8)) > 0
        if inside.sum() < 5:
            inside = obj > 0
        v = np.median(L[inside], axis=0) - bg
        if float(v @ v) < MIN_DIFF ** 2:                     # inside hardly differs from the skin around it
            continue
        if warm_only and not (v[2] >= WARM_DB and v[2] > v[1]):     # not yellow/orange against its own skin
            continue
        f = ((L - bg) @ v) / float(v @ v)
        ok = (f >= edge_point) & ~(cv2.dilate(others.astype(np.uint8), clear_k) > 0)
        near = cv2.dilate(obj, near_k) > 0
        ok &= near
        g = obj.copy()
        for _ in range(reach + 2):                           # geodesic: only pixels joined to the chromatophore
            ng = ((cv2.dilate(g, _K3) > 0) & (ok | (obj > 0))).astype(np.uint8)
            if (ng == g).all():
                break
            g = ng
        # holes: what the grown chromatophore (with any counted pixels around) closes off from the window's edge
        inv = (~((g > 0) | others)).astype(np.uint8)
        nh, hl, hs, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        keep = hs[:, cv2.CC_STAT_AREA] <= HOLE_SHARE * a
        keep[0] = False
        keep[np.unique(np.concatenate([hl[0], hl[-1], hl[:, 0], hl[:, -1]]))] = False      # outside, not a hole
        big = others & (st[cl[Y0:Y1, X0:X1], cv2.CC_STAT_AREA] >= MIN_PX)
        keep[np.unique(hl[cv2.dilate(big.astype(np.uint8), _K3) > 0])] = False          # would join a neighbour
        new = ((g > 0) | keep[hl]) & (obj == 0)
        if new.any():
            o = owner[Y0:Y1, X0:X1]
            o[new & (o > 0)] = -1
            o[new & (o == 0)] = i
            grown += 1
    # two chromatophores' additions must not meet (that would join them into one region): a pixel claimed by both, or
    # next to another chromatophore's added pixel, is dropped, leaving a gap of at least one pixel between them
    big = 1 << 24                                   # larger than any label, exact in float32
    hi = cv2.dilate(owner.astype(np.float32), _K3)
    lo = cv2.erode(np.where(owner > 0, owner, big).astype(np.float32), _K3)
    clash = (owner == -1) | ((owner > 0) & ((hi != owner) | ((lo != owner) & (lo != big))))
    added = (owner != 0) & ~clash & ~counted
    return added, grown


def table_settings(npz):
    """(mode, edge_point, steps) of a colour table (.lookup_table.npz): mode 'fit' (Edge fit On), 'yellow' (saved with
    the earlier Yellow edges Standard/Strong) or 'off'.  ('off', EDGE_POINT, 16) when it cannot be read."""
    try:
        with np.load(str(npz), allow_pickle=False) as d:
            steps = table_steps(d['weights'])
            e = float(d['edge_point']) if 'edge_point' in d.files else EDGE_POINT
            if 'edge_fit' in d.files:
                mode = 'fit' if str(d['edge_fit']) == 'On' else 'off'
            elif 'yellow_edges' in d.files and str(d['yellow_edges']) in ('Standard', 'Strong'):
                mode = 'yellow'
            else:
                mode = 'off'
    except (OSError, ValueError, KeyError):
        return 'off', EDGE_POINT, 16
    return mode, e, steps


def needs_runner(npz):
    """True when a lookup run with this table must go through this file: edge fit on, or a table CHROMAS cannot read
    (not 16 steps)."""
    mode, _, steps = table_settings(npz)
    return mode != 'off' or steps != 16


# ── the runner (CHROMAS Python) ─────────────────────────────────────────────────────────────────
_RUN = {'mode': 'off', 'edge': EDGE_POINT}   # set by main() before CHROMAS starts; copied to the workers with segment_frames


def segment_frames(frames, video_path, lookup_table, frame_shape):
    """CHROMAS's segmentation_lookup.segment_frames (same reading), with a table of any size, then the edge fit."""
    import click
    cap = cv2.VideoCapture(video_path)
    rgb = np.zeros((len(frames), *frame_shape, 3), dtype=np.uint8)
    assert np.all(np.diff(frames) == 1), 'Frames must be in ascending order.'
    cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
    for i, frame_idx in enumerate(frames):
        ret, frame = cap.read()
        if not ret:
            click.secho(f'[Warning] Could not read frame {frame_idx}', fg='yellow')
            continue
        rgb[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cap.release()
    out = apply_table(rgb, lookup_table).astype(np.uint8)
    if _RUN['mode'] != 'off':
        for i in range(len(out)):
            add, _ = extend(rgb[i], out[i] > 0, _RUN['edge'], warm_only=_RUN['mode'] == 'yellow')
            out[i][add] = 1
    return out


def _record(zarr_path, text):
    try:
        import zarr
        root = zarr.open(str(zarr_path), mode='a')
        root.attrs['segmentation_postprocess'] = text
        zarr.consolidate_metadata(str(zarr_path))
    except Exception as exc:
        print(f'Could not record the modification in the dataset: {exc}', flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    mode, edge, steps = (table_settings(argv[argv.index('--weights') + 1]) if '--weights' in argv
                         else ('off', EDGE_POINT, 16))
    _RUN.update(mode=mode, edge=edge)
    from chromas.chromas import cli
    changed = mode != 'off' or steps != 16
    text = description(edge, mode, steps)
    if changed:
        import chromas.source.segmentation.segmentation_lookup as sl
        sl.segment_frames = segment_frames       # in this process only; CHROMAS's files are not changed
        print('NOTE: ' + text + '.', flush=True)
    cli.main(args=argv, prog_name='chromas', standalone_mode=False)
    if changed and '--output-name' in argv:
        out = Path(argv[argv.index('--output-name') + 1])
        if out.exists():
            _record(out, text)
    return 0


if __name__ == '__main__':                        # guard: CHROMAS's worker processes import this file again
    sys.exit(main())
