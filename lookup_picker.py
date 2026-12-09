"""Interactive colour picker for CHROMAS lookup segmentation (part of the Datasets tab; used by chromas_view.py).

CHROMAS (segmentation_lookup.py) makes its lookup table from clicks in a separate window and shows the result only
afterwards.  This picker does the same in the dashboard, with a live preview: click on a video frame, see which pixels
become chromatophore after every click, and only start CHROMAS when the preview looks right.  CHROMAS itself is not
changed or imported: the picker writes the same kind of table (`weights` 16x16x16 uint8 and `color_space`, as in the
lookup_table.npz that CHROMAS saves) and CHROMAS is started with it as the model file, so its own clicking window
never opens.

How CHROMAS uses a table: the colour of a pixel, each of R, G and B divided by 16, indexes the table; label 0 is
background, a label above 0 is chromatophore (areas.py counts segmentation > 0).  CHROMAS's own click window gives every
click its own class and only the first click is background, so a second background click would count as chromatophore.
Here every Background click is class 0 and every Chromatophore click is class 1, so the background can have as many
shades as needed.  Each pixel colour takes the class of the nearest clicked colour (nearest in Lab; CHROMAS first moves
the clicked colours with k-means, so the result can differ a little at the edges).  suggest_clicks() proposes a first
set of clicks from the frame's own colours, so the picker starts from a default and the person only corrects it.
pale_edge_bins() / with_pale_edges() add the pale edge of yellow and orange chromatophores, which a table made from
clicks on their deeper-coloured centres misses (the measured area then stops growing while the chromatophore keeps
spreading, as thin pale pigment).
"""
import threading
from pathlib import Path
from functools import partial

import cv2
import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn
import param

import chromas_bridge as cb
import plot_tools

hv.extension('bokeh')            # also loaded by the dashboard; repeating it is harmless

SHOW_WIDTH = 960               # frames are shown at most this wide; the colours are read from the full-size frame
KINDS = ('Background', 'Chromatophore')
PICTURE_WIDTH = 560          # px: each picture's first frame width, before the page script fits the pair to the page
SIDE_WIDTH = 540             # px: the column beside the pictures (pale edges, clicks, run button)
SIDE_TOP = 48                # px: space above that column, the height of the pictures' toolbar and title
CLICK_LIST_HEIGHT = 180      # px: the click list shows 5 clicks (header, 5 rows of 29 px, scrollbar)
VIEWS = ('Chromatophores (class > 0)', 'Class 0 outline (as CHROMAS shows it)', 'Segmented')
EDGE_COLOUR = {'Background': '#1b9e77', 'Chromatophore': '#e7298a'}


# ── pure functions (numpy only) ──────────────────────────────────────────────────────────────────
def read_frame(video, seconds):
    """A frame of a video as RGB.  `video` is a name as typed in the dashboard (cb.find_video).  Returns a dict with
    rgb (full size), small (for display), width, height, time (of the frame shown), duration, fps and path."""
    path = cb.find_video(video)
    cap = cv2.VideoCapture(str(path))
    try:
        return frame_from_capture(cap, path, seconds)
    finally:
        cap.release()


def frame_from_capture(cap, path, seconds):
    """Like read_frame, from a video already open in `cap` (kept open while the slider is dragged)."""
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps or fps <= 0 or n <= 0:
        raise RuntimeError(f'Could not read the frame rate or length of {path.name}.')
    frame = max(0, min(int(round(float(seconds) * fps)), n - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, bgr = cap.read()
    if not ok:
        raise RuntimeError(f'Could not read frame {frame} of {path.name}.')
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    small = rgb if w <= SHOW_WIDTH else cv2.resize(rgb, (SHOW_WIDTH, int(round(h * SHOW_WIDTH / w))),
                                                   interpolation=cv2.INTER_AREA)
    return {'rgb': rgb, 'small': small, 'width': w, 'height': h, 'time': frame / fps, 'frame': frame,
            'duration': n / fps, 'fps': float(fps), 'path': path}


BG_CLICK_PALE_RADIUS = 5      # px: a Background click takes out the pale edge colours in this square around it (11 x 11)


def square_bins(rgb, col, row, radius=BG_CLICK_PALE_RADIUS):
    """Flat indices (as classify uses them) of the 16x16x16 colours in a square of (2 x radius + 1) pixels."""
    h, w = rgb.shape[:2]
    patch = rgb[max(0, row - radius):min(h, row + radius + 1), max(0, col - radius):min(w, col + radius + 1)]
    q = (patch >> 4).astype(np.int64).reshape(-1, 3)
    return sorted(set((q[:, 0] << 8 | q[:, 1] << 4 | q[:, 2]).tolist()))


def sample_colour(rgb, col, row, radius):
    """Median colour of the (2*radius+1) square around a pixel, so one noisy pixel does not set the colour."""
    h, w = rgb.shape[:2]
    patch = rgb[max(0, row - radius):min(h, row + radius + 1), max(0, col - radius):min(w, col + radius + 1)]
    return tuple(int(v) for v in np.median(patch.reshape(-1, 3), axis=0))


def _lab(rgb):
    """RGB uint8 array (..., 3) -> CIE Lab (L 0-100), float32.  Distances in Lab follow perceived colour difference,
    which RGB distances do not (pale mauve and grey-white are close in RGB, clearly different in Lab)."""
    arr = np.asarray(rgb, dtype=np.uint8).reshape(-1, 1, 3)
    return cv2.cvtColor(arr.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab).reshape(-1, 3)


def build_table(background, chromatophore):
    """16x16x16 uint8 lookup table: 0 where a colour is closest to a Background click, 1 where closest to a
    Chromatophore click (closest = smallest distance in Lab).  Needs at least one of each."""
    if not background or not chromatophore:
        raise ValueError('Click at least one background and one chromatophore.')
    centres = _lab(list(background) + list(chromatophore))
    is_background = np.array([True] * len(background) + [False] * len(chromatophore))
    g = (np.arange(16) * 16 + 8).astype(np.uint8)               # the middle of each of the 16 colour steps
    bins = _lab(np.stack(np.meshgrid(g, g, g, indexing='ij'), axis=-1))
    nearest = ((bins[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
    return np.where(is_background[nearest], 0, 1).astype(np.uint8).reshape(16, 16, 16)


def suggest_clicks(rgb, groups=8, tolerance=14.0, per_group=2, seed=0):
    """A default set of clicks, chosen from the frame's own colours.  The pixel colours are grouped by k-means (in
    Lab); the biggest group is the background, and any group within `tolerance` (Lab distance) of it is another shade
    of background (glare, haze, a halo); every other group is chromatophore.  Each group gets `per_group` clicks, on
    pixels well inside that group's colour.  Returns [{'kind', 'x', 'y'}] in the coordinates of `rgb`."""
    h, w = rgb.shape[:2]
    lab = _lab(rgb)
    rng = np.random.default_rng(seed)
    sample = lab[rng.choice(len(lab), size=min(len(lab), 80000), replace=False)]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.5)
    cv2.setRNGSeed(int(seed))              # cv2.kmeans draws its start centres from OpenCV's own random generator: without this each call differs
    _, _, centres = cv2.kmeans(sample, int(groups), None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    dist = ((lab[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    assign = dist.argmin(axis=1)
    sizes = np.bincount(assign, minlength=len(centres))
    biggest = int(sizes.argmax())
    out = []
    for c in np.argsort(-sizes):
        if sizes[c] < 0.0003 * len(lab):                       # a handful of pixels: noise
            continue
        kind = KINDS[0] if np.linalg.norm(centres[c] - centres[biggest]) <= tolerance else KINDS[1]
        mask = (assign == c).reshape(h, w).astype(np.uint8)
        inner = cv2.erode(mask, np.ones((5, 5), np.uint8))      # keep pixels with a same-group neighbourhood
        if inner.sum() < per_group:
            inner = cv2.erode(mask, np.ones((3, 3), np.uint8))
        if inner.sum() < per_group:
            inner = mask
        ys, xs = np.nonzero(inner)
        d = dist.reshape(h, w, -1)[ys, xs, c]
        best = np.argsort(d)[:60]
        picks = [best[0]]
        while len(picks) < per_group and len(best) > len(picks):   # the next click: far from the ones already taken
            far = [(min((xs[b] - xs[p]) ** 2 + (ys[b] - ys[p]) ** 2 for p in picks), b) for b in best if b not in picks]
            picks.append(max(far)[1])
        for b in picks:
            out.append({'kind': kind, 'x': int(xs[b]), 'y': int(ys[b]), 'group': int(c), 'share': float(sizes[c] / len(lab))})
    return out


def classify(rgb, table):
    """Class (0 or 1) of every pixel of an RGB image, the way CHROMAS applies a table (segment_image_with_lookup)."""
    q = (rgb >> 4).astype(np.uint16)
    return table.reshape(-1)[q[..., 0] << 8 | q[..., 1] << 4 | q[..., 2]]


# Pale chromatophore edges: an expanded yellow or orange chromatophore spreads as thin, pale pigment that a table made
# from clicks on its centre does not count.  Colours that are warm (yellowish, not the blue-white background), lie just
# beside pixels the table counts, and are (almost) never seen in clear background, are added as chromatophore.
# Warmth is Lab b* (yellow +, blue -), not hue: where the pale edge fades into the background its saturation is only
# 5-30 and its hue is unreliable, so a hue/saturation test (hue 5-30, saturation >= 45) caught 0.2% of it.  On FASTEC
# 000026 the clear background stays below b* -6 and b* > -2 adds 50 colours: the yellows' largest areas grew by a
# median 33% (up to 64%), touching none of the clear background.
PALE_MIN_WARMTH = -2.0      # default; [chromas] pale_min_warmth in config.defaults.toml overrides it (cb.settings)
PALE_NEAR_PX = 7            # within this many pixels of pigment the table already counts
PALE_FAR_PX = 15            # 'clear background': further than this from any pigment or coloured pixel
PALE_SHARE = 0.9            # a colour is added only if at least this share of its pixels are such edges
PALE_FRAMES = 24            # frames sampled across the video
PALE_STRAY_WARN = 0.5       # warn when the added colours count more than this % of the frame away from all pigment


def _warmth(bgr):
    """Lab b* of every pixel (OpenCV's 0-255 scale minus 128): above 0 yellowish, below 0 bluish."""
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 2].astype(np.int16) - 128


def pale_min_warmth():
    """The warmth a missed pixel needs to count as pale pigment: [chromas] pale_min_warmth, else PALE_MIN_WARMTH."""
    try:
        return float(cb.settings().get('pale_min_warmth', PALE_MIN_WARMTH))
    except Exception:
        return PALE_MIN_WARMTH


_FRAME_CACHE = {'key': None, 'frames': None}
_FRAME_LOCK = threading.Lock()


def _warm_frames(video):
    """Read the frames the pale edge search uses into the cache (background thread at Load video), so the search
    that starts after the first clicks is quick.  Errors are left for the search itself to report."""
    try:
        sampled_frames(video)
    except Exception:
        pass


def sampled_frames(video, n_frames=PALE_FRAMES):
    """[(colour index of every pixel (uint16, as classify uses it), Lab b* warmth (int16)), ...] for n_frames frames
    spread over the video.  Reading them (jumping through the video) is most of a pale-edge search, so the frames of
    the last video searched are kept in memory (about 3 bytes per pixel per frame: ~100 MB for 24 frames of
    1350 x 1076) until another video is searched or the file changes."""
    with _READ_LOCK:            # one reader at a time: a search started while Load video's read runs waits for it
        return _sampled_frames(video, n_frames)


_READ_LOCK = threading.Lock()


def _sampled_frames(video, n_frames):
    p = Path(str(video))
    st = p.stat()
    key = (str(p.resolve()), st.st_mtime_ns, st.st_size, int(n_frames))
    with _FRAME_LOCK:
        if _FRAME_CACHE['key'] == key:
            return _FRAME_CACHE['frames']
    cap = cv2.VideoCapture(str(p))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for f in np.linspace(0, max(total - 1, 0), n_frames).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, bgr = cap.read()
        if not ok:
            continue
        q = (cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) >> 4).astype(np.uint16)
        frames.append((q[..., 0] << 8 | q[..., 1] << 4 | q[..., 2], _warmth(bgr)))
    cap.release()
    with _FRAME_LOCK:
        _FRAME_CACHE['key'], _FRAME_CACHE['frames'] = key, frames
    return frames


def pale_edge_bins(video, table, n_frames=PALE_FRAMES, min_share=PALE_SHARE, min_warmth=None):
    """(flat indices of the 16x16x16 colours to add, report) for a table on a video: the warm (yellow-orange) colours
    found next to counted pigment but not counted themselves, kept only when they (almost) never occur in clear
    background.  min_warmth: Lab b* a pixel needs (None = pale_min_warmth()).  The report also gives it.
    The report: frames sampled, colours added, edge pixels gained and background pixels that the added colours cover
    (count and share)."""
    flat = np.asarray(table).reshape(-1)
    min_warmth = pale_min_warmth() if min_warmth is None else float(min_warmth)
    edge, clear = np.zeros(4096), np.zeros(4096)
    near_k = np.ones((2 * PALE_NEAR_PX + 1,) * 2, np.uint8)
    far_k = np.ones((2 * PALE_FAR_PX + 1,) * 2, np.uint8)
    frames = sampled_frames(video, n_frames)
    for k, warmth in frames:
        counted = flat[k] > 0
        coloured = warmth > min_warmth
        missed = coloured & ~counted & (cv2.dilate(counted.astype(np.uint8), near_k) > 0)
        background = cv2.dilate((counted | coloured).astype(np.uint8), far_k) == 0
        edge += np.bincount(k[missed], minlength=4096)
        clear += np.bincount(k[background], minlength=4096)
    sampled = len(frames)
    cand = np.where((edge > 0) & (flat == 0))[0]
    add = cand[edge[cand] / (edge[cand] + clear[cand]) >= min_share]
    # stray: pixels the added colours count away from any pigment the table counts (further than PALE_FAR_PX).  The
    # share test above cannot see a flood: once the warmth is as low as the background's own, little 'clear
    # background' is left to test against, so it is measured here directly (on FASTEC 000160: 0% at -10, 6% at -12)
    is_add = np.zeros(4096, bool)
    is_add[add] = True
    stray = total = 0
    for k, _ in frames:
        counted = flat[k] > 0
        far = cv2.dilate(counted.astype(np.uint8), far_k) == 0
        stray += int((is_add[k] & far).sum())
        total += k.size
    report = {'frames': sampled, 'colours_added': int(len(add)), 'edge_px_gained': int(edge[add].sum()),
              'edge_px_missed': int(edge[cand].sum()), 'background_px': int(clear[add].sum()),
              'background_share_pct': round(100.0 * float(clear[add].sum()) / max(float(clear.sum()), 1.0), 4),
              'min_warmth': min_warmth, 'stray_pct': round(100.0 * stray / max(total, 1), 3)}
    return add, report


def with_pale_edges(table, bins):
    """The table with the colours `bins` (from pale_edge_bins) counted as chromatophore (class 1); colours the table
    already counts keep their class."""
    out = np.asarray(table, dtype=np.uint8).copy().reshape(-1)
    bins = np.asarray(bins, dtype=np.int64)
    out[bins[out[bins] == 0]] = 1
    return out.reshape(16, 16, 16)


def outline(mask, thickness=1):
    """Boundary pixels of a boolean mask (as a boolean array)."""
    m = mask.astype(np.uint8)
    edge = m - cv2.erode(m, np.ones((3, 3), np.uint8))
    if thickness > 1:
        edge = cv2.dilate(edge, np.ones((thickness, thickness), np.uint8))
    return edge.astype(bool)


PALE_SHOWN = (0, 190, 255)     # preview colour of the pixels that only the added pale edge colours count


def preview_image(rgb, table, view, clicked_table=None):
    """The right-hand picture: the frame with the result of the table drawn on it.  With clicked_table (the table from
    the clicks alone, when pale edges were added), the pixels only the pale edge colours count are shown in cyan."""
    if table is None:
        return rgb
    cls = classify(rgb, table)
    pale = (cls > 0) & (classify(rgb, clicked_table) == 0) if clicked_table is not None else None
    if view == VIEWS[0]:                                        # chromatophore pixels in magenta, pale edges in cyan
        out = rgb.astype(np.float32)
        out[cls > 0] = 0.4 * out[cls > 0] + 0.6 * np.array([255, 0, 255], np.float32)
        if pale is not None:
            out[pale] = 0.2 * out[pale] + 0.8 * np.array(PALE_SHOWN, np.float32)
        return out.astype(np.uint8)
    if view == VIEWS[1]:                                        # what CHROMAS draws: the outline of class 0
        out = rgb.copy()
        out[outline(cls == 0, 2)] = (0, 255, 0)
        return out
    out = np.empty_like(rgb)                                    # the two classes as flat colours
    out[cls == 0] = (225, 235, 245)
    out[cls > 0] = (70, 20, 90)
    if pale is not None:
        out[pale] = PALE_SHOWN
    return out


def save_table(path, table, pale=None):
    """Write a table in the form CHROMAS reads (it loads `weights` and `color_space`).  pale: (used, warmth, colours)
    of Add pale edges, kept in the same file (CHROMAS ignores the extra entries) so the table always says how it was
    made: it is copied to the dataset's export folder after the run and shown in the Datasets table."""
    extra = {}
    if pale is not None:
        used, warmth, n = pale
        extra = dict(pale_edges=np.array(bool(used)), pale_warmth=np.array(float(warmth)), pale_colours=np.array(int(n)))
    np.savez(str(path), weights=table, color_space=np.array('RGB'), **extra)


# ── the dashboard part ───────────────────────────────────────────────────────────────────────────
class ColourPicker(param.Parameterized):
    """`video_in` is the form's video box; `on_run(table_path)` starts CHROMAS with the saved table and returns an
    error message, or None when the run started."""
    version = param.Integer(0)                                  # changes whenever the frame or the clicks change

    def __init__(self, video_in, on_run, name_in=None, **kw):
        super().__init__(**kw)
        self.video_in, self.on_run, self.name_in = video_in, on_run, name_in      # name_in: the form's dataset name box
        self.clicks = []                                        # dicts: kind, time, x, y, rgb
        self.frame = None
        self.table = None
        self.clicked_table = None                               # the table from the clicks alone (no pale edges)
        self.pale_bins = None                                   # pale edge colours added with the button (or None)
        self._tap = None
        # live slider: a background thread reads the newest slider position from a video kept open; frames are shown
        # on the server's own thread, one at a time, so positions passed while one is on its way are skipped
        self._doc = pn.state.curdoc
        self._live = {'want': None, 'running': False, 'cap': None, 'path': None, 'shown': threading.Event()}
        self._live_lock = threading.Lock()

        self.load_btn = pn.widgets.Button(name='Load video', button_type='primary', width=130,
                                          css_classes=['gl-fit-anchor'])   # the pictures are sized so that this button and the run button both fit on screen
        self.slider = pn.widgets.FloatSlider(name='Frame time (s)', start=0, end=1, step=0.04, value=0, width=520,
                                             disabled=True)
        self.kind = pn.widgets.RadioButtonGroup(name='Next click is', options=list(KINDS), value=KINDS[0],
                                                button_type='success', width=300)
        self.radius = pn.widgets.IntSlider(name='Colour from a square of (2 x radius + 1) pixels', start=0, end=8,
                                           value=2, width=300)
        self.view = pn.widgets.RadioButtonGroup(name='Preview', options=list(VIEWS), value=VIEWS[0], width=640)
        self.suggest_btn = pn.widgets.Button(name='Suggest colours (replaces clicks)', width=240)
        self.groups = pn.widgets.IntSlider(name='Colour groups', start=4, end=14, value=8, width=180)
        self.tolerance = pn.widgets.FloatSlider(name='Background tolerance', start=4, end=30, step=1, value=14, width=200)
        self.prev_btn = pn.widgets.Button(name='\u25c0 Previous suggestion', width=200, disabled=True)
        self.next_btn = pn.widgets.Button(name='Next suggestion \u25b6', width=200, disabled=True)
        self.hist_label = pn.pane.Markdown('', width=600)
        self.hist, self.hist_i = [], -1         # suggestions tried on the frame, so you can go back and forth between them
        self.undo_btn = pn.widgets.Button(name='Undo last click', width=130)
        self.remove_btn = pn.widgets.Button(name='Remove ticked', width=130)
        self.clear_btn = pn.widgets.Button(name='Clear all', width=100)
        self.list = pn.widgets.Tabulator(self._clicks_df(), theme='midnight', show_index=False, disabled=True,
                                         selectable='checkbox', height=CLICK_LIST_HEIGHT, width=SIDE_WIDTH - 20)
        self.msg = pn.pane.Alert('', alert_type='info', visible=False, sizing_mode='stretch_width')
        self.stats = pn.pane.Markdown('', width=SIDE_WIDTH - 20)
        self.run_btn = pn.widgets.Button(name='Use these colours and run CHROMAS', button_type='primary', disabled=True,
                                         width=300, css_classes=['gl-fit-anchor-bottom'])   # on screen with Load video
        # one tick box beside the pictures: ticked = the pale edge colours are found and added (cyan in the preview);
        # unticked = taken out again.  Ticked by default: the search starts by itself once there is a Background and a
        # Chromatophore click.  _pale_quiet: set while the code itself changes the box, so no search starts
        self.pale_box = pn.widgets.Checkbox(name='Add pale edges (yellow, orange chromatophores)', value=True,
                                            width=360, margin=(8, 10, 0, 10))
        self._pale_quiet = False
        self._pale_searching = False
        # how warm (Lab b*) a missed colour must be to count as pale pigment: starts at [chromas] pale_min_warmth;
        # moving it looks again (on release).  Higher = stricter (less haze), lower = fainter rims (background below ~-5)
        self.pale_warmth = pn.widgets.FloatSlider(name='Pale edge warmth, Lab b* above (higher = stricter)',
                                                  start=-20.0, end=20.0, step=0.5, value=pale_min_warmth(),
                                                  width=SIDE_WIDTH - 60, margin=(0, 10, 0, 30))
        self.pale_note = pn.pane.Markdown('', width=SIDE_WIDTH - 20)
        # replace a dataset of the same name (off by default; unticks itself after each run)
        self.overwrite_box = pn.widgets.Checkbox(name='Overwrite a dataset of the same name (old CHROMAS result goes to '
                                                 'the trash)', value=False, width=SIDE_WIDTH - 20)
        self.plot = pn.Column(pn.pane.Markdown('*Choose or type the video in the Video box above, then press **Load video**.*'))

        self.load_btn.on_click(self._load)
        self.suggest_btn.on_click(lambda _: self._suggest())
        self.prev_btn.on_click(self._prev)
        self.next_btn.on_click(self._next)
        self.slider.param.watch(self._on_slider, 'value')
        self.undo_btn.on_click(self._undo)
        self.remove_btn.on_click(self._remove)
        self.clear_btn.on_click(self._clear)
        self.run_btn.on_click(self._run)
        self.pale_box.param.watch(self._pale_ticked, 'value')
        self.pale_warmth.param.watch(self._pale_warmth_moved, 'value_throttled')
        self.view.param.watch(lambda *_: self._touch(), 'value')
        self.list.param.watch(lambda *_: self._touch(), 'selection')     # ticking a row rings that click on the frame

        self.panel = pn.Column(
            pn.pane.Markdown(
                '**Click the colours yourself, check the preview, then run.**\n\n'
                '1. Press **Load video**.\n'
                '2. Either click on the frame on the left (**Background** first, then **Chromatophore**), or press '
                '**Suggest colours** (it replaces your clicks): the frame\'s colours are sorted into groups; the biggest '
                'group is the background, groups close to it (glare, haze, a halo) are more background, and the rest '
                'are chromatophore.\n'
                '3. Check the picture on the right, which shows the result. Correct it by clicking on the frame on the '
                'left:\n'
                '    - **Background** wherever chromatophore colour has spread into the background;\n'
                '    - **Chromatophore** on any pigment that is missing, in its dark centre, not its soft edge.\n'
                '4. Move the slider to check other frames before you run: the table is made from the colours, wherever '
                'they were clicked.\n'
                '5. Yellow and orange chromatophores spread as thin, pale pigment when they expand, which clicks on '
                'their centres can miss (their area then stops growing too early). **Add pale edges** beside the '
                'pictures (ticked by default) adds those colours and the preview shows them in **cyan**. Check a frame where the '
                'yellow chromatophores are expanded. The run uses exactly the colours the preview shows: pale edges '
                'are included only while the box is ticked.\n\n'
                '**Suggest colours settings:** more **Colour groups** finds finer colours; a higher **Background '
                'tolerance** counts more of the groups as background.', sizing_mode='stretch_width', max_width=900),
            # compact: Load video and the run button fit on one screen with the pictures (plot_tools fits their size);
            # the clicks, pale edges and the run button sit beside the pictures, where a height-limited pair leaves room
            pn.Row(self.load_btn, self.slider),
            pn.Row(self.suggest_btn, self.groups, self.tolerance, self.prev_btn, self.next_btn, self.hist_label),
            pn.Row(self.kind, pn.Spacer(width=20), self.radius, self.view),
            self.msg,
            # gl-fit-row / gl-fit-side: the page script sizes the pictures to the row's width less the side column
            pn.Row(self.plot,
                   pn.Column(pn.Spacer(height=SIDE_TOP),           # level with the top of the pictures (under the toolbar)
                             self.pale_box, self.pale_warmth, self.pale_note, self.stats,
                             pn.Row(self.undo_btn, self.remove_btn, self.clear_btn),
                             self.list, self.run_btn, self.overwrite_box, width=SIDE_WIDTH, css_classes=['gl-fit-side']),
                   sizing_mode='stretch_width', css_classes=['gl-fit-row']),
            sizing_mode='stretch_width')

    # clicks ----------------------------------------------------------------------------------
    def _clicks_df(self):
        rows = [(i + 1, c['kind'], c.get('by', 'you'), round(c['time'], 2), c['x'], c['y'], *c['rgb'])
                for i, c in enumerate(self.clicks)]
        return pd.DataFrame(rows, columns=['#', 'kind', 'by', 'time (s)', 'x', 'y', 'R', 'G', 'B'])

    def _on_tap(self, x, y):
        if self.frame is None or x is None or y is None:
            return
        w, h = self.frame['width'], self.frame['height']
        col, row = int(np.clip(x, 0, w - 1)), int(np.clip(h - y, 0, h - 1))      # y points up in the plot
        click = {'kind': self.kind.value, 'time': self.frame['time'], 'x': col, 'y': row, 'by': 'you',
                 'rgb': sample_colour(self.frame['rgb'], col, row, self.radius.value)}
        if click['kind'] == KINDS[0]:                           # your Background clicks win over pale edges there
            click['square_bins'] = square_bins(self.frame['rgb'], col, row)
        self.clicks.append(click)
        self._changed()

    def _undo(self, _):
        if self.clicks:
            self.clicks.pop()
            self._changed()

    def _remove(self, _):
        drop = set(self.list.selection)
        if drop:
            self.clicks = [c for i, c in enumerate(self.clicks) if i not in drop]
            self.list.selection = []
            self._changed()

    def _clear(self, _):
        self.clicks = []
        self.list.selection = []
        self._changed()

    def _changed(self):
        bg = [c['rgb'] for c in self.clicks if c['kind'] == KINDS[0]]
        ch = [c['rgb'] for c in self.clicks if c['kind'] == KINDS[1]]
        self.table = build_table(bg, ch) if bg and ch else None
        self.clicked_table = self.table
        active = self._pale_active()
        if self.table is not None and len(active):
            self.table = with_pale_edges(self.table, active)
        self._pale_note_update()
        self.list.value = self._clicks_df()
        self.run_btn.disabled = self.table is None or self._pale_searching
        self._touch()
        # box ticked (the default) and nothing found yet for these clicks: look now, once the clicks make a table
        if self.pale_box.value and self.pale_bins is None and not self._pale_searching and self.frame is not None:
            if self.clicked_table is not None:
                self._add_pale(None)
            else:
                self.pale_note.object = ('*Pale edges are looked for once there is at least one Background and one '
                                         'Chromatophore click.*')

    def _pale_excluded(self):
        """The pale colours your own Background clicks took out (colours in the square around each click)."""
        out = set()
        for c in self.clicks:
            if c['kind'] == KINDS[0] and c.get('by') == 'you':
                out.update(c.get('square_bins', ()))
        return out

    def _pale_active(self):
        """The pale edge colours in use: those found by the search, less the ones your Background clicks took out."""
        if self.pale_bins is None or not len(self.pale_bins):
            return np.array([], dtype=np.int64)
        excluded = self._pale_excluded()
        return np.array([b for b in np.asarray(self.pale_bins).tolist() if b not in excluded], dtype=np.int64)

    def _pale_note_update(self):
        """The search's report, plus how many of its colours your Background clicks took out."""
        base = getattr(self, '_pale_report', '')
        if not base or self.pale_bins is None:
            return
        n_out = len(self.pale_bins) - len(self._pale_active())
        self.pale_note.object = base + (f' **{n_out} left out** where you clicked Background.' if n_out else '')

    def _touch(self):
        self._update_stats()
        self.version += 1

    def _update_stats(self):
        nb = sum(c['kind'] == KINDS[0] for c in self.clicks)
        nc = len(self.clicks) - nb
        text = f'{nb} background and {nc} chromatophore clicks.'
        if self.frame is not None and self.table is not None:
            pct = 100.0 * float((classify(self.frame['small'], self.table) > 0).mean())
            text += f' On this frame **{pct:.1f}%** of the pixels are chromatophore (class > 0).'
            if pct < 0.2:
                text += ' Far too little: CHROMAS would find no chromatophores.'
            elif pct > cb.LOOKUP_SANE_LIMIT:
                text += ' Far too much: the chromatophores would merge into huge patches. Is some background marked as chromatophore?'
        elif self.frame is not None:
            text += ' The preview starts when there is at least one of each.'
        self.stats.object = text

    # frame -----------------------------------------------------------------------------------
    def _show(self, text, kind='info'):
        self.msg.object, self.msg.alert_type, self.msg.visible = text, kind, bool(text)

    def _load(self, _):
        try:
            self.frame = read_frame(self.video_in.value.strip(), self.slider.value)
        except Exception as exc:
            self._show(f'Could not load the video: {exc}', 'danger')
            return
        self._show('')
        if getattr(self, '_pale_video', None) != self.frame['path']:
            # pale edges found for another video (or a search for it still running): forget them; a ticked box looks
            # again for this video once there are clicks
            self._pale_job = getattr(self, '_pale_job', 0) + 1
            self._pale_searching = False
            self.pale_bins, self.pale_note.object, self._pale_report = None, '', ''
            self._pale_video = self.frame['path']
            if self.pale_box.value:                             # read the frames the search needs now, while you click
                threading.Thread(target=_warm_frames, args=(self.frame['path'],), daemon=True).start()
        f = self.frame
        self.slider.disabled = False
        self.slider.end = max(f['duration'] - 1.0 / f['fps'], 0.1)
        self.slider.step = round(1.0 / f['fps'], 4)
        self._build_plot()
        self._changed()
        if not self.clicks:
            self._show('Click the frame on the left: **Background** first, then at least one **Chromatophore**, and the '
                       'preview appears. Or press **Suggest colours** to start from colours found in the frame '
                       '(it replaces any clicks you have made).', 'info')

    def _keep_clicks(self):
        """Store the clicks as they are now (with your own changes) in the suggestion being shown."""
        if 0 <= self.hist_i < len(self.hist):
            self.hist[self.hist_i]['clicks'] = [dict(c) for c in self.clicks]

    def _hist_update(self):
        n = len(self.hist)
        self.prev_btn.disabled = self.hist_i <= 0
        self.next_btn.disabled = self.frame is None
        if 0 <= self.hist_i < n:
            e = self.hist[self.hist_i]
            self.hist_label.object = (f'**Suggestion {self.hist_i + 1} of {n}** (seed {e["seed"]}, {e["groups"]} colour groups, '
                                      f'background tolerance {e["tolerance"]:g}). Your own clicks on it are kept when you move '
                                      'away and come back.')
        else:
            self.hist_label.object = ''

    def _goto(self, i):
        self._keep_clicks()
        self.hist_i = i
        e = self.hist[i]
        self.clicks = [dict(c) for c in e['clicks']]
        self.groups.value, self.tolerance.value = e['groups'], e['tolerance']
        self.list.selection = []
        self._changed()
        self._hist_update()

    def _prev(self, _):
        if self.hist_i > 0:
            self._goto(self.hist_i - 1)

    def _next(self, _):
        if self.frame is None:
            return
        if self.hist_i < len(self.hist) - 1:
            self._goto(self.hist_i + 1)
        else:                                   # at the newest one: try another, with a new random start
            self._suggest(seed=int(np.random.default_rng().integers(1, 1_000_000)), new_history=False)

    def _suggest(self, seed=0, new_history=True):
        """Replace the clicks with a default chosen from the colours of the frame shown.  The same seed, groups and
        tolerance always give the same clicks; 'Next suggestion' tries another seed and keeps the earlier ones."""
        if self.frame is None:
            self._show('Press **Load video** first: colours are suggested from the frame that is shown.', 'warning')
            return
        f = self.frame
        small = f['small']
        scale = f['width'] / small.shape[1]
        try:
            picks = suggest_clicks(small, self.groups.value, self.tolerance.value, seed=seed)
        except Exception as exc:
            self._show(f'Could not suggest colours: {exc}', 'danger')
            return
        self._keep_clicks()
        self.clicks = []
        for p in picks:
            col = min(int(p['x'] * scale), f['width'] - 1)
            row = min(int(p['y'] * scale), f['height'] - 1)
            self.clicks.append({'kind': p['kind'], 'time': f['time'], 'x': col, 'y': row, 'by': 'auto',
                                'rgb': sample_colour(f['rgb'], col, row, self.radius.value)})
        self.list.selection = []
        entry = {'seed': seed, 'groups': int(self.groups.value), 'tolerance': float(self.tolerance.value),
                 'clicks': [dict(c) for c in self.clicks]}
        if new_history:
            self.hist, self.hist_i = [entry], 0
        else:
            self.hist.append(entry)
            self.hist_i = len(self.hist) - 1
        nb = sum(c['kind'] == KINDS[0] for c in self.clicks)
        self._show(f'Suggested {nb} background and {len(self.clicks) - nb} chromatophore clicks from the colours of this '
                   'frame. Check the preview and correct it with your own clicks, or press **Next suggestion** to try another '
                   'start (**Previous suggestion** goes back to the earlier ones).', 'info')
        self._changed()
        self._hist_update()

    def _on_slider(self, event):
        """The frame follows the slider while it is dragged (see _live_loop)."""
        if self.frame is None or self.slider.disabled:
            return
        if self._doc is None:                                   # no server session: read it here
            try:
                self.frame = read_frame(self.frame['path'], event.new)
            except Exception as exc:
                self._show(f'Could not read that frame: {exc}', 'danger')
                return
            self._show('')
            self._touch()
            return
        with self._live_lock:
            self._live['want'] = event.new
            if self._live['running']:
                return
            self._live['running'] = True
        threading.Thread(target=self._live_loop, daemon=True).start()

    def _live_loop(self):
        live = self._live
        while True:
            with self._live_lock:
                t, live['want'] = live['want'], None
                if t is None:
                    live['running'] = False
                    return
            path = self.frame['path']
            try:
                if live['path'] != path or live['cap'] is None:
                    if live['cap'] is not None:
                        live['cap'].release()
                    live['cap'], live['path'] = cv2.VideoCapture(str(path)), path
                frame = frame_from_capture(live['cap'], path, t)
            except Exception as exc:
                self._doc.add_next_tick_callback(partial(self._show, f'Could not read that frame: {exc}', 'danger'))
                continue
            live['shown'].clear()
            self._doc.add_next_tick_callback(partial(self._show_live, frame))
            live['shown'].wait(timeout=2.0)                     # one frame at a time

    def _show_live(self, frame):
        try:
            self.frame = frame
            self._show('')
            self._touch()
        finally:
            self._live['shown'].set()

    # plot ------------------------------------------------------------------------------------
    def _rgb(self, img):
        f = self.frame
        # hv.RGB draws the array's first row at the top, like the video itself; y points up in the plot, so the pixel
        # row of a point at height y is height - y (as _on_tap and the click rings use).  No flipud: it turned the
        # frame upside down, so a click sampled the colour of the mirror-image spot.
        return hv.RGB(img, bounds=(0, 0, f['width'], f['height']), kdims=['x', 'y'])

    def _build_plot(self):
        f = self.frame
        # the two pictures get an explicit frame size with the frame's shape; the page script (plot_tools.fit_pair_hook
        # / FULLSCREEN_FIT_JS) sets it to half the page width each, and the pane has no fixed height, so there is no
        # blank band under them.  Not Bokeh's responsive 'scale_both': in Edge it left them at their minimum size.
        # The script guards against the scrollbar feedback that once froze the browser.  Full screen fills the screen.
        ratio = f['height'] / max(f['width'], 1)
        pane_opts = dict(frame_width=PICTURE_WIDTH, frame_height=int(round(PICTURE_WIDTH * ratio)), xaxis=None, yaxis=None,
                         border=1,                     # thin border: the two pictures sit close together
                         active_tools=['wheel_zoom'], tools=['wheel_zoom', 'pan', 'reset'], toolbar='above',
                         hooks=[plot_tools.fit_pair_hook(ratio)])
        stream = hv.streams.Params(self, ['version'])

        def left(version):
            return self._rgb(self.frame['small']).opts(title='Click here', **pane_opts)

        def marks(version):
            t = self.frame['time']
            h = self.frame['height']
            ticked = set(self.list.selection)
            rows = [(c['x'], h - c['y'], i + 1, c['kind'], c.get('by', 'you'), i in ticked) for i, c in enumerate(self.clicks)
                    if abs(c['time'] - t) < 1e-6]
            df = pd.DataFrame(rows, columns=['x', 'y', 'n', 'kind', 'by', 'ticked'])
            colours = hv.dim('kind').categorize(EDGE_COLOUR)
            rings = hv.Points(df, ['x', 'y'], ['n', 'kind', 'by']).opts(
                size=11, fill_alpha=0, line_width=3, marker='circle', color=colours, line_color=colours,
                tools=['hover'], hover_tooltips=[('click', '@n'), ('kind', '@kind'), ('set by', '@by')])
            numbers = hv.Labels(df, ['x', 'y'], 'n').opts(text_font_size='9pt', text_color='#222222', text_align='left',
                                                          xoffset=int(0.012 * self.frame['width']), yoffset=0)
            layers = rings * numbers
            if df['ticked'].any():                                  # ticked rows of the list: a big gold ring on the frame
                layers = layers * hv.Points(df[df['ticked']], ['x', 'y']).opts(
                    size=26, fill_alpha=0, line_width=4, line_color='#ffb000', marker='circle', tools=[])
            return layers

        def right(version):
            pale = self.clicked_table if self.pale_bins is not None and len(self.pale_bins) else None
            return self._rgb(preview_image(self.frame['small'], self.table, self.view.value, pale)).opts(
                title='Preview: ' + self.view.value, **pane_opts)

        left_map = hv.DynamicMap(left, streams=[stream])
        self._tap = hv.streams.Tap(source=left_map)
        self._tap.add_subscriber(self._on_tap)
        layout = (left_map * hv.DynamicMap(marks, streams=[stream])) + hv.DynamicMap(right, streams=[stream])
        # the pair keeps its own size (no stretching), so the two pictures sit side by side with no gap between them
        self.plot[:] = [pn.pane.HoloViews(layout.opts(shared_axes=True), linked_axes=True)]

    # pale edges ------------------------------------------------------------------------------
    def _set_pale_box(self, value):
        """Tick or untick the box without starting (or undoing) a search."""
        self._pale_quiet = True
        try:
            self.pale_box.value = value
        finally:
            self._pale_quiet = False

    def _pale_ticked(self, event):
        if self._pale_quiet:
            return
        if event.new:
            self._add_pale(None)
        else:
            self._remove_pale(None)

    def _add_pale(self, _):
        if self.clicked_table is None or self.frame is None:
            self.pale_note.object = ('*Pale edges are looked for once there is at least one Background and one '
                                     'Chromatophore click.*')
            return
        self._pale_searching = True                             # set first: _changed() below must not start another
        self.pale_bins, self._pale_report = None, ''
        self._changed()                                         # the table from the clicks alone
        path, table = self.frame['path'], self.table
        first = _FRAME_CACHE['key'] is None or _FRAME_CACHE['key'][0] != str(Path(str(path)).resolve())
        self.run_btn.disabled = True                            # while it looks (unticking the box cancels it)
        self.pale_note.object = ('⏳ *Looking for pale edges' + (' (reading 24 frames of the video; the first search '
                                 'takes a while)...*' if first else '...*'))
        self._pale_job = job = getattr(self, '_pale_job', 0) + 1
        if self._doc is None:                                   # no server session (tests): search here
            self._pale_search(job, path, table)
            return
        threading.Thread(target=self._pale_search, args=(job, path, table), daemon=True).start()

    def _pale_warmth_moved(self, _):
        """A new warmth: look again with it (box ticked and clicks there); unticked, it is used when ticked."""
        if self.pale_box.value and self.clicked_table is not None and self.frame is not None:
            self._pale_job = getattr(self, '_pale_job', 0) + 1  # a search with the old warmth is ignored when it ends
            self._pale_searching = False
            self._add_pale(None)

    def _pale_search(self, job, path, table):
        """Background thread: the search, then its result is shown on the server's own thread."""
        try:
            result = pale_edge_bins(path, table, min_warmth=self.pale_warmth.value)
        except Exception as exc:
            result = exc
        if self._doc is None:
            self._pale_found(job, path, result)
        else:
            self._doc.add_next_tick_callback(partial(self._pale_found, job, path, result))

    def _pale_found(self, job, path, result):
        if job != getattr(self, '_pale_job', 0) or not self.pale_box.value:
            return                                              # unticked, or a newer search started, meanwhile
        self._pale_searching = False
        if isinstance(result, Exception):
            self.pale_note.object = f'Could not look for pale edges: {result}'
            self._set_pale_box(False)
            self._changed()
            return
        bins, rep = result
        self.pale_bins, self._pale_video = bins, path
        self._changed()
        if not len(bins):
            self._pale_report = ''
            self.pale_note.object = f'No pale edges missing ({rep["frames"]} frames checked).'
            return
        warn = ''
        if rep['stray_pct'] >= PALE_STRAY_WARN:
            warn = (f'⚠️ **Background is coming in:** these colours also count {rep["stray_pct"]:.1f}% of the frame away '
                    'from any chromatophore. Raise the warmth until this warning goes. ')
        self._pale_report = warn + (
            f'**Added {rep["colours_added"]} pale colour{"s" if rep["colours_added"] != 1 else ""}** (b\\* above {rep["min_warmth"]:g}): '
            f'{rep["edge_px_gained"]:,} pale-edge pixels ({100 * rep["edge_px_gained"] / max(rep["edge_px_missed"], 1):.0f}% '
            f'of those missed), {rep["background_share_pct"]:g}% of clear background. Cyan in the preview; the run uses them. '
            'Click **Background** on a cyan spot that is not pigment to leave its colours out.')
        self._pale_note_update()

    def _remove_pale(self, _):
        self._pale_job = getattr(self, '_pale_job', 0) + 1     # a search still running is ignored when it ends
        self._pale_searching = False
        self.pale_bins, self.pale_note.object, self._pale_report = None, '', ''
        self._changed()

    # run -------------------------------------------------------------------------------------
    def _run(self, _):
        if self.table is None or self.frame is None:
            return
        try:
            video = cb.find_video(self.video_in.value.strip())
        except Exception as exc:
            self._show(f'{exc}', 'danger')
            return
        if video != self.frame['path']:
            self._show('The Video box now names a different video from the one loaded here. Press **Load video** '
                       'again, or put the loaded video\'s name back.', 'warning')
            return
        # the run uses the table exactly as the preview shows it: pale edges only if added with the button
        n_pale = len(self._pale_active())
        pale_text = (f' Pale edges: the {n_pale} colour{"s" if n_pale != 1 else ""} added with **Add pale edges** are '
                     'included.' if n_pale else ' No pale edges were added (tick **Add pale edges** before running to '
                     'include them).')
        out = cb.settings()['output_dir']
        out.mkdir(parents=True, exist_ok=True)
        candidate = out / '_picker_candidate.npz'                 # checked first, so a bad table is never kept for reuse
        save_table(candidate, self.table)
        problem = cb.lookup_table_problem(candidate, video, self.frame['frame'])
        if problem:
            self._show(problem, 'danger')
            return
        name = self.name_in.value.strip() if self.name_in is not None else ''
        dataset = name or video.stem
        used = cb.dataset_in_use(dataset)
        replaced = ''
        if used and not self.overwrite_box.value:                  # before saving, so that dataset's table is not replaced
            self._show(f'A dataset named "{dataset}" already exists ({"; ".join(used)}). Type a new name in the '
                       f'Dataset name box, for example "{cb.free_dataset_name(dataset)}", tick **Overwrite a dataset of '
                       'the same name** under the run button, or delete the old dataset in the Datasets table first.',
                       'warning')
            return
        if used:
            # overwrite: the same steps as the Datasets table's buttons.  The dashboard copy (database rows, export and
            # Activation folders) is removed; the CHROMAS result goes to the trash, so Restore can bring it back.
            self.overwrite_box.value = False                        # one run only: never carried over to the next
            try:
                cb.remove_dataset(dataset, also_lookup=False, log=lambda *_: None)
                if cb.locate_results().get(dataset, {}).get('where') in ('here', 'archived'):
                    cb.trash_result(dataset, log=lambda *_: None)
            except Exception as exc:
                self._show(f'Could not overwrite "{dataset}": {exc}', 'danger')
                return
            replaced = (f' The old "{dataset}" was taken out of the dashboard and its CHROMAS result moved to the trash '
                        '(Datasets table: Restore CHROMAS result brings it back).')
        final = out / f'{name or video.stem}.lookup_table.npz'      # named after the dataset, so another run's table is not replaced
        save_table(final, self.table, pale=(n_pale > 0, self.pale_warmth.value, n_pale))
        error = self.on_run(final)
        if error:
            self._show(error + replaced, 'warning')
        else:
            self._show(replaced.strip() + (' ' if replaced else '') + f'Started CHROMAS with these colours. They are saved as {final.name}; the next run of this '
                       'video or dataset name reuses them when you press **Run CHROMAS** with lookup.' + pale_text, 'success')
