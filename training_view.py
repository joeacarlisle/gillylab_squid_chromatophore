"""The Training tab: teach CHROMAS to segment the lab's own squid skin (docs/TRAINING_THE_NETWORK.md as buttons).

The random forest and the neural network learn from the same hand-painted frames, so the tab shares the first steps:

    0 before you start        is training worth it; is this computer ready (CHROMAS training patch, supplied network, GPU)
    1 training and test sets  folders under training/ with images/, painted/ and masks/
    2 export frames           chromas_training.export_frames
    3 drafts                  chromas_training.draft_masks (a lookup table's guess, to correct by hand)
    4 paint                   by hand in Microsoft Paint: "Open this frame in Paint" writes the frame with its paint
                              as a red checkerboard (paint_edit.py) and starts Paint; "Bring the paint back" turns
                              the saved picture into painted/<name>.png.  Fiji or any editor also works, on painted/ directly
    5 masks and check         chromas_training.convert_masks + check
    6a random forest          chromas_training.make_crops + `chromas train -m rf`   (chromas_bridge.train_forest)
    6b neural network         `chromas train -m fcn_resnet50 -c 2 --weights ...`     (chromas_bridge.train_network)
    7 score on test frames    chromas_score_segmentation.py: lookup, forests and networks on frames they never saw
    8 use the model           puts it in the Run CHROMAS form of the Datasets tab

The tab shows these as five sections (1 frames, 2 paint, 3 masks, 4 train, 5 score and use, plus setup), with pictures
along the way: the frames a video will give before saving them, the frames of the set, and for one frame the frame, its
paint and its mask.  Videos come only from the CHROMAS data folder and are read where they are: never copied.

CHROMAS itself is not changed: models go to <CHROMAS folder>/training_runs/<name>/, where `chromas train` puts them.
"""
import contextlib
import json
import os
import re
import threading
import time
from pathlib import Path

import cv2
import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn
import section_card as sc

import chromas_bridge as cb
import chromas_training as ct
import dataset_state
import paint_edit as pe
import rf_training_view as rtv

TRAIN_ROOT = rtv.TRAIN_ROOT
DEFAULT_TRAIN, DEFAULT_TEST = 'squid/train', 'squid/test'
DRAFT_TIMES = '.draft_times.json'       # in painted/: when each draft was made, to count the drafts edited since
CROPS_FILE = 'crops.json'                # in the training set's folder: crop squares chosen by hand (centres)
RULES_FILE = 'PAINTING_RULES.md'        # in the set's folder: what counts as a chromatophore, kept with the frames
NO_START = '(ImageNet only: needs far more frames)'
SET_NAME = re.compile(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+')
GALLERY_MAX = 40
_PICS = {}                              # (file, mtime, kind, width) -> JPEG bytes


def _jpg(img, width):
    h, w = img.shape[:2]
    if w > width:
        img = cv2.resize(img, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else b''


def picture(path, kind='frame', width=520, paint=None):
    """JPEG bytes of a training picture, cached by file and time: kind 'frame' (the picture), 'paint' (the frame,
    paler, with the paint layer in red) or 'mask' (the mask: white = chromatophore = 1, black = background = 0)."""
    path = Path(path)
    if not path.exists():
        return None
    extra = paint.stat().st_mtime if paint is not None and paint.exists() else 0
    key = (str(path), path.stat().st_mtime, extra, kind, width)
    if key in _PICS:
        return _PICS[key]
    if kind == 'mask':
        m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if m is None:
            return None
        m = m if m.ndim == 2 else m[..., 0]
        img = cv2.cvtColor(((m > 0) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    else:
        img = cv2.imread(str(path))
        if img is None:
            return None
        if kind == 'paint':
            layer = cv2.imread(str(paint), cv2.IMREAD_UNCHANGED) if paint is not None and paint.exists() else None
            img = (img * 0.75 + 255 * 0.25).astype(np.uint8)
            if layer is not None and layer.shape[:2] == img.shape[:2]:
                on = pe.painted(layer)
                img[on] = (img[on] * 0.35 + np.array([0, 0, 255]) * 0.65).astype(np.uint8)
    out = _jpg(img, width)
    if len(_PICS) > 400:
        _PICS.clear()
    _PICS[key] = out
    return out


def _pic(data, caption, width):
    if not data:
        return pn.Column(pn.pane.Markdown(f'*{caption}*', width=width), width=width)
    return pn.Column(pn.pane.JPG(data, width=width), pn.pane.Markdown(caption, width=width, margin=(0, 5)), width=width)


SCRUB_WIDTH = 720                    # px: the frame shown under the slider in section 1
_VIDEO_INFO = {}


def video_info(path):
    """{'w', 'h', 'fps', 'frames'} of a video (cached), or None."""
    try:
        key = (path, Path(path).stat().st_mtime)
    except OSError:
        return None
    if key not in _VIDEO_INFO:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return None
        _VIDEO_INFO[key] = {'w': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), 'h': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                            'fps': cap.get(cv2.CAP_PROP_FPS) or 25.0, 'frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
        cap.release()
    return _VIDEO_INFO[key]


def data_videos(st):
    """Videos in the CHROMAS data folder only: {file name: full path}.  CHROMAS's own work files are left out."""
    d = st['data_dir']
    if not d.is_dir():
        return {}
    return {p.name: str(p) for p in sorted(d.iterdir(), key=lambda p: p.name.lower())
            if p.is_file() and p.suffix.lower() in cb.VIDEO_EXTS and not any(k in p.name for k in rtv.VIDEO_SKIP)}


def frame_label(name):
    m = re.search(r'_f(\d+)$', Path(name).stem)
    return f'frame {int(m.group(1))}' if m else Path(name).stem


def all_sets():
    """Training sets: folders training/<group>/<name> that hold images/ (and the two defaults)."""
    names = {DEFAULT_TRAIN, DEFAULT_TEST}
    if TRAIN_ROOT.is_dir():
        for p in TRAIN_ROOT.glob('*/*'):
            if p.is_dir() and not p.name.endswith('_crops') and (p / 'images').is_dir():
                names.add(p.relative_to(TRAIN_ROOT).as_posix())
    return sorted(names)


def set_progress(name):
    """Counts for one set: images, drafts or paint layers, those edited since drafting, masks."""
    d = TRAIN_ROOT / name
    images = {p.name for p in (d / 'images').glob('*.png')}
    painted = {p.name: p for p in (d / 'painted').glob('*.png')}
    masks = {p.name for p in (d / 'masks').glob('*.png')}
    try:
        drafted = json.loads((d / 'painted' / DRAFT_TIMES).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        drafted = {}
    edited = sum(1 for n, p in painted.items() if n in drafted and p.stat().st_mtime > drafted[n] + 1)
    unknown = sum(1 for n in painted if n not in drafted)          # painted from nothing, or drafted on the command line
    return {'images': len(images), 'painted': len(painted), 'drafted': len([n for n in painted if n in drafted]),
            'edited': edited, 'unknown': unknown, 'masks': len(masks & images)}


def run_results(st=None):
    """Training runs that have result pictures: {run name: folder}."""
    runs = cb.training_runs_dir(st)
    if not runs.is_dir():
        return {}
    return {p.name: str(p) for p in sorted(runs.iterdir())
            if p.is_dir() and ((p / 'metrics_plot.png').exists() or (p / 'predictions.png').exists())}


class TrainingTab:
    def __init__(self):
        st = cb.settings()
        self.problems = cb.check_install(st)
        self.job = {'running': False, 'log': [], 'status': ''}
        self.lock = threading.Lock()
        self.ready = {'checked': False, 'info': None}

        # 0
        self.ready_pane = pn.pane.Markdown('*Checking this computer ...*', sizing_mode='stretch_width')
        self.ready_btn = pn.widgets.Button(name='Check again', width=120)
        # 1
        self.train_set = pn.widgets.Select(name='Training set', options=all_sets(), value=DEFAULT_TRAIN, width=220)
        self.test_set = pn.widgets.Select(name='Test set (never trained on)', options=all_sets(), value=DEFAULT_TEST,
                                          width=220)
        self.new_set = pn.widgets.TextInput(name='New set (group/name)', placeholder='e.g. squid/train2', width=200)
        self.new_btn = pn.widgets.Button(name='Create', width=80)
        self.progress = pn.pane.Markdown('', sizing_mode='stretch_width')
        self.refresh_btn = pn.widgets.Button(name='Refresh lists', width=120)
        # which set steps 2 to 5 work on
        self.target = pn.widgets.RadioButtonGroup(name='Work on', options=['Training set', 'Test set'],
                                                  value='Training set', button_type='primary', button_style='outline',
                                                  width=260)
        # 2
        self.video_in = pn.widgets.Select(name='Video', options={}, width=420)
        self.how_in = pn.widgets.RadioButtonGroup(name='Which frames', options=['Spread over the video', 'At these seconds'],
                                                  value='Spread over the video', width=330)
        self.n_in = pn.widgets.Select(name='Frames', options=[1, 2, 3, 4, 5, 6, 8, 10, 15, 20], value=5, width=90)
        self.times_in = pn.widgets.TextInput(name='Seconds', placeholder='e.g. 0 3 4.5 10', width=180, visible=False)
        self.frames_btn = pn.widgets.Button(name='Save these frames', button_type='primary', width=160)
        # look through the video frame by frame and add exactly the frame you want
        self.scrub = pn.widgets.IntSlider(name='Frame', start=0, end=1, value=0, width=720)
        self.scrub_back = pn.widgets.Button(name='\u25c0 1', width=60)
        self.scrub_fwd = pn.widgets.Button(name='1 \u25b6', width=60)
        self.add_btn = pn.widgets.Button(name='Add this frame to the set', button_type='primary', width=200)
        self.scrub_text = pn.pane.Markdown('', sizing_mode='stretch_width')
        self.scrub_pic = pn.pane.JPG(None, width=SCRUB_WIDTH)
        self._scrub = {'cap': None, 'path': None, 'lock': threading.Lock()}
        # 3
        self.lookup_in = pn.widgets.Select(name='Lookup table for the drafts', options={}, width=340)
        self.draft_btn = pn.widgets.Button(name='Make drafts', button_type='primary', width=140)
        # 4
        self.open_btn = pn.widgets.Button(name='Open the painted folder', width=200)
        self.paint_btn = pn.widgets.Button(name='Open this frame in Paint', button_type='primary', width=210)
        self.back_btn = pn.widgets.Button(name='Bring the paint back from Paint', width=240)
        self.rules_in = pn.widgets.TextAreaInput(name='Painting rules for this set (saved as PAINTING_RULES.md)',
                                                 height=110, sizing_mode='stretch_width',
                                                 placeholder='e.g. Paint every chromatophore, small ones too, as large as '
                                                             'its pigment in this frame. Partly hidden ones: paint the '
                                                             'visible part. Out of focus: leave out. The electrode, '
                                                             'debris and bubbles: never.')
        self.rules_btn = pn.widgets.Button(name='Save the rules', width=130)
        # 5
        self.masks_btn = pn.widgets.Button(name='Make masks and check', button_type='primary', width=200)
        # 6a
        self.size_in = pn.widgets.Select(name='Crop size (px)', options=[256, 384, 512], value=512, width=120)
        self.per_in = pn.widgets.Select(name='Crops per frame', options=[1, 2, 3], value=1, width=130)
        self.crops_btn = pn.widgets.Button(name='Make crops', button_type='primary', width=130)
        self.crop_frame = pn.widgets.Select(name='Frame (training set, frames with a mask)', options={}, width=440)
        self.crop_undo = pn.widgets.Button(name='Undo last square', width=150)
        self.crop_clear = pn.widgets.Button(name='Back to automatic', width=160)
        self.crop_text = pn.pane.Markdown('', sizing_mode='stretch_width')
        self.crops_view = pn.FlexBox(sizing_mode='stretch_width')
        self._crop_img = hv.streams.Pipe(data=None)
        self._crop_rects = hv.streams.Pipe(data=[])
        crop_img = hv.DynamicMap(self._crop_rgb, streams=[self._crop_img])
        crop_boxes = hv.DynamicMap(self._crop_boxes, streams=[self._crop_rects])
        self._crop_tap = hv.streams.Tap(source=crop_img, x=None, y=None)
        self._crop_tap.add_subscriber(self._crop_tapped)
        self._crop_h = 0
        self._crop_key = None                     # what the crop picture shows: it is sent again only when it changes
        self._crop_img_key = None                 # the frame under the squares: sent again only for another frame
        self.crop_plot = pn.pane.HoloViews(crop_img * crop_boxes)
        self.rf_on_in = pn.widgets.Select(name='Train on', options={'Crops (recommended)': 'crops', 'Full frames': 'full'},
                                          value='crops', width=190)
        self.rf_name = pn.widgets.TextInput(name='Model name', value='rf_v1', width=150)
        self.rf_btn = pn.widgets.Button(name='Train random forest', button_type='primary', width=190)
        self.rf_mode = pn.widgets.RadioButtonGroup(name='How', options={'Quick (minutes)': 'quick',
                                                                        'Search the best settings (hours)': 'search'},
                                                   value='quick', button_type='primary', button_style='outline',
                                                   width=420)
        self.rf_trees = pn.widgets.IntInput(name='Trees', value=32, start=4, end=500, step=8, width=90)
        self.rf_depth = pn.widgets.IntInput(name='Depth (0 = no limit)', value=32, start=0, end=100, step=4, width=140)
        self.rf_mode.param.watch(lambda e: [setattr(w, 'visible', e.new == 'quick')
                                            for w in (self.rf_trees, self.rf_depth)], 'value')
        # 6b
        self.start_in = pn.widgets.Select(name='Start from', options={}, width=420)
        self.epochs_in = pn.widgets.IntInput(name='Passes (-e)', value=50, start=1, step=10, width=110)
        self.val_in = pn.widgets.IntInput(name='Validate every (-v)', value=5, start=1, step=1, width=140)
        self.nn_name = pn.widgets.TextInput(name='Run name', value='squid_v1', width=150)
        self.nn_btn = pn.widgets.Button(name='Train the network', button_type='primary', width=170)
        self.nn_cmd = pn.pane.Markdown('', sizing_mode='stretch_width')
        self.run_sel = pn.widgets.Select(name='Results of a run', options={}, width=260)
        self.run_view = pn.Column(sizing_mode='stretch_width')
        # 7
        self.score_lookup = pn.widgets.Select(name='Lookup table', options={}, width=340)
        self.score_forests = pn.widgets.MultiSelect(name='Random forests', options={}, size=4, width=280)
        self.score_nets = pn.widgets.MultiSelect(name='Networks', options={}, size=4, width=420)
        self.score_btn = pn.widgets.Button(name='Score on the test set', button_type='primary', width=190)
        self.score_view = pn.Column(sizing_mode='stretch_width')
        # 8
        self.use_in = pn.widgets.Select(name='Model', options={}, width=420)
        self.use_btn = pn.widgets.Button(name='Use it in Run CHROMAS', button_type='success', width=200)

        # pictures along the way
        self.flow = pn.pane.Markdown('', sizing_mode='stretch_width')
        self.video_text = pn.pane.Markdown('', sizing_mode='stretch_width')
        self.preview_btn = pn.widgets.Button(name='Show these frames', width=160)
        self.preview_view = pn.FlexBox(sizing_mode='stretch_width')
        self._preview = {'items': None}
        self.gallery = pn.FlexBox(sizing_mode='stretch_width')
        self._remove_boxes = {}
        self._remove_pending = None
        self.remove_btn = pn.widgets.Button(name='Remove the ticked frames', button_type='danger', width=240)
        self.frame_sel = pn.widgets.Select(name='Frame', options={}, width=380)
        self.prev_btn = pn.widgets.Button(name='\u25c0', width=45)
        self.next_btn = pn.widgets.Button(name='\u25b6', width=45)
        self.frame_view = pn.Row(sizing_mode='stretch_width')

        # training progress: one bar, text and Stop under the random forest's button, one under the network's
        self._progress = {}
        for kind in ('forest', 'network'):
            bar = pn.indicators.Progress(name='Training', value=None, max=100, width=420, bar_color='primary',
                                         visible=False)
            stop = pn.widgets.Button(name='Stop training', button_type='danger', width=140, visible=False)
            stop.on_click(self._stop_training)
            self._progress[kind] = (bar, pn.pane.Markdown('', sizing_mode='stretch_width'), stop)
        self.train_bar, self.train_text, self.train_stop = self._progress['forest']     # the one in use

        self.status = pn.pane.Alert('', alert_type='info', visible=False, sizing_mode='stretch_width')
        self.log_view = pn.widgets.TextAreaInput(name='Output (newest first)', value='', disabled=True, height=220,
                                                 sizing_mode='stretch_width')

        self.ready_btn.on_click(lambda _: self._check_ready())
        self.new_btn.on_click(self._create_set)
        self.refresh_btn.on_click(lambda _: self.refresh())
        self.how_in.param.watch(self._how, 'value')
        self.frames_btn.on_click(lambda _: self._start('Export frames', self._frames))
        self.draft_btn.on_click(lambda _: self._start('Make drafts', self._drafts))
        self.open_btn.on_click(self._open_folder)
        self.rules_btn.on_click(self._save_rules)
        self.masks_btn.on_click(lambda _: self._start('Make masks and check', self._masks))
        self.crops_btn.on_click(lambda _: self._start('Make crops', self._crops))
        self.rf_btn.on_click(lambda _: self._start('Train random forest', self._train_forest))
        self.nn_btn.on_click(lambda _: self._start('Train the network', self._train_network))
        self.score_btn.on_click(lambda _: self._start('Score', self._score))
        self.use_btn.on_click(self._use)
        self.video_in.param.watch(lambda *_: (self._show_video(), self._clear_preview()), 'value')
        for w in (self.how_in, self.n_in, self.times_in, self.target, self.train_set, self.test_set):
            w.param.watch(lambda *_: (self._show_video(), self._clear_preview()), 'value')
        self.preview_btn.on_click(lambda _: self._start('Show the frames', self._preview_frames))
        self.video_in.param.watch(lambda *_: self._scrub_video(), 'value')
        self.scrub.param.watch(lambda *_: self._scrub_show(), 'value_throttled')
        self.scrub_back.on_click(lambda _: self._scrub_step(-1))
        self.scrub_fwd.on_click(lambda _: self._scrub_step(1))
        self.add_btn.on_click(lambda _: self._start('Add a frame', self._add_frame))
        self.frame_sel.param.watch(lambda *_: self._show_frame(), 'value')
        self.prev_btn.on_click(lambda _: self._step_frame(-1))
        self.next_btn.on_click(lambda _: self._step_frame(1))
        self.paint_btn.on_click(self._open_paint)
        self.remove_btn.on_click(self._remove_frames)
        self.crop_frame.param.watch(lambda *_: self._crop_show(), 'value')
        for w in (self.size_in, self.per_in):
            w.param.watch(lambda *_: self._crop_show(), 'value')
        self.crop_undo.on_click(lambda _: self._crop_edit('undo'))
        self.crop_clear.on_click(lambda _: self._crop_edit('clear'))
        self.back_btn.on_click(lambda _: self._start('Bring the paint back from Paint', self._paint_back))
        for w in (self.target, self.train_set, self.test_set):
            w.param.watch(lambda *_: (self._show_set(), self._load_rules()), 'value')
        for w in (self.start_in, self.epochs_in, self.val_in, self.nn_name, self.train_set):
            w.param.watch(lambda *_: self._show_command(), 'value')
        self.run_sel.param.watch(lambda *_: self._show_run(), 'value')
        self.poller = dataset_state.poll_while_running(self._poll, lambda: self.job['running'], period=1500)
        self.ready_poller = dataset_state.poll_while_running(self._show_ready, lambda: not self.ready['checked'],
                                                             period=1000)

        self.refresh()
        self._load_rules()
        self._check_ready()
        self.panel = self._layout()

    # ── layout ───────────────────────────────────────────────────────────────────
    def _layout(self):
        how_paint = pn.pane.Markdown(
            '**Correcting in Microsoft Paint.** Choose the frame above and press **Open this frame in Paint**. Paint '
            'opens the frame with the current paint (the draft, or your earlier corrections) as a **red checkerboard**, '
            'so you can still see what is under it.\n'
            '- **Remove paint** (the probe, smudges, debris, shadows): rub it out with the **Eraser**. Painting over '
            'the checkerboard with any colour other than red also removes it.\n'
            '- **Add a chromatophore the draft missed**: choose **red** in Paint\'s colours and fill it with the '
            '**Pencil** or a **Brush**. Paint every chromatophore as large as its pigment is in this frame, small ones '
            'too.\n'
            '- Zoom in (Ctrl + mouse wheel). **Ctrl+Z** undoes a stroke.\n'
            '- Save with **Ctrl+S** (same name, PNG). Do not save as JPEG: it changes the colours.\n\n'
            'Then press **Bring the paint back from Paint**: the *Paint* picture above changes to what you painted '
            '(solid red). Section 3 also brings it back before it makes the masks. Opening the frame again shows your '
            'corrections as the checkerboard. Any editor that saves PNG works the same way: the file is '
            '`edit\\<name>.png` in the set\'s folder.', sizing_mode='stretch_width')
        rules = sc.add_arrow(pn.Card(self.rules_in, pn.Row(self.rules_btn, self.open_btn),
                                     title='Painting rules for this set', collapsed=True, sizing_mode='stretch_width'))
        network = sc.add_arrow(pn.Card(
            pn.pane.Markdown(
                'Starts from the network that comes with CHROMAS (trained on cuttlefish) and trains it further on your '
                'frames: `chromas train -m fcn_resnet50 -c 2`. Practical on an NVIDIA GPU (about an hour); on a CPU it '
                'takes much longer. **Passes**: how many times it goes over the frames (fewer is safer with few '
                'frames). **Validate every**: how often it checks itself. Afterwards `metrics_plot.png`, shown below, '
                'should show the validation scores improving and then levelling off; if training keeps improving while '
                'validation gets worse, it is memorising: use fewer passes or more frames. Keep this page open while it '
                'runs; **Stop** ends it and a stopped run saves no network.', sizing_mode='stretch_width'),
            pn.Row(self.start_in), pn.Row(self.epochs_in, self.val_in, self.nn_name,
                                          pn.Column(pn.Spacer(height=22), self.nn_btn)),
            pn.Row(self._progress['network'][0], self._progress['network'][2]), self._progress['network'][1],
            self.nn_cmd, pn.Row(self.run_sel), self.run_view,
            title='Neural network (fine-tune the one supplied with CHROMAS)', collapsed=True,
            sizing_mode='stretch_width'))
        b = lambda w: pn.Column(pn.Spacer(height=22), w)
        sections = sc.accordion(
            ('1. Get frames from a video', pn.Column(
                pn.pane.Markdown(
                    'Pick a video and which moments to use. **Show these frames** shows them first; **Save these '
                    'frames** saves them as pictures in the set. Choose moments that cover what the model will meet: '
                    'relaxed and expanded chromatophores, the electrode, debris, blur, bright and dark light; frames '
                    'from several videos and animals are best.', sizing_mode='stretch_width'),
                pn.Row(self.video_in, self.how_in, self.n_in, self.times_in, b(self.preview_btn), b(self.frames_btn)),
                self.video_text, self.preview_view,
                pn.pane.Markdown('**Or pick one frame yourself:** drag the slider (or step with \u25c0 1 / 1 \u25b6) to the '
                                 'moment you want, then **Add this frame to the set**.', sizing_mode='stretch_width'),
                pn.Row(b(self.scrub_back), self.scrub, b(self.scrub_fwd), b(self.add_btn)),
                self.scrub_text, self.scrub_pic,
                pn.pane.Markdown('**Frames in this set** (press *Look* to see one below, in section 2; tick *remove* '
                                 'and press **Remove the ticked frames** to delete frames you do not need)'),
                self.gallery, pn.Row(self.remove_btn), sizing_mode='stretch_width')),
            ('2. Paint the chromatophores', pn.Column(
                pn.pane.Markdown(
                    'The model learns exactly what you paint. **Drafts** (optional, saves most of the work): a lookup '
                    'table\'s guess for every frame that has no paint yet, with the **Edge fit** (rims out to the halfway '
                    'point, holes inside chromatophores filled), which you then correct: erase the electrode and any '
                    'halo, fill chromatophores the colours missed. The forest can only be as accurate as this paint. '
                    'The colour picker in the Datasets tab saves a table for each video it runs.', sizing_mode='stretch_width'),
                pn.Row(self.lookup_in, b(self.draft_btn)),
                pn.Row(self.prev_btn, self.frame_sel, self.next_btn, align='end'),
                self.frame_view,
                pn.Row(self.paint_btn, self.back_btn),
                how_paint, rules, sizing_mode='stretch_width')),
            ('3. Make the masks', pn.Column(
                pn.pane.Markdown(
                    'Turns the paint into the masks CHROMAS learns from, in `masks\\`: 0 = background, 1 = '
                    'chromatophore, and checks them. A mask file looks black in a picture viewer because 1 is almost '
                    'black; the *Mask* picture in section 2 shows it in white. Do it for the training set and the test '
                    'set.', sizing_mode='stretch_width'),
                pn.Row(self.masks_btn), sizing_mode='stretch_width')),
            ('4. Train', pn.Column(
                pn.pane.Markdown(
                    '**Random forest** (no GPU needed, minutes to half an hour). It looks at every pixel of every '
                    'picture, so first **Make crops**: small squares of the richest parts of each frame. Then **Train '
                    'random forest**; it saves the model in the CHROMAS folder, `training_runs\\<model name>\\`. Ignore '
                    'the "validation balanced accuracy" it prints: section 5 gives the honest score.',
                    sizing_mode='stretch_width'),
                pn.Row(self.size_in, self.per_in, b(self.crops_btn)),
                pn.pane.Markdown(
                    '**Which squares are cropped.** Choose a frame: the squares that **Make crops** will cut are drawn '
                    'on it, **orange** = chosen automatically (where your mask has the most chromatophores, *Crops per '
                    'frame* of them), **green** = chosen by you. **Click on the frame** to put a square there instead '
                    '(centred where you click; each click adds one). **Undo last square** and **Back to automatic** '
                    'change your choice. Your mask is shown in red. Then press **Make crops**.',
                    sizing_mode='stretch_width'),
                pn.Row(self.crop_frame, b(self.crop_undo), b(self.crop_clear)), self.crop_text, self.crop_plot,
                pn.pane.Markdown('**The crops made** (what the random forest trains on; your mask in red)'),
                self.crops_view,
                pn.Row(self.rf_on_in, self.rf_name, b(self.rf_mode), self.rf_trees, self.rf_depth, b(self.rf_btn)),
                pn.Row(self._progress['forest'][0], self._progress['forest'][2]), self._progress['forest'][1],
                pn.pane.Markdown(
                    '**Quick** (recommended): one forest of **Trees** trees, at most **Depth** deep; 32 and 32 are the '
                    'settings CHROMAS uses when it does not search. Minutes to train, and segmenting a video is several '
                    'times faster than with the forest the search picks. **Search the best settings**: `chromas train '
                    '-m rf`, which tries 144 settings 3 times each (432 fits) and usually keeps 200 deep trees: hours '
                    'to train (about 4 h 20 min for 5 crops here) and 10-20 s per frame to segment. With few frames, '
                    'more frames help far more than the search. Both make the same kind of model file. Painted specks '
                    'and holes under 4 pixels are left out of the training masks (in Quick, and in the crops), so the '
                    'smallest scale the forest looks at is not zero.', sizing_mode='stretch_width'),
                network, sizing_mode='stretch_width')),
            ('5. Score on the test set and use the model', pn.Column(
                pn.pane.Markdown(
                    'Compares each method with your painting on test frames it never trained on. **Dice** and **IoU**: '
                    'overlap with your mask, 1 = identical. **Precision** low = it marks debris or the electrode. '
                    '**Recall** low = it misses or shrinks chromatophores. **Found**: your chromatophores it touches. '
                    '**Extra**: regions it marks that are not chromatophores. Each random forest is scored twice: with '
                    'CHROMAS\'s clean-up after the forest, and with the **keep small** squid modification (Run CHROMAS '
                    'method *randomforest, keep small chromatophores*). Use a trained model only if it clearly '
                    'beats lookup; otherwise keep lookup, which is faster.', sizing_mode='stretch_width'),
                pn.Row(self.score_lookup, self.score_forests, self.score_nets), pn.Row(self.score_btn),
                self.score_view,
                pn.pane.Markdown('**Use it**: puts the model in the Run CHROMAS form of the Datasets tab (method and '
                                 'model file); then run CHROMAS on a video as usual. A forest model is a Python '
                                 'pickle: open only files you made.', sizing_mode='stretch_width'),
                pn.Row(self.use_in, b(self.use_btn)), sizing_mode='stretch_width')),
            ('Setup: this computer and the sets', pn.Column(
                pn.pane.Markdown('**This computer**'), pn.Row(self.ready_pane, b(self.ready_btn)),
                pn.pane.Markdown(
                    '**Sets.** Keep about 80 % of the frames for training and 20 % for testing, the test frames '
                    'preferably from other videos: section 5 scores against them and they are never trained on. A new '
                    'set is a folder `training\\<group>\\<name>`.', sizing_mode='stretch_width'),
                pn.Row(self.train_set, self.test_set, self.new_set, b(self.new_btn)), sizing_mode='stretch_width')),
            active=[0, 1], sizing_mode='stretch_width')
        return pn.Column(
            pn.pane.Markdown('### Teach CHROMAS your squid skin'),
            pn.pane.Markdown(
                '**Lookup** finds chromatophores by colour alone. A **random forest** or the **neural network** learns '
                'it from frames you paint, so it can also use shape and surroundings (glare, blur, debris). Train only '
                'if lookup falls short; section 5 tells you whether it was worth it. Guide: '
                '`docs/TRAINING_THE_NETWORK.md`.', sizing_mode='stretch_width'),
            self.flow,
            pn.Row(pn.pane.Markdown('**Working on:**', margin=(12, 5)), self.target, self.refresh_btn),
            self.progress, sections, self.status, self.log_view, sizing_mode='stretch_width')

    # ── lists and views ──────────────────────────────────────────────────────────
    def _dir(self, which=None):
        name = self.train_set.value if (which or self.target.value) == 'Training set' else self.test_set.value
        return TRAIN_ROOT / name

    def refresh(self):
        st = cb.settings()
        sets = all_sets()
        for w in (self.train_set, self.test_set):
            keep = w.value
            w.options = sets
            w.value = keep if keep in sets else w.value
        vids = data_videos(st)
        self.video_in.name = f'Video (from {st["data_dir"]})'
        keep = self.video_in.value
        self.video_in.options = vids
        self.video_in.value = rtv._pick(vids, keep)
        looks = rtv.find_lookups(st)
        for w, empty in ((self.lookup_in, False), (self.score_lookup, True)):
            keep = w.value
            opts = {'(none)': ''} | looks if empty else looks
            w.options = opts
            w.value = keep if keep in opts.values() else rtv._pick(looks, keep) or ''
        forests = rtv.find_models(st)
        nets = cb.network_models(st)
        keep = self.start_in.value
        self.start_in.options = nets | {NO_START: ''}
        self.start_in.value = keep if keep in self.start_in.options.values() else next(iter(nets.values()), '')
        for w, opts in ((self.score_forests, forests), (self.score_nets, nets)):
            keep = [v for v in w.value if v in opts.values()]
            w.options = opts
            w.value = keep
        models = {f'network: {k.split(": ", 1)[-1]}': v for k, v in nets.items()} | \
                 {f'random forest: {k}': v for k, v in forests.items()}
        keep = self.use_in.value
        self.use_in.options = models
        self.use_in.value = keep if keep in models.values() else next(iter(models.values()), None)
        runs = run_results(st)
        keep = self.run_sel.value
        self.run_sel.options = {'(choose a run)': ''} | runs
        self.run_sel.value = keep if keep in runs.values() else ''
        self._show_set()
        self._show_command()
        self._show_video()
        self._scrub_video()                 # the frame slider: this video's frames, and whether the frame shown is in the set
        self._render_preview()

    def _show_set(self):
        rows = []
        for label, name in (('Training set', self.train_set.value), ('Test set', self.test_set.value)):
            c = set_progress(name)
            painted = f"{c['painted']} paint layers"
            if c['drafted']:
                painted += f" ({c['edited']} of {c['drafted']} drafts edited since they were made)"
            rows.append(f"- **{label}** `training/{name}`: {c['images']} frames, {painted}, {c['masks']} masks")
        same = self.train_set.value == self.test_set.value
        warn = '\n\n**The training set and the test set are the same folder**: scores on it would only show memorising.' \
            if same else ''
        self.progress.object = '\n'.join(rows) + warn
        self._show_flow()
        self._show_frames()
        self._crop_frames()
        self._show_crops()

    # ── pictures ─────────────────────────────────────────────────────────────────
    def _show_flow(self):
        st = cb.settings()
        d = self._dir()
        try:
            rel = d.relative_to(cb.BASE_DIR)
        except ValueError:
            rel = d
        self.flow.object = (
            '**How it fits together.** The video is only read, never copied or changed. Everything you make goes in '
            f'the set\'s folder in this project, `{d}`; only the trained model goes in the CHROMAS folder.\n\n'
            f'`{st["data_dir"]}\\<video>` &rarr; **1** frames in `{rel}\\images\\` &rarr; **2** paint in '
            f'`painted\\` (the pictures for Paint in `edit\\`) &rarr; **3** masks in `masks\\` &rarr; **4** model in '
            f'`{cb.training_runs_dir(st)}\\<model name>\\` &rarr; **5** score, then use it in Run CHROMAS')

    def _set_name(self):
        return (self.train_set.value if self.target.value == 'Training set' else self.test_set.value).replace('/', '\\')

    def _images(self):
        return sorted(p.name for p in (self._dir() / 'images').glob('*.png'))

    def _show_frames(self):
        names = self._images()
        keep = self.frame_sel.value
        d = self._dir()
        opts = {}
        for n in names:
            marks = [m for m, ok in (('painted', (d / 'painted' / n).exists()), ('mask', (d / 'masks' / n).exists()))
                     if ok]
            opts[f'{n}' + (f'  ({", ".join(marks)})' if marks else '  (not painted)')] = n
        self.frame_sel.options = opts
        self.frame_sel.value = keep if keep in names else (names[0] if names else None)
        cards = []
        ticked = {n for n, box in self._remove_boxes.items() if box.value and n in names}   # kept across refreshes
        if self._remove_pending and not set(self._remove_pending) <= set(names):
            self._remove_pending = None
        self.remove_btn.name = (f'Press again to delete {len(self._remove_pending)} frame(s)' if self._remove_pending
                                else 'Remove the ticked frames')
        self._remove_boxes = {}
        for n in names[:GALLERY_MAX]:
            p = d / 'painted' / n
            data = picture(d / 'images' / n, 'paint' if p.exists() else 'frame', 220, p)
            state = ('mask \u2713' if (d / 'masks' / n).exists() else
                     'painted, no mask yet' if p.exists() else 'not painted yet')
            look = pn.widgets.Button(name='Look', width=60, margin=(0, 5))
            look.on_click(lambda _, n=n: setattr(self.frame_sel, 'value', n))
            box = pn.widgets.Checkbox(name='remove', value=n in ticked, margin=(0, 5))
            self._remove_boxes[n] = box
            cards.append(pn.Column(pn.pane.JPG(data, width=220) if data else pn.Spacer(height=10),
                                   pn.Row(pn.pane.Markdown(f'**{frame_label(n)}** - {state}', width=150,
                                                           margin=(0, 5)), look), box, width=230))
        if not names:
            cards = [pn.pane.Markdown('*No frames yet: pick a video above and press Save these frames.*')]
        elif len(names) > GALLERY_MAX:
            cards.append(pn.pane.Markdown(f'*... and {len(names) - GALLERY_MAX} more (choose them in section 2)*'))
        self.gallery.objects = cards
        self._show_frame()

    def _remove_frames(self, _):
        """Delete the ticked frames from the set: the frame and its paint, mask and Paint picture.  The first press
        asks for a second one."""
        ticked = sorted(n for n, box in self._remove_boxes.items() if box.value)
        if not ticked:
            self._say('Tick *remove* under the frames you do not need first.')
            return
        if self._remove_pending != ticked:
            self._remove_pending = ticked
            self.remove_btn.name = f'Press again to delete {len(ticked)} frame(s)'
            self._say(f'This deletes {len(ticked)} frame(s) from {self._set_name()} for good: '
                      + ', '.join(frame_label(n) for n in ticked)
                      + ', with their paint, mask and Paint picture. The video is not touched. Press the button again '
                        'to delete them, or untick to cancel.')
            return
        d = self._dir()
        gone = 0
        self._remove_pending = None
        for box in self._remove_boxes.values():
            box.value = False
        for n in ticked:
            for sub in ('images', 'painted', 'masks', pe.FOLDER):
                f = d / sub / n
                if f.exists():
                    f.unlink()
                    gone += 1
        for f in (d / 'painted' / DRAFT_TIMES, d / pe.FOLDER / pe.MADE):   # forget their draft and Paint times
            try:
                times = json.loads(f.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                continue
            f.write_text(json.dumps({k: v for k, v in times.items() if k not in ticked}, indent=1), encoding='utf-8')
        self.refresh()
        self._say(f'Deleted {len(ticked)} frame(s) ({gone} files) from {self._set_name()}. Make the masks again '
                  '(section 3) before training.')

    # ── crops ─────────────────────────────────────────────────────────────────────
    def _crop_choice(self):
        try:
            return json.loads((TRAIN_ROOT / self.train_set.value / CROPS_FILE).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return {}

    def _crop_save(self, choice):
        f = TRAIN_ROOT / self.train_set.value / CROPS_FILE
        f.write_text(json.dumps({k: v for k, v in choice.items() if v}, indent=1), encoding='utf-8')

    @staticmethod
    def _crop_rgb(data):
        if data is None:
            return hv.RGB(np.full((10, 10, 3), 235, np.uint8), bounds=(0, 0, 10, 10)).opts(
                width=900, height=60, xaxis=None, yaxis=None, toolbar=None, default_tools=[])
        arr, w, h = data
        return hv.RGB(arr, bounds=(0, 0, w, h)).opts(width=900, height=int(900 * h / w), xaxis=None, yaxis=None,
                                                      tools=['tap'], toolbar=None, default_tools=[])

    @staticmethod
    def _crop_boxes(data):
        colour = hv.dim('kind').categorize({'by hand': 'lime', 'automatic': 'orange'}, default='orange')
        return hv.Rectangles(data or [], vdims=['kind']).opts(fill_color=colour, fill_alpha=0.15, line_color=colour,
                                                              line_width=3)

    def _crop_frames(self):
        d = TRAIN_ROOT / self.train_set.value
        names = sorted(p.name for p in (d / 'masks').glob('*.png') if (d / 'images' / p.name).exists())
        keep = self.crop_frame.value
        self.crop_frame.options = {f'{frame_label(n)}  ({n})': n for n in names}
        self.crop_frame.value = keep if keep in names else (names[0] if names else None)
        self._crop_show()

    def _crop_show(self):
        n = self.crop_frame.value
        d = TRAIN_ROOT / self.train_set.value
        if not n:
            if self._crop_key is not None:
                self._crop_key = self._crop_img_key = None
                self._crop_img.send(None)
                self._crop_rects.send([])
            self.crop_text.object = '*No frame with a mask in the training set yet: make the masks (section 3).*'
            return
        size = int(self.size_in.value)
        hand = self._crop_choice().get(n) or []
        try:
            key = (str(d / n), (d / 'images' / n).stat().st_mtime, (d / 'masks' / n).stat().st_mtime, size,
                   int(self.per_in.value), json.dumps(hand))
        except OSError:
            return
        if key == self._crop_key:
            return                                # nothing changed: leave the picture as it is
        img = cv2.imread(str(d / 'images' / n))
        m = cv2.imread(str(d / 'masks' / n), cv2.IMREAD_UNCHANGED)
        if img is None or m is None:
            return
        self._crop_key = key
        m = m if m.ndim == 2 else m[..., 2]
        h, w = m.shape
        self._crop_h = h
        spots = [ct.placed_crop(m, c, size) for c in hand] if hand else ct.auto_crops(m, size, int(self.per_in.value))
        kind = 'by hand' if hand else 'automatic'
        view = img.copy()
        on = m == 1
        view[on] = (view[on] * 0.4 + np.array([0, 0, 255]) * 0.6).astype(np.uint8)
        small = cv2.resize(view, (900, int(900 * h / w)), interpolation=cv2.INTER_AREA)
        if key[:3] != self._crop_img_key:         # another frame (or the frame or mask changed)
            self._crop_img_key = key[:3]
            self._crop_img.send((cv2.cvtColor(small, cv2.COLOR_BGR2RGB), w, h))
        self._crop_rects.send([(x, h - y - size, x + size, h - y, kind) for x, y, _ in spots])
        what = ', '.join(f'x {x}, y {y}: {c} chromatophores' for x, y, c in spots) or 'none (the frame is too small)'
        self.crop_text.object = (f'**{frame_label(n)}**: {len(spots)} square(s) of {size} px, '
                                 f'{"chosen by you (green)" if hand else "chosen automatically (orange)"}: {what}.')

    def _crop_tapped(self, x=None, y=None):
        n = self.crop_frame.value
        if x is None or y is None or not n or not self._crop_h:
            return
        choice = self._crop_choice()
        choice.setdefault(n, []).append([round(x), round(self._crop_h - y)])
        self._crop_save(choice)
        self._crop_show()

    def _crop_edit(self, how):
        n = self.crop_frame.value
        choice = self._crop_choice()
        if n and choice.get(n):
            if how == 'undo':
                choice[n].pop()
            else:
                choice.pop(n)
            self._crop_save(choice)
        self._crop_show()

    def _show_crops(self):
        d = TRAIN_ROOT / (self.train_set.value + '_crops')
        names = sorted(p.name for p in (d / 'images').glob('*.png'))
        cards = []
        for n in names[:GALLERY_MAX]:
            data = picture(d / 'images' / n, 'paint', 200, d / 'masks' / n)
            label = frame_label(re.sub(r'_c\d+(?=\.png$)', '', n)) + (f', square {int(n[-5]) + 1}'
                                                                      if re.search(r'_c\d\.png$', n) else '')
            cards.append(_pic(data, label, 200))
        self.crops_view.objects = cards or [pn.pane.Markdown('*No crops yet: press Make crops.*')]

    def _show_frame(self):
        n = self.frame_sel.value
        d = self._dir()
        if not n or not (d / 'images' / n).exists():
            self.frame_view.objects = [pn.pane.Markdown('*No frame chosen.*')]
            return
        p, m = d / 'painted' / n, d / 'masks' / n
        w = 430
        self.frame_view.objects = [
            _pic(picture(d / 'images' / n, 'frame', w), f'**Frame** `images\\{n}`', w),
            _pic(picture(d / 'images' / n, 'paint', w, p) if p.exists() else None,
                 f'**Paint** (red) `painted\\{n}`' if p.exists() else
                 'No paint yet: make drafts above, or paint it in Paint', w),
            _pic(picture(m, 'mask', w) if m.exists() else None,
                 f'**Mask** `masks\\{n}`: white = chromatophore (1), black = background (0)' if m.exists() else
                 'No mask yet: section 3 makes it from the paint', w)]

    def _step_frame(self, k):
        names = self._images()
        if not names:
            return
        i = names.index(self.frame_sel.value) if self.frame_sel.value in names else 0
        self.frame_sel.value = names[(i + k) % len(names)]

    def _show_video(self):
        v = self.video_in.value
        info = video_info(v) if v else None
        if not info:
            self.video_text.object = ('*No video found. Put the videos in the CHROMAS data folder, '
                                      f'`{cb.settings()["data_dir"]}`, then press Refresh lists.*')
            return
        times = self._times(quiet=True)
        idx = ct.frame_indices(info['fps'], info['frames'], int(self.n_in.value), times)
        dur = info['frames'] / info['fps']
        stem = Path(v).stem
        ex = idx[0] if idx else 0
        which = (f'{len(idx)} frames at ' + ', '.join(f'{i / info["fps"]:.2f} s' for i in idx[:12])
                 + (' ...' if len(idx) > 12 else '')) if idx else 'no frames (enter the seconds)'
        self.video_text.object = (
            f'**Video:** `{v}`: {info["w"]} x {info["h"]}, {info["fps"]:.3g} frames/s, {dur:.1f} s '
            f'({info["frames"]} frames). **This choice gives** {which}. Each is saved as a picture, for example frame '
            f'{ex} as `training\\{self._set_name()}\\images\\{stem}_f{ex:05d}.png`.'
            + ('' if min(info['w'], info['h']) >= ct.MIN_SIDE else
               f' **Too small:** CHROMAS needs at least {ct.MIN_SIDE} px on each side.'))

    # ── pick one frame with the slider ─────────────────────────────────────────────
    def _scrub_video(self):
        """A new video: the slider spans its frames (keeping the position when it fits) and the frame is shown."""
        v = self.video_in.value
        info = video_info(v) if v else None
        if not info:
            self.scrub.disabled = self.add_btn.disabled = True
            self.scrub_pic.object, self.scrub_text.object = None, ''
            return
        last = max(info['frames'] - 1, 1)
        self.scrub.disabled = self.add_btn.disabled = False
        self.scrub.end = last
        if self.scrub.value > last:
            self.scrub.value = 0
        self._scrub_show()

    def _scrub_step(self, k):
        self.scrub.value = min(max(self.scrub.value + k, self.scrub.start), self.scrub.end)
        self._scrub_show()

    def _scrub_frame(self, v, i):
        """Frame i of video v (BGR), read from a capture kept open while the same video is shown."""
        s = self._scrub
        with s['lock']:
            if s['path'] != v:
                if s['cap'] is not None:
                    s['cap'].release()
                s['cap'], s['path'], s['last'] = cv2.VideoCapture(str(v)), v, None
            if s.get('last') is None or int(i) != s['last'] + 1:    # the next frame is read on, without a jump
                s['cap'].set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = s['cap'].read()
            s['last'] = int(i) if ok else None
        return frame if ok else None

    def _scrub_show(self):
        v = self.video_in.value
        info = video_info(v) if v else None
        if not info:
            return
        i = int(self.scrub.value)
        frame = self._scrub_frame(v, i)
        if frame is None:
            self.scrub_text.object = f'*Frame {i} could not be read.*'
            return
        self.scrub_pic.object = _jpg(frame, SCRUB_WIDTH)
        name = f'{Path(v).stem}_f{i:05d}.png'
        there = (self._dir() / 'images' / name).exists()
        self.scrub_text.object = (f'**Frame {i}** of {info["frames"]}, {i / info["fps"]:.2f} s'
                                  + (f' (already in the {self.target.value.lower()})' if there else
                                     f' (saved as `{name}`)'))

    def _add_frame(self):
        v = self.video_in.value
        if not v:
            raise RuntimeError('choose a video first.')
        i = int(self.scrub.value)
        d = self._dir()
        if (d / 'images' / f'{Path(v).stem}_f{i:05d}.png').exists():
            return f'Frame {i} is already in {d.name}.'
        ct.export_frames(v, d, frames=[i])
        return f'Done: frame {i} added to {d / "images"}. Next: paint it (section 2).'

    def _times(self, quiet=False):
        if self.how_in.value != 'At these seconds':
            return None
        try:
            return [float(t) for t in self.times_in.value.replace(',', ' ').split()] or ([] if quiet else None)
        except ValueError:
            if quiet:
                return []
            raise RuntimeError('the seconds must be numbers, like 0 3 4.5 10.') from None

    def _clear_preview(self):
        self._preview['items'] = None
        self.preview_view.objects = []

    def _preview_frames(self):
        v = self.video_in.value
        info = video_info(v) if v else None
        if not info:
            raise RuntimeError('choose a video first.')
        times = self._times()
        if self.how_in.value == 'At these seconds' and not times:
            raise RuntimeError('enter the seconds of the frames, like 0 3 4.5 10.')
        idx = ct.frame_indices(info['fps'], info['frames'], int(self.n_in.value), times)
        cap = cv2.VideoCapture(str(v))
        items = []
        try:
            for i in idx:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, frame = cap.read()
                if ok:
                    items.append((_jpg(frame, 260), f'frame {i}, {i / info["fps"]:.2f} s'))
                    print(f'frame {i} ({i / info["fps"]:.2f} s)')
        finally:
            cap.release()
        self._preview['items'] = items
        return (f'These {len(items)} frames would be saved. Press Save these frames to keep them, or change the '
                'choice and look again.')

    def _render_preview(self):
        items = self._preview.get('items')
        if items is None:
            return
        self.preview_view.objects = [pn.pane.Markdown('**Preview: what Save these frames will keep**',
                                                      sizing_mode='stretch_width')] + \
            [_pic(data, cap, 260) for data, cap in items]
        self._preview['items'] = None

    # ── Microsoft Paint ──────────────────────────────────────────────────────────
    def _open_paint(self, _):
        n = self.frame_sel.value
        if not n:
            self._say('Failed: no frame chosen: save some frames in section 1 first.')
            return
        try:
            pic = pe.open_in_paint(self._dir(), n)
        except Exception as exc:
            self._say(f'Failed: {exc}')
            return
        self._say(f'Opening {pic.name} in Paint. Erase paint that is not a chromatophore, add missed ones in red, save '
                  'with Ctrl+S, then press Bring the paint back from Paint.')

    def _paint_back(self):
        done = pe.paint_back(self._dir(), self._log)
        return (f'Done: paint of {len(done)} frame(s) brought back from Paint.' if done else
                'Nothing new from Paint: save the picture in Paint (Ctrl+S) first.')

    def _load_rules(self):
        try:
            self.rules_in.value = (self._dir() / RULES_FILE).read_text(encoding='utf-8')
        except OSError:
            self.rules_in.value = ''

    def _show_command(self):
        st = cb.settings()
        name = self.nn_name.value.strip() or 'squid_v1'
        cmd = cb.network_command(TRAIN_ROOT / self.train_set.value, name, self.epochs_in.value or 50,
                                 self.val_in.value or 5, self.start_in.value or None, st)
        text = ' '.join(f'"{c}"' if ' ' in str(c) else str(c) for c in cmd)
        self.nn_cmd.object = ('**On a GPU machine instead** (same CHROMAS install, training set copied there; create the '
                              f'output folder first): `{text}`')

    def _show_run(self):
        d = Path(self.run_sel.value) if self.run_sel.value else None
        if not d or not d.is_dir():
            self.run_view.objects = []
            return
        parts = []
        for f, what in (('metrics_plot.png', 'Loss and scores over the passes (training and validation)'),
                        ('predictions.png', 'Validation windows: frame, your mask, the prediction')):
            if (d / f).exists():
                parts += [pn.pane.Markdown(f'**{what}**'), pn.pane.PNG(str(d / f), sizing_mode='scale_width',
                                                                       max_width=1100)]
        self.run_view.objects = parts

    # ── job runner (one at a time; output in the box below) ─────────────────────────────────────────────────────
    def _log(self, line):
        with self.lock:
            self.job['log'].append(line)

    def _say(self, text):
        with self.lock:
            self.job['status'] = text
        self._poll()

    # forest: the lines CHROMAS prints, in order, and what each step is
    FOREST_STEPS = (('Training Random Forest', 'starting'),
                    ('Estimated object radii', 'measuring how big the chromatophores are in your masks'),
                    ('Combined training features shape', 'describing every pixel (24 numbers each)'),
                    ('Removing duplicate', 'removing duplicate pixels'),
                    ('Performing grid search', 'trying 144 forest settings, 3 times each (432 fits): the long part'),
                    ('Best parameters', 'keeping the best forest and saving it'))

    QUICK_STEPS = (('Training Random Forest', 'starting'),
                   ('Estimated object radii', 'measuring how big the chromatophores are in your masks'),
                   ('Combined training features shape', 'describing every pixel (24 numbers each)'),
                   ('Removing duplicate', 'removing duplicate pixels'),
                   ('Fitting the forest', 'training one forest: the long part (minutes)'),
                   ('Model wrapper saved', 'saving the model'))

    def _use_progress(self, name):
        """Point train_bar, train_text and train_stop at the progress row under the button of this job."""
        kind = 'network' if name == 'Train the network' else 'forest'
        for k, (bar, _, stop) in self._progress.items():
            if k != kind:
                bar.visible = stop.visible = False
        self.train_bar, self.train_text, self.train_stop = self._progress[kind]

    def _show_training(self, running, lines):
        name = self.job.get('name', '')
        self._use_progress(name)
        training = running and name in ('Train random forest', 'Train the network')
        self.train_bar.visible = self.train_stop.visible = training
        if not training:
            self.train_stop.disabled = False
            if name in ('Train random forest', 'Train the network') and self.job.get('status'):
                self.train_text.object = f'**Last run:** {self.job["status"]}'
            return
        if self.train_stop.disabled:                       # Stop pressed: wait for the run to end
            self.train_text.object = '**Stopping ...** the training is being ended; a stopped run saves no model.'
            return
        secs = int(time.time() - self.job.get('started', time.time()))
        elapsed = f'{secs // 3600}:{secs // 60 % 60:02d}:{secs % 60:02d}'
        if name == 'Train random forest':
            steps = self.QUICK_STEPS if self.job.get('rf_quick') else self.FOREST_STEPS
            step = 0
            for i, (key, _) in enumerate(steps):
                if any(key in line for line in lines):
                    step = i
            self.train_bar.value = None                    # CHROMAS does not report its progress inside a step
            self.train_text.object = (f'**Training the random forest** ({"quick" if self.job.get("rf_quick") else "searching the best settings"}) - '
                                      f'{elapsed} elapsed - step {step + 1} of {len(steps)}: {steps[step][1]}. '
                                      + ('A few minutes' if self.job.get('rf_quick') else 'Hours') +
                                      '; the bar moves while it works.')
        else:
            done = total = None
            for line in reversed(lines):
                m = re.search(r'Epoch (\d+)/(\d+)', line)
                if m:
                    done, total = int(m.group(1)), int(m.group(2))
                    break
            if done:
                self.train_bar.value = int(100 * done / total)
                left = secs / done * (total - done)
                self.train_text.object = (f'**Training the network** - pass {done} of {total} - {elapsed} elapsed, '
                                          + (f'about {int(left // 60)} min left' if left >= 60 else
                                             'less than a minute left'))
            else:
                self.train_bar.value = None
                self.train_text.object = (f'**Training the network** - {elapsed} elapsed - preparing (the bar shows the '
                                          'passes once the first check is done)')

    def _stop_training(self, _):
        self._use_progress(self.job.get('name', ''))
        cb.request_stop()
        self.train_stop.disabled = True
        self.train_text.object = '**Stopping ...** the training is being ended; a stopped run saves no model.'

    def _poll(self):
        with self.lock:
            lines, msg, running = list(self.job['log'][-80:]), self.job['status'], self.job['running']
            all_lines = list(self.job['log'])
        self._show_training(running, all_lines)
        self.log_view.value = '\n'.join(reversed(lines))
        self.status.visible = bool(msg)
        self.status.object = msg
        self.status.alert_type = 'info' if running else ('danger' if msg.startswith('Failed') else 'success')
        busy = (self.frames_btn, self.add_btn, self.draft_btn, self.masks_btn, self.crops_btn, self.rf_btn, self.nn_btn,
                self.score_btn, self.preview_btn, self.back_btn)
        for b in busy:
            b.disabled = running or bool(self.problems and b in (self.rf_btn, self.nn_btn, self.score_btn))
        if not running:
            self.refresh()

    def _start(self, name, fn):
        if self.job['running']:
            return
        with self.lock:
            self.job.update(running=True, log=[], status=f'Running: {name} ...', started=time.time(), name=name)
        cb.clear_stop()
        self._poll()
        self.poller()

        def work():
            try:
                with rtv._print_lock, contextlib.redirect_stdout(rtv._LineWriter(self._log)):
                    msg = fn()
                with self.lock:
                    self.job['status'] = msg or 'Done.'
            except cb.Stopped as exc:
                with self.lock:
                    self.job['status'] = f'Failed: stopped. {exc}'
            except (Exception, SystemExit) as exc:
                with self.lock:
                    self.job['status'] = f'Failed: {exc}'
            finally:
                with self.lock:
                    self.job['running'] = False
        threading.Thread(target=work, daemon=True).start()

    # ── step 0 ───────────────────────────────────────────────────────────────────
    def _check_ready(self):
        self.ready.update(checked=False, info=None)
        self.ready_pane.object = '*Checking this computer (asks the CHROMAS Python about PyTorch: a few seconds) ...*'

        def work():
            try:
                info = cb.training_readiness()
            except Exception as exc:
                info = {'problems': [str(exc)]}
            self.ready.update(checked=True, info=info)
        self.ready_thread = threading.Thread(target=work, daemon=True)
        self.ready_thread.start()
        self.ready_poller()

    def _show_ready(self):
        if not self.ready['checked']:
            return
        info = self.ready['info'] or {}
        ok, no, warn = '\u2705', '\u274c', '\u26a0\ufe0f'
        lines = [f'- {ok if not self.problems else no} CHROMAS installed'
                 + ('' if not self.problems else ': ' + '; '.join(self.problems))]
        if info.get('torch'):
            lines.append(f'- {ok if info.get("patched") else no} CHROMAS training patch '
                         + ('applied' if info.get('patched') else 'not applied: run `gillylab_chromas\\.venv\\Scripts\\'
                            'python gillylab_chromas\\extras\\apply_patches.py` once'))
        lines.append(f'- {ok if info.get("weights") else no} supplied network '
                     + ('found' if info.get('weights') else 'not found (only needed to fine-tune it: the network in section 4)'))
        if info.get('torch'):
            gpu, torch_v = info.get('gpu'), info['torch']
            slow = ('the network trains on the CPU, which is slow (for real runs use the command under the network in section 4 on a GPU '
                    'machine); the random forest is not affected')
            if gpu:
                lines.append(f'- {ok} NVIDIA GPU: {gpu} (PyTorch {torch_v}, CUDA {info.get("cuda")})')
            elif not info.get('cuda'):
                lines.append(f'- {warn} The PyTorch installed in CHROMAS ({torch_v}) is the **CPU-only build**, so '
                             'this install cannot use a GPU: ' + slow + '. Installing a **CUDA build** of PyTorch there '
                             'gives GPU and CPU support in one install: it uses an NVIDIA GPU when the computer has one '
                             'and the CPU when it does not.')
            else:
                lines.append(f'- {warn} PyTorch {torch_v} can use an NVIDIA GPU (CUDA {info["cuda"]}), but **none was '
                             'found**: no card, or its driver is missing or too old. So ' + slow + '.')
        else:
            lines += [f'- {no} {p}' for p in info.get('problems', []) if 'PyTorch' in p]
        self.ready_pane.object = '\n'.join(lines)

    # ── steps 1 to 5 ─────────────────────────────────────────────────────────────
    def _create_set(self, _):
        name = self.new_set.value.strip().strip('/').replace('\\', '/')
        if not SET_NAME.fullmatch(name):
            self._say('Failed: a set name is a group and a name, like squid/train2 (letters, digits, _ . and -).')
            return
        (TRAIN_ROOT / name / 'images').mkdir(parents=True, exist_ok=True)
        self.refresh()
        w = self.train_set if self.target.value == 'Training set' else self.test_set
        w.value = name
        self.new_set.value = ''
        self._say(f'Created training/{name}. It is now the {self.target.value.lower()}.')

    def _how(self, *_):
        spread = self.how_in.value == 'Spread over the video'
        self.n_in.visible, self.times_in.visible = spread, not spread

    def _frames(self):
        if not self.video_in.value:
            raise RuntimeError(f'No video found. Put videos in the CHROMAS data folder, {cb.settings()["data_dir"]}.')
        times = self._times()
        if self.how_in.value == 'At these seconds' and not times:
            raise RuntimeError('enter the seconds of the frames, like 0 3 4.5 10.')
        d = self._dir()
        written = ct.export_frames(self.video_in.value, d, int(self.n_in.value), times)
        return (f'Done: {len(written)} frame(s) in {d / "images"}. Next: paint them (section 2); add '
                'frames from other videos too.')

    def _drafts(self):
        if not self.lookup_in.value:
            raise RuntimeError('no lookup table found: make one with the colour picker in the Datasets tab.')
        d = self._dir()
        if not any((d / 'images').glob('*.png')):
            raise RuntimeError('this set has no frames yet: save some first (section 1).')
        before = {p.name for p in (d / 'painted').glob('*.png')}
        ct.draft_masks(d, self.lookup_in.value)
        times_file = d / 'painted' / DRAFT_TIMES
        try:
            times = json.loads(times_file.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            times = {}
        new = [p for p in (d / 'painted').glob('*.png') if p.name not in before]
        times.update({p.name: p.stat().st_mtime for p in new})
        times_file.write_text(json.dumps(times, indent=1), encoding='utf-8')
        return f'Done: {len(new)} draft(s) in {d / "painted"}. Next: correct them in Paint (section 2).'

    def _open_folder(self, _):
        p = self._dir() / 'painted'
        if not p.is_dir():
            self._say('Nothing to open yet: save frames (section 1) and make drafts (section 2) first.')
        elif os.name == 'nt':
            os.startfile(str(p))                                  # the dashboard runs on this computer
            self._say(f'Opened {p}. The frames are in {p.parent / "images"}.')
        else:
            self._say(f'The paint layers are in {p}; the frames in {p.parent / "images"}.')

    def _save_rules(self, _):
        d = self._dir()
        d.mkdir(parents=True, exist_ok=True)
        (d / RULES_FILE).write_text(self.rules_in.value, encoding='utf-8')
        self._say(f'Saved the painting rules as {d / RULES_FILE}.')

    def _masks(self):
        d = self._dir()
        pe.paint_back(d, self._log)                    # paint saved in Paint and not brought back yet
        if not (d / 'painted').is_dir():
            raise RuntimeError('no paint in this set: make drafts or paint in Paint first (section 2).')
        ct.convert_masks(d)
        if ct.check(d) != 0:
            raise RuntimeError('the check found problems (listed in the output below).')
        return f'Done: masks of {d.name} are ready. Do the same for the other set, then train (section 4).'

    # ── step 6 ───────────────────────────────────────────────────────────────────
    def _need_masks(self, d):
        if not any((d / 'masks').glob('*.png')):
            raise RuntimeError(f'{d.relative_to(TRAIN_ROOT).as_posix()} has no masks yet: make them (section 3).')

    def _crops(self):
        d = TRAIN_ROOT / self.train_set.value
        self._need_masks(d)
        dest = ct.make_crops(d, int(self.size_in.value), int(self.per_in.value), self._crop_choice())
        return f'Done: crops are in {dest}. Next: train the random forest.'

    def _train_forest(self):
        name = self.rf_name.value.strip()
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', name):
            raise RuntimeError('the model name may contain only letters, digits, _ . and -.')
        d = TRAIN_ROOT / self.train_set.value
        if self.rf_on_in.value == 'crops':
            d = d.parent / (d.name + '_crops')
            if not d.is_dir():
                raise RuntimeError('no crops yet: press Make crops, or choose "Full frames".')
        self._need_masks(d)
        quick = self.rf_mode.value == 'quick'
        self.job['rf_quick'] = quick
        pkl = cb.train_forest(d, name, self._log, quick=quick, trees=int(self.rf_trees.value or 32),
                              depth=int(self.rf_depth.value or 0))
        return f'Done: random forest saved as {pkl}. Next: score it on the test set (section 5).'

    def _train_network(self):
        d = TRAIN_ROOT / self.train_set.value
        self._need_masks(d)
        if ct.check(d) != 0:
            raise RuntimeError('the training set has problems (listed below): fix them in section 3 first.')
        name = self.nn_name.value.strip()
        info = self.ready.get('info') or {}
        if info.get('torch') and not info.get('patched'):
            raise RuntimeError('the CHROMAS training patch is not applied (see Setup): chromas train would stop at once.')
        model = cb.train_network(d, name, int(self.epochs_in.value), int(self.val_in.value), self.start_in.value or None,
                                 self._log)
        self.run_sel.options = {'(choose a run)': ''} | run_results()
        self.run_sel.value = str(model.parent)
        return f'Done: network saved as {model}. Its plots are shown under the network in section 4. Next: score it (section 5).'

    # ── step 7 ───────────────────────────────────────────────────────────────────
    def _score(self):
        d = TRAIN_ROOT / self.test_set.value
        self._need_masks(d)
        if self.test_set.value == self.train_set.value:
            self._log('NOTE: the test set is the training set: these scores show memorising, not how well it works.')
        if not (self.score_lookup.value or self.score_forests.value or self.score_nets.value):
            raise RuntimeError('choose a lookup table, a random forest or a network to score.')
        out = d / f'scores_{time.strftime("%Y%m%d_%H%M%S")}.csv'
        cb.score_models(d, self.score_lookup.value or None, list(self.score_forests.value), self._log,
                        networks=list(self.score_nets.value), out=out)
        self._show_scores(out)
        return f'Done: scores below (and in {out.name} in the test set\'s folder).'

    def _show_scores(self, csv):
        try:
            df = pd.read_csv(csv)
        except Exception:
            self.score_view.objects = []
            return
        g = df.groupby('method', sort=False)
        mean = g[['dice', 'iou', 'precision', 'recall']].mean()
        tot = g[['n_found', 'n_true', 'n_extra']].sum()
        table = pd.DataFrame({'Dice': mean['dice'].round(3), 'IoU': mean['iou'].round(3),
                              'precision': mean['precision'].round(3), 'recall': mean['recall'].round(3),
                              'found': tot['n_found'].astype(str) + ' of ' + tot['n_true'].astype(str),
                              'extra': tot['n_extra']}).reset_index()
        best = table.loc[table['Dice'].idxmax(), 'method']
        self.score_view.objects = [
            pn.pane.Markdown(f'**Mean over {df["image"].nunique()} test frames** (highest Dice: {best})'),
            pn.widgets.Tabulator(table, show_index=False, disabled=True, theme='simple', sizing_mode='stretch_width',
                                 height=40 + 34 * len(table))]

    # ── step 8 ───────────────────────────────────────────────────────────────────
    def _use(self, _):
        import chromas_view
        model = self.use_in.value
        form = chromas_view.run_form_widgets()
        if not model:
            self._say('Failed: no trained model yet (section 4).')
            return
        if form is None:
            self._say(f'Failed: the Run CHROMAS form is not open yet. Open the Datasets tab once, then press this again '
                      f'(or put {model} in its Model file box).')
            return
        method_in, weights_in = form
        if not model.endswith('.pkl'):
            method_in.value = 'neuralnet'
        elif method_in.value not in ('randomforest', cb.RF_KEEP_SMALL):
            method_in.value = cb.RF_KEEP_SMALL          # keeps the small chromatophores (squid modification)
        weights_in.value = model
        self._say(f'Done: Run CHROMAS in the Datasets tab now uses {method_in.value} with {Path(model).name}.')


def training_panel():
    """The Training tab."""
    return TrainingTab().panel
