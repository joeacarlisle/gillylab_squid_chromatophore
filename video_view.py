"""Video tab for the dashboard: prepare a video for CHROMAS.

Runs the ffprobe and ffmpeg steps (video_prep.py): check the video, see the first frame with the crop drawn on it,
make an H.264 .mp4 copy (cropped and/or trimmed if wanted) in the CHROMAS data folder, and check that the copy has the
same frames and frame rate.  The original is never changed.  Runs in a background thread, one job at a time.
"""
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import panel as pn
import section_card as sc
from bokeh.models import BoxAnnotation, BoxSelectTool, ColumnDataSource, CustomJS, Range1d
from bokeh.plotting import figure

import chromas_bridge as cb
import dataset_state
import video_prep as vp

_job = {'running': False, 'log': [], 'status': '', 'started': 0.0}
_lock = threading.Lock()


def _log(text):
    with _lock:
        _job['log'].extend(l for l in str(text).splitlines() if l.strip())


EDITOR_MAX_W = 960         # the frame is sent to the browser at most this wide; the box works in full-frame pixels


def box_to_crop(x0, x1, y0, y1, W, H):
    """A box in full-frame pixels (edges in any order, possibly outside the frame) -> (x, y, w, h) inside the frame,
    all even (H.264 4:2:0 needs an even width and height; an even x and y keep the crop exact), or None for the whole frame."""
    xa, xb = sorted((min(max(x0, 0), W), min(max(x1, 0), W)))
    ya, yb = sorted((min(max(y0, 0), H), min(max(y1, 0), H)))
    x, y = int(xa) // 2 * 2, int(ya) // 2 * 2
    w = max(2, int(round((xb - x) / 2.0)) * 2)
    h = max(2, int(round((yb - y) / 2.0)) * 2)
    w, h = min(w, (W - x) // 2 * 2), min(h, (H - y) // 2 * 2)
    if (x, y, w, h) == (0, 0, W // 2 * 2, H // 2 * 2):
        return None
    return x, y, w, h


def video_groups(st):
    """{folder label: {file label: full path}} for the videos the dashboard can find: the CHROMAS data folder, this
    project's examples/<name>/ folders.  Newest first within each folder.  The project's videos/ folder (the Signal
    tab's demo and jeb clips) is left out: those are not CHROMAS recordings."""
    folders = [('CHROMAS data folder', st['data_dir'])]
    ex = cb.BASE_DIR / 'examples'
    if ex.is_dir():
        folders += [(f'examples/{d.name}/', d) for d in sorted(ex.iterdir()) if d.is_dir()]
    groups = {}
    for label, folder in folders:
        if not Path(folder).is_dir():
            continue
        files = sorted((f for f in Path(folder).iterdir() if f.is_file() and f.suffix.lower() in cb.VIDEO_EXTS),
                       key=lambda f: f.stat().st_mtime, reverse=True)
        if files:
            groups[label] = {f'{f.name}  ({f.stat().st_size / 1e6:.0f} MB)': str(f.resolve()) for f in files}
    return groups


def _rgba(frame_bgr):
    """A BGR frame, shrunk to at most EDITOR_MAX_W wide, as the uint32 RGBA array Bokeh's image_rgba wants."""
    import cv2
    scale = min(1.0, EDITOR_MAX_W / frame_bgr.shape[1])
    if scale < 1:
        frame_bgr = cv2.resize(frame_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    rgba = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGBA))
    return rgba.view(np.uint32).reshape(rgba.shape[:2])


def video_panel():
    st = cb.settings()
    NONE = '(choose a video)'
    video_sel = pn.widgets.Select(name='Original video', width=520)
    refresh_btn = pn.widgets.Button(name='Refresh list', width=110)
    src_in = pn.widgets.TextInput(name='Or type a file name or full path (used instead of the list when filled in)',
                                  placeholder=r'C:\Videos\clip.avi', width=520)

    def _fill_list(_=None):
        groups = video_groups(st)
        keep = video_sel.value
        video_sel.groups = {'Nothing chosen': {NONE: ''}, **groups}
        values = [v for g in groups.values() for v in g.values()]
        video_sel.value = keep if keep in values else ''
    _fill_list()
    check_btn = pn.widgets.Button(name='Check video', button_type='primary', width=130)
    crop_in = pn.widgets.TextInput(name='Crop: x y width height (empty = whole frame)', placeholder='1000 0 920 1080', width=300)
    at_in = pn.widgets.FloatSlider(name='Preview time (s)', value=0.0, start=0.0, end=10.0, step=0.05, width=260)
    frame_btn = pn.widgets.Button(name='Show frame and crop box', width=190)
    grid_btn = pn.widgets.Button(name='Show 4 frames', width=130)
    advice_btn = pn.widgets.Button(name='Check crop', width=110)
    reset_btn = pn.widgets.Button(name='Reset crop and options', width=190)
    click_btn = pn.widgets.Button(name='Make clicking copy at the preview time', width=290)
    rev_in = pn.widgets.Checkbox(name='Reverse (the preview-time frame becomes the first frame)', value=False)
    name_in = pn.widgets.TextInput(name='Output name (empty = automatic)', placeholder='cropped.mp4', width=260)
    crf_in = pn.widgets.IntInput(name='CRF (quality)', value=16, start=0, end=40, step=1, width=110)
    start_in = pn.widgets.FloatInput(name='Start (s)', value=0.0, start=0.0, step=1.0, width=100)
    len_in = pn.widgets.FloatInput(name='Length (s, 0 = to end)', value=0.0, start=0.0, step=1.0, width=150)
    data_in = pn.widgets.Checkbox(name='Save in the CHROMAS data folder', value=True)
    over_in = pn.widgets.Checkbox(name='Replace an existing file', value=False)
    make_btn = pn.widgets.Button(name='Make H.264 copy and check it', button_type='success', width=240)
    status = pn.pane.Alert('', alert_type='info', visible=False, sizing_mode='stretch_width')
    bar = pn.indicators.Progress(name='Working', active=False, visible=False, width=300, bar_color='primary')
    info_md = pn.pane.Markdown('', sizing_mode='stretch_width')
    checks_tbl = pn.widgets.Tabulator(pd.DataFrame(columns=['Check', 'Result', 'Detail']), show_index=False, disabled=True,
                                      visible=False, sizing_mode='stretch_width', layout='fit_data_stretch')
    frame_pane = pn.pane.PNG(None, visible=False, sizing_mode='scale_width', max_width=900)

    # Crop editor: the frame with a box on it.  Drag on the frame to draw a box; drag inside it to move it and drag its
    # edges or corners to resize it.  The crop numbers follow (even, inside the frame); typing numbers moves the box.
    # Drawing and editing happen in the browser; the box's edges come back to the server, which writes the numbers.
    doc = pn.state.curdoc
    img_src = ColumnDataSource(data=dict(image=[], x=[], y=[], dw=[], dh=[]))
    fig = figure(x_range=Range1d(0, 1920), y_range=Range1d(1080, 0), tools='', toolbar_location=None,
                 frame_width=900, frame_height=506, min_border=0, x_axis_location='above')
    img_r = fig.image_rgba(image='image', x='x', y='y', dw='dw', dh='dh', source=img_src)
    fig.grid.visible = False
    fig.axis.axis_label_text_font_size = fig.axis.major_label_text_font_size = '9pt'
    box = BoxAnnotation(left=0, right=1, top=0, bottom=1, visible=False, editable=True,
                        fill_color='red', fill_alpha=0.08, line_color='red', line_width=3, line_alpha=1.0)
    fig.add_layout(box)
    draw = BoxSelectTool(renderers=[img_r], select_every_mousemove=False)
    draw.overlay.line_color, draw.overlay.line_dash, draw.overlay.fill_alpha = 'red', 'dashed', 0.05
    fig.add_tools(draw)
    fig.toolbar.active_drag = draw
    # when a box is drawn, move the crop box there (in the browser, so it appears at once)
    fig.js_on_event('selectiongeometry', CustomJS(args=dict(box=box), code='''
        const g = cb_obj.geometry
        if (!cb_obj.final || g.type !== 'rect') return
        box.setv({left: Math.min(g.x0, g.x1), right: Math.max(g.x0, g.x1),
                  top: Math.min(g.y0, g.y1), bottom: Math.max(g.y0, g.y1), visible: true})
    '''))
    fig.visible = False
    editor_pane = pn.pane.Bokeh(fig, visible=False)
    editor_note = pn.pane.Markdown('', visible=False, sizing_mode='stretch_width')
    editor = {'W': None, 'H': None, 'busy': False, 'pending': None}
    advice_md = pn.pane.Markdown('', visible=False, sizing_mode='stretch_width')
    log_view = pn.widgets.TextAreaInput(name='Output (newest first)', value='', disabled=True, height=180, sizing_mode='stretch_width')
    state = {'info': None, 'path': None, 'last': None}

    def _box_from_text():
        """Put the box where the crop text says; no box when the text is empty (whole frame).  An invalid text leaves
        the box where it is."""
        if not editor['W']:
            return
        try:
            crop = vp.parse_crop(crop_in.value)
        except ValueError:
            return
        editor['busy'] = True
        try:
            if crop:
                x, y, w, h = crop
                box.update(left=x, right=x + w, top=y, bottom=y + h, visible=True)
            else:
                box.visible = False
        finally:
            editor['busy'] = False

    def _box_soon(*_):
        """Run _box_from_text on the server's next tick, where changes to the plot reach the browser."""
        if editor['busy']:
            return
        if doc is not None:
            doc.add_next_tick_callback(_box_from_text)
        else:
            _box_from_text()

    def _text_from_box(attr, old, new):
        """The box was drawn, moved or resized: write the crop it now covers into the crop text."""
        if editor['busy'] or not editor['W'] or not box.visible:
            return
        crop = box_to_crop(box.left, box.right, box.top, box.bottom, editor['W'], editor['H'])
        text = ' '.join(map(str, crop)) if crop else ''
        if crop_in.value != text:
            editor['busy'] = True
            try:
                crop_in.value = text
            finally:
                editor['busy'] = False

    for _a in ('left', 'right', 'top', 'bottom', 'visible'):
        box.on_change(_a, _text_from_box)
    crop_in.param.watch(_box_soon, 'value')

    def _apply_pending():
        """Show a frame read in the background (called on the server's own thread: from the poller, or as a next-tick
        callback while the preview slider is dragged)."""
        item, editor['pending'] = editor['pending'], None
        if item is None:
            return
        frame, W, H, note = item
        new_size = (W, H) != (editor['W'], editor['H'])
        editor.update(W=W, H=H)
        img_src.data = dict(image=[_rgba(frame)], x=[0], y=[0], dw=[W], dh=[H])
        if new_size:
            fig.x_range.update(start=0, end=W)
            fig.y_range.update(start=H, end=0)
            fig.frame_height = int(round(fig.frame_width * H / W))
            _box_from_text()
        if note:
            editor_note.object, editor_note.visible = note, True
        if not editor_pane.visible:
            frame_pane.visible = False
            fig.visible = editor_pane.visible = True
        live['shown'].set()

    # Live preview: while the preview slider is dragged, frames are read in a background thread from a video kept open,
    # and each one is shown as soon as the server is free.  Only the newest slider position is read; positions passed
    # while a frame was being read or shown are skipped, so the picture keeps up with the slider.
    live = {'want': None, 'running': False, 'cap': None, 'path': None, 'shown': threading.Event()}

    def _live_loop():
        import cv2
        while True:
            with _lock:
                t, live['want'] = live['want'], None
                if t is None:
                    live['running'] = False
                    return
            path, info = state['path'], state['info']
            try:
                if live['path'] != path or live['cap'] is None:
                    if live['cap'] is not None:
                        live['cap'].release()
                    live['cap'], live['path'] = cv2.VideoCapture(str(path)), path
                idx = int(round(t * info['fps'])) if info['fps'] else 0
                live['cap'].set(cv2.CAP_PROP_POS_FRAMES, max(0, min(idx, info['frames'] - 1)))
                ok, frame = live['cap'].read()
                if not ok:
                    continue
                live['shown'].clear()
                editor['pending'] = (frame, info['width'], info['height'], f'*Frame at {t:.2f} s (frame {idx}).*')
                if doc is not None:
                    doc.add_next_tick_callback(_apply_pending)
                    live['shown'].wait(timeout=2.0)      # one frame at a time: wait until this one is on its way
            except Exception as exc:                     # a bad read skips this position; the next one may work
                _log(f'Preview at {t:.2f} s failed: {exc}')

    def _source():
        text = src_in.value.strip().strip('"')
        if not text:
            if video_sel.value:
                return Path(video_sel.value)
            raise ValueError('Choose a video in the list first (or type its name or full path in the box under it).')
        return cb.find_video(text, st)

    def _crop(info):
        crop = vp.parse_crop(crop_in.value)
        if crop and info:
            vp.check_crop(crop, info)
        return crop

    def _start(fn, label):
        with _lock:
            if _job['running']:
                return
            _job.update(running=True, log=[], status=f'{label} ...', started=time.time())

        def work():
            try:
                msg = f'Done: {fn()}'
            except Exception as exc:
                msg = f'Failed: {exc}'
            with _lock:
                _job.update(running=False, status=msg)
        threading.Thread(target=work, daemon=True).start()
        poller()

    def _check(_):
        def run():
            path = _source()
            info = vp.probe(path, _log)
            state.update(info=info, path=path)
            _set_range(info)
            info_md.object = (f'**{path.name}**  \n{vp.describe(info)}  \n'
                              f'Measured with {info["tool"]}. '
                              + ('This is **not H.264**: make a copy (below) before CHROMAS.' if info['codec'] != 'h264'
                                 else 'Already H.264.'))
            return f'{path.name}: {vp.describe(info)}'
        _start(run, 'Checking the video')

    view_btns = (frame_btn, grid_btn, advice_btn)

    def _mark(active):
        """Highlight the view button last used."""
        for b in view_btns:
            b.button_type = 'primary' if b is active else 'default'

    def _at(info):
        """The 'Frame at' time, kept inside the video (the last frame is at duration - 1 frame)."""
        last = max(0.0, info['seconds'] - (1.0 / info['fps'] if info['fps'] else 0.0))
        return min(float(at_in.value or 0.0), last)

    def _set_range(info):
        """The preview slider runs from 0 to the last frame of the video."""
        last = max(0.05, info['seconds'] - (1.0 / info['fps'] if info['fps'] else 0.0))
        at_in.end = round(last, 2)
        if at_in.value > at_in.end:
            at_in.value = at_in.end

    def _info_for(path):
        info = state['info'] if state['path'] == path else vp.probe(path, _log)
        state.update(info=info, path=path)
        _set_range(info)
        return info

    def _frame(_):
        def run():
            path = _source()
            info = _info_for(path)
            _crop(info)                      # a typed crop that does not fit the frame is reported, not drawn
            at = _at(info)
            editor['pending'] = (vp.read_frame(path, at), info['width'], info['height'], '')
            return (f'frame at {at:.2f} s, {info["width"]} x {info["height"]} px. Drag on the frame to draw the crop box; '
                    'drag inside it to move it, drag its edges or corners to resize it.')
        _mark(frame_btn); state['last'] = 'frame'
        _start(run, 'Reading a frame')

    def _grid(_):
        def run():
            path = _source()
            info = _info_for(path)
            crop = _crop(info)
            frame_pane.object = vp.frames_grid(path, crop, 4)
            frame_pane.visible = True
            fig.visible = editor_pane.visible = False
            return ('4 frames from the start to the end' + ('; the red rectangle is the crop' if crop else ' (no crop given)'))
        _mark(grid_btn); state['last'] = None
        _start(run, 'Reading frames')

    def _advice(_):
        def run():
            path = _source()
            info = _info_for(path)
            crop = _crop(info)
            icon = {'ok': 'OK', 'warn': 'CHECK', 'info': 'NOTE'}
            advice_md.object = '**Checks of this crop**' + ('' if crop else ' (no crop typed: the whole frame)') + '\n\n' + '\n'.join(
                f'- **{icon[l]}** {t}' for l, t in vp.crop_advice(path, info, crop))
            advice_md.visible = True
            return 'checks are shown below the buttons'
        _mark(advice_btn); state['last'] = None
        _start(run, 'Checking the crop')

    def _show_result(res, hint):
        state.update(info=res['before'])
        checks_tbl.value = pd.DataFrame([(n, r.upper(), t) for n, r, t in res['checks']], columns=['Check', 'Result', 'Detail'])
        checks_tbl.visible = True
        info_md.object = (f'**Copy:** `{res["out"]}`  \n{vp.describe(res["after"])}  \nRecord: `{res["record"]}`  \n' + hint)
        if not res['ok']:
            raise RuntimeError('a check failed (see the table): do not use this copy')

    def _make(_):
        def run():
            path = _source()
            crop = vp.parse_crop(crop_in.value)
            out_dir = st['data_dir'] if data_in.value else path.parent
            res = vp.make_copy(path, name_in.value.strip() or None, crop, int(crf_in.value), float(start_in.value),
                               float(len_in.value), out_dir, over_in.value, log=_log)
            _show_result(res, 'Type this name in the Datasets tab, **Video** box.' if data_in.value else
                         'It is not in the CHROMAS data folder: give its full path in the Datasets tab.')
            return f'{res["out"].name} is ready.'
        _start(run, 'Making the copy')

    def _click(_):
        def run():
            path = _source()
            info = _info_for(path)
            crop = _crop(info)
            out_dir = st['data_dir'] if data_in.value else path.parent
            peak = float(at_in.value)
            res = vp.make_click_copy(path, peak, crop, int(crf_in.value), name_in.value.strip() or None, out_dir, over_in.value,
                                     rev_in.value, log=_log)
            stem = res['out'].stem
            _show_result(res, '**For clicking colours only, not for analysis.** In the Datasets tab put `' + stem + '` in the '
                         '**Video** box, choose **lookup**, and run (CHROMAS opens a window for the clicks). The first frame is the frame at '
                         f'{peak:g} s' + (' (the copy is reversed)' if rev_in.value else '') + '. Afterwards the table is saved in '
                         f'the CHROMAS output folder as `{stem}.lookup_table.npz`: copy it, in that folder, to `<name of the real video>.lookup_table.npz` so the real video uses it.')
            return f'{res["out"].name} is ready ' + ('; ' + ' '.join(res['notes']) if res['notes'] else '')
        _start(run, 'Making the clicking copy')

    def _slider(_):
        """Dragging the preview time shows that frame at once, when the last view was the frame with the crop box."""
        if state['last'] != 'frame' or not state['info'] or not state['path'] or _job['running']:
            return
        t = _at(state['info'])
        with _lock:
            live['want'] = t
            if live['running']:
                return
            live['running'] = True
        threading.Thread(target=_live_loop, daemon=True).start()

    def _poll():
        with _lock:
            lines, msg, running, started = list(_job['log'][-80:]), _job['status'], _job['running'], _job['started']
        _apply_pending()
        editor_note.visible = bool(msg)
        editor_note.object = f'*{msg}*'
        log_view.value = '\n'.join(reversed(lines))
        status.visible = bool(msg)
        status.object = msg
        status.alert_type = 'info' if running else ('danger' if msg.startswith('Failed') else 'success')
        bar.visible = bar.active = running
        for b in (check_btn, frame_btn, grid_btn, advice_btn, make_btn, click_btn):
            b.disabled = running
        if running:
            secs = int(time.time() - started)
            status.object = f'{msg} {secs // 60}:{secs % 60:02d} elapsed'

    poller = dataset_state.poll_while_running(_poll, lambda: _job['running'], period=1000)
    check_btn.on_click(_check)
    refresh_btn.on_click(_fill_list)

    def _chosen(event):
        if event.new:
            src_in.value = ''
            _frame(None)
    video_sel.param.watch(_chosen, 'value')
    frame_btn.on_click(_frame)
    grid_btn.on_click(_grid)
    advice_btn.on_click(_advice)
    make_btn.on_click(_make)
    click_btn.on_click(_click)

    def _reset(_):
        # the crop, the preview time and the copy options back to how the tab opened; the video named above and the
        # results of Check video stay
        crop_in.value = ''
        at_in.value = 0.0
        rev_in.value = False
        name_in.value = ''
        crf_in.value, start_in.value, len_in.value = 16, 0.0, 0.0
        data_in.value, over_in.value = True, False
        frame_pane.visible = advice_md.visible = editor_pane.visible = fig.visible = False
    reset_btn.on_click(_reset)
    at_in.param.watch(_slider, 'value')

    intro = pn.pane.Markdown(
        '### Prepare a video for CHROMAS\n'
        'CHROMAS wants an H.264 `.mp4` with the same frames as the original, cropped to the region of interest. This tab '
        'does the steps with ffmpeg and ffprobe: **Check video** reads the codec, size, frame '
        'rate and the exact number of frames; **Show frame and crop box** shows the frame so you can draw the crop as a red box, then move and resize it, and **Show 4 frames** shows four times from start to end; '
        '**Make H.264 copy** writes the copy to the CHROMAS data folder and checks it against the original. '
        '**The original is never changed.** A record (the commands, the checksum of the original, before and after) is '
        'saved in `processed/video_prep/`. CRF 16 is a starting value that lost nothing visible on the 2024 video; lower is larger.',
        sizing_mode='stretch_width')
    return pn.Column(
        intro,
        pn.pane.Markdown(f'The copy goes to `{st["data_dir"]}` unless you untick the box.'),
        pn.Row(video_sel, pn.Column(pn.Spacer(height=22), pn.Row(refresh_btn, check_btn))),
        src_in,
        pn.Row(crop_in, at_in),
        pn.Row(frame_btn, grid_btn, advice_btn, reset_btn),
        editor_note, editor_pane, frame_pane, advice_md,
        pn.pane.Markdown('**Crop box.** On the frame, press and drag to draw the crop box (drawing again replaces it). Drag '
                         'inside the box to move it, drag its edges or corners to resize it. The **Crop** numbers follow (rounded '
                         'to even numbers and kept inside the frame); typing numbers moves the box. No box means the whole frame. '
                         '**Reset crop and options** clears it.',
                         sizing_mode='stretch_width'),
        pn.pane.Markdown('**Preview time (s)** is the time, in seconds from the start of the video, of the frame that **Show frame '
                         'and crop box** displays (the frame follows the slider while you drag it). It runs from 0 to the end once the video has been checked. Choose a time '
                         'when the chromatophores you want to measure are **largest**, so the crop is placed around them at their '
                         'full size; in a display that is usually near the peak, not at 0 (where they are small). If you are '
                         'unsure, press **Show 4 frames**, which shows four times from start to end, then set the best time here. '
                         'It does not change the copy, which keeps every frame unless you set Start and Length.',
                         sizing_mode='stretch_width'),
        sc.add_arrow(pn.Card(pn.pane.Markdown(vp.CROP_ADVICE, sizing_mode='stretch_width'), title='Recommendations for cropping',
                collapsed=False, sizing_mode='stretch_width')),
        pn.Row(name_in, crf_in, start_in, len_in),
        pn.pane.Markdown('**Clicking copy (for a lookup table).** CHROMAS shows only the first frame of a video to click colours on. '
                         '**Make clicking copy at the preview time** makes a copy whose first frame is the frame at the preview time, '
                         'so you click on large chromatophores (it keeps at least 130 frames, because CHROMAS drops chunks under 100). '
                         'Tick **Reverse** to put the preview-time frame exactly first when it is near the end. Use the copy only to '
                         'click colours, then use the saved table on the real video.', sizing_mode='stretch_width'),
        pn.Row(rev_in, click_btn),
        pn.Row(data_in, over_in, make_btn),
        status, bar, info_md, checks_tbl, log_view, sizing_mode='stretch_width')
