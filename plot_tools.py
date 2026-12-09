"""A full-screen button and an opaque white background on every Bokeh plot of the dashboard.

White background: the dashboard theme makes a figure's border transparent, so a plot downloaded with the toolbar's
save button had a transparent area around it (a checkerboard in image viewers).  _white_figure() makes the figure
opaque white, with dark labels (the same fix as the CTD dashboard).

Bokeh's FullscreenTool adds a button to a plot's toolbar that expands that plot to fill the screen (Esc returns).
HoloViews has no option for it, so a plot hook adds it.  enable() sets the hook as a default for the element types
the dashboard draws; a plot made of several elements gets one button.  Call enable() after hv.extension('bokeh').

Filling the screen: Bokeh's button (3.9) only asks the browser to show the plot's box full screen; the plot inside keeps
the size its options gave it (most have a fixed height), so it stayed a strip or a small square on a black screen.
enable() also loads FULLSCREEN_FIT_JS on the page: when any element goes full screen, it switches the Bokeh plot(s) in
that box to stretch both ways, and on leaving full screen it puts back each one's own sizing exactly, so the page
layout is unchanged.  A layout of several plots (one shared toolbar) goes full screen as a whole and its plots share
the screen.  Plots that keep the frame's shape (data_aspect) stay in shape, centred.  Check it again after a Bokeh
upgrade past 3.9 (it relies on Bokeh.index and each view's .el / child views).

Picture pairs sized to the page: plots tagged 'gl_fit_pair:<height/width>' (fit_pair_hook; the colour picker's two
frames) get an explicit frame size in pixels, half the width the page gives the pair each (inside a 'gl-fit-row':
the row's width less its 'gl-fit-side' column, so the pair sits beside that column with no gap), with the frame's shape,
capped so the pair is at most 90% of the window's height, and so that everything from the nearest element above with
css class 'gl-fit-anchor' (the picker's Load video button) down to the nearest element below with css class
'gl-fit-anchor-bottom' (its run button) fits in the visible page.  Their layout has no fixed height, so it is exactly as tall
as the pictures (no blank band).  Explicit sizes are used because Bokeh's own 'scale_both' sizing left the pictures at
their minimum size in one browser (Edge, 2026-12-08) while it worked in Chromium.  Size following width can loop
through the page's scrollbar (bigger -> scrollbar -> narrower -> smaller -> no scrollbar ...), which once froze the
browser, so a frame is only resized when its width is off by more than 12 px (a scrollbar changes it by about 8),
and never while a plot is full screen.

Browser zoom (Ctrl + / -): the window's size is taken as it would be at 100% zoom (CSS size times the zoom, from
devicePixelRatio), so the pair keeps its size in CSS pixels and grows and shrinks on screen with the text, as the rest
of the page does.  Zoomed in, the page may then need scrolling, as any page does.
"""
import base64
import contextlib
import time

import holoviews as hv
import panel as pn
from bokeh.models import FullscreenTool

FULLSCREEN_FIT_JS = r"""
(function () {
  if (window.__glFullscreenFit) { return; }
  window.__glFullscreenFit = true;
  var KINDS = /^(Figure|Plot|GridPlot|GridBox)$/;
  var saved = null;                                   // [[model, its own sizing], ...] while a plot is full screen
  function walk(view, out) {
    out.push(view);
    var kids = [];
    try { kids = view.child_views || Array.from(view.children()); } catch (e) { kids = []; }
    for (var i = 0; i < kids.length; i++) { walk(kids[i], out); }
    return out;
  }
  function viewOf(el) {
    if (!window.Bokeh || !Bokeh.index) { return null; }
    var roots = Array.from(Bokeh.index.roots);
    for (var i = 0; i < roots.length; i++) {
      var all = walk(roots[i], []);
      for (var j = 0; j < all.length; j++) { if (all[j].el === el) { return all[j]; } }
    }
    return null;
  }
  function restore() {
    if (!saved) { return; }
    for (var i = 0; i < saved.length; i++) { saved[i][0].setv(saved[i][1]); }
    saved = null;
  }
  function onChange() {
    var el = document.fullscreenElement || document.webkitFullscreenElement || null;
    restore();
    if (el) {
      var view = viewOf(el);
      if (view) {
        saved = [];
        var all = walk(view, []);
        for (var i = 0; i < all.length; i++) {
          var m = all[i].model;
          if (!m || !KINDS.test(m.type)) { continue; }
          var own = {sizing_mode: m.sizing_mode, width: m.width, height: m.height,
                     max_width: m.max_width, max_height: m.max_height};
          var full = {sizing_mode: 'stretch_both', max_width: null, max_height: null};
          if ('frame_width' in m) { own.frame_width = m.frame_width; own.frame_height = m.frame_height;
                                    full.frame_width = null; full.frame_height = null; }
          var r = m.type === 'Figure' ? pairRatio(m) : null;
          if (r !== null) {                               // a picture pair: largest size that keeps the frame's shape
            var fw = Math.floor(window.innerWidth / 2) - 30;
            if (fw * r > window.innerHeight - 90) { fw = Math.floor((window.innerHeight - 90) / r); }
            full = {frame_width: fw, frame_height: Math.round(fw * r)};
          }
          saved.push([m, own]);
          m.setv(full);
        }
      }
    }
    window.dispatchEvent(new Event('resize'));
  }
  document.addEventListener('fullscreenchange', onChange);
  document.addEventListener('webkitfullscreenchange', onChange);

  // picture pairs that fit their height to their width (tag 'gl_fit_pair:<height/width>', see the module docstring)
  var fitted = new WeakSet(), pairs = [];
  // browser zoom (Ctrl + / -): the pair is sized from the window, which in CSS pixels shrinks as the zoom grows, so it
  // would keep the same size on screen while the text grows.  zoom() is the zoom relative to the page's first view
  // (devicePixelRatio, which includes the zoom, over its value at 100% zoom); the window's size is scaled by it
  // before fitting, so the pictures grow and shrink with the text.  The 100% value is estimated once from
  // outerWidth / innerWidth (the zoom on a normal window), rounded to the browser's zoom steps, 100% when unclear.
  var baseDpr = (function () {
    var dpr = window.devicePixelRatio || 1, z = 1;
    if (window.outerWidth && window.innerWidth) {
      var est = window.outerWidth / window.innerWidth, steps = [0.25, 0.33, 0.5, 0.67, 0.75, 0.8, 0.9, 1, 1.1, 1.25,
        1.5, 1.75, 2, 2.5, 3, 4, 5], best = 1;
      for (var i = 0; i < steps.length; i++) { if (Math.abs(steps[i] - est) < Math.abs(best - est)) { best = steps[i]; } }
      if (Math.abs(best - est) < 0.04 * best) { z = best; }
    }
    return dpr / z;
  })();
  function zoom() { return (window.devicePixelRatio || 1) / baseDpr; }
  function pairRatio(m) {
    var tags = m.tags || [];
    for (var i = 0; i < tags.length; i++) {
      if (typeof tags[i] === 'string' && tags[i].indexOf('gl_fit_pair:') === 0) { return parseFloat(tags[i].slice(12)); }
    }
    return null;
  }
  function visibleHeight(el) {                                // height of the scrolling area that shows el (not the
    var n = el;                                               // template's header bar): its nearest scrolling ancestor
    while (n) {
      if (n.nodeType === 1 && n !== document.documentElement && n !== document.body) {
        var st = getComputedStyle(n);
        if (/(auto|scroll)/.test(st.overflowY) && n.scrollHeight > n.clientHeight) { return n.clientHeight; }
      }
      n = n.parentNode || n.host || null;                    // .host: step out of a shadow root
    }
    var bar = document.querySelector('#header, header, .header');
    return window.innerHeight - (bar ? bar.getBoundingClientRect().height : 0);
  }
  function anchors(name) {
    var out = [], roots = Array.from(Bokeh.index.roots);
    for (var i = 0; i < roots.length; i++) {
      var all = walk(roots[i], []);
      for (var j = 0; j < all.length; j++) {
        var m = all[j].model, cls = (m && m.css_classes) || [];
        if (cls.indexOf(name) >= 0 && all[j].el.isConnected) { out.push(all[j].el); }
      }
    }
    return out;
  }
  function anchorAbove(top) {                                  // the nearest 'gl-fit-anchor' element above `top`
    var best = null, bestTop = -Infinity, list = anchors('gl-fit-anchor');
    for (var i = 0; i < list.length; i++) {
      var t = list[i].getBoundingClientRect().top;
      if (t < top && t > bestTop) { best = list[i]; bestTop = t; }
    }
    return best;
  }
  function anchorBelow(gr) {                                   // the nearest 'gl-fit-anchor-bottom' element under the
    var best = null, bestTop = Infinity, list = anchors('gl-fit-anchor-bottom');   // pair (overlapping it sideways)
    for (var i = 0; i < list.length; i++) {
      var r = list[i].getBoundingClientRect();
      if (r.top > gr.bottom && r.left < gr.right && r.right > gr.left && r.top < bestTop) { best = list[i]; bestTop = r.top; }
    }
    return best;
  }
  function pairWidth(grid, z) {
    // the width for the pair: inside a 'gl-fit-row', the row's width less its 'gl-fit-side' column (the pair keeps its
    // own size there, so it cannot measure itself); otherwise the width of the pair's parent
    for (var v = grid.parent; v; v = v.parent) {
      var cls = (v.model && v.model.css_classes) || [];
      if (cls.indexOf('gl-fit-row') >= 0) {
        var side = walk(v, []).filter(function (x) { return ((x.model && x.model.css_classes) || []).indexOf('gl-fit-side') >= 0; })[0];
        return v.el.clientWidth * z - (side ? side.el.offsetWidth : 0) - 30;
      }
    }
    var host = grid.parent ? grid.parent.el : grid.el.parentElement;
    return host ? host.clientWidth * z : 0;
  }
  function fitPair(grid, ratio) {
    if (document.fullscreenElement || document.webkitFullscreenElement) { return; }
    var z = zoom();                                             // window sizes as at 100% zoom (in CSS pixels)
    var w = pairWidth(grid, z);
    if (!w) { return; }
    var fw = Math.floor(w / 2) - 30;                            // each frame: half the width less its borders
    // height: from the anchor above the pair (css class 'gl-fit-anchor', e.g. the picker's Load video button) down
    // to the row just under the pair must fit in the window; no anchor: the pair within 90% of the window
    var maxFh = Math.round(window.innerHeight * z * 0.9) - 90;
    var anchor = anchorAbove(grid.el.getBoundingClientRect().top);
    if (anchor) {
      var gr = grid.el.getBoundingClientRect();
      var above = gr.top - anchor.getBoundingClientRect().top;
      // 'gl-fit-anchor-bottom' (the run button) under the pair: keep it on screen too.  Beside the pair it does not
      // depend on the pair's size, so it is left out (counting it would shrink the pair towards nothing).
      var bottom = anchorBelow(gr);
      var below = bottom ? bottom.getBoundingClientRect().bottom - gr.bottom + 10 : 20;
      maxFh = Math.min(maxFh, visibleHeight(grid.el) * z - above - below - 60);   // 60: titles, toolbar
    }
    maxFh = Math.max(maxFh, 150);
    if (fw * ratio > maxFh) { fw = Math.floor(maxFh / ratio); }
    fw = Math.max(fw, 200);
    var fh = Math.round(fw * ratio);
    var parts = walk(grid, []);
    for (var i = 0; i < parts.length; i++) {
      var m = parts[i].model;
      if (!m || m.type !== 'Figure' || pairRatio(m) === null) { continue; }
      if (Math.abs((m.frame_width || 0) - fw) > 12) { m.setv({frame_width: fw, frame_height: fh}); }
    }
  }
  function scanPairs() {
    if (!window.Bokeh || !Bokeh.index) { return; }
    var roots = Array.from(Bokeh.index.roots);
    for (var i = 0; i < roots.length; i++) {
      var all = walk(roots[i], []);
      for (var j = 0; j < all.length; j++) {
        var g = all[j];
        if (!g.model || g.model.type !== 'GridPlot' || fitted.has(g.model)) { continue; }
        var parts = walk(g, []), ratio = null;
        for (var k = 0; k < parts.length && ratio === null; k++) { if (parts[k].model) { ratio = pairRatio(parts[k].model); } }
        if (ratio === null) { continue; }
        fitted.add(g.model);
        pairs.push([g, ratio]);
        (function (grid, r) {
          var host = grid.parent ? grid.parent.el : grid.el.parentElement;
          if (host && window.ResizeObserver) { new ResizeObserver(function () { fitPair(grid, r); }).observe(host); }
          window.addEventListener('resize', function () { fitPair(grid, r); });
          fitPair(grid, r);
        })(g, ratio);
      }
    }
    // fit again once a second: what is above or below a pair can change height (a message appears); the pair's own
    // size does not change those distances, and fitPair ignores small differences, so this cannot loop
    pairs = pairs.filter(function (p) { return p[0].el.isConnected; });
    for (var q = 0; q < pairs.length; q++) { fitPair(pairs[q][0], pairs[q][1]); }
  }
  setInterval(scanPairs, 1000);                              // picks up pairs drawn later (e.g. Load video)
})();
"""

ELEMENTS = ('Curve', 'Scatter', 'Points', 'Image', 'RGB', 'HeatMap', 'Histogram', 'Bars', 'Polygons', 'Labels',
            'Rectangles', 'VSpan', 'HSpan', 'VLine', 'HLine', 'Bounds', 'QuadMesh', 'Area', 'Spikes', 'Path')
_done = {'on': False}


def _white_figure(fig):
    """Opaque white figure, so a downloaded PNG has no transparent (checkerboard) area."""
    from bokeh.models import ColorBar
    fig.background_fill_color = 'white'
    fig.border_fill_color = 'white'
    # The dashboard theme sets border_fill_alpha = 0.  Bokeh does not send a property that equals its default (1.0),
    # so the theme would win; 0.999 is sent and still exports fully opaque.
    fig.background_fill_alpha = 0.999
    fig.border_fill_alpha = 0.999
    fig.outline_line_color = '#888888'
    for ax in list(fig.xaxis) + list(fig.yaxis):
        ax.axis_label_text_color = '#222222'
        ax.major_label_text_color = '#222222'
    if fig.title is not None:
        fig.title.text_color = '#222222'
    for side in (fig.right, fig.left, fig.above, fig.below):
        for item in side:
            if isinstance(item, ColorBar):
                item.background_fill_color = 'white'
                item.background_fill_alpha = 0.999
                item.major_label_text_color = '#222222'
                item.title_text_color = '#222222'


def _add_fullscreen(plot, element):
    fig = plot.state
    try:
        _white_figure(fig)
    except Exception:                     # never let styling break a plot
        pass
    tools = getattr(fig, 'tools', None)
    if tools is None or getattr(fig, 'toolbar_location', 'right') is None:
        return
    if not any(isinstance(t, FullscreenTool) for t in tools):
        fig.add_tools(FullscreenTool())


def fit_pair_hook(ratio):
    """A HoloViews plot hook that tags a plot for the picture-pair fitting in FULLSCREEN_FIT_JS (ratio = frame
    height / width).  Hooks given in .opts replace the defaults, so this one also adds the full-screen button."""
    tag = f'gl_fit_pair:{float(ratio):.5f}'

    def hook(plot, element):
        _add_fullscreen(plot, element)
        fig = plot.state
        if tag not in (fig.tags or []):
            fig.tags = list(fig.tags or []) + [tag]
    return hook


def _load_fullscreen_fit():
    """Put FULLSCREEN_FIT_JS on the page.  Panel keeps js_files per browser session, so this runs on every call of
    enable() (each new session runs the dashboard script again), not only on the first."""
    url = 'data:text/javascript;base64,' + base64.b64encode(FULLSCREEN_FIT_JS.encode()).decode()
    if pn.config.js_files.get('gl_fullscreen_fit') != url:
        pn.config.js_files = {**pn.config.js_files, 'gl_fullscreen_fit': url}


def enable():
    _load_fullscreen_fit()
    if _done['on']:
        return
    opts = []
    for name in ELEMENTS:
        el = getattr(hv.opts, name, None)
        if el is not None:
            opts.append(el(hooks=[_add_fullscreen]))
    hv.opts.defaults(*opts, backend='bokeh')
    _done['on'] = True


@contextlib.contextmanager
def timing(tab, label):
    """Prints how long a part of a tab took to build (server side, in the terminal that runs the dashboard); drawing in
    the browser comes on top of this."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        print(f'[{tab}] {label}: {time.perf_counter() - t0:.2f} s', flush=True)
