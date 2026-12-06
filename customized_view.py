"""Advanced Analytics tab: reports built for the Gilly lab on top of the CHROMAS areas.

Rate of area change (the "Derivatives" report)
    For each chosen chromatophore, the frame-by-frame rate of change of its area:

        A_mm2[f] = A_px[f] / (pixels per mm)^2
        rate[f]  = (A_mm2[f+1] - A_mm2[f-1]) / 2          (central difference, mm^2 per frame)
        rate[first] = A_mm2[1] - A_mm2[0],  rate[last] = A_mm2[last] - A_mm2[last-1]   (one-sided at the ends)

    This is numpy.gradient, and the same as Igor Pro's Differentiate (central differences) used for the lab's original
    Derivatives.png.  Checked on FASTEC-IL5-714_2024-07-19_000005_Gilly at 400.1765 px/mm: chromatophore #43 peaks at
    10.9e-3 mm^2/frame at frame 17 and falls to -3.2e-3 at frame 38, as in that figure.

    Positive = expanding, negative = retracting.  Per second = per frame x frame rate.

Activation threshold
    A chromatophore's activation frame is the first frame in which its area derivative (the rate plotted, in the
    units chosen) is greater than the value typed in the "Activation Threshold" box.  No value: no activation frames.

Duration
    After the activation frame, the area derivative falls below the negative value typed in the "Retraction Threshold"
    box (a positive number typed there is taken as its negative) and later rises above it again for good.  The end
    frame is the first frame back above that value after which it never falls below it again (to the end of the
    video); brief dips below it after a first recovery therefore push the end later.
    Duration = end frame - activation frame, in frames (and seconds = frames / frame rate).

Saved parameters (params_store.py)
    The tab's settings are saved per dataset as you change them (processed/settings/<dataset>/customized.json) and come
    back when the dataset is chosen again; "Reset to defaults" puts the defaults back.  Pixels per mm belongs to the
    original recording and is shared with the other tabs.  Every download also writes a snapshot - the exact settings,
    the definitions below, pixels per mm and the code version, with a copy of the file - to
    processed/exports/<dataset>/<date-time>_customized/, and the table carries its settings in extra columns.

Reads the areas from processed/gl_chromas.duckdb (table chromas_areas) through chromas_view.
"""
import io
import json

import holoviews as hv
import numpy as np
import pandas as pd
import table_files as tables   # Parquet tables (table_files.py; not PyTables)
import panel as pn

import chromas_view as chv
import chromatophore_views as cv
import params_store as ps
from ppm_control import PpmControl
import section_card as sc

# Colours in the order of the lab's Derivatives figure (Igor Pro style), then more distinct ones.
RATE_COLOURS = ['#ff0000', '#000000', '#00e000', '#ff40c0', '#ff8040', '#909090', '#ff80c0', '#4040ff', '#408000',
                '#00c0ff', '#a000a0', '#808000', '#00a080', '#c08040', '#0080ff']
METHODS = ('Central difference (as the original report)', 'Forward difference (A[f+1] - A[f])')
RATE_UNITS = ('mm² per frame', 'mm² per second', 'pixels per frame')
X_UNITS = ('frames', 'seconds')
TOP_N = 10
TAB = 'customized'
DEFAULTS = {'cells': [], 'rate_unit': RATE_UNITS[0], 'x_unit': X_UNITS[0], 'method': METHODS[0], 'smooth': 1,
            'markers': True, 'activation_threshold': None, 'retraction_threshold': None}
DEFINITIONS = {
    'rate': 'central difference (A[f+1] - A[f-1]) / 2, one-sided at the ends (numpy.gradient; Igor Pro Differentiate); '
            'forward difference A[f+1] - A[f] when chosen. Areas in mm2 = pixels / (pixels per mm)^2',
    'activation_frame': 'first frame whose rate is greater than the activation threshold',
    'end_frame': 'after the activation frame the rate falls below the retraction threshold (negative); the end frame '
                 'is the frame after the last frame below it, so from the end frame on the rate stays above it to the '
                 'end of the video',
    'duration': 'end frame - activation frame (frames); seconds = frames / frame rate',
    'duration_rule': 'last_recovery',
}


def rates(areas, method=METHODS[0], smooth=1):
    """Rate of change of each column of `areas` (index = frame in the video, one column per chromatophore), in the
    units of `areas` per frame.  Gaps (frames CHROMAS did not measure) are left as gaps.  `smooth` > 1 first averages
    the areas over that many frames (centred), which calms single-frame noise but lowers and widens the peaks."""
    a = areas.sort_index()
    a = a.reindex(range(int(a.index.min()), int(a.index.max()) + 1))       # missing frames as NaN, so steps are 1 frame
    if smooth and smooth > 1:
        a = a.rolling(int(smooth), center=True, min_periods=1).mean()
    if method == METHODS[1]:
        return a.shift(-1) - a
    out = pd.DataFrame(index=a.index, columns=a.columns, dtype=float)
    for c in a.columns:
        out[c] = np.gradient(a[c].to_numpy(float)) if a[c].notna().sum() > 1 else np.nan
    return out


def activation_frames(r, threshold):
    """{chromatophore: first frame whose rate is greater than `threshold`, or None if it never is}."""
    out = {}
    for c in r.columns:
        above = r[c][r[c] > threshold]
        out[int(c)] = int(above.index[0]) if len(above) else None
    return out


def retraction_frames(r, act, neg_threshold):
    """{chromatophore: (below, end)}: `below` is the first frame after its activation frame whose rate is below
    `neg_threshold` (a negative value); `end` is the frame after the last frame below it, so from `end` on the rate
    stays above it to the end of the video.  Either is None when it does not happen (not activated, never that low,
    or still below at the end of the video)."""
    out = {}
    for c in r.columns:
        f0 = act.get(int(c))
        below = end = None
        if f0 is not None:
            s = r[c]
            fall = s[(s.index > f0) & (s < neg_threshold)]
            if len(fall):
                below = int(fall.index[0])
                last_below = int(fall.index[-1])                 # the last frame below the threshold
                rest = s[s.index > last_below].dropna()          # every frame after it is above the threshold
                end = int(rest.index[0]) if len(rest) else None  # nothing after it: still below at the end
        out[int(c)] = (below, end)
    return out


def end_frames(r, act, neg_threshold):
    """{chromatophore: end frame}: the first frame from which the rate stays above `neg_threshold` for good."""
    return {c: be[1] for c, be in retraction_frames(r, act, neg_threshold).items()}


def summary(r, fps, threshold=None, neg_threshold=None):
    """Per chromatophore: its activation frame (first frame above `threshold`, when given), the end frame (first frame
    after that below `neg_threshold`, when given) and the duration between them, and the fastest expansion and
    retraction and the frames they happen at."""
    act = activation_frames(r, threshold) if threshold is not None else {}
    ret = retraction_frames(r, act, neg_threshold) if (threshold is not None and neg_threshold is not None) else {}
    rows = []
    for c in r.columns:
        s = r[c].dropna()
        if not len(s):
            continue
        row = {'chromatophore': int(c)}
        if threshold is not None:
            f = act.get(int(c))
            row['activation frame'] = f if f is not None else 'not reached'
            row['activation time (s)'] = round(f / fps, 3) if (f is not None and fps) else ''
            if neg_threshold is not None:
                b, e = ret.get(int(c), (None, None))
                row['below from frame'] = b if b is not None else ('not reached' if f is not None else '')
                row['end frame'] = e if e is not None else ('not reached' if f is not None else '')
                row['duration (frames)'] = (e - f) if (e is not None and f is not None) else ''
                row['duration (s)'] = round((e - f) / fps, 3) if (e is not None and f is not None and fps) else ''
        rows.append({**row, 'peak expansion rate': s.max(), 'at frame': int(s.idxmax()),
                     'at time (s)': round(s.idxmax() / fps, 3) if fps else np.nan,
                     'peak retraction rate': s.min(), 'at frame ': int(s.idxmin()),
                     'at time (s) ': round(s.idxmin() / fps, 3) if fps else np.nan})
    return pd.DataFrame(rows)


def _areas(dataset_id, cells):
    df = chv._q(f'SELECT orig_frame, t_s, chromatophore, area FROM chromas_areas WHERE dataset_id = ? AND chromatophore '
                f'IN ({",".join("?" * len(cells))}) ORDER BY chromatophore, orig_frame', (dataset_id, *cells))
    if df is None or not len(df):
        return None, 0.0
    w = df.pivot_table(index='orig_frame', columns='chromatophore', values='area')
    w = w[[c for c in cells if c in w.columns]]
    t = df.drop_duplicates('orig_frame').set_index('orig_frame')['t_s']
    fps = float(np.median(t.index[t > 0] / t[t > 0])) if (t > 0).any() else 0.0
    return w, fps


def _peak_order(dataset_id):
    """Chromatophores with the fastest expansion first (in pixels per frame), as the default choice."""
    df = chv._q('SELECT orig_frame, chromatophore, area FROM chromas_areas WHERE dataset_id = ?', (dataset_id,))
    if df is None or not len(df):
        return []
    w = df.pivot_table(index='orig_frame', columns='chromatophore', values='area')
    return [int(c) for c in rates(w).max().sort_values(ascending=False).index]


def customized_panel(dataset_sel):
    """The Advanced Analytics tab for the dataset chosen in the sidebar."""
    # tick boxes, as on the Chromatophores tab: a click turns a chromatophore on, a second click turns it off
    cells_sel = pn.widgets.CheckBoxGroup(name='Chromatophores', options=[], value=[], inline=False, width=190)
    cells_box = pn.Column(pn.pane.Markdown('**Chromatophores**, fastest expansion first (click to plot, click again '
                                           'to remove)', margin=(8, 5, 0, 10), width=220),
                          pn.Column(cells_sel, height=260, scroll=True, width=220,
                                    styles={'border': '1px solid #c0392b', 'border-radius': '4px'}), width=230)
    ppm = PpmControl(dataset_sel, 'Advanced Analytics tab', editable=False)       # read-only here: set on the Datasets tab
    rate_unit = pn.widgets.Select(name='Rate in', options=list(RATE_UNITS), value=RATE_UNITS[0], width=220)
    x_unit = pn.widgets.RadioButtonGroup(name='x axis', options=list(X_UNITS), value=X_UNITS[0],
                                         button_type='primary', button_style='outline', width=220)
    method = pn.widgets.Select(name='Derivative', options=list(METHODS), value=METHODS[0], width=220)
    smooth = pn.widgets.IntSlider(name='Smooth areas over (frames; 1 = none)', start=1, end=9, step=2, value=1,
                                  width=220)
    markers = pn.widgets.Checkbox(name='A dot on every frame', value=True)
    threshold = pn.widgets.FloatInput(name='Activation Threshold', value=None, step=0.0001, width=220,
                                      placeholder='e.g. 0.0005 (in the rate units)')
    neg_threshold = pn.widgets.FloatInput(name='Retraction Threshold (negative)', value=None, step=0.0001, width=220,
                                          placeholder='e.g. -0.0005 (in the rate units)')
    reset_btn = pn.widgets.Button(name='Reset to defaults', width=220)
    saved_note = pn.pane.Markdown('', margin=(0, 5, 5, 10), width=220)
    state = {'loading': False}
    widgets = {'rate_unit': rate_unit, 'x_unit': x_unit, 'method': method, 'smooth': smooth, 'markers': markers,
               'activation_threshold': threshold, 'retraction_threshold': neg_threshold}

    def _values():
        return {**{k: w.value for k, w in widgets.items()}, 'cells': [int(c) for c in (cells_sel.value or [])]}

    def _apply(values, order):
        """Put saved (or default) values in the widgets without saving them again."""
        state['loading'] = True
        try:
            for k, w in widgets.items():
                v = values.get(k, DEFAULTS[k])
                if k in ('rate_unit', 'x_unit', 'method') and v not in w.options:
                    v = DEFAULTS[k]
                w.value = v
            keep = [c for c in values.get('cells') or [] if c in order]
            cells_sel.value = keep or order[:TOP_N]
        finally:
            state['loading'] = False

    def _save(*_):
        if not state['loading'] and dataset_sel.value and chv._in_db(dataset_sel.value):
            ps.save_settings(dataset_sel.value, TAB, _values())
            saved_note.object = '*Settings saved for this dataset.*'


    def _on_dataset(*_):
        ds = dataset_sel.value
        if not chv._in_db(ds):
            cells_sel.options, cells_sel.value = [], []
            return
        order = _peak_order(ds)
        cells_sel.options = order
        values, saved = ps.load_settings(ds, TAB, DEFAULTS)
        _apply(values, order)
        saved_note.object = f'*Settings as saved for this dataset ({saved[:16].replace("T", " ")} UTC).*' if saved else \
            '*Default settings (none saved for this dataset yet).*'

    def _reset(_):
        _apply(DEFAULTS, list(cells_sel.options))
        _save()
        saved_note.object = '*Back to the defaults (saved for this dataset).*'

    dataset_sel.param.watch(_on_dataset, 'value')
    for w in list(widgets.values()) + [cells_sel]:
        w.param.watch(_save, 'value')
    reset_btn.on_click(_reset)
    _on_dataset()

    def _report(ds, cells, ppm, unit, xu, meth, sm, dots, thr, neg):
        if not ds or not chv._in_db(ds):
            return pn.pane.Markdown('*Choose a CHROMAS dataset in the sidebar (it must be loaded in the Datasets tab).*')
        if not cells:
            return pn.pane.Markdown('*Choose chromatophores in the list.*')
        w, fps = _areas(ds, [int(c) for c in cells])
        if w is None:
            return pn.pane.Markdown('*No areas for these chromatophores.*')
        note = None
        if unit != RATE_UNITS[2] and not ppm:
            note = pn.pane.Alert('Set the **pixels per mm** on the **2 Datasets** tab to get mm²; until then the rate is in pixels.',
                                 alert_type='warning', sizing_mode='stretch_width')
            unit = RATE_UNITS[2]
        scale = 1.0 if unit == RATE_UNITS[2] else 1.0 / ppm ** 2
        r = rates(w * scale, meth, sm)
        if unit == RATE_UNITS[1]:
            r = r * fps
        ylabel = {'mm² per frame': 'Rate of area change (mm²/frame)', 'mm² per second': 'Rate of area change (mm²/s)',
                  'pixels per frame': 'Rate of area change (px/frame)'}[unit]
        in_s = xu == X_UNITS[1] and fps
        xs = r.index / fps if in_s else r.index
        layers = [hv.HLine(0).opts(color='black', line_width=1)]
        act = activation_frames(r, thr) if thr is not None else {}
        if thr is not None:
            layers.append(hv.HLine(thr).opts(color='#555555', line_width=1.5, line_dash='dashed'))
        neg = -abs(neg) if neg is not None else None
        end = end_frames(r, act, neg) if (thr is not None and neg is not None) else {}
        if neg is not None:
            layers.append(hv.HLine(neg).opts(color='#555555', line_width=1.5, line_dash='dotted'))
        chosen = [int(x) for x in cells]
        for c in r.columns:
            # by its place in the chosen list (as the map's territory overlay), so a chosen chromatophore without data
            # does not shift the colours of the ones after it
            colour = RATE_COLOURS[chosen.index(int(c)) % len(RATE_COLOURS)] if int(c) in chosen else '#444444'
            d = pd.DataFrame({'x': xs, 'rate': r[c].to_numpy(), 'frame': r.index, 'chromatophore': int(c)})
            kd = hv.Dimension('x', label='time (s)' if in_s else 'frame')
            vd = [hv.Dimension('rate', label=ylabel), 'frame', 'chromatophore']
            layers.append(hv.Curve(d, kd, vd, label=f'#{c}').opts(color=colour, line_width=2, tools=['hover']))
            if dots:
                layers.append(hv.Scatter(d, kd, vd).opts(color=colour, size=4))
            f = act.get(int(c))
            if f is not None:                             # the activation frame: a ring on the curve
                a = d[d['frame'] == f]
                layers.append(hv.Scatter(a, kd, vd).opts(color=colour, size=14, marker='circle', fill_alpha=0,
                                                         line_width=2.5, line_color=colour))
            e = end.get(int(c))
            if e is not None:                             # the end frame: a square on the curve
                b = d[d['frame'] == e]
                layers.append(hv.Scatter(b, kd, vd).opts(color=colour, size=13, marker='square', fill_alpha=0,
                                                         line_width=2.5, line_color=colour))
        plot = hv.Overlay(layers).opts(
            height=460, responsive=True, xlabel='Time (s)' if in_s else 'Frames', ylabel=ylabel,
            title='Rate of area change of each chromatophore', legend_position='right', show_grid=False,
            yformatter='%.3g', tools=['hover'])
        table = summary(r, fps, thr, neg)
        fmt = '{:.3e}' if unit != RATE_UNITS[2] else '{:.0f}'
        shown = table.copy()
        for col in ('peak expansion rate', 'peak retraction rate'):
            shown[col] = shown[col].map(lambda v: fmt.format(v))

        settings = {'cells': [int(c) for c in cells], 'px_per_mm': ppm, 'rate_unit': unit, 'x_unit': xu,
                    'method': meth, 'smooth': sm, 'activation_threshold': thr, 'retraction_threshold': neg}
        extra = {'frame_rate': fps}

        def _snap(name, text):
            try:
                ps.snapshot(ds, TAB, settings, {name: text}, DEFINITIONS, extra)
            except Exception:
                pass                                       # a failed snapshot must not stop the download

        def _csv():
            out = r.copy()
            out.index.name = 'frame'
            out.insert(0, 'time_s', out.index / fps if fps else np.nan)
            out.columns = [str(c) if not isinstance(c, str) else c for c in out.columns]
            text = out.to_csv()
            _snap(f'{ds}_rate_of_area_change_{unit_tag}.csv', text)
            return io.StringIO(text)
        unit_tag = {'mm² per frame': 'mm2_per_frame', 'mm² per second': 'mm2_per_s', 'pixels per frame': 'px_per_frame'}[unit]
        dl = pn.widgets.FileDownload(callback=_csv, filename=f'{ds}_rate_of_area_change_{unit_tag}.csv',
                                     label='Download the rates (CSV, one column per chromatophore)', button_type='primary',
                                     width=380)

        def _table_csv():
            t = table.copy()                               # the settings travel with the table, one column each
            for k, v in (('dataset', ds), ('rate_unit', unit), ('px_per_mm', ppm or ''), ('derivative', meth),
                         ('smoothing_frames', sm), ('activation_threshold', '' if thr is None else thr),
                         ('retraction_threshold', '' if neg is None else neg),
                         ('duration_rule', DEFINITIONS['duration_rule']), ('code_version', ps.code_version())):
                t[k] = v
            text = t.to_csv(index=False)
            _snap(f'{ds}_activation_{unit_tag}.csv', text)
            return io.StringIO(text)

        def _settings_json():
            return io.StringIO(json.dumps(ps.snapshot_record(ds, TAB, settings, DEFINITIONS, extra), indent=2,
                                          default=str))
        dl_table = pn.widgets.FileDownload(callback=_table_csv, filename=f'{ds}_activation_{unit_tag}.csv',
                                           label='Download the table (CSV)', width=220)
        dl_settings = pn.widgets.FileDownload(callback=_settings_json, filename=f'{ds}_customized_settings.json',
                                              label='Download the settings (JSON)', width=220)
        dl = pn.Column(pn.Row(dl, dl_table, dl_settings),
                       pn.pane.Markdown('*Each download also saves a copy, with the exact settings, in '
                                        f'`processed/exports/{ds}/`.*'))
        parts = [note] if note else []
        title = ('**Activation (first frame with a rate above ' + f'{thr:g} {unit}' + ')'
                 + (f', end (first frame back above {neg:g} for good, after falling below it) and duration '
                   '(end - activation)'
                    if neg is not None else '') + ', and fastest expansion and retraction**' if thr is not None else '**Fastest expansion and retraction** (rate in ' + unit + '). '
                 'Type an **Activation Threshold** to get each chromatophore\'s activation frame.')
        parts += [pn.pane.HoloViews(plot, sizing_mode='stretch_width', linked_axes=False),
                  pn.pane.Markdown(title),
                  pn.widgets.Tabulator(shown, show_index=False, disabled=True, theme='midnight',
                                       sizing_mode='stretch_width', height=min(40 + 30 * len(shown), 420)), dl]
        return pn.Column(*parts, sizing_mode='stretch_width')

    intro = pn.pane.Markdown(
        '### Rate of area change\n'
        'How fast each chromatophore expands (above 0) and retracts (below 0), frame by frame: the change in its area '
        'from the frame before to the frame after, divided by 2 (a central difference, as Igor Pro\'s *Differentiate* '
        'and the lab\'s original *Derivatives* figure), in mm² per frame. Areas are CHROMAS\'s, converted with the '
        'pixels per mm of the original video, set on the **2 Datasets** tab. Smoothing averages the areas over a few frames first; it lowers and widens the peaks, so '
        'leave it at 1 to match the original figure.', sizing_mode='stretch_width')
    controls = pn.Column(cells_box, ppm.panel(), rate_unit, threshold,
                         pn.pane.Markdown('*Activation: the first frame whose rate is above this value, in the rate '
                                          'units chosen above (dashed line and rings on the plot).*',
                                          margin=(0, 5, 5, 10), width=220),
                         neg_threshold,
                         pn.pane.Markdown('*End: after activation the rate falls below this negative value and rises '
                                          'above it again; the end is the first frame back above it without falling '
                                          'below it again (dotted line and squares). Duration = end frame - '
                                          'activation frame.*',
                                          margin=(0, 5, 5, 10), width=220),
                         pn.pane.Markdown('**x axis**', margin=(6, 5, 0, 10)), x_unit,
                         method,
                         pn.pane.Markdown('*Central difference: (A[f+1] - A[f-1]) / 2, the slope across the frames '
                                          'before and after; matches Igor Pro and the original figure, smoother '
                                          '(default).*\n\n*Forward difference: A[f+1] - A[f], the change to the '
                                          'next frame; noisier, and activation, end and peak frames can come out '
                                          'one frame earlier.*',
                                          margin=(0, 5, 5, 10), width=220),
                         smooth, markers, reset_btn, saved_note, width=240)
    # the chromatophore map of the Chromatophores tab: a click adds a chromatophore to this graph and table (the list
    # on the left follows, and the other way round); "Clear graph" and "Plot top 10" as there
    def _map(ds):
        if not ds:
            return pn.pane.Markdown('')
        exp = cv.export_dir(ds)
        if not tables.exists(exp / 'centroids.csv'):
            return pn.pane.Markdown('*The map needs chromatophore positions: load the dataset into the dashboard again in the '
                                    '**2 Datasets** tab.*')
        try:
            return cv.map_view(ds, cells_sel, None, ppm.param.value, palette=RATE_COLOURS)   # territories in their curves' colours
        except Exception as exc:              # the report below still works without the map
            return pn.pane.Alert(f'The map could not be drawn: {exc}', alert_type='warning')
    map_card = sc.add_arrow(pn.Card(
        pn.pane.Markdown('Click a chromatophore to add it to the graph and table below (click it again to take it '
                         'out); drag a box to add several. **Clear graph** empties the selection; '
                         '**Plot top 10** chooses the first 10 of the list. The list on the left follows.', sizing_mode='stretch_width', max_width=900),
        pn.bind(_map, dataset_sel), title='Map: click chromatophores to add them to the graph', collapsed=False,
        sizing_mode='stretch_width'))
    return pn.Column(intro, map_card,
                     pn.Row(controls, pn.Column(pn.bind(_report, dataset_sel, cells_sel, ppm.param.value, rate_unit, x_unit,
                                                        method, smooth, markers, threshold, neg_threshold),
                                                sizing_mode='stretch_width'),
                            sizing_mode='stretch_width'),
                     sizing_mode='stretch_width')
