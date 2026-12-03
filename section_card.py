"""Numbered, colour-coded sections ("cards") for the Datasets tab.

Each function of the tab is one card with a number in workflow order, a title, a one-line summary and a coloured strip
on its left edge that says what kind of action it is:

    setup    blue   set up and bring data in (Run CHROMAS, Import, Pixels per mm)
    process  teal   CHROMAS processing that takes minutes to an hour (extra steps, areas again, QC video)
    output   green  results leave the dashboard (Share)
    danger   red    removes data (Remove datasets)

Help text inside a card is written out on screen (never hidden behind a "?"), capped at a readable line length.
"""
import panel as pn

KINDS = {   # strip colour, number badge background, number badge text
    'setup': ('#378ADD', '#E6F1FB', '#0C447C'),
    'process': ('#1D9E75', '#E1F5EE', '#085041'),
    'output': ('#639922', '#EAF3DE', '#27500A'),
    'danger': ('#E24B4A', '#FCEBEB', '#791F1F'),
    'new': ('#378ADD', '#E6F1FB', '#0C447C'),
    'plain': ('#B4B2A9', '#F1EFE8', '#444441'),
}
HELP_WIDTH = 900          # px: longer lines are hard to read on a wide screen


def help_text(text, **kw):
    """Help written out on the screen, at a readable width."""
    return pn.pane.Markdown(text, sizing_mode='stretch_width', max_width=HELP_WIDTH, **kw)


def summary(text):
    return pn.pane.Markdown(text, sizing_mode='stretch_width', max_width=HELP_WIDTH, margin=(0, 10, 4, 10),
                            styles={'color': '#5f5e5a'})


ARROW_OPEN, ARROW_CLOSED = '\u25be', '\u25b8'

# Opening and closing.  Panel's own Card collapsing stops working for a card that is closed when its tab is left and
# shown again (the dashboard's tabs are redrawn when you come back to them): it then shows the arrow turning but no
# contents, or does not open at all.  So the cards here never use it: the contents sit in a column that is shown or
# hidden by a toggle button in the title bar, which survives the redraw.


def _toggle_label(open_):
    return f'{ARROW_OPEN}  close' if open_ else f'{ARROW_CLOSED}  click to open'


def _make_toggle(open_):
    return pn.widgets.Toggle(name=_toggle_label(open_), value=open_, button_type='light', width=120,
                             margin=(2, 4, 2, 6), stylesheets=[':host .bk-btn {font-size: 12px; text-align: left;}'])


def _wire(card, body, toggle):
    def _changed(event):
        body.visible = event.new
        toggle.name = _toggle_label(event.new)
    toggle.param.watch(_changed, 'value')
    card._sc_toggle, card._sc_body = toggle, body


def set_open(card, open_):
    """Open or close a card made here."""
    card._sc_toggle.value = bool(open_)


def is_open(card):
    return bool(card._sc_toggle.value)


def watch_open(card, fn):
    """Call fn(opened: bool) when the card is opened or closed."""
    card._sc_toggle.param.watch(lambda e: fn(e.new), 'value')


def set_content(card, objects):
    """Replace a card's contents (for panels built when first opened)."""
    card._sc_body.objects = list(objects)


def header(num, title, kind='setup', tag=None, extra=None, arrow=None):
    """The card's header line: number badge, title, an optional tag, and an optional pane on the right (for example the
    ticked dataset the buttons act on)."""
    _, bg, fg = KINDS[kind]
    badge = (f'<span style="background:{bg};color:{fg};border-radius:6px;padding:1px 8px;font-size:12px;'
             f'margin-right:8px">{num}</span>') if num else ''
    tag_html = (f'<span style="background:{tag[1]};color:{tag[2]};border-radius:6px;padding:1px 8px;font-size:11px;'
                f'margin-left:10px;font-weight:400">{tag[0]}</span>') if tag else ''
    title_pane = pn.pane.HTML(f'<div style="font-size:15px;font-weight:600">{badge}{title}{tag_html}</div>',
                              margin=(2, 5))
    parts = ([arrow] if arrow is not None else []) + [title_pane, pn.HSpacer()]
    if extra is not None:
        parts.append(extra)
    return pn.Row(*parts, sizing_mode='stretch_width', margin=0)


def card(num, title, summary_text, *objects, kind='setup', collapsed=False, tag=None, extra=None, nested=False):
    """A numbered section.  `objects` are its controls and help, in order.  collapsed: starts closed."""
    strip = KINDS[kind][0]
    items = ([summary(summary_text)] if summary_text else []) + list(objects)
    toggle = _make_toggle(not collapsed)
    body = pn.Column(*items, visible=not collapsed, sizing_mode='stretch_width', margin=0)
    c = pn.Card(body, header=header(num, title, kind, tag, extra, toggle), collapsible=False,
                   sizing_mode='stretch_width', header_background='#f6f6f4' if not nested else '#fbfbfa',
                   margin=(6, 0) if not nested else (8, 0, 4, 0),
                   styles={'border-left': f'6px solid {strip}', 'border-radius': '0',
                           **({'border-color': '#E24B4A'} if kind == 'danger' else {})})
    _wire(c, body, toggle)
    return c


def ticked_label():
    """A small pane for a card header naming the dataset(s) its buttons act on; set with set_ticked()."""
    return pn.pane.HTML('', margin=(4, 10), styles={'font-size': '12px', 'color': '#5f5e5a'})


def set_ticked(panes, names, prefix='Ticked'):
    if not names:
        text = '<i>tick a dataset in the table (card 2)</i>'
    elif len(names) == 1:
        text = f'{prefix}: <b>{names[0]}</b>'
    else:
        text = f'{prefix}: <b>{len(names)} datasets</b> ({names[0]}, …)'
    for p in panes:
        p.object = text


def add_arrow(card, title=None):
    """Turn an ordinary pn.Card (made with title= and collapsed=) into one that opens and closes with the toggle in its
    title bar (\u25b8 "click to open" / \u25be "close"), like the numbered cards.  Returns the same card."""
    title = title if title is not None else (card.title or '')
    open_ = not card.collapsed
    toggle = _make_toggle(open_)
    body = pn.Column(*list(card.objects), visible=open_, sizing_mode='stretch_width', margin=0)
    card.objects = [body]
    card.collapsed = False
    card.collapsible = False
    card.header = pn.Row(toggle, pn.pane.HTML(f'<div style="font-size:15px;font-weight:600">{title}</div>',
                                              margin=(6, 5)), pn.HSpacer(), sizing_mode='stretch_width', margin=0)
    _wire(card, body, toggle)
    return card


def accordion(*items, active=(), **kw):
    """Like pn.Accordion(('title', content), ...) but made of add_arrow cards, so each section says "click to open"
    while closed.  active: indexes of the sections open at the start."""
    cards = [add_arrow(pn.Card(obj, title=t, collapsed=i not in set(active), sizing_mode='stretch_width'))
             for i, (t, obj) in enumerate(items)]
    return pn.Column(*cards, **kw)
