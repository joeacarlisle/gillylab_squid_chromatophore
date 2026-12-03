"""A slim "job running" line in the dashboard's black header bar, so a running job is seen from any tab and any scroll
position (Panel's page layout does not allow a bar that stays put while the page scrolls).

It shows only while a job runs - a CHROMAS run (card 1 of the Datasets tab), an import or extra step (cards 2 and
4 to 8), or a training job - with its elapsed time and where to find it.  Finished results are not shown here: they
appear in the card whose button started the job.
"""
import time

import panel as pn

import chromas_view
import import_view

SOURCES = [   # (job dict, its lock, where it is shown)
    (chromas_view._job, chromas_view._job_lock, 'Datasets tab, card 1'),
    (import_view._job, import_view._job_lock, 'Datasets tab'),
]
for _mod, _where in (('activation_view', 'Activation tab'), ('video_view', 'Video tab')):
    try:
        _m = __import__(_mod)
        SOURCES.append((_m._job, getattr(_m, '_job_lock', None), _where))
    except Exception:
        pass
try:
    import training_view
    if hasattr(training_view, '_job'):
        SOURCES.append((training_view._job, getattr(training_view, '_job_lock', None), 'Training tab'))
except Exception:                                   # the header never stops the dashboard from starting
    pass


def _text():
    for job, lock, where in SOURCES:
        if lock is not None:
            with lock:
                running, status, started, stopping = (job.get('running'), job.get('status', ''), job.get('started', 0),
                                                      job.get('stopping'))
        else:
            running, status, started, stopping = job.get('running'), job.get('status', ''), job.get('started', 0), job.get('stopping')
        if running:
            secs = int(time.time() - (started or time.time()))
            what = 'Stopping' if stopping else (status.split(':')[0].split('.')[0].strip() or 'Working')
            if len(what) > 60:
                what = what[:57] + '...'
            return (f'<span style="color:#ffd27a">&#9203; {what}</span> &nbsp;<span style="color:#ddd">'
                    f'{secs // 3600}:{secs // 60 % 60:02d}:{secs % 60:02d} elapsed &middot; {where}</span>')
    return ''


def header_pane():
    """The header line for one browser session; it updates itself every 1.5 s."""
    pane = pn.pane.HTML('', margin=(12, 20), styles={'font-size': '14px', 'white-space': 'nowrap'})

    def update():
        t = _text()
        if pane.object != t:
            pane.object = t
    update()
    if pn.state.curdoc is not None:
        # a background check: Panel would otherwise count every check as "busy" and the spinner in the header would
        # turn every 1.5 s, so it could no longer tell that something is really running
        cb = pn.state.add_periodic_callback(update, period=1500, start=False)
        cb._background = True
        cb.start()
    return pane
