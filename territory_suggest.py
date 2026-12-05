"""A suggested minimum territory area for CHROMAS's area step (card 5, Measure areas again), from a dataset's own
measurements.

Territory size alone cannot tell debris from a chromatophore (a small real chromatophore on dense skin can have a
smaller territory than a sliver on sparse skin), but its pigment can: a real chromatophore holds pigment in most frames
and reaches a fair size; a sliver made by debris, the probe or a smear holds next to none.  So:

1. "holds pigment": found (area above 0) in at least half the frames, and a largest area at least a quarter of the
   median largest area of the dataset's bigger territories (the bigger half, which are nearly all real);
2. for each candidate minimum (200 px up to 10,000 px) count the territories it would leave out, and how many of those
   hold pigment;
3. suggest the largest candidate that leaves out none of the pigment-holding chromatophores (if even the smallest
   would, keep the current value).

The candidates and their counts are returned too, so the choice can be checked rather than trusted.
"""
from pathlib import Path

import numpy as np
import table_files as tables   # Parquet tables (table_files.py; not PyTables)

CANDIDATES = (200, 300, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000, 7500, 10000)


def _table(export_dir):
    export_dir = Path(export_dir)
    c = tables.read(export_dir / 'centroids.csv')
    if 'territory_px' not in c.columns or c['territory_px'].isna().all():
        raise ValueError('this dataset has no territory sizes; load it into the dashboard again in card 2')
    chunk = c['chunk'].min()
    c = c[(c['chunk'] == chunk) & (c['territory_px'] > 0)]
    a = tables.read(export_dir / 'areas.csv', columns=['chunk', 'chromatophore', 'area'])
    a = a[a['chunk'] == chunk]
    stats = a.groupby('chromatophore')['area'].agg(peak='max', found=lambda s: float((s > 0).mean()))
    m = c.merge(stats, left_on='chromatophore', right_index=True, how='left').fillna({'peak': 0, 'found': 0})
    if len(m) < 5:
        raise ValueError(f'only {len(m)} territories: too few to suggest a value')
    return m


def suggest_min_area(export_dir, current=None):
    """(suggested minimum territory area in px, Markdown explanation, rows of the candidate table) for an exported
    dataset (processed/chromas_export/<dataset>/).  `current`: the minimum these territories were measured with
    (territories below it are already gone).  Raises ValueError when the dataset has no territory sizes."""
    m = _table(export_dir)
    t = m['territory_px'].to_numpy(float)
    big = m[t >= np.median(t)]
    p0 = 0.25 * float(np.median(big['peak']))
    real = (m['found'] >= 0.5) & (m['peak'] >= p0)
    n, n_real = len(m), int(real.sum())
    cur = int(current) if current is not None else CANDIDATES[0]
    rows, value = [], None
    for cand in CANDIDATES:
        out = m['territory_px'] < cand
        lost = int((out & real).sum())
        rows.append({'minimum': cand, 'left out': int(out.sum()), 'of them holding pigment': lost,
                     'kept': int((~out).sum())})
        if lost == 0:
            value = cand
    held = (f'chromatophores that hold pigment (found in at least half the frames and reaching at least {p0:.0f} px, a '
            'quarter of the typical largest area)')
    if value is None or value <= cur:
        value = cur
        text = (f'**Keep {cur:,} px.** No larger minimum is safe: it would also leave out {held}. The table shows '
                'what each choice would leave out.')
    else:
        out_n = next(r['left out'] for r in rows if r['minimum'] == value)
        text = (f'**Suggested minimum territory area: {value:,} px.** It leaves out {out_n} of the {n} current '
                f'territories and none of the {n_real} {held}; the next larger choice would lose some. The table shows '
                'the other choices. Check the map afterwards: if a small real chromatophore loses its territory, lower '
                'it; if slivers remain, raise it.')
    return value, text, rows
