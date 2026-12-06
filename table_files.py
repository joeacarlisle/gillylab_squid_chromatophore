"""Reading and writing the dashboard's tables: Parquet on disk, CSV only when data is shared.

Every table the dashboard keeps (processed/chromas_export/<dataset>/, processed/chromas_activation/<dataset>/) is a
Parquet file: about 10 to 40 times smaller than CSV and much faster to read.  CSV appears only in what is shared
(share_datasets.py writes the zips as CSV, with csv_text).

The code names a table by its CSV name (for example export_dir / 'areas.csv'), the name it has in a shared zip; the
file on disk is the Parquet file beside it (areas.parquet).

Parquet is read and written with pandas + pyarrow.  Both environments install pyarrow: the dashboard's
(pyproject.toml) and the CHROMAS one (gillylab_chromas/requirements.txt), where chromas_export.py writes the exported
tables.  The module is named table_files, not tables, so it never clashes with the PyTables package.
"""
import io
import os
from pathlib import Path

import pandas as pd

FLOAT_FORMAT = '%.6g'           # numbers in shared CSV files (Parquet keeps full precision)


def parquet_path(path):
    """The Parquet file of a table named by its CSV name (or already by its Parquet name)."""
    p = Path(path)
    return p.with_suffix('.parquet') if p.suffix.lower() in ('.csv', '') else p


def find(path):
    """The Parquet file of the table, or None when it does not exist."""
    pq = parquet_path(path)
    return pq if pq.exists() else None


def exists(path):
    return find(path) is not None


def mtime(path):
    f = find(path)
    return f.stat().st_mtime if f else 0.0


def read(path, columns=None):
    """The table as a DataFrame; an empty DataFrame when it does not exist."""
    f = find(path)
    return pd.read_parquet(f, columns=columns) if f else pd.DataFrame()


def _clean(df):
    """A frame Parquet can store: string column names, and object columns of one type."""
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    for c in df.columns:
        if df[c].dtype == object:
            kinds = {type(v) for v in df[c].dropna()}
            if len(kinds) > 1:
                df[c] = df[c].map(lambda v: v if v is None or (isinstance(v, float) and v != v) else str(v))
    return df


def write(df, path, index=False, **_csv_options):
    """Save a table as Parquet (through a temporary file, so a crash never leaves half a file).  index=True keeps the
    frame's index as the first column(s), as to_csv(index=True) did.  CSV options (float_format, ...) are accepted
    and ignored: Parquet keeps full precision.  Returns the file written."""
    pq = parquet_path(path)
    pq.parent.mkdir(parents=True, exist_ok=True)
    data = _clean(df.reset_index() if index else df.reset_index(drop=True))
    tmp = pq.with_name(pq.name + '.tmp')
    data.to_parquet(tmp, index=False)
    os.replace(tmp, pq)
    return pq


def list_tables(folder, recursive=True):
    """The tables in a folder: {CSV name relative to the folder ('x.csv' or 'extras/x.csv'): Parquet file}."""
    folder = Path(folder)
    if not folder.is_dir():
        return {}
    files = folder.rglob('*.parquet') if recursive else folder.glob('*.parquet')
    return {p.relative_to(folder).with_suffix('.csv').as_posix(): p for p in sorted(files)}


def csv_text(path, bom=True):
    """A table as CSV text (for shared zips and snapshots): Excel-friendly (UTF-8 with BOM), numbers with
    FLOAT_FORMAT."""
    return frame_csv_text(read(path), bom)


def frame_csv_text(df, bom=True):
    """A DataFrame as CSV text, as csv_text writes a stored table (for tables made only for a share zip)."""
    buf = io.StringIO()
    df.to_csv(buf, index=False, float_format=FLOAT_FORMAT, lineterminator='\n')
    return ('﻿' if bom else '') + buf.getvalue()
