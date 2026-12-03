"""Helpers of the Training tab (training_view.py): the dropdown lists of lookup tables and random-forest models, the
default choice in a dropdown, and a writer that sends printed output to the tab's log."""
import threading

import chromas_bridge as cb

BASE = cb.BASE_DIR
TRAIN_ROOT = BASE / 'training'
VIDEO_SKIP = ('_chunk_', 'registered_', '.lookup')
DEFAULT_KEY = 'example_humboldtsquid'     # the video and lookup table whose name holds this are chosen by default


def _pick(options, keep=None):
    """The value to show in a dropdown: the current one if it is still listed, else the entry named DEFAULT_KEY, else
    the first."""
    if keep in options.values():
        return keep
    for label, value in options.items():
        if DEFAULT_KEY in label.lower():
            return value
    return next(iter(options.values()), None)
_print_lock = threading.Lock()


class _LineWriter:
    """Sends everything printed inside `with redirect_stdout(...)` to log, line by line."""

    def __init__(self, log):
        self.log, self.buf = log, ''

    def write(self, text):
        self.buf += text
        while '\n' in self.buf:
            line, self.buf = self.buf.split('\n', 1)
            if line.strip():
                self.log(line.rstrip())
        return len(text)

    def flush(self):
        if self.buf.strip():
            self.log(self.buf.rstrip())
        self.buf = ''


def find_lookups(st):
    out = {}
    for p in sorted((BASE / 'examples').glob('*/lookup_table.npz')):
        out[f'{p.parent.name}/{p.name}'] = str(p)
    for p in sorted(st['output_dir'].glob('*.lookup_table.npz')) if st['output_dir'].is_dir() else []:
        out[p.name] = str(p)
    return out


def find_models(st):
    runs = cb.training_runs_dir(st)
    return {p.parent.name: str(p) for p in sorted(runs.glob(f'*/{cb.RF_MODEL_NAME}'))} if runs.is_dir() else {}
