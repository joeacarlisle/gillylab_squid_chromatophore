"""Train a CHROMAS random forest quickly: one forest of a chosen size instead of `chromas train -m rf`'s grid search.

Runs in the CHROMAS Python (it uses CHROMAS's own training functions, unchanged), from the Training tab or by hand:

    <CHROMAS folder>\\.venv\\Scripts\\python rf_quick_train.py INPUT_DIR OUTPUT_DIR [--trees 32] [--depth 32] [--min-speck 4]

INPUT_DIR holds images/ and masks/ (0 = background, 1 = chromatophore), as for `chromas train`.  The model is saved as
OUTPUT_DIR/rf_segmentation_model_wrapper.pkl, the same kind of file `chromas train -m rf` writes, so
`chromas run --method randomforest --weights ...` and the scores use it unchanged.

Differences from `chromas train -m rf` (CHROMAS's own function with use_grid_search=True):
  - no grid search (432 fits): one forest of --trees trees, at most --depth deep.  32 x 32 is CHROMAS's own setting
    when the grid search is off.  Training takes minutes, and segmenting a video is several times faster than with
    the 200 deep trees the search tends to pick;
  - specks: painted regions and holes smaller than --min-speck pixels are left out of the masks first (in memory; the
    files are not changed).  CHROMAS sets its smallest scale from the thinnest painted region, and a 1-pixel speck
    made it 0, which broke part of the pixel description (sigma_min=0 and "divide by zero in log2");
  - the smallest scale is at least 0.5 pixel for the same reason;
  - the saved forest uses half the processor cores when segmenting, so the two CHROMAS workers do not fight over
    them (the "delayed should be used with Parallel" warnings).
"""
import argparse
import os
import sys
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier

from chromas_training import clean_specks           # this project's file, next to this one (needs only OpenCV)

from chromas.source.training.random_forest_utils import (SegmentationModelWrapper, compute_scale_parameters,
                                                         extract_multiscale_features)

MODEL_NAME = 'rf_segmentation_model_wrapper.pkl'
NUM_SIGMA = 4
MIN_SIGMA = 0.5


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input_dir')
    ap.add_argument('output_dir')
    ap.add_argument('--trees', type=int, default=32)
    ap.add_argument('--depth', type=int, default=32, help='0 = no limit')
    ap.add_argument('--min-speck', type=int, default=4, help='leave out painted specks and holes smaller than this (px)')
    a = ap.parse_args(argv)
    print('Training Random Forest segmentation model (quick: '
          f'{a.trees} trees, depth {a.depth or "unlimited"}, no grid search)...', flush=True)
    inp, out = Path(a.input_dir), Path(a.output_dir)
    names = sorted(p.name for p in (inp / 'images').glob('*.png') if (inp / 'masks' / p.name).exists())
    if not names:
        raise SystemExit(f'No image/mask pairs in {inp}')
    images, labels, removed = [], [], 0
    for n in names:
        images.append(np.array(Image.open(inp / 'images' / n).convert('RGB')))
        m = np.array(Image.open(inp / 'masks' / n).convert('L'))
        c = clean_specks(m, a.min_speck)
        removed += int(((m > 0) != (c > 0)).sum())
        labels.append(c)
    print(f'{len(names)} image(s); specks and holes under {a.min_speck} px left out: {removed} pixels changed', flush=True)
    sigma_min, sigma_max = compute_scale_parameters(labels)        # prints "Estimated object radii ..."
    if sigma_min < MIN_SIGMA:
        print(f'Smallest scale raised from {sigma_min:.2f} to {MIN_SIGMA} pixel.', flush=True)
        sigma_min = MIN_SIGMA
    sigma_max = max(sigma_max, sigma_min * 2)
    feats = []
    for img in images:                                             # 24 numbers per pixel, kept as float32
        f = extract_multiscale_features(img, sigma_min, sigma_max, NUM_SIGMA)
        feats.append(f.reshape(-1, f.shape[-1]).astype(np.float32))
        del f
    x = np.concatenate(feats)
    del feats
    y = np.concatenate([lab.ravel() for lab in labels])
    print(f'Combined training features shape: {x.shape}', flush=True)
    print('Removing duplicate features to reduce training size...', flush=True)
    x, idx = np.unique(x, axis=0, return_index=True)
    y = y[idx]
    print(f'After duplicate removal, features shape: {x.shape}', flush=True)
    print(f'Fitting the forest: {a.trees} trees...', flush=True)
    clf = RandomForestClassifier(n_estimators=a.trees, max_depth=a.depth or None, random_state=42, n_jobs=-1)
    clf.fit(x, y)
    clf.n_jobs = max(1, (os.cpu_count() or 2) // 2)                # when segmenting, next to the other CHROMAS worker
    out.mkdir(parents=True, exist_ok=True)
    model = SegmentationModelWrapper(clf, sigma_min, sigma_max, num_sigma=NUM_SIGMA)
    joblib.dump(model, out / MODEL_NAME)
    print(f'Model wrapper saved to {out / MODEL_NAME}.', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
