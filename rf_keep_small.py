"""SQUID-PROJECT MODIFICATION of CHROMAS's random-forest segmentation: keep small chromatophores.

CHROMAS itself is not changed.  This script runs CHROMAS's own `chromas run` (same steps, same options, same code) in the
CHROMAS Python, with one difference that exists only inside this process: after the random forest has labelled each
frame, CHROMAS's clean-up

    shrink 1 px, shrink 1 px, grow 1 px, grow 1 px, fill gaps (binary erosion x2, dilation x2, closing)

is replaced by

    remove regions smaller than 4 pixels, fill holes smaller than 20 pixels (keep_small below).

Why: the shrinking erases everything narrower than about 5 pixels.  Relaxed Humboldt squid chromatophores are often
only 3-6 pixels across at the lab's magnification, so CHROMAS's clean-up removed about half of them (252 of 509
painted regions on the training frames), even with a perfect forest.  Removing by size instead of width keeps them
and still removes single-pixel noise.

Use it the way `chromas run` is used (the dashboard's Run CHROMAS does this for the method
"randomforest-keep-small"):

    <CHROMAS folder>\\.venv\\Scripts\\python rf_keep_small.py run VIDEO --output-name OUT.zarr --method randomforest
        --weights rf_segmentation_model_wrapper.pkl [any other `chromas run` option]

The dataset records the modification in its attributes (segmentation_postprocess), so it is always clear how it was
made.  `chromas run --method randomforest` without this script keeps CHROMAS's own clean-up.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

MIN_SPECK = 4       # regions smaller than this (pixels) are noise
MAX_HOLE = 20       # holes smaller than this (pixels) inside a region are filled (glints, pale centres)
DESCRIPTION = (f'squid-project modification of CHROMAS randomforest: regions under {MIN_SPECK} px removed and holes '
               f'under {MAX_HOLE} px filled, instead of CHROMAS\'s clean-up (erosion x2, dilation x2, closing), so '
               'small chromatophores are kept')


def keep_small(y, min_speck=MIN_SPECK, max_hole=MAX_HOLE):
    """The squid clean-up of one labelled frame (any value > 0 = chromatophore): 0/1 uint8 of the same shape."""
    on = np.asarray(y) > 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(on.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_speck
    on = keep[lab]
    if max_hole > 1:
        n, lab, stats, _ = cv2.connectedComponentsWithStats((~on).astype(np.uint8), connectivity=4)
        small = np.zeros(n, bool)
        small[1:] = stats[1:, cv2.CC_STAT_AREA] < max_hole
        small[lab[0, 0]] = small[lab[0, -1]] = small[lab[-1, 0]] = small[lab[-1, -1]] = False   # never the background
        on |= small[lab]
    return on.astype(np.uint8)


def _record(zarr_path):
    """Write the modification into the dataset's attributes."""
    try:
        import zarr
        root = zarr.open(str(zarr_path), mode='a')
        root.attrs['segmentation_postprocess'] = DESCRIPTION
        zarr.consolidate_metadata(str(zarr_path))
    except Exception as exc:                     # the run itself is fine; say so and go on
        print(f'Could not record the modification in the dataset: {exc}', flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    import chromas.source.segmentation.segmentation_randomforest as srf
    srf.postprocess = keep_small                 # in this process only; CHROMAS's files are not changed
    from chromas.chromas import cli
    print('NOTE: ' + DESCRIPTION + '.', flush=True)
    cli.main(args=argv, prog_name='chromas', standalone_mode=False)
    if '--output-name' in argv:
        out = Path(argv[argv.index('--output-name') + 1])
        if out.exists():
            _record(out)
    return 0


if __name__ == '__main__':                        # guard: CHROMAS's worker processes import this file again
    sys.exit(main())
