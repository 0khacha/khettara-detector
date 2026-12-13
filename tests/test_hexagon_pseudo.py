"""Low-confidence masking used for the HEXAGON pseudo labels."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))


def test_mask_discs_masks_low_confidence_but_keeps_pseudo_labels():
    from run_hexagon_pseudo import mask_discs

    m = np.ones((40, 40), bool)
    out = mask_discs(m, np.array([[10.0, 10.0], [30.0, 30.0]]), 3.0, np.array([[30.0, 31.0]]))
    assert not out[10, 10] and not out[10, 13] and out[10, 14]      # disc of radius 3 around (10, 10)
    assert out[30, 31] and out[30, 30]                               # inside the disc but next to a kept label
    assert m.all()                                                   # input untouched
