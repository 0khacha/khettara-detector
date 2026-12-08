import numpy as np
from shapely.geometry import LineString

from khettara.change.s2 import ChangeParams, segment_indicators, segments


def _field(ridge=True, ndvi_val=0.05, seed=0):
    rng = np.random.default_rng(seed)

    def bright(xy):  # ridge along y = 0 (a surviving line of mounds), noisy background
        base = 0.2 + 0.01 * rng.standard_normal(len(xy))
        return base + (0.05 * np.exp(-xy[:, 1] ** 2 / (2 * 4.0**2)) if ridge else 0)

    return bright, (lambda xy: np.full(len(xy), ndvi_val))


def test_segments_cover_line():
    ln = LineString([(0, 0), (1000, 0), (1000, 450)])
    seg = segments(ln, 200)
    assert len(seg) == 7 and abs(sum(s.length for s in seg) - ln.length) < 1e-6


def test_visible_ridge_vs_flat_and_vegetation():
    seg = LineString([(0, 0), (200, 0)])
    p = ChangeParams(visible_z=1.0, ndvi_veg=0.25)
    assert segment_indicators(seg, *_field(ridge=True), p)["class"] == "visible"
    assert segment_indicators(seg, *_field(ridge=False), p)["class"] == "not_visible"
    r = segment_indicators(seg, *_field(ridge=False, ndvi_val=0.5), p)
    assert r["class"] == "under_vegetation" and r["ndvi"] == 0.5
