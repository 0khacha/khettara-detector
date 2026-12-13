"""1970 / 1980 comparison: shift, shaft classes, line coverage; and the matching it relies on."""

import numpy as np
from shapely.geometry import LineString

from khettara.change.compare import densify, line_cover, pair_offsets, residual_shift, shaft_change, shaft_classes
from khettara.eval.metrics import match_points


def test_match_points_is_maximal_on_a_long_chain():
    # 61 shafts and 61 references: the maximal matching needs 60 pairs at 0.6 and one at 0.99; minimising the
    # total distance with a too small out-of-tolerance cost would keep 60 pairs at 0.4 and drop one.
    k = 60
    pred = np.column_stack([np.arange(k + 1, dtype=float), np.zeros(k + 1)])
    ref = np.column_stack([np.r_[np.arange(k) + 0.4, -0.99], np.zeros(k + 1)])
    pi, ri = match_points(pred, ref, 1.0)
    assert len(pi) == k + 1
    assert np.all(np.linalg.norm(pred[pi] - ref[ri], axis=1) <= 1.0)


def test_match_points_one_to_one_and_tolerance():
    pred = np.array([[0, 0], [0.5, 0], [10, 10]], float)
    ref = np.array([[0.2, 0], [30, 30]], float)
    pi, ri = match_points(pred, ref, 1.0)
    assert len(pi) == 1 and ri.tolist() == [0]


def test_residual_shift_recovers_a_translation_and_applies_it_only_above_threshold():
    rng = np.random.default_rng(0)
    E = rng.uniform(0, 1000, (50, 2))
    L = E + [3.0, -12.0] + rng.normal(0, 0.5, E.shape)
    d = pair_offsets(E, L, 25)
    shift, rep = residual_shift(d, 20, 5)
    assert rep["n_pairs"] == 50 and rep["applied"]
    assert np.allclose(shift, [3, -12], atol=0.3)
    small, rep2 = residual_shift(d * 0.1, 20, 5)
    assert not rep2["applied"] and np.all(small == 0)
    none, rep3 = residual_shift(d[:5], 20, 5)
    assert rep3 == {"n_pairs": 5, "applied": False} and np.all(none == 0)


def test_shaft_change_counts_and_classes():
    E = np.array([[0, 0], [100, 0], [200, 0]], float)
    L = np.array([[3, 0], [100, 9], [500, 0], [600, 0]], float)
    r = shaft_change(E, L, 10)
    assert r == {"persisting": 2, "early_only": 1, "late_only": 2, "share_early_persisting": 0.667}
    ce, cl = shaft_classes(E, L, 10)
    assert ce.tolist() == ["persisting", "persisting", "early_only"]
    assert cl.tolist() == ["persisting", "persisting", "late_only", "late_only"]
    assert shaft_change(np.zeros((0, 2)), L, 10)["share_early_persisting"] is None


def test_line_cover_counts_only_the_length_within_the_buffer():
    a = LineString([(0, 0), (1000, 0)])
    b = LineString([(0, 20), (600, 20)])           # parallel, 20 m away, over the first 600 m
    cov, tot = line_cover(a, b, 25)
    assert tot == 1000 and abs(cov - 600 - np.sqrt(25**2 - 20**2)) < 0.1   # buffer arcs are polygons
    assert line_cover(a, LineString([(0, 30), (1000, 30)]), 25) == (0.0, 1000.0)
    assert line_cover(a, LineString(), 25) == (0.0, 1000.0)


def test_densify_keeps_ends_and_step():
    xy = densify(LineString([(0, 0), (10, 0)]), 3)
    assert xy[0].tolist() == [0, 0] and xy[-1].tolist() == [10, 0]
    assert np.max(np.diff(xy[:, 0])) <= 3
