import numpy as np
import pytest

from khettara.eval.metrics import PRF, match_points, mean_ci, shaft_prf
from khettara.models.blob import BlobParams, ChainParams, chain_filter, dedupe, detect_shafts


def _line(start, direction, n, spacing):
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    return np.asarray(start, float) + np.outer(np.arange(n) * spacing, d)


def _render(pts, shape=(300, 300), sigma=1.5, amp=1.0, seed=0):
    rng = np.random.default_rng(seed)
    img = 0.4 + 0.03 * rng.standard_normal(shape)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    for r, c in pts:
        img += amp * np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / (2 * sigma**2))
    return img.astype(np.float32)


# ---------------------------------------------------------------- chain filter

def test_chain_filter_keeps_lines_drops_isolated():
    line = _line((50, 20), (0.2, 1), 15, 8.0)
    rng = np.random.default_rng(1)
    noise = rng.uniform(150, 290, (20, 2))  # scattered, away from the line
    pts = np.vstack([line, noise])
    keep = chain_filter(pts, ChainParams(min_spacing=4, max_spacing=12, max_turn_deg=20, min_chain=4))
    assert keep[: len(line)].all()
    assert keep[len(line):].mean() < 0.2


def test_chain_filter_gentle_curve_kept():
    t = np.linspace(0, 1, 20)
    pts = np.column_stack([100 + 30 * t**2, 20 + 160 * t])  # gently curving
    assert chain_filter(pts, ChainParams(4, 12, 25, 4)).all()


def test_chain_filter_short_chain_removed():
    pts = _line((10, 10), (0, 1), 3, 8.0)
    assert not chain_filter(pts, ChainParams(4, 12, 20, 4)).any()


def test_dedupe():
    pts = np.array([[0, 0], [0.5, 0], [10, 10], [10.2, 10.1]])
    assert len(dedupe(pts, 1.0)) == 2


# ---------------------------------------------------------------- full baseline on a synthetic scene

def test_detect_shafts_synthetic_scene():
    line_a = _line((60, 20), (0.1, 1), 30, 8.0)
    line_b = _line((150, 30), (0.5, 1), 20, 9.0)
    rng = np.random.default_rng(2)
    distractors = rng.uniform([200, 20], [290, 280], (25, 2))
    truth = np.vstack([line_a, line_b])
    img = _render(np.vstack([truth, distractors]))
    blobs, keep = detect_shafts(img, BlobParams(1.0, 3.0, 5, 3.0), ChainParams(4, 12, 20, 4), nodata=None)
    det = blobs[keep, :2]
    m = shaft_prf(det, truth, tol=2.0)
    assert m.recall > 0.9 and m.precision > 0.85, m.as_dict()


# ---------------------------------------------------------------- metrics

def test_match_points_one_to_one():
    ref = np.array([[0, 0], [10, 0]])
    pred = np.array([[0.5, 0], [0.6, 0], [10, 3]])  # two preds near ref0; one near ref1 at 3 m
    pi, ri = match_points(pred, ref, tol=5.0)
    assert len(pi) == 2 and sorted(ri.tolist()) == [0, 1]
    m = shaft_prf(pred, ref, 5.0)
    assert (m.tp, m.fp, m.fn) == (2, 1, 0)
    assert shaft_prf(pred, ref, 1.0).tp == 1  # tolerance matters


def test_match_prefers_global_optimum():
    # greedy nearest would pair p0-r1 and leave r0 unmatched; Hungarian matches both
    ref = np.array([[0, 0], [4, 0]])
    pred = np.array([[3, 0], [7, 0]])
    assert len(match_points(pred, ref, 3.5)[0]) == 2


def test_empty_and_prf_edges():
    assert shaft_prf(np.zeros((0, 2)), np.array([[0, 0]]), 5).recall == 0
    assert PRF(0, 0, 0).f1 == 0


def test_mean_ci():
    m, lo, hi = mean_ci([0.8, 0.82, 0.78, 0.81, 0.79])
    assert lo < m < hi and m == pytest.approx(0.8)
    assert np.isnan(mean_ci([0.5])[1])


def test_block_bootstrap_prf_point_estimate_and_ci():
    from khettara.eval.metrics import block_bootstrap_prf

    rng = np.random.default_rng(0)
    ref = rng.uniform(0, 2000, (300, 2))
    pred = np.vstack([ref[:240] + rng.normal(0, 1, (240, 2)), rng.uniform(0, 2000, (30, 2))])
    m = block_bootstrap_prf(pred, ref, tol=5, tile=250, n_resamples=500, seed=1)
    assert m["tp"] == 240 and m["fn"] == 60 and m["fp"] == 30
    assert abs(m["recall"] - 0.8) < 1e-9 and abs(m["precision"] - 240 / 270) < 1e-9
    lo, hi = m["recall_ci"]
    assert lo < 0.8 < hi and hi - lo < 0.2
    # perfect predictions -> degenerate CI at 1
    p = block_bootstrap_prf(ref, ref, tol=5, tile=250, n_resamples=100, seed=1)
    assert p["f1"] == 1.0 and p["f1_ci"] == (1.0, 1.0)


def test_block_bootstrap_mean_f1_averages_fold_f1_and_brackets_it():
    from khettara.eval.metrics import block_bootstrap_mean_f1, block_bootstrap_prf

    rng = np.random.default_rng(0)
    ref = rng.uniform(0, 2000, (200, 2))
    perfect = (ref + 1.0, ref)                        # F1 = 1
    half = (np.vstack([ref[:100] + 1.0, ref[:100] + 500.0]), ref)   # 100 TP, 100 FP, 100 FN -> F1 = 0.5
    r = block_bootstrap_mean_f1([perfect, half], tol=5.0, tile=250.0, n_resamples=300, seed=1)
    assert r["mean_f1"] == pytest.approx(0.75, abs=0.01)
    assert r["mean_f1_ci"][0] <= r["mean_f1"] <= r["mean_f1_ci"][1]
    assert block_bootstrap_prf(*half, 5.0, 250.0, 300, 1)["f1"] == pytest.approx(0.5, abs=0.01)
