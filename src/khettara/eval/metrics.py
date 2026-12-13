"""Shaft-level evaluation: one-to-one matching within a distance tolerance.

Protocol (docs/experiments.md, SKILL.md section 6): Hungarian matching,
default tolerance 5 m, also report 3 m and 10 m; P/R/F1 per fold, mean and
95% CI (t-distribution) across folds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

DEFAULT_TOLERANCES_M = (3.0, 5.0, 10.0)


@dataclass
class PRF:
    tp: int
    fp: int
    fn: int

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def as_dict(self) -> dict[str, float]:
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn,
                "precision": self.precision, "recall": self.recall, "f1": self.f1}


def match_points(pred: np.ndarray, ref: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one matching of pred (n,2) to ref (m,2) with distance <= tol.

    The number of matched pairs is maximal; among maximal matchings, the total distance is
    minimal. Returns index arrays (pred_idx, ref_idx) of matched pairs. Coordinates must be
    in a metric CRS (EPSG:32630) for tol in metres.
    """
    pred, ref = np.asarray(pred, float).reshape(-1, 2), np.asarray(ref, float).reshape(-1, 2)
    if len(pred) == 0 or len(ref) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    # Sparse candidate pairs first, so large scenes stay cheap.
    pairs = cKDTree(pred).query_ball_tree(cKDTree(ref), tol)
    # A pair beyond tol costs more than any full set of pairs within tol, so the assignment
    # never trades a match for a shorter total distance.
    big = tol * (min(len(pred), len(ref)) + 1) + 1.0
    cost = np.full((len(pred), len(ref)), big)
    for i, js in enumerate(pairs):
        if js:
            cost[i, js] = np.linalg.norm(ref[js] - pred[i], axis=1)
    rows, cols = linear_sum_assignment(cost)
    ok = cost[rows, cols] <= tol
    return rows[ok], cols[ok]


def shaft_prf(pred: np.ndarray, ref: np.ndarray, tol: float) -> PRF:
    """Precision/recall/F1 at one tolerance."""
    pi, _ = match_points(pred, ref, tol)
    tp = len(pi)
    return PRF(tp=tp, fp=len(np.asarray(pred).reshape(-1, 2)) - tp, fn=len(np.asarray(ref).reshape(-1, 2)) - tp)


def mean_ci(values: list[float] | np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """Mean and t-based CI across folds. With one fold the CI is (nan, nan)."""
    v = np.asarray(values, float)
    m = float(v.mean())
    if len(v) < 2:
        return m, float("nan"), float("nan")
    h = stats.t.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return m, m - h, m + h


def line_metrics(pred, ref, tol: float, min_frac: float = 0.5) -> dict[str, float]:
    """Line-level scores (SKILL.md section 6).

    pred, ref: sequences of shapely LineStrings in the same metric units, already clipped to the
    scored area. A reference line counts as recovered when >= `min_frac` of its length lies within
    `tol` of some predicted line. Also returns length-weighted recall and length precision
    (share of predicted length within `tol` of a reference line).
    """
    from shapely.ops import unary_union

    ref = [g for g in ref if g.length > 0]
    pred = [g for g in pred if g.length > 0]
    ref_len = float(sum(g.length for g in ref))
    pred_len = float(sum(g.length for g in pred))
    if pred:
        pbuf = unary_union(pred).buffer(tol)
        matched = [g.intersection(pbuf).length for g in ref]
    else:
        matched = [0.0] * len(ref)
    rbuf = unary_union(ref).buffer(tol) if ref else None
    pred_ok = float(sum(g.intersection(rbuf).length for g in pred)) if ref else 0.0
    n_rec = int(sum(m >= min_frac * g.length for m, g in zip(matched, ref)))
    return {
        "n_ref": len(ref), "n_pred": len(pred), "n_recovered": n_rec,
        "frac_recovered": n_rec / len(ref) if ref else float("nan"),
        "ref_length": ref_len, "pred_length": pred_len,
        "length_recall": float(sum(matched)) / ref_len if ref_len else float("nan"),
        "length_precision": pred_ok / pred_len if pred_len else float("nan"),
    }


def _end_dir(line, at_start: bool) -> tuple[np.ndarray, np.ndarray]:
    c = np.asarray(line.coords, float)
    if at_start:
        return c[0], c[0] - c[min(1, len(c) - 1)]
    return c[-1], c[-1] - c[max(len(c) - 2, 0)]


def _lateral_offset(a, b) -> float:
    """Offset of line b sideways from line a's extension, at their closest pair of endpoints.

    ~0 when b continues a (same khettara drawn in pieces); large when b runs beside a (a parallel khettara).
    """
    best = None
    for sa in (True, False):
        pa, da = _end_dir(a, sa)
        for pb in (np.asarray(b.coords[0], float), np.asarray(b.coords[-1], float)):
            d = np.linalg.norm(pb - pa)
            if best is None or d < best[0]:
                best = (d, pa, da, pb)
    _, pa, da, pb = best
    n = np.linalg.norm(da)
    if n == 0:
        return float(np.linalg.norm(pb - pa))
    u = da / n
    v = pb - pa
    return float(abs(u[0] * v[1] - u[1] * v[0]))


def line_topology(pred, ref, tol: float, min_overlap: float, merge_lateral: float) -> dict[str, float]:
    """Fragmentation and merging between predicted and reference lines (same units, already clipped).

    A predicted line *covers* a reference line when at least `min_overlap` of the reference's length lies
    within `tol` of it. Fragments: number of predicted lines covering each covered reference line.
    A predicted line *merges* when it covers two reference lines that run beside each other (lateral
    offset > `merge_lateral`), i.e. it joins two different khettaras; reference pieces that continue each
    other end to end do not count.
    """
    ref = [g for g in ref if g.length > 0]
    pred = [g for g in pred if g.length > 0]
    cover = np.zeros((len(pred), len(ref)), bool)
    for i, p in enumerate(pred):
        buf = p.buffer(tol)
        for j, r in enumerate(ref):
            if r.distance(p) <= tol and r.intersection(buf).length >= min_overlap:
                cover[i, j] = True
    frags = cover.sum(0)
    covered = frags > 0
    merged = 0
    for i in range(len(pred)):
        js = np.nonzero(cover[i])[0]
        if any(_lateral_offset(ref[a], ref[b]) > merge_lateral and _lateral_offset(ref[b], ref[a]) > merge_lateral
               for k, a in enumerate(js) for b in js[k + 1:]):
            merged += 1
    return {"n_ref": len(ref), "n_pred": len(pred), "n_covered": int(covered.sum()),
            "fragments_sum": int(frags[covered].sum()),
            "fragments_per_covered_ref": float(frags[covered].mean()) if covered.any() else float("nan"),
            "n_merging_pred": merged}


def _tile_counts(pred: np.ndarray, ref: np.ndarray, tol: float, tile: float):
    """One-to-one matching, then (tp, fp, fn) per square tile (TP/FN at the reference, FP at the prediction)."""
    pred, ref = np.asarray(pred, float).reshape(-1, 2), np.asarray(ref, float).reshape(-1, 2)
    pi, ri = match_points(pred, ref, tol)
    tp_ref = np.zeros(len(ref), bool)
    tp_ref[ri] = True
    fp_pred = np.ones(len(pred), bool)
    fp_pred[pi] = False
    key = lambda xy: [tuple(k) for k in np.floor(xy / tile).astype(int)]
    tiles: dict[tuple, list[int]] = {}
    for k, is_tp in zip(key(ref), tp_ref):
        tiles.setdefault(k, [0, 0, 0])[0 if is_tp else 2] += 1
    for k, is_fp in zip(key(pred), fp_pred):
        if is_fp:
            tiles.setdefault(k, [0, 0, 0])[1] += 1
    return np.array(list(tiles.values()), float).reshape(-1, 3), tp_ref, fp_pred


def _prf(c) -> tuple[float, float, float]:
    tp, fp, fn = c
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else float("nan")
    return p, r, (2 * p * r / (p + r) if tp else 0.0)


def block_bootstrap_prf(pred: np.ndarray, ref: np.ndarray, tol: float, tile: float, n_resamples: int = 2000,
                        seed: int = 0, level: float = 0.95) -> dict[str, float]:
    """P/R/F1 with a spatial block-bootstrap CI.

    Matching is done once (one-to-one, `tol`). Each TP and FN is assigned to the tile (square, side `tile`, same
    units as the coordinates) of its reference point, each FP to the tile of its prediction. Tiles are resampled
    with replacement; shafts of one khettara are not independent, so resampling tiles instead of points gives
    an honest CI. Returns point estimates and (lo, hi) per metric.
    """
    T, tp_ref, fp_pred = _tile_counts(pred, ref, tol, tile)
    prf = _prf
    est = prf(T.sum(0)) if len(T) else (0.0, float("nan"), 0.0)
    rng = np.random.default_rng(seed)
    boots = np.array([prf(T[rng.integers(0, len(T), len(T))].sum(0)) for _ in range(n_resamples)]) if len(T) else np.zeros((0, 3))
    a = (1 - level) / 2
    out = {"tp": int(tp_ref.sum()), "fp": int(fp_pred.sum()), "fn": int((~tp_ref).sum()), "n_tiles": len(T)}
    for i, name in enumerate(("precision", "recall", "f1")):
        out[name] = float(est[i])
        v = boots[:, i][np.isfinite(boots[:, i])] if len(boots) else np.array([])
        out[f"{name}_ci"] = (float(np.quantile(v, a)), float(np.quantile(v, 1 - a))) if len(v) else (float("nan"),) * 2
    return out


def block_bootstrap_mean_f1(folds: list[tuple[np.ndarray, np.ndarray]], tol: float, tile: float,
                            n_resamples: int = 2000, seed: int = 0, level: float = 0.95) -> dict[str, float]:
    """Mean of per-fold F1 with a block-bootstrap CI: in each resample the tiles of every fold are resampled
    (within that fold) and the per-fold F1 values are averaged. folds: [(pred, ref), ...], map units."""
    Ts = [_tile_counts(p, r, tol, tile)[0] for p, r in folds]
    est = float(np.mean([_prf(T.sum(0))[2] if len(T) else 0.0 for T in Ts]))
    rng = np.random.default_rng(seed)
    boots = np.array([np.mean([_prf(T[rng.integers(0, len(T), len(T))].sum(0))[2] if len(T) else 0.0 for T in Ts])
                      for _ in range(n_resamples)])
    a = (1 - level) / 2
    return {"mean_f1": est, "mean_f1_ci": (float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))),
            "n_folds": len(folds)}
