"""Comparison of two annotation dates (shafts and lines), shared by the Todgha and Jorf comparisons."""

from __future__ import annotations

import numpy as np
from shapely.geometry import LineString

from khettara.eval.metrics import match_points


def densify(ls: LineString, step: float) -> np.ndarray:
    """Vertices every `step` units along a line (both ends included), so a curved mapping bends it."""
    n = max(2, int(np.ceil(ls.length / step)) + 1)
    return np.array([ls.interpolate(t).coords[0] for t in np.linspace(0, ls.length, n)])


def line_cover(a, b, buf: float) -> tuple[float, float]:
    """Length of `a` within `buf` of `b`, and total length of `a`."""
    if a.is_empty:
        return 0.0, 0.0
    if b.is_empty:
        return 0.0, a.length
    return a.intersection(b.buffer(buf)).length, a.length


def pair_offsets(E: np.ndarray, L: np.ndarray, tol: float) -> np.ndarray:
    """(k, 2) offsets late - early of the one-to-one pairs within `tol`."""
    pi, ri = match_points(E, L, tol)
    return np.asarray(L, float).reshape(-1, 2)[ri] - np.asarray(E, float).reshape(-1, 2)[pi]


def residual_shift(d: np.ndarray, min_pairs: int, apply_above: float) -> tuple[np.ndarray, dict]:
    """Mean translation from pair offsets `d`; applied only with >= `min_pairs` pairs and a norm > `apply_above`.

    Returns the translation to add to the early positions (zero if not applied) and a report.
    """
    d = np.asarray(d, float).reshape(-1, 2)
    if len(d) < min_pairs:
        return np.zeros(2), {"n_pairs": int(len(d)), "applied": False}
    m = d.mean(0)
    applied = bool(np.hypot(*m) > apply_above)
    rep = {"dx": round(float(m[0]), 2), "dy": round(float(m[1]), 2), "n_pairs": int(len(d)),
           "std_dx": round(float(d[:, 0].std()), 2), "std_dy": round(float(d[:, 1].std()), 2), "applied": applied}
    return (m if applied else np.zeros(2)), rep


def shaft_change(E: np.ndarray, L: np.ndarray, tol: float) -> dict:
    """Counts of persisting (matched), early-only and late-only shafts at one tolerance."""
    pi, ri = match_points(E, L, tol)
    n_e, n_l = len(np.asarray(E).reshape(-1, 2)), len(np.asarray(L).reshape(-1, 2))
    return {"persisting": int(len(pi)), "early_only": int(n_e - len(pi)), "late_only": int(n_l - len(ri)),
            "share_early_persisting": round(len(pi) / n_e, 3) if n_e else None}


def shaft_classes(E: np.ndarray, L: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Class label per early and per late shaft at one tolerance."""
    pi, ri = match_points(E, L, tol)
    ce = np.full(len(np.asarray(E).reshape(-1, 2)), "early_only", object)
    ce[pi] = "persisting"
    cl = np.full(len(np.asarray(L).reshape(-1, 2)), "late_only", object)
    cl[ri] = "persisting"
    return ce, cl
