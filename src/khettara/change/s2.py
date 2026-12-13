"""First-pass 1970 -> today change indicators for khettara lines on Sentinel-2 (10 m).

At 10 m single spoil mounds (~7 m) are sub-pixel, but a surviving line of mounds still shows as a
narrow bright ridge across the line. For each segment of a 1970 line we measure:
  * contrast: mean brightness in the line corridor (|offset| <= core_m) minus the mean of the flanks
    (flank_m[0] <= |offset| <= flank_m[1]), in units of the flanks' standard deviation;
  * NDVI in the corridor (fields, palm groves or gardens now over the line).
Classes (provisional, to be validated in the field / on sub-metre imagery):
  visible           contrast >= visible_z
  under_vegetation  not visible and corridor NDVI >= ndvi_veg
  not_visible       otherwise (erased, buried by sand/flood deposits, or too faint at 10 m: NOT "destroyed")
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from shapely.geometry import LineString
from shapely.ops import substring


@dataclass(frozen=True)
class ChangeParams:
    segment_m: float = 200.0
    step_m: float = 10.0
    core_m: float = 5.0
    flank_m: tuple[float, float] = (30.0, 60.0)
    visible_z: float = 1.0
    ndvi_veg: float = 0.25


def segments(line: LineString, length: float) -> list[LineString]:
    """Cut a line into pieces of ~`length` (the last one absorbs the remainder)."""
    L = line.length
    n = max(1, int(round(L / length)))
    cuts = np.linspace(0, L, n + 1)
    return [substring(line, a, b) for a, b in zip(cuts[:-1], cuts[1:])]  # keeps the vertices (corners)


def _stations(seg: LineString, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Points every `step` along seg and unit normals there."""
    L = seg.length
    ds = np.arange(step / 2, L, step) if L > step else np.array([L / 2])
    pts = np.array([seg.interpolate(d).coords[0] for d in ds])
    eps = min(step / 2, L / 4) or 1e-6
    a = np.array([seg.interpolate(max(d - eps, 0)).coords[0] for d in ds])
    b = np.array([seg.interpolate(min(d + eps, L)).coords[0] for d in ds])
    t = b - a
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    return pts, np.column_stack([-t[:, 1], t[:, 0]])


def segment_indicators(seg: LineString, bright: Callable[[np.ndarray], np.ndarray],
                       ndvi: Callable[[np.ndarray], np.ndarray], p: ChangeParams = ChangeParams()) -> dict:
    pts, nrm = _stations(seg, p.step_m)
    offs = np.arange(-p.flank_m[1], p.flank_m[1] + 1e-9, p.step_m / 2)
    xy = (pts[:, None, :] + offs[None, :, None] * nrm[:, None, :]).reshape(-1, 2)
    v = bright(xy).reshape(len(pts), len(offs))
    prof = np.nanmean(v, axis=0)                       # mean cross-profile of the segment
    core = np.abs(offs) <= p.core_m
    flank = (np.abs(offs) >= p.flank_m[0]) & (np.abs(offs) <= p.flank_m[1])
    fl = v[:, flank]
    sd = np.nanstd(fl)
    contrast = (np.nanmean(prof[core]) - np.nanmean(prof[flank])) / sd if sd > 0 else float("nan")
    corr = (pts[:, None, :] + np.array([-p.core_m * 2, 0, p.core_m * 2])[None, :, None] * nrm[:, None, :]).reshape(-1, 2)
    nd = float(np.nanmean(ndvi(corr)))
    if not np.isfinite(contrast):
        cls = "no_data"
    elif contrast >= p.visible_z:
        cls = "visible"
    elif nd >= p.ndvi_veg:
        cls = "under_vegetation"
    else:
        cls = "not_visible"
    return {"contrast_z": float(contrast), "ndvi": nd, "class": cls}
