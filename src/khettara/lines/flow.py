"""Orient khettara lines downslope with a DEM.

A khettara taps groundwater upslope (head, "mother well") and delivers it downslope to the fields
(mouth). The terrain gradient along the line therefore gives its flow direction. Elevation is sampled
every `step` metres along the line and regressed on distance, which is more robust to DEM noise than
comparing the two end points. Lines are returned head -> mouth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from shapely.geometry import LineString


@dataclass(frozen=True)
class FlowParams:
    step_m: float = 30.0       # DEM resolution
    min_drop_m: float = 3.0    # fitted drop over the line below this -> "flat" (GLO-30 relative noise ~ few m)
    min_points: int = 3


@dataclass
class Flow:
    line: LineString          # oriented head -> mouth when decided, else as given
    drop_m: float             # fitted elevation drop head -> mouth (>= 0 when decided)
    slope_permil: float       # drop / length * 1000
    z_head: float
    z_mouth: float
    status: str               # "downslope" | "flat" | "no_dem"
    reversed: bool


def orient_line(line: LineString, sample: Callable[[np.ndarray], np.ndarray], p: FlowParams = FlowParams()) -> Flow:
    """`sample` maps (n, 2) map xy -> (n,) elevations (NaN outside the DEM)."""
    L = line.length
    n = max(p.min_points, int(np.ceil(L / p.step_m)) + 1)
    s = np.linspace(0.0, L, n)
    xy = np.array([line.interpolate(d).coords[0] for d in s])
    z = sample(xy)
    ok = np.isfinite(z)
    if ok.sum() < p.min_points or L == 0:
        return Flow(line, float("nan"), float("nan"), float("nan"), float("nan"), "no_dem", False)
    b, a = np.polyfit(s[ok], z[ok], 1)           # z ~ a + b s
    drop = -b * L                                 # > 0 when the line as given runs downhill
    rev = drop < 0
    out = LineString(list(line.coords)[::-1]) if rev else line
    drop = abs(drop)
    z0, z1 = a, a + b * L
    z_head, z_mouth = (z1, z0) if rev else (z0, z1)
    status = "downslope" if drop >= p.min_drop_m else "flat"
    return Flow(out, float(drop), float(drop / L * 1000), float(z_head), float(z_mouth), status, bool(rev))


def raster_sampler(src) -> Callable[[np.ndarray], np.ndarray]:
    """Bilinear sampler over an open single-band rasterio dataset (read fully; DEM clips are small)."""
    from scipy.ndimage import map_coordinates

    a = src.read(1).astype(float)
    if src.nodata is not None:
        a[a == src.nodata] = np.nan
    inv = ~src.transform

    def f(xy: np.ndarray) -> np.ndarray:
        cols, rows = inv * (xy[:, 0], xy[:, 1])
        v = map_coordinates(a, [np.asarray(rows) - 0.5, np.asarray(cols) - 0.5], order=1, cval=np.nan)
        return v

    return f
