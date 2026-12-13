"""Georeference scanned CORONA frames from ground control points (GCPs).

GCPs come from the QGIS Georeferencer (`.points` file). CORONA panoramic
geometry is strongly non-linear, so we support polynomial orders 1-3 and thin
plate spline (TPS), and report leave-one-out (LOO) error to choose between them:
residuals at the GCPs are meaningless for TPS (zero by construction).
"""

from __future__ import annotations

import json
from xml.sax.saxutils import escape
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.control import GroundControlPoint
from rasterio.warp import Resampling, calculate_default_transform, reproject
from scipy.interpolate import RBFInterpolator

METHODS = ("poly1", "poly2", "poly3", "tps")


@dataclass
class GCP:
    """Pixel position (col, row; 0,0 = top-left corner of the image) and map position (x, y)."""

    col: float
    row: float
    x: float
    y: float


def read_qgis_points(path: str | Path) -> tuple[list[GCP], CRS | None]:
    """Parse a QGIS Georeferencer `.points` file.

    QGIS stores source Y as a negative pixel row; we flip it. Disabled points
    (enable=0) are skipped. The `#CRS:` header, if present, gives the map CRS.
    """
    gcps: list[GCP] = []
    crs = None
    header: list[str] | None = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#CRS:"):
            wkt = line[len("#CRS:"):].strip()
            crs = CRS.from_user_input(wkt) if wkt else None
            continue
        if line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if header is None:
            header = [p.lower() for p in parts]
            continue
        rec = dict(zip(header, parts))
        if rec.get("enable", "1") in ("0", "false"):
            continue
        sy = float(rec["sourcey"])
        gcps.append(GCP(col=float(rec["sourcex"]), row=-sy if sy <= 0 else sy,
                        x=float(rec["mapx"]), y=float(rec["mapy"])))
    return gcps, crs


def reproject_gcps(gcps: list[GCP], src_crs: CRS | str, dst_crs: CRS | str) -> list[GCP]:
    """Transform GCP map coordinates to another CRS."""
    t = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    xs, ys = t.transform([g.x for g in gcps], [g.y for g in gcps])
    return [GCP(g.col, g.row, float(x), float(y)) for g, x, y in zip(gcps, xs, ys)]


# ---------------------------------------------------------------- error estimates

def _poly_terms(col: np.ndarray, row: np.ndarray, order: int) -> np.ndarray:
    # Normalise pixel coords so high-order terms stay well conditioned.
    c = (col - col.mean()) / (col.std() or 1.0)
    r = (row - row.mean()) / (row.std() or 1.0)
    return np.column_stack([c**i * r**j for i in range(order + 1) for j in range(order + 1 - i)])


def min_gcps(method: str) -> int:
    """Minimum GCP count for a method (GDAL needs these for polynomial fits)."""
    return {"poly1": 3, "poly2": 6, "poly3": 10, "tps": 3}[method]


def _fit_predict(train: np.ndarray, test: np.ndarray, method: str) -> np.ndarray:
    """train: (n, 4) [col, row, x, y]; test: (m, 2) [col, row] -> (m, 2) predicted [x, y]."""
    if method == "tps":
        rbf = RBFInterpolator(train[:, :2], train[:, 2:], kernel="thin_plate_spline")
        return rbf(test)
    order = int(method[-1])
    allc = np.concatenate([train[:, 0], test[:, 0]])
    allr = np.concatenate([train[:, 1], test[:, 1]])
    A = _poly_terms(allc, allr, order)
    coef, *_ = np.linalg.lstsq(A[: len(train)], train[:, 2:], rcond=None)
    return A[len(train):] @ coef


def gcp_errors(gcps: list[GCP], method: str) -> dict[str, float]:
    """Fit RMSE (at GCPs) and leave-one-out RMSE, in map units (metres in UTM)."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    arr = np.array([[g.col, g.row, g.x, g.y] for g in gcps], dtype=float)
    n = len(arr)
    if n < min_gcps(method) + 1:
        raise ValueError(f"{method} needs at least {min_gcps(method) + 1} GCPs for LOO, got {n}")
    fit = _fit_predict(arr, arr[:, :2], method)
    fit_rmse = float(np.sqrt(np.mean(np.sum((fit - arr[:, 2:]) ** 2, axis=1))))
    loo = np.empty((n, 2))
    for i in range(n):
        mask = np.arange(n) != i
        loo[i] = _fit_predict(arr[mask], arr[i:i + 1, :2], method)[0]
    loo_err = np.sqrt(np.sum((loo - arr[:, 2:]) ** 2, axis=1))
    return {
        "n_gcps": n,
        "fit_rmse": round(fit_rmse, 3),
        "loo_rmse": round(float(np.sqrt(np.mean(loo_err**2))), 3),
        "loo_max": round(float(loo_err.max()), 3),
    }


def block_cv_errors(gcps: list[GCP], method: str, band_px: float) -> dict[str, float]:
    """Spatial cross-validation: the scan is cut into bands of `band_px` columns; each band's GCPs are
    predicted from the GCPs of all other bands. Errors in map units (metres in UTM).

    Less optimistic than leave-one-out, because neighbouring GCPs are held out together.
    """
    arr = np.array([[g.col, g.row, g.x, g.y] for g in gcps], dtype=float)
    band = np.floor(arr[:, 0] / band_px).astype(int)
    errs = []
    for b in np.unique(band):
        te = band == b
        if (~te).sum() < min_gcps(method) + 1:
            continue
        pred = _fit_predict(arr[~te], arr[te, :2], method)
        errs.append(np.sqrt(np.sum((pred - arr[te, 2:]) ** 2, axis=1)))
    e = np.concatenate(errs)
    return {
        "n_gcps": int(len(e)),
        "n_bands": int(len(errs)),
        "band_px": float(band_px),
        "median": round(float(np.median(e)), 1),
        "rmse": round(float(np.sqrt(np.mean(e ** 2))), 1),
        "p95": round(float(np.percentile(e, 95)), 1),
        "max": round(float(e.max()), 1),
    }


# ---------------------------------------------------------------- warping

_GDAL_TYPES = {"uint8": "Byte", "uint16": "UInt16", "int16": "Int16", "uint32": "UInt32",
               "int32": "Int32", "float32": "Float32", "float64": "Float64"}


def write_gcp_vrt(src_path: str | Path, gcps: list[GCP], crs: str, vrt_path: str | Path) -> Path:
    """Write a VRT that references the raw scan (unchanged) and carries the GCPs.

    Also handy for checking GCPs in QGIS.
    """
    src_path, vrt_path = Path(src_path).resolve(), Path(vrt_path)
    wkt = escape(CRS.from_user_input(crs).to_wkt(), {'"': "&quot;"})
    with rasterio.open(src_path) as src:
        bands = "".join(
            f'<VRTRasterBand dataType="{_GDAL_TYPES[src.dtypes[b - 1]]}" band="{b}"><SimpleSource>'
            f'<SourceFilename relativeToVRT="0">{escape(str(src_path))}</SourceFilename>'
            f"<SourceBand>{b}</SourceBand></SimpleSource></VRTRasterBand>"
            for b in range(1, src.count + 1)
        )
        size = f'rasterXSize="{src.width}" rasterYSize="{src.height}"'
    pts = "".join(
        f'<GCP Id="{i}" Pixel="{g.col}" Line="{g.row}" X="{g.x}" Y="{g.y}" Z="0"/>' for i, g in enumerate(gcps)
    )
    vrt_path.parent.mkdir(parents=True, exist_ok=True)
    vrt_path.write_text(
        f'<VRTDataset {size}><GCPList Projection="{wkt}">{pts}</GCPList>{bands}</VRTDataset>\n', encoding="utf-8"
    )
    return vrt_path


def _gdal_opts(method: str) -> dict[str, object]:
    if method == "tps":
        return {"SRC_METHOD": "GCP_TPS"}
    return {"SRC_METHOD": "GCP_POLYNOMIAL", "MAX_GCP_ORDER": int(method[-1])}


def georeference(
    src_path: str | Path,
    gcps: list[GCP],
    dst_path: str | Path,
    dst_crs: str = "EPSG:32630",
    resolution: float = 2.0,
    method: str = "tps",
    resampling: str = "bilinear",
) -> dict[str, object]:
    """Warp a raw scan to `dst_crs` using GCPs already expressed in `dst_crs`.

    Writes a tiled, LZW-compressed GeoTIFF and a `<dst>.json` report with GCP errors.
    The raw file is opened read-only and never modified.
    """
    if len(gcps) < min_gcps(method):
        raise ValueError(f"{method} needs >= {min_gcps(method)} GCPs, got {len(gcps)}")
    rio_gcps = [GroundControlPoint(row=g.row, col=g.col, x=g.x, y=g.y, z=0.0) for g in gcps]  # z=None breaks GDAL
    opts = _gdal_opts(method)
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    # Attach GCPs via a VRT wrapping the raw scan: rasterio ignores `gcps=` when the
    # source is a dataset band, and reading whole CORONA scans into RAM isn't an option.
    vrt_path = dst_path.with_suffix(".gcps.vrt")
    write_gcp_vrt(src_path, gcps, dst_crs, vrt_path)
    with rasterio.open(vrt_path) as src:
        transform, width, height = calculate_default_transform(
            dst_crs, dst_crs, src.width, src.height, gcps=rio_gcps, resolution=resolution, **opts
        )
        profile = {
            "driver": "GTiff", "dtype": src.dtypes[0], "count": src.count, "crs": dst_crs,
            "transform": transform, "width": width, "height": height, "nodata": 0,
            "tiled": True, "blockxsize": 512, "blockysize": 512, "compress": "lzw", "BIGTIFF": "IF_SAFER",
        }
        with rasterio.open(dst_path, "w", **profile) as dst:
            for b in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, b), destination=rasterio.band(dst, b),
                    dst_transform=transform, dst_crs=dst_crs,
                    dst_nodata=0, resampling=Resampling[resampling], **opts,
                )
    report: dict[str, object] = {
        "source": str(src_path), "output": str(dst_path), "gcp_vrt": str(vrt_path), "method": method,
        "dst_crs": dst_crs, "resolution": resolution,
    }
    if len(gcps) > min_gcps(method):
        report.update(gcp_errors(gcps, method))
    dst_path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ---------------------------------------------------------------- panoramic-form model (outlier screening)

def panoramic_residuals(gcps: list[GCP], scan_width: float, center_row: float | None = None,
                        f_scale: float = 20.0) -> tuple[np.ndarray, dict]:
    """Residuals (map units) of a robust panoramic-form fit of map (x, y) on scan (col, row).

    Along the scan (columns) a panoramic camera maps ground position ~ tan(scan angle), with the angle
    linear in column; across the scan it is near-linear. Model: map = C @ [1, u, v, uv, u^2, u^2 v, v^2],
    u = tan(k (col - c0) / W) / k, v = row offset; k, c0 found by robust least squares (soft L1), C by
    linear least squares inside. Empirical form, not the rigorous KH-4B camera model; meant to flag GCPs
    that disagree with a smooth panoramic geometry (a TPS can bend around a bad point instead).
    """
    from scipy.optimize import least_squares

    A = np.array([[g.col, g.row, g.x, g.y] for g in gcps], float)
    col, row, X = A[:, 0], A[:, 1], A[:, 2:]
    r0 = float(np.median(row)) if center_row is None else center_row
    W = float(scan_width)

    def design(p):
        k, c0 = p
        u = np.tan(k * (col - c0) / W) / k * W / 1e4
        v = (row - r0) / 1e4
        return np.column_stack([np.ones_like(u), u, v, u * v, u * u, u * u * v, v * v])

    def res(p):
        D = design(p)
        coef, *_ = np.linalg.lstsq(D, X, rcond=None)
        return (D @ coef - X).ravel()

    best = None
    for k0 in (0.3, 0.6, 0.9, 1.2):
        for c in (0.25 * W, 0.5 * W, 0.75 * W):
            r = least_squares(res, [k0, c], loss="soft_l1", f_scale=f_scale, bounds=([0.01, 0.0], [2.0, W]))
            if best is None or r.cost < best.cost:
                best = r
    e = np.linalg.norm(res(best.x).reshape(-1, 2), axis=1)
    return e, {"k": float(best.x[0]), "c0": float(best.x[1])}


def robust_outliers(err: np.ndarray, n_sigma: float = 3.5, min_m: float = 30.0) -> np.ndarray:
    """Boolean mask of residuals above max(median + n_sigma * 1.4826 * MAD, min_m)."""
    med = np.median(err)
    sig = 1.4826 * np.median(np.abs(err - med))
    return err > max(med + n_sigma * sig, min_m)
