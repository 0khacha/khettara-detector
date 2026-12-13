"""Automatic GCPs for a raw CORONA strip against a Sentinel-2 reference (to be checked in QGIS).

  python scripts/auto_gcps.py --config configs/auto_gcps.yaml

1. Coarse: SIFT on both images at ~40 m, ratio-test matches, RANSAC affine -> inliers; a 2nd-order
   polynomial (scan px <-> map) is fitted on them, both directions.
2. Fine: on a regular grid over the strip, the CORONA patch is resampled into the Sentinel-2 10 m grid
   through the inverse polynomial and registered to the Sentinel-2 patch by phase correlation; a node is
   kept if the normalised cross-correlation after the shift is >= ncc_min.
3. Outliers: iterative removal of the worst leave-one-out residual under `tps` while it exceeds
   loo_max_m, then spatial thinning to at most one GCP per grid cell.
Output: a QGIS Georeferencer `.points` file (sourceY negative, #CRS header), every point enabled,
for a check in QGIS before use. GCP accuracy is bounded by the 10 m reference.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio
import yaml
from pyproj import CRS
from rasterio.enums import Resampling
from scipy.ndimage import map_coordinates
from skimage.exposure import equalize_adapthist
from skimage.feature import SIFT, match_descriptors
from skimage.measure import ransac
from skimage.registration import phase_cross_correlation
from skimage.transform import AffineTransform

from khettara.data.georef import GCP, _fit_predict, gcp_errors, panoramic_residuals, robust_outliers
from khettara.data.splits import ground_extent


def stretch(a: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(a, 1), np.percentile(a, 99)
    return equalize_adapthist(np.clip((a - lo) / (hi - lo + 1e-9), 0, 1), clip_limit=0.02)


def poly2(src: np.ndarray, dst: np.ndarray):
    """Least-squares 2nd-order polynomial src (n,2) -> dst (n,2); returns a callable."""
    mu, sd = src.mean(0), src.std(0) + 1e-9

    def terms(p):
        u, v = ((p - mu) / sd).T
        return np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])

    coef, *_ = np.linalg.lstsq(terms(src), dst, rcond=None)
    return lambda p: terms(np.atleast_2d(p)) @ coef


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def write_points(path: Path, gcps: list[GCP], crs: str, enabled: list[bool] | None = None,
                 resid: list[float] | None = None) -> None:
    """QGIS .points; rejected points are kept with enable=0 so they can be checked."""
    enabled = enabled or [True] * len(gcps)
    resid = resid or [0.0] * len(gcps)
    lines = [f"#CRS: {CRS.from_user_input(crs).to_wkt()}", "mapX,mapY,sourceX,sourceY,enable,dX,dY,residual"]
    lines += [f"{g.x:.3f},{g.y:.3f},{g.col:.2f},{-g.row:.2f},{int(e)},0,0,{r:.2f}"
              for g, e, r in zip(gcps, enabled, resid)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text(encoding="utf-8"))
    cc, fc, oc = cfg["coarse"], cfg["fine"], cfg["outliers"]
    rng = np.random.default_rng(cfg["seed"])

    # ---------------- coarse
    DC = cc["corona_factor"]
    with rasterio.open(cfg["corona"]) as r:
        H, W = r.height, r.width
        c = r.read(1, out_shape=(H // DC, W // DC), resampling=Resampling.average).astype(float)
        DF = fc["corona_factor"]
        cf = r.read(1, out_shape=(H // DF, W // DF), resampling=Resampling.average).astype(np.float32)
    with rasterio.open(cfg["reference"]) as s:
        crs = str(s.crs)
        DS = cc["reference_factor"]
        sa = s.read(out_shape=(s.count, s.height // DS, s.width // DS), resampling=Resampling.average).astype(float)
        sf = s.read().astype(np.float32)
        s_tr = s.transform
        sx_scale, sy_scale = s.width / (s.width // DS), s.height / (s.height // DS)
    sg, sfg = sa[:2].mean(0), sf[:2].mean(0)  # red + green ~ panchromatic film response

    if cfg.get("init_points"):
        # local refinement: start from existing GCPs (scan px <-> map) instead of a global SIFT match
        from scipy.interpolate import RBFInterpolator
        from khettara.data.georef import read_qgis_points
        g0, _ = read_qgis_points(cfg["init_points"])
        a0 = np.array([[q.col, q.row, q.x, q.y] for q in g0])
        pix = (~s_tr * (a0[:, 2], a0[:, 3]))
        dst0 = np.column_stack(pix)                         # reference px (col, row)
        f_rbf = RBFInterpolator(a0[:, :2], dst0, kernel="thin_plate_spline")
        i_rbf = RBFInterpolator(dst0, a0[:, :2], kernel="thin_plate_spline")
        fwd = lambda p: f_rbf(np.atleast_2d(p))
        inv = lambda p: i_rbf(np.atleast_2d(p))
        print(f"init: {len(a0)} GCPs from {cfg['init_points']} (no SIFT)")
    else:
        fwd = inv = None
    sift = SIFT(upsampling=1, n_octaves=5)
    sift.detect_and_extract(stretch(sg))
    ks, ds = sift.keypoints, sift.descriptors
    sift.detect_and_extract(stretch(c))
    kc, dc = sift.keypoints, sift.descriptors
    m = match_descriptors(dc, ds, max_ratio=cc["max_ratio"], cross_check=True)
    src = (kc[m[:, 0]][:, ::-1] + 0.5) * DC                                    # scan px (col, row)
    dst_pix = (ks[m[:, 1]][:, ::-1] + 0.5) * [sx_scale, sy_scale]              # reference px (col, row)
    _, inl = ransac((src / DC, dst_pix / [sx_scale, sy_scale]), AffineTransform, min_samples=3,
                    residual_threshold=cc["ransac_px"], max_trials=5000, rng=cfg["seed"])
    print(f"coarse: {len(kc)} / {len(ks)} keypoints, {len(m)} matches, {int(inl.sum())} RANSAC inliers")
    if fwd is None:
        fwd = poly2(src[inl], dst_pix[inl])    # scan px -> reference px
        inv = poly2(dst_pix[inl], src[inl])    # reference px -> scan px

    # ---------------- fine
    gc0, gc1 = ground_extent((cf > 5).mean(0), DF)
    valid_rows = np.where((cf > 5).mean(1) > 0.5)[0] * DF
    rr0, rr1 = valid_rows.min(), valid_rows.max()
    half = fc["patch_px"] // 2
    cols = np.arange(gc0 + fc["step_px"] // 2, gc1, fc["step_px"])
    rows = np.linspace(rr0 + fc["edge_px"], rr1 - fc["edge_px"], fc["n_rows"])
    if fc.get("col_range"):
        cols = np.arange(fc["col_range"][0], fc["col_range"][1], fc["step_px"])
    if fc.get("row_range"):
        rows = np.arange(fc["row_range"][0], fc["row_range"][1], fc.get("row_step_px", fc["step_px"]))
    yy, xx = np.mgrid[-half:half, -half:half].astype(float)
    cand = []
    for col in cols:
        for row in rows:
            u = fwd(np.array([[col, row]]))[0]                                  # reference px
            u0 = np.round(u).astype(int)
            if (u0 - half < 0).any() or u0[0] + half > sfg.shape[1] or u0[1] + half > sfg.shape[0]:
                continue
            S = sfg[u0[1] - half:u0[1] + half, u0[0] - half:u0[0] + half]
            grid = np.column_stack([(u0[0] + xx + 0.5).ravel(), (u0[1] + yy + 0.5).ravel()])
            p = inv(grid) / DF - 0.5                                            # scan px at factor DF
            Wp = map_coordinates(cf, [p[:, 1], p[:, 0]], order=1, cval=0).reshape(S.shape)
            if (Wp <= 5).mean() > 0.1 or S.std() < 1e-3:
                continue
            shift, _, _ = phase_cross_correlation(S, Wp, upsample_factor=10, normalization=None)
            if np.abs(shift).max() > fc["max_shift_px"]:
                continue
            k = int(fc["max_shift_px"])
            a = S[k:-k, k:-k]
            sh = np.round(shift).astype(int)
            b = Wp[k - sh[0]:Wp.shape[0] - k - sh[0], k - sh[1]:Wp.shape[1] - k - sh[1]]
            score = ncc(a, b)
            if score < fc["ncc_min"]:
                continue
            # moving patch shifted by `shift` matches S: S(u) ~ W(u - shift); so map(u_c) <-> scan(inv(u_c - shift))
            uc = np.array([u0[0] + 0.5, u0[1] + 0.5])
            scan = inv((uc - shift[::-1])[None])[0]
            x, y = s_tr * (uc[0], uc[1])
            cand.append((GCP(float(scan[0]), float(scan[1]), float(x), float(y)), score))
    print(f"fine: {len(cols) * len(rows)} grid nodes, {len(cand)} with NCC >= {fc['ncc_min']}")

    # ---------------- outliers: panoramic-form robust fit first, then TPS leave-one-out as a safety net
    allg = [c_[0] for c_ in cand]
    pano_err, pano_par = panoramic_residuals(allg, W)
    keep = ~robust_outliers(pano_err, oc["pano_n_sigma"], oc["pano_min_m"])
    print(f"panoramic fit (k={pano_par['k']:.3f}, c0={pano_par['c0']:.0f}): residual median {np.median(pano_err):.1f} m; "
          f"{int((~keep).sum())} outliers (> max(median + {oc['pano_n_sigma']} sigma, {oc['pano_min_m']} m))")
    idx = list(np.nonzero(keep)[0])
    while len(idx) > 10:
        arr = np.array([[allg[i].col, allg[i].row, allg[i].x, allg[i].y] for i in idx])
        err = np.array([np.linalg.norm(_fit_predict(np.delete(arr, j, 0), arr[j:j + 1, :2], "tps")[0] - arr[j, 2:])
                        for j in range(len(arr))])
        if err.max() <= oc["loo_max_m"]:
            break
        idx.pop(int(err.argmax()))
    enabled = np.zeros(len(allg), bool)
    enabled[idx] = True
    print(f"after TPS LOO check (<= {oc['loo_max_m']} m): {len(idx)} enabled, {len(allg) - len(idx)} disabled")
    for lo in range(0, W, 5000):
        m = np.array([lo <= q.col < lo + 5000 for q in allg])
        if m.any():
            print(f"  cols {lo}-{lo + 5000}: {int(m.sum())} candidates, {int((m & enabled).sum())} enabled")
    g = [allg[i] for i in idx]
    for method in ("poly1", "poly2", "poly3", "tps"):
        print(f"  {method}: {gcp_errors(g, method)}")
    out = Path(cfg["out_points"])
    write_points(out, allg, crs, list(enabled), [float(e) for e in pano_err])
    print(f"-> {out} (check in QGIS Georeferencer before use)")


if __name__ == "__main__":
    main()
