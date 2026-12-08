"""First-pass change classes for 1970 khettara lines on Sentinel-2 (see src/khettara/change/s2.py).

  python scripts/change_s2.py --config configs/change_s2.yaml

Lines are cut into segments; each gets a contrast z-score (bright line of mounds vs flanks, red band)
and corridor NDVI. Controls: the same segments shifted sideways by control.offset_m on both sides. The
"visible" threshold is the configured quantile of control contrast. Output layers: `segments` (class,
contrast_z, ndvi, line id) and `controls`. Classes are provisional: validate in the field / on sub-metre
imagery before using them as change results. "not_visible" is not "destroyed".
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.windows import from_bounds
from scipy.ndimage import map_coordinates
from shapely.affinity import translate

from khettara.change.s2 import ChangeParams, segment_indicators, segments


def band(zpath: str, suffix: str) -> str:
    n = [m for m in zipfile.ZipFile(zpath).namelist() if m.endswith(suffix)]
    return f"/vsizip/{zpath}/{n[0]}"


def sampler(arr: np.ndarray, transform):
    inv = ~transform

    def f(xy):
        c, r = inv * (xy[:, 0], xy[:, 1])
        return map_coordinates(arr, [np.asarray(r) - 0.5, np.asarray(c) - 0.5], order=1, cval=np.nan)

    return f


def shifted(seg, d):
    """Segment translated by d metres along its mean normal."""
    (x0, y0), (x1, y1) = seg.coords[0], seg.coords[-1]
    t = np.array([x1 - x0, y1 - y0])
    t /= np.linalg.norm(t) + 1e-12
    return translate(seg, -t[1] * d, t[0] * d)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text(encoding="utf-8"))
    pr = cfg["params"]
    p = ChangeParams(segment_m=pr["segment_m"], step_m=pr["step_m"], core_m=pr["core_m"],
                     flank_m=tuple(pr["flank_m"]), ndvi_veg=pr["ndvi_veg"])
    lines = gpd.read_file(cfg["lines"], layer=cfg["layer"])
    x0, y0, x1, y1 = lines.total_bounds
    m = cfg["margin_m"]
    arrs = {}
    srcs = ({"B04_10m.jp2": cfg["red_tif"], "B08_10m.jp2": cfg["nir_tif"]} if cfg.get("red_tif")
            else {b: band(cfg["s2_zip"], b) for b in ("B04_10m.jp2", "B08_10m.jp2")})
    for b, path in srcs.items():
        with rasterio.open(path) as src:
            if src.crs != lines.crs:
                raise SystemExit(f"S2 CRS {src.crs} != lines CRS {lines.crs}")
            w = from_bounds(x0 - m, y0 - m, x1 + m, y1 + m, src.transform).round_offsets().round_lengths()
            a = src.read(1, window=w).astype(float)
            a[a == 0] = np.nan
            arrs[b] = (a + cfg["boa_offset"]) / 10000.0
            tr = src.window_transform(w)
    red, nir = arrs["B04_10m.jp2"], arrs["B08_10m.jp2"]
    ndvi_arr = (nir - red) / (nir + red + 1e-9)
    bright, ndvi = sampler(red, tr), sampler(ndvi_arr, tr)

    seg_rows, ctl_rows = [], []
    for ln in lines.itertuples():
        for k, seg in enumerate(segments(ln.geometry, p.segment_m)):
            r = segment_indicators(seg, bright, ndvi, p)
            seg_rows.append({"line_id": ln.id, "seg": k, "length_m": seg.length, **r, "geometry": seg})
            for side in (-1, 1):
                cs = shifted(seg, side * cfg["control"]["offset_m"])
                rc = segment_indicators(cs, bright, ndvi, p)
                ctl_rows.append({"line_id": ln.id, "seg": k, "side": side, "length_m": cs.length, **rc, "geometry": cs})
    segs = gpd.GeoDataFrame(seg_rows, crs=lines.crs)
    ctls = gpd.GeoDataFrame(ctl_rows, crs=lines.crs)
    thr = float(np.nanquantile(ctls.contrast_z, cfg["control"]["visible_quantile"]))

    def classify(df):
        c = np.where(~np.isfinite(df.contrast_z), "no_data",
                     np.where(df.contrast_z >= thr, "visible",
                              np.where(df.ndvi >= p.ndvi_veg, "under_vegetation", "not_visible")))
        return c

    segs["class"], ctls["class"] = classify(segs), classify(ctls)
    out = Path(cfg["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    segs.to_file(out, layer="segments")
    ctls.to_file(out, layer="controls")

    def summary(df):
        L = df.groupby("class").length_m.sum()
        return (L / L.sum()).round(3).to_dict()

    print(f"visible threshold (control q{cfg['control']['visible_quantile']:.2f}): contrast_z >= {thr:.2f}")
    print(f"khettara segments ({len(segs)}, {segs.length_m.sum() / 1000:.1f} km): {summary(segs)}")
    print(f"control segments  ({len(ctls)}, {ctls.length_m.sum() / 1000:.1f} km): {summary(ctls)}")
    print(f"contrast_z median: khettara {segs.contrast_z.median():.2f}, control {ctls.contrast_z.median():.2f}")
    vis = segs.assign(v=segs["class"] == "visible").groupby("line_id").apply(
        lambda d: (d.v * d.length_m).sum() / d.length_m.sum(), include_groups=False)
    print(f"per line, share of length visible: median {vis.median():.2f}; lines >50% visible: {(vis > 0.5).mean():.0%} "
          f"of {len(vis)}")
    if cfg.get("zones_geojson"):
        zones = gpd.read_file(cfg["zones_geojson"]).to_crs(segs.crs)
        segs["zone"] = [next((z.zone_id for z in zones.itertuples() if z.geometry.buffer(200).intersects(g)), "")
                        for g in segs.geometry]
        segs.to_file(out, layer="segments")
        for zid, d in segs.groupby("zone"):
            print(f"  zone {zid or '-'}: {len(d)} segments, {d.length_m.sum() / 1000:.1f} km: {summary(d)}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
