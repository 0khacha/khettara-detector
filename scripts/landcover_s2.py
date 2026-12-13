"""Land cover in 2026 around the khettaras from one Sentinel-2 L2A date (NDVI classes; descriptive context).

  python scripts/landcover_s2.py --config configs/landcover_s2.yaml

For each site: the study area (polygons) and a corridor of +-`corridor_m` around the khettara lines are classified
per 10 m pixel by NDVI: bare / sparse (< sparse_max), low vegetation (sparse_max .. veg_min), vegetated (>= veg_min,
irrigated crops, palms, trees). Shares of area are written to a JSON file. One autumn date only: fallow fields count as
bare, and NDVI does not separate crops from trees or detect buildings.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import yaml
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds

sys.path.insert(0, str(Path(__file__).parent))
from change_s2 import band  # noqa: E402


def read(path: str, bounds, offset: float):
    with rasterio.open(path) as r:
        win = from_bounds(*bounds, r.transform).round_offsets().round_lengths()
        a = r.read(1, window=win).astype(np.float32)
        return (a + offset) / 10000.0, r.window_transform(win), r.crs


def shares(ndvi: np.ndarray, valid: np.ndarray, c: dict) -> dict:
    v = ndvi[valid]
    n = len(v)
    return {"area_km2": round(n * 100 / 1e6, 3),
            "bare_sparse": round(float((v < c["sparse_max"]).mean()), 3) if n else None,
            "low_vegetation": round(float(((v >= c["sparse_max"]) & (v < c["veg_min"])).mean()), 3) if n else None,
            "vegetated": round(float((v >= c["veg_min"]).mean()), 3) if n else None,
            "ndvi_median": round(float(np.median(v)), 3) if n else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text(encoding="utf-8"))
    out = {}
    for name, s in cfg["sites"].items():
        areas = gpd.read_file(s["areas"], layer=s.get("areas_layer"))
        lines = gpd.read_file(s["lines"], layer=s.get("lines_layer"))
        if s.get("red_tif"):
            red_p, nir_p = s["red_tif"], s["nir_tif"]
        else:
            red_p, nir_p = band(s["s2_zip"], "B04_10m.jp2"), band(s["s2_zip"], "B08_10m.jp2")
        with rasterio.open(red_p) as r:
            crs = r.crs
        areas, lines = areas.to_crs(crs), lines.to_crs(crs)
        area = areas.union_all()
        corridor = lines.buffer(cfg["corridor_m"]).union_all().intersection(area)
        b = area.buffer(50).bounds
        red, tr, _ = read(red_p, b, cfg["boa_offset"])
        nir, _, _ = read(nir_p, b, cfg["boa_offset"])
        ndvi = (nir - red) / np.maximum(nir + red, 1e-6)
        ok = (red > 0) & (nir > 0)
        in_area = ~geometry_mask([area], red.shape, tr) & ok
        in_corr = ~geometry_mask([corridor], red.shape, tr) & ok
        out[name] = {"s2_date": str(s["s2_date"]), "study_area": shares(ndvi, in_area, cfg["classes"]),
                     f"line_corridor_{cfg['corridor_m']}m": shares(ndvi, in_corr, cfg["classes"])}
        print(name, json.dumps(out[name]))
    p = Path(cfg["out"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"-> {p}")


if __name__ == "__main__":
    main()
