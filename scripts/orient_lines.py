"""Orient khettara lines head -> mouth with the DEM and add elevation attributes.

  python scripts/orient_lines.py --dem data/interim/dem/copernicus_glo30_pilot_jorf_utm30.tif \
      --in data/processed/annotations/DS1110-2221DF004_utm.gpkg --layer khettaras \
      --out data/processed/lines/DS1110-2221DF004_khettaras_oriented.gpkg

Input lines must be in the DEM's CRS (EPSG:32630). Adds drop_m, slope_permil, z_head, z_mouth,
flow_status (downslope / flat / no_dem), reversed, azimuth_deg (head -> mouth, 0 = north, clockwise).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio

from khettara.lines.flow import FlowParams, orient_line, raster_sampler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dem", required=True)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--layer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-drop-m", type=float, default=FlowParams.min_drop_m)
    args = ap.parse_args()
    g = gpd.read_file(args.inp, layer=args.layer)
    with rasterio.open(args.dem) as dem:
        if g.crs != dem.crs:
            raise SystemExit(f"lines CRS {g.crs} != DEM CRS {dem.crs}; reproject first")
        f = raster_sampler(dem)
    p = FlowParams(min_drop_m=args.min_drop_m)
    flows = [orient_line(ln, f, p) for ln in g.geometry]
    out = g.copy()
    out["geometry"] = [fl.line for fl in flows]
    for k in ("drop_m", "slope_permil", "z_head", "z_mouth", "reversed"):
        out[k] = [getattr(fl, k) for fl in flows]
    out["flow_status"] = [fl.status for fl in flows]
    az = []
    for ln in out.geometry:
        (x0, y0), (x1, y1) = ln.coords[0], ln.coords[-1]
        az.append(float(np.degrees(np.arctan2(x1 - x0, y1 - y0)) % 360))
    out["azimuth_deg"] = az
    out["length_m"] = out.geometry.length
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_file(args.out, layer=args.layer)
    print(out["flow_status"].value_counts().to_string())
    d = out[out.flow_status == "downslope"]
    print(f"downslope lines: {len(d)}; slope median {d.slope_permil.median():.1f} permil "
          f"(IQR {d.slope_permil.quantile(.25):.1f}-{d.slope_permil.quantile(.75):.1f}); "
          f"length median {d.length_m.median():.0f} m")
    a = np.radians(d.azimuth_deg)
    w = d.length_m
    mean_az = np.degrees(np.arctan2((np.sin(a) * w).sum(), (np.cos(a) * w).sum())) % 360
    R = np.hypot((np.sin(a) * w).sum(), (np.cos(a) * w).sum()) / w.sum()
    print(f"length-weighted mean flow azimuth {mean_az:.0f} deg, resultant length {R:.2f} (1 = all parallel)")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
