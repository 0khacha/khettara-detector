"""Project annotations from frame pixel space to the map CRS with the strip's GCPs (same TPS as the warp).

  python scripts/project_annotations.py --config configs/georef_corona.yaml \
      --gpkg data/annotations/DS1110-2221DF004.gpkg --out data/processed/annotations/DS1110-2221DF004_utm.gpkg

For every strip in the georef config, features of the `shafts`, `khettaras` and `windows` layers lying on
that strip (frame x in [k*STRIP_STRIDE, (k+1)*STRIP_STRIDE)) are transformed vertex by vertex with GDAL's
GCP transformer (TPS when the strip's method is tps, else polynomial). The annotation file is not modified.
Output layers carry `strip_idx`; CRS = config dst_crs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import yaml
from rasterio.control import GroundControlPoint
from rasterio.transform import GCPTransformer
from shapely import transform as shp_transform

from khettara.data import georef
from khettara.data.annotations import STRIP_STRIDE

LAYERS = ("shafts", "khettaras", "windows")


def strip_index(raw: str, strips: list[str]) -> int:
    names = [Path(s).name for s in strips]
    return names.index(Path(raw).name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--splits", default="configs/splits.yaml")
    ap.add_argument("--gpkg", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    strips = yaml.safe_load(Path(args.splits).read_text(encoding="utf-8"))["strips"]
    dst = cfg["dst_crs"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    layers = {name: gpd.read_file(args.gpkg, layer=name) for name in LAYERS}
    result: dict[str, list[gpd.GeoDataFrame]] = {name: [] for name in LAYERS}

    for fr in cfg["frames"]:
        k = strip_index(fr["raw"], strips)
        gcps, crs = georef.read_qgis_points(fr["gcps"])
        gcps = georef.reproject_gcps(gcps, crs or fr["gcp_crs"], dst)
        tr = GCPTransformer([GroundControlPoint(row=g.row, col=g.col, x=g.x, y=g.y) for g in gcps],
                            tps=fr.get("method", "tps") == "tps")

        def to_map(xy: np.ndarray) -> np.ndarray:
            cols, rows = xy[:, 0] - k * STRIP_STRIDE, -xy[:, 1]
            xs, ys = tr.xy(rows, cols, offset="ul")  # frame coords are pixel-corner units already
            return np.column_stack([xs, ys])

        for name, gdf in layers.items():
            cx = gdf.geometry.centroid.x
            sel = gdf[(cx >= k * STRIP_STRIDE) & (cx < (k + 1) * STRIP_STRIDE)].copy()
            if not len(sel):
                continue
            sel["geometry"] = shp_transform(sel.geometry.values, to_map)
            sel["strip_idx"] = k
            result[name].append(gpd.GeoDataFrame(sel, geometry="geometry", crs=dst))
            print(f"strip {k} ({Path(fr['raw']).name}): {name} {len(sel)}")

    for name, parts in result.items():
        if parts:
            gpd.GeoDataFrame(gpd.pd.concat(parts, ignore_index=True), crs=dst).to_file(out, layer=name)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
