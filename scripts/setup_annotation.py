"""Prepare QGIS annotation of a raw scanned frame.

  python scripts/setup_annotation.py --config configs/splits.yaml

Writes:
  data/annotations/<frame>/strip_<k>_<name>.vrt   raw strips placed in frame pixel space (raw files untouched)
  data/annotations/<frame>.gpkg                   layers: windows, shafts, khettaras
Pre-annotated windows get baseline points with annotator='baseline_prefill_unchecked'.
Never overwrites an existing annotation GeoPackage.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio
import yaml
from shapely.geometry import Point

from khettara.data import splits
from khettara.models.blob import BlobParams, ChainParams, run_window

SHAFT_COLS = ["id", "source_image", "window_id", "annotator", "confidence", "notes"]
LINE_COLS = ["id", "source_image", "window_id", "annotator", "name", "notes"]


def write_vrt(raw: Path, k: int, crs_wkt: str, out: Path) -> None:
    with rasterio.open(raw) as s:
        w, h = s.width, s.height
    from xml.sax.saxutils import escape
    out.write_text(
        f'<VRTDataset rasterXSize="{w}" rasterYSize="{h}"><SRS>{escape(crs_wkt)}</SRS>'
        f"<GeoTransform>{k * splits.STRIP_STRIDE}, 1, 0, 0, 0, -1</GeoTransform>"
        f'<VRTRasterBand dataType="Byte" band="1"><NoDataValue>0</NoDataValue><SimpleSource>'
        f'<SourceFilename relativeToVRT="0">{escape(str(raw.resolve()))}</SourceFilename>'
        f"<SourceBand>1</SourceBand></SimpleSource></VRTRasterBand></VRTDataset>\n",
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    frame = cfg["frame_id"]
    crs = splits.frame_pixel_crs(frame)
    root = Path("data/annotations")
    gpkg = root / f"{frame}.gpkg"
    if gpkg.exists():
        raise SystemExit(f"{gpkg} exists; refusing to overwrite annotations")
    (root / frame).mkdir(parents=True, exist_ok=True)

    for k, p in enumerate(cfg["strips"]):
        out = root / frame / f"strip_{k}_{Path(p).stem}.vrt"
        write_vrt(Path(p), k, crs.to_wkt(), out)
        with rasterio.open(out) as v:  # sanity: VRT opens with our CRS and transform
            assert v.crs is not None and v.transform.c == k * splits.STRIP_STRIDE
        print(f"vrt -> {out}")

    wdf = pd.read_csv(cfg["output"]["windows_csv"])
    windows = gpd.read_file(cfg["output"]["gpkg"], layer="windows")

    bcfg = yaml.safe_load(Path(cfg["baseline_config"]).read_text(encoding="utf-8"))
    bp, cp = BlobParams(**bcfg["blob"]), ChainParams(**bcfg["chain"])
    pre = []
    for r in wdf[wdf["mode"] == "preannotated"].itertuples():
        with rasterio.open(cfg["strips"][r.strip_idx]) as src:
            res = run_window(src, r.col0, r.row0, r.width, r.height, bp, cp)
        for row, col, _, kept in res:
            if kept:
                x, y = splits.to_frame_xy(r.strip_idx, col + 0.5, row + 0.5)
                pre.append({"source_image": r.source_image, "window_id": r.window_id,
                            "annotator": "baseline_prefill_unchecked", "confidence": None, "notes": "",
                            "geometry": Point(float(x), float(y))})
    shafts = gpd.GeoDataFrame(pre, columns=SHAFT_COLS[1:] + ["geometry"], geometry="geometry", crs=crs)
    shafts.insert(0, "id", range(1, len(shafts) + 1))
    shafts["confidence"] = shafts["confidence"].astype("Int64")
    lines = gpd.GeoDataFrame({c: pd.Series(dtype="int64" if c == "id" else "str") for c in LINE_COLS},
                             geometry=gpd.GeoSeries([], crs=crs), crs=crs)

    windows.to_file(gpkg, layer="windows", driver="GPKG")
    shafts.to_file(gpkg, layer="shafts", driver="GPKG", geometry_type="Point")
    lines.to_file(gpkg, layer="khettaras", driver="GPKG", geometry_type="LineString")
    print(f"{len(windows)} windows, {len(shafts)} pre-annotated shafts (unchecked) -> {gpkg}")


if __name__ == "__main__":
    main()
