"""Pre-fill annotation windows with classical-baseline points for the annotator to check (configurable dark/bright blobs).

  python scripts/prefill_windows.py --config configs/prefill_todgha_1970.yaml [--dry-run]

Points get annotator='baseline_prefill_unchecked' (no confidence); the window's mode becomes 'preannotated'. The checker
refuses 'done' while unchecked points remain. Refuses windows that are not 'todo' or already contain points, and
a GeoPackage open elsewhere (-wal file). Backs up the GeoPackage first.
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio
import yaml
from shapely.geometry import Point

from khettara.data import splits
from khettara.data.annotations import PREFILL_UNCHECKED
from khettara.models.blob import BlobParams, ChainParams, run_window


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    gpkg = Path(cfg["gpkg"])
    win = gpd.read_file(gpkg, layer="windows")
    sh = gpd.read_file(gpkg, layer="shafts")
    bp, cp = BlobParams(**cfg["blob"]), ChainParams(**cfg["chain"])
    new = []
    with rasterio.open(cfg["raster"]) as src:
        for wid in cfg["windows"]:
            w = win[win.window_id == wid].iloc[0]
            if w.status != "todo":
                raise SystemExit(f"{wid} has status {w.status!r}; only 'todo' windows are pre-filled")
            if len(sh) and sh.within(w.geometry).any():
                raise SystemExit(f"{wid} already has points; refusing")
            res = run_window(src, int(w.col0), int(w.row0), int(w.width), int(w.height), bp, cp,
                             cfg["tile"]["size"], cfg["tile"]["overlap"], cfg["nodata"])
            kept = res[res[:, 3] > 0]
            print(f"{wid}: {len(res)} blobs, {len(kept)} kept by the chain filter")
            for row, col, _, _ in kept:
                x, y = splits.to_frame_xy(cfg["strip_idx"], col + 0.5, row + 0.5)
                new.append({"source_image": w.source_image, "window_id": wid, "annotator": PREFILL_UNCHECKED,
                            "confidence": None, "notes": "prefill", "geometry": Point(float(x), float(y))})
    if args.dry_run:
        return
    if Path(str(gpkg) + "-wal").exists():
        raise SystemExit(f"{gpkg} looks open in another program (-wal file present); close QGIS and retry")
    bak = gpkg.parent / "_old" / f"{gpkg.stem}_{datetime.now():%Y%m%d_%H%M%S}_before_prefill.gpkg"
    bak.parent.mkdir(exist_ok=True)
    shutil.copy2(gpkg, bak)
    start = int(sh["id"].max()) + 1 if len(sh) else 1
    add = gpd.GeoDataFrame(new, geometry="geometry", crs=sh.crs)
    add.insert(0, "id", range(start, start + len(add)))
    out = gpd.GeoDataFrame(pd.concat([sh, add], ignore_index=True), crs=sh.crs)
    out["confidence"] = out["confidence"].astype("Int64")
    out.to_file(gpkg, layer="shafts", driver="GPKG", mode="w")
    win.loc[win.window_id.isin(cfg["windows"]), "mode"] = "preannotated"
    win.to_file(gpkg, layer="windows", driver="GPKG", mode="w")
    print(f"+{len(add)} unchecked points; windows set to preannotated; backup {bak}")


if __name__ == "__main__":
    main()
