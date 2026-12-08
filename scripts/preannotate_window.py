"""Switch one training window to pre-annotated mode and fill it with baseline points for the annotator to check.

  python scripts/preannotate_window.py --config configs/splits.yaml --window w0_002 [--dry-run]

Points get annotator='baseline_prefill_unchecked' and no confidence; the annotator deletes,
adds and grades them, then sets status=done. Pre-annotated windows are used to train
models only, never to evaluate or tune the baseline (its own output would bias them).

Refuses: test-fold windows, windows that are not 'todo' or already have points, and
running while the GeoPackage is open elsewhere (a -wal file exists, e.g. QGIS).
Backs up the GeoPackage first and updates the versioned windows CSV.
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
    ap.add_argument("--window", required=True)
    ap.add_argument("--dry-run", action="store_true", help="run the baseline and print counts, write nothing")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    frame = cfg["frame_id"]
    gpkg = Path("data/annotations") / f"{frame}.gpkg"
    csv = Path(cfg["output"]["windows_csv"])

    wdf = pd.read_csv(csv)
    sel = wdf[wdf["window_id"] == args.window]
    if len(sel) != 1:
        raise SystemExit(f"window {args.window} not found in {csv}")
    r = sel.iloc[0]
    if int(r["fold"]) == cfg["blocks"]["test_fold"]:
        raise SystemExit(f"{args.window} is in the test fold; test windows are always annotated from scratch")

    win = gpd.read_file(gpkg, layer="windows")
    sh = gpd.read_file(gpkg, layer="shafts")
    wrow = win[win["window_id"] == args.window].iloc[0]
    if wrow["status"] != "todo":
        raise SystemExit(f"{args.window} has status {wrow['status']!r}; only 'todo' windows can be pre-annotated")
    if len(sh) and sh.within(wrow.geometry).any():
        raise SystemExit(f"{args.window} already has points; refusing")

    bcfg = yaml.safe_load(Path(cfg["baseline_config"]).read_text(encoding="utf-8"))
    bp, cp = BlobParams(**bcfg["blob"]), ChainParams(**bcfg["chain"])
    with rasterio.open(cfg["strips"][int(r["strip_idx"])]) as src:
        res = run_window(src, int(r["col0"]), int(r["row0"]), int(r["width"]), int(r["height"]), bp, cp)
    kept = res[res[:, 3] > 0]
    print(f"{args.window}: {len(res)} blobs, {len(kept)} kept by the chain filter")
    if args.dry_run:
        return

    if Path(str(gpkg) + "-wal").exists():
        raise SystemExit(f"{gpkg} looks open in another program (-wal file present); close QGIS and retry")
    bak = gpkg.parent / "_old" / f"{gpkg.stem}_{datetime.now():%Y%m%d_%H%M%S}_before_preannotate.gpkg"
    bak.parent.mkdir(exist_ok=True)
    shutil.copy2(gpkg, bak)

    start = int(sh["id"].max()) + 1 if len(sh) else 1
    pts = []
    for i, (row, col, _, _) in enumerate(kept):
        x, y = splits.to_frame_xy(int(r["strip_idx"]), col + 0.5, row + 0.5)
        pts.append({"id": start + i, "source_image": r["source_image"], "window_id": args.window,
                    "annotator": PREFILL_UNCHECKED, "confidence": None, "notes": "",
                    "geometry": Point(float(x), float(y))})
    new = gpd.GeoDataFrame(pts, geometry="geometry", crs=sh.crs)
    new["confidence"] = new["confidence"].astype("Int64")
    new.to_file(gpkg, layer="shafts", driver="GPKG", mode="a")

    # rewrite the small windows layer (raw SQL UPDATE fails: GPKG rtree triggers need SpatiaLite functions)
    win.loc[win["window_id"] == args.window, "mode"] = "preannotated"
    win.to_file(gpkg, layer="windows", driver="GPKG")
    wdf.loc[wdf["window_id"] == args.window, "mode"] = "preannotated"
    wdf.to_csv(csv, index=False)
    print(f"backup -> {bak}\n{len(new)} unchecked points (ids {start}-{start + len(new) - 1}) -> {gpkg}; "
          f"{args.window} mode = preannotated in gpkg and {csv}")


if __name__ == "__main__":
    main()
