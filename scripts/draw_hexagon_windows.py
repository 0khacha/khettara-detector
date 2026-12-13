"""Draw the HEXAGON test fold and random windows, and create the annotation windows (run once).

  python scripts/draw_hexagon_windows.py --config configs/splits_hexagon.yaml

Draw order (configs/splits_hexagon.yaml -> draws), all from np.random.default_rng(seed):
  1. test fold: rng.choice([0, 1, 2, 3])
  2. 6 random windows: rng.choice(pool, 6, replace=False), pool = v1 candidates >= 400 m from any zone
  3. random-window folds: one per fold (pool order), the remaining 2 to rng.choice(4, 2, replace=False)
Writes the `windows` layer of data/annotations/<frame>.gpkg (refuses if it already has features) and the
versioned CSV configs/splits/<frame>_windows.csv. Every window is annotated from scratch, exhaustively.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.enums import Resampling
from rasterio.windows import from_bounds


def coverage(path: str, geom) -> float:
    with rasterio.open(path) as r:
        b = geom.bounds
        a = r.read(1, window=from_bounds(*b, r.transform), out_shape=(40, 40), boundless=True, fill_value=0,
                   resampling=Resampling.nearest)
    return float((a > 0).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text(encoding="utf-8"))
    frame, crs = cfg["frame_id"], cfg["crs"]
    ann = Path("data/annotations") / f"{frame}.gpkg"
    if len(gpd.read_file(ann, layer="windows")):
        raise SystemExit(f"{ann}: windows already exist; the draws are done once")
    rng = np.random.default_rng(cfg["seed"])

    test_fold = int(rng.choice([0, 1, 2, 3]))
    zw = gpd.read_file(cfg["output_v2"]["gpkg"], layer="zone_windows")
    zones = gpd.read_file(cfg["zones"]["geojson"]).to_crs(crs)
    cand = gpd.read_file(cfg["output"]["proposal_gpkg"], layer="candidates")
    keep_out = zones.buffer(cfg["zones"]["buffer_m"]).union_all()
    pool = cand[~cand.intersects(keep_out)].sort_values("cand_id").reset_index(drop=True)
    pick = rng.choice(len(pool), 6, replace=False)
    rw = pool.iloc[pick].copy().reset_index(drop=True)
    extra = rng.choice(4, 2, replace=False)
    rw["fold"] = list(range(4)) + [int(e) for e in extra]

    rows = []
    for r in zw.sort_values(["fold", "window_id"]).itertuples():
        rows.append({"block_id": r.block_id, "fold": int(r.fold), "selection": "zone", "zone_id": r.zone_id,
                     "cand_id": "", "geometry": r.geometry})
    for r in rw.itertuples():
        rows.append({"block_id": f"random-{r.cand_id}", "fold": int(r.fold), "selection": "random", "zone_id": "",
                     "cand_id": r.cand_id, "geometry": r.geometry})
    w = gpd.GeoDataFrame(rows, crs=crs)
    w["source_image"] = [max(((coverage(p, g), Path(p).stem) for p in cfg["rasters"]))[1] for g in w.geometry]
    w["mode"] = "from_scratch"
    w["status"] = "todo"
    w["role"] = np.where(w.fold == test_fold, "test", "adaptation")
    w = w.sort_values(["role", "selection", "fold"], ascending=[True, False, True]).reset_index(drop=True)
    w["window_id"] = [f"h{f}_{i:03d}" for i, f in enumerate(w.fold)]
    w["area_km2"] = (w.area / 1e6).round(3)
    cols = ["window_id", "block_id", "fold", "role", "selection", "zone_id", "cand_id", "source_image", "mode",
            "status", "area_km2", "geometry"]
    w = w[cols]
    w.to_file(ann, layer="windows", driver="GPKG", mode="w")
    csv = Path("configs/splits") / f"{frame}_windows.csv"
    w.assign(wkt=w.geometry.to_wkt()).drop(columns="geometry").to_csv(csv, index=False)
    print(f"seed {cfg['seed']}: test fold = {test_fold}")
    print(f"random windows: {list(rw.cand_id)} -> folds {list(rw.fold)} (pool {len(pool)})")
    print(w.drop(columns="geometry").to_string(index=False))
    print(f"-> {ann} (layer windows), {csv}")


if __name__ == "__main__":
    main()
