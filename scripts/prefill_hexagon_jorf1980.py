"""Create the Jorf 1980 annotation file (HEXAGON, map coordinates) pre-filled with the HEXAGON U-Net, for the annotator to check.

  python scripts/prefill_hexagon_jorf1980.py --config configs/prefill_jorf_1980.yaml

Windows = the 1970 annotated units clipped to reliable 1980 coverage (data/interim/jorf1980/windows_proposal.gpkg).
Points come from the U-Net fine-tuned on all Todgha HEXAGON folds; the 1970 Jorf annotations are NOT used, so the
1970 -> 1980 comparison is not biased towards "unchanged". Points get annotator 'baseline_prefill_unchecked'. Refuses to
overwrite an existing annotation file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import torch
import yaml
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from shapely.geometry import Point

sys.path.insert(0, str(Path(__file__).parent))
import run_hexagon_transfer as R  # noqa: E402
from khettara.data.annotations import PREFILL_UNCHECKED  # noqa: E402
from khettara.models.blob import normalise  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text(encoding="utf-8"))
    out = Path(cfg["out_gpkg"])
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite annotations")
    hc = yaml.safe_load(Path(cfg["heatmap_config"]).read_text(encoding="utf-8"))
    jorf = torch.load(hc["init_model"], map_location="cpu", weights_only=False)
    model = R.UNetSmall(**jorf["config"]["model"])
    model.load_state_dict(torch.load(cfg["model"], map_location="cpu"))
    res, cz, th = float(cfg.get("res_m", hc["res_m"])), hc["data"]["clip_z"], float(cfg["threshold"])
    win = gpd.read_file(cfg["windows"])
    pts = []
    for w in win.itertuples():
        x0, y0, x1, y1 = w.geometry.bounds
        Wd, Ht = int(np.ceil((x1 - x0) / res)), int(np.ceil((y1 - y0) / res))
        tr = from_origin(x0, y1, res, res)
        with rasterio.open(cfg["rasters"][w.source_image]) as r:
            a = r.read(1, window=from_bounds(x0, y1 - Ht * res, x0 + Wd * res, y1, r.transform), out_shape=(Ht, Wd),
                       boundless=True, fill_value=0, resampling=Resampling.average).astype(np.float32)
        m = ~geometry_mask([w.geometry], (Ht, Wd), tr) & (a > 0)
        a[~m] = 0
        z = (np.clip(normalise(a, 0), -cz, cz) / cz).astype(np.float32)
        z[~m] = 0
        wobj = R.Win(w.window_id, -1, "jorf1980", "zone", z, m, np.zeros((0, 2)), np.zeros_like(z), tr, w.area_km2)
        p = R.predict(model, wobj, hc)
        p = p[p[:, 2] >= th]
        xs, ys = tr * (p[:, 1], p[:, 0])
        pts += [{"source_image": w.source_image, "window_id": w.window_id, "annotator": PREFILL_UNCHECKED, "confidence": None,
                 "notes": f"prefill u-net {s:.2f}", "geometry": Point(x, y)} for x, y, s in zip(xs, ys, p[:, 2])]
        print(f"{w.window_id}: {len(p)} points", flush=True)
    crs = win.crs
    sh = gpd.GeoDataFrame(pts, geometry="geometry", crs=crs)
    sh.insert(0, "id", range(1, len(sh) + 1))
    sh["confidence"] = sh["confidence"].astype("Int64")
    win = win.assign(fold=-1, selection="zone", block_id=win["region"], zone_id=win["region"])
    win[["window_id", "unit_1970", "region", "block_id", "zone_id", "fold", "selection", "source_image", "mode", "status",
         "area_km2", "geometry"]].to_file(out, layer="windows", driver="GPKG")
    sh.to_file(out, layer="shafts", driver="GPKG", geometry_type="Point")
    empty = lambda cols: gpd.GeoDataFrame({c: pd.Series(dtype=t) for c, t in cols.items()}, geometry=gpd.GeoSeries([], crs=crs), crs=crs)
    empty({"id": "int64", "source_image": "str", "window_id": "str", "annotator": "str", "name": "str", "notes": "str"}).to_file(
        out, layer="khettaras", driver="GPKG", geometry_type="LineString")
    empty({"id": "int64", "name": "str", "kind": "str", "annotator": "str", "notes": "str"}).to_file(
        out, layer="places", driver="GPKG", geometry_type="Point")
    print(f"{len(win)} windows, {len(sh)} unchecked points -> {out}")


if __name__ == "__main__":
    main()
