"""Build spatial blocks and annotation windows for a scanned frame.

  python scripts/make_splits.py --config configs/splits.yaml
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
from shapely.geometry import box

from khettara.data import splits
from khettara.models.blob import BlobParams, ChainParams, run_window

DS = 16  # downsampling for the valid-pixel mask


def frame_box(k: int, c0: float, r0: float, c1: float, r1: float):
    x0, y0 = splits.to_frame_xy(k, c0, r0)
    x1, y1 = splits.to_frame_xy(k, c1, r1)
    return box(float(x0), float(y1), float(x1), float(y0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    bc, wc = cfg["blocks"], cfg["windows"]
    rng = np.random.default_rng(cfg["seed"])
    bcfg = yaml.safe_load(Path(cfg["baseline_config"]).read_text(encoding="utf-8"))
    bp, cp = BlobParams(**bcfg["blob"]), ChainParams(**bcfg["chain"])

    srcs = [rasterio.open(p) for p in cfg["strips"]]
    masks = [s.read(1, out_shape=(s.height // DS, s.width // DS), resampling=Resampling.average) > 5 for s in srcs]

    def valid_fn(k):
        m = masks[k]
        return lambda c, r, size: float(m[r // DS:(r + size) // DS, c // DS:(c + size) // DS].mean())

    extents = [splits.ground_extent(m.mean(axis=0), DS) for m in masks]
    for p, e in zip(cfg["strips"], extents):
        print(f"{Path(p).name}: ground cols {e[0]}-{e[1]}")
    blocks = splits.make_blocks(extents, bc["width_px"], bc["buffer_px"], bc["strip_end_buffer_px"], bc["n_folds"])
    zones = []
    if wc.get("zones_csv"):
        zones = [splits.Zone(z.zone_id, int(z.strip_idx), int(z.col0), int(z.row0), int(z.col1), int(z.row1))
                 for z in pd.read_csv(wc["zones_csv"]).itertuples()]
    use_baseline = wc["top_density_per_fold"] > 0 or wc["preannotated_per_train_fold"] > 0
    S = wc["size_px"]
    rows_w = []

    def add(fold, b, c0, r0, w, h, how, score, zone_id=""):
        rows_w.append({"window_id": f"w{fold}_{len(rows_w):03d}", "block_id": b.block_id, "strip_idx": b.strip_idx,
                       "source_image": Path(cfg["strips"][b.strip_idx]).name, "col0": c0, "row0": r0,
                       "width": w, "height": h, "fold": fold, "selection": how, "zone_id": zone_id,
                       "mode": "preannotated" if how == "preannotated" else "from_scratch",
                       "baseline_score": score, "status": "todo"})

    for fold in range(bc["n_folds"]):
        fb = [b for b in blocks if b.fold == fold]
        n_pre = 0 if fold == bc["test_fold"] else wc["preannotated_per_train_fold"]
        cands, owners = [], []
        per_block = max(1, int(np.ceil(wc["candidates_per_fold"] / len(fb))))
        for b in fb:
            for c, r in splits.candidate_windows(b, srcs[b.strip_idx].height, S, per_block, rng,
                                                 valid_fn(b.strip_idx), wc["min_valid_frac"]):
                if not splits.overlaps_any(b.strip_idx, c, r, c + S, r + S, zones):
                    cands.append((c, r)); owners.append(b)
        if use_baseline:
            scores = [float(run_window(srcs[b.strip_idx], c, r, S, S, bp, cp)[:, 3].sum()) for (c, r), b in zip(cands, owners)]
            print(f"fold {fold}: {len(cands)} candidates, kept-chain blobs per window: {sorted(int(s) for s in scores)}")
        else:
            scores = [float("nan")] * len(cands)
            print(f"fold {fold}: {len(cands)} random candidates (not on a zone)")
        idx = list(range(len(cands)))
        sel = splits.select_windows([(i, 0) for i in idx], scores, wc["top_density_per_fold"], wc["random_per_fold"], rng)
        chosen = {i for i, _, _ in sel}
        # pre-annotated extras: next-densest unused candidates (training folds only)
        rest = [i for i in np.argsort(scores)[::-1] if i not in chosen][:n_pre]
        for i, _, how in sel + [(i, 0, "preannotated") for i in rest]:
            add(fold, owners[i], *cands[i], S, S, how, scores[i])
        for z in zones:
            for b, c0, r0, c1, r1 in splits.zone_windows(z, [b for b in fb], wc.get("zone_window_max_px", S)):
                add(fold, b, c0, r0, c1 - c0, r1 - r0, "zone", float("nan"), z.zone_id)
    for s in srcs:
        s.close()

    crs = splits.frame_pixel_crs(cfg["frame_id"])
    gb = gpd.GeoDataFrame(
        [{"block_id": b.block_id, "strip_idx": b.strip_idx, "col0": b.col0, "col1": b.col1, "fold": b.fold,
          "is_test": b.fold == bc["test_fold"],
          "geometry": frame_box(b.strip_idx, b.col0, 0, b.col1, masks[b.strip_idx].shape[0] * DS)} for b in blocks],
        crs=crs)
    wdf = pd.DataFrame(rows_w)
    gw = gpd.GeoDataFrame(wdf, geometry=[frame_box(r.strip_idx, r.col0, r.row0, r.col0 + r.width, r.row0 + r.height)
                                         for r in wdf.itertuples()], crs=crs)
    out = Path(cfg["output"]["gpkg"]); out.parent.mkdir(parents=True, exist_ok=True)
    gb.to_file(out, layer="blocks", driver="GPKG")
    gw.to_file(out, layer="windows", driver="GPKG")
    Path(cfg["output"]["windows_csv"]).parent.mkdir(parents=True, exist_ok=True)
    wdf.to_csv(cfg["output"]["windows_csv"], index=False)
    print(f"{len(gb)} blocks, {len(gw)} windows ({(wdf['selection'] == 'zone').sum()} on zones) "
          f"({(wdf['mode'] == 'from_scratch').sum()} from scratch, {(wdf['mode'] == 'preannotated').sum()} pre-annotated) -> {out}")


if __name__ == "__main__":
    main()
