"""Grid-search the classical baseline on the development windows (never the test fold).

  python scripts/tune_blob_baseline.py --config configs/splits.yaml [--out data/interim/baseline_blob/tuning.csv]

Development units: status 'done', mode 'from_scratch', fold != test fold (fold regions v2 when configured).
Pre-annotated windows are excluded (they started from baseline output).
Tolerances are in metres, converted with the nominal pixel size (frame not yet georeferenced).
Objective: pooled F1 at 5 m. Also reported: P/R/F1 at 3/5/10 m, and false positives per
megapixel on windows without any reference shaft.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.windows import Window

from khettara.data.annotations import window_points
from khettara.data.splits import load_scoring_units
from khettara.data.tiling import tile_windows
from khettara.eval.metrics import DEFAULT_TOLERANCES_M, shaft_prf
from khettara.models.blob import BlobParams, ChainParams, chain_filter, dedupe, detect_blobs, normalise

GRID_BLOB = {"threshold": [1.0, 1.5, 2.0, 2.5, 3.0]}
GRID_CHAIN = {"max_spacing": [15.0, 22.0], "max_turn_deg": [15.0, 25.0, 40.0],
              "min_chain": [3, 5, 8], "max_gap_ratio": [1.6, 2.5]}


def blobs_for(src, r, bp: BlobParams, tile=1024, overlap=64) -> np.ndarray:
    parts = []
    for t in tile_windows(int(r.width), int(r.height), tile, overlap):
        a = src.read(1, window=Window(r.col0 + t.col_off, r.row0 + t.row_off, t.width, t.height))
        b = detect_blobs(normalise(a, 0), bp)
        b[:, 0] += r.row0 + t.row_off
        b[:, 1] += r.col0 + t.col_off
        parts.append(b)
    b = np.vstack(parts)
    return b[dedupe(b[:, :2], 1.5)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="data/interim/baseline_blob/tuning.csv")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    bcfg = yaml.safe_load(Path(cfg["baseline_config"]).read_text(encoding="utf-8"))
    px_m = float(bcfg["pixel_size_m"])
    gpkg = Path("data/annotations") / f"{cfg['frame_id']}.gpkg"
    win, sh = load_scoring_units(cfg, gpkg)
    test_fold = cfg["blocks"]["test_fold"]
    dev = win[(win["status"] == "done") & (win["mode"] == "from_scratch") & (win["fold"] != test_fold)]
    print(f"dev units ({len(dev)}): {', '.join(dev['unit_id'])}")

    data = []  # (unit row, ref [row, col] array in full-strip pixels)
    for r in dev.itertuples():
        ref = window_points(r, sh) + [r.row0, r.col0]
        data.append((r, ref))
    print(f"reference shafts: {sum(len(d[1]) for d in data)}")

    srcs = {k: rasterio.open(p) for k, p in enumerate(cfg["strips"])}
    rows = []
    base = bcfg["blob"]
    for th in GRID_BLOB["threshold"]:
        bp = BlobParams(**{**base, "threshold": th})
        B = [blobs_for(srcs[r.strip_idx], r, bp) for r, _ in data]
        for ms, mt, mc, gr in itertools.product(*GRID_CHAIN.values()):
            cp = ChainParams(min_spacing=bcfg["chain"]["min_spacing"], max_spacing=ms, max_turn_deg=mt,
                             min_chain=mc, max_gap_ratio=gr)
            rec = {"threshold": th, "max_spacing": ms, "max_turn_deg": mt, "min_chain": mc, "max_gap_ratio": gr}
            tot = {t: [0, 0, 0] for t in DEFAULT_TOLERANCES_M}
            fp_empty, px_empty = 0, 0
            for (r, ref), b in zip(data, B):
                keep = chain_filter(b[:, :2], cp) if len(b) else np.zeros(0, bool)
                pred = b[keep, :2] + 0.5
                if len(ref) == 0:
                    fp_empty += len(pred)
                    px_empty += r.width * r.height
                for t in DEFAULT_TOLERANCES_M:
                    m = shaft_prf(pred, ref, t / px_m)
                    tot[t][0] += m.tp; tot[t][1] += m.fp; tot[t][2] += m.fn
            for t, (tp, fp, fn) in tot.items():
                p = tp / (tp + fp) if tp + fp else 0.0
                rc = tp / (tp + fn) if tp + fn else 0.0
                rec[f"P@{t:g}m"], rec[f"R@{t:g}m"] = p, rc
                rec[f"F1@{t:g}m"] = 2 * p * rc / (p + rc) if p + rc else 0.0
            rec["fp_per_Mpx_empty"] = fp_empty / (px_empty / 1e6) if px_empty else float("nan")
            rows.append(rec)
    df = pd.DataFrame(rows).sort_values("F1@5m", ascending=False)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print(df.head(10).round(3).to_string(index=False))
    print(f"{len(df)} settings -> {out}")


if __name__ == "__main__":
    main()
