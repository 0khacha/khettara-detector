"""Score the final U-Net and the classical baseline on the TEST fold. Run once per final model.

  python scripts/evaluate_test.py --config configs/heatmap.yaml --model data/interim/heatmap/model_final.pt --confirm-test

Everything is fixed beforehand in config: the U-Net threshold (infer.threshold, chosen on dev CV)
and the baseline parameters (configs/baseline_blob.yaml, tuned on dev units). Scored units: test
fold, status 'done', mode in data.eval_modes. Tolerances are given in metres and converted to scan
pixels with the nominal pixel size (`pixel_size_m`); the ground size of a scan pixel is measured
separately (scripts/build_results.py). The F1 confidence interval is a spatial block bootstrap
over square tiles of `eval.bootstrap_tile_px` scan pixels (shafts of one khettara are not independent).
Predictions are written to test_predictions.csv. Every run appends a [TEST] touch line to
docs/experiments.md, so test touches cannot go unlogged.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import yaml
from rasterio.windows import Window

from khettara.data.annotations import window_points
from khettara.data.splits import load_scoring_units
from khettara.eval.metrics import DEFAULT_TOLERANCES_M, block_bootstrap_prf, shaft_prf
from khettara.models.blob import BlobParams, ChainParams, normalise, run_window
from khettara.models.heatmap import UNetSmall, extract_peaks, predict_heatmap, torch_predictor


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--confirm-test", action="store_true", help="required: this reads the test fold")
    ap.add_argument("--out-dir", default="data/interim/test")
    args = ap.parse_args()
    if not args.confirm_test:
        raise SystemExit("refusing to touch the test fold without --confirm-test")
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    scfg = yaml.safe_load(Path(cfg["splits_config"]).read_text(encoding="utf-8"))
    bcfg = yaml.safe_load(Path(scfg["baseline_config"]).read_text(encoding="utf-8"))
    ck = torch.load(args.model, map_location="cpu", weights_only=False)
    if ck["config"]["model"] != cfg["model"] or ck["config"]["data"] != cfg["data"]:
        raise SystemExit("model checkpoint was trained with a different model/data config")
    model = UNetSmall(**cfg["model"])
    model.load_state_dict(ck["state_dict"])
    fn = torch_predictor(model)
    th, ic, px_m = float(cfg["infer"]["threshold"]), cfg["infer"], float(cfg["pixel_size_m"])
    bp, cp = BlobParams(**bcfg["blob"]), ChainParams(**bcfg["chain"])

    gpkg = Path("data/annotations") / f"{scfg['frame_id']}.gpkg"
    units, sh = load_scoring_units(scfg, gpkg)
    test_fold = scfg["blocks"]["test_fold"]
    te = units[(units.fold == test_fold) & (units.status == "done") & units["mode"].isin(cfg["data"]["eval_modes"])]
    print(f"test units ({len(te)}): {', '.join(te.unit_id)}")

    rows, preds, refs = [], [], []
    srcs = {k: rasterio.open(p) for k, p in enumerate(scfg["strips"])}
    for r in te.sort_values("unit_id").itertuples():
        src = srcs[r.strip_idx]
        a = src.read(1, window=Window(r.col0, r.row0, r.width, r.height))
        cz = cfg["data"]["clip_z"]
        z = (np.clip(normalise(a, cfg["nodata"]), -cz, cz) / cz).astype(np.float32)
        ref = window_points(r, sh)
        unet = extract_peaks(predict_heatmap(fn, z, ic["tile"], ic["margin"]), th, ic["nms_px"])[:, :2]
        res = run_window(src, r.col0, r.row0, r.width, r.height, bp, cp)
        base = res[res[:, 3] > 0, :2] + 0.5 - [r.row0, r.col0]
        off = np.array([r.row0, r.col0], float)
        refs += [{"unit_id": r.unit_id, "row": p[0] + off[0], "col": p[1] + off[1]} for p in ref]
        for name, pred in (("unet", unet), ("baseline", base)):
            preds += [{"model": name, "unit_id": r.unit_id, "row": p[0] + off[0], "col": p[1] + off[1]} for p in pred]
        for name, pred in (("unet", unet), ("baseline", base)):
            for t in DEFAULT_TOLERANCES_M:
                m = shaft_prf(pred, ref, t / px_m)
                rows.append({"model": name, "unit_id": r.unit_id, "tol_m": t, "n_ref": len(ref), "px": r.width * r.height,
                             "tp": m.tp, "fp": m.fp, "fn": m.fn})
    for s in srcs.values():
        s.close()

    df = pd.DataFrame(rows)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "test_units.csv", index=False)
    pr, rf = pd.DataFrame(preds, columns=["model", "unit_id", "row", "col"]), pd.DataFrame(refs, columns=["unit_id", "row", "col"])
    pr.to_csv(out / "test_predictions.csv", index=False)
    summ = {"date": str(date.today()), "git": git_hash(), "model": args.model, "unet_threshold": th,
            "pixel_size_m_nominal": px_m, "n_ref": int(len(rf))}
    for name in ("unet", "baseline"):
        d = df[df.model == name]
        for t in DEFAULT_TOLERANCES_M:
            g = d[d.tol_m == t][["tp", "fp", "fn"]].sum()
            P = g.tp / (g.tp + g.fp) if g.tp + g.fp else 0.0
            R = g.tp / (g.tp + g.fn) if g.tp + g.fn else float("nan")
            summ[f"{name}@{t:g}m"] = {"tp": int(g.tp), "fp": int(g.fp), "fn": int(g.fn), "P": P, "R": R,
                                      "F1": 2 * P * R / (P + R) if g.tp else 0.0}
            # pooled tile bootstrap; units are moved 1e6 px apart so no pair or tile spans two units
            bs, uid = cfg["eval"], {u: k * 1e6 for k, u in enumerate(sorted(te.unit_id))}
            sep = lambda f: f[["row", "col"]].to_numpy() + np.column_stack([np.zeros(len(f)), f.unit_id.map(uid).to_numpy()])
            ci = block_bootstrap_prf(sep(pr[pr.model == name]), sep(rf), t / px_m, bs["bootstrap_tile_px"],
                                     bs["bootstrap_resamples"], cfg["seed"])
            if (ci["tp"], ci["fp"], ci["fn"]) != (int(g.tp), int(g.fp), int(g.fn)):
                raise SystemExit("pooled matching differs from per-unit matching")
            summ[f"{name}@{t:g}m"]["F1_ci95"] = list(ci["f1_ci"])
            summ[f"{name}@{t:g}m"]["n_tiles"] = ci["n_tiles"]
        e = d[(d.tol_m == 5.0) & (d.n_ref == 0)]
        summ[f"{name}_fp_per_Mpx_empty"] = float(e.fp.sum() / (e.px.sum() / 1e6)) if len(e) else None
    (out / "test_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(json.dumps(summ, indent=2))

    u5, b5 = summ["unet@5m"], summ["baseline@5m"]
    line = (f"\n- **[TEST]** {summ['date']}, git {summ['git']}, `scripts/evaluate_test.py` ({args.model}, threshold {th}): "
            f"U-Net P/R/F1@5m {u5['P']:.3f}/{u5['R']:.3f}/{u5['F1']:.3f} (F1 95% CI {u5['F1_ci95'][0]:.3f}-{u5['F1_ci95'][1]:.3f}); "
            f"baseline {b5['P']:.3f}/{b5['R']:.3f}/{b5['F1']:.3f} (F1 95% CI {b5['F1_ci95'][0]:.3f}-{b5['F1_ci95'][1]:.3f}).\n")
    log = Path("docs/experiments.md")
    s = log.read_text(encoding="utf-8")
    if "## Test-fold touches" not in s:
        s = s.rstrip("\n") + "\n\n## Test-fold touches\n"
    log.write_text(s.rstrip("\n") + "\n" + line, encoding="utf-8")


if __name__ == "__main__":
    main()
