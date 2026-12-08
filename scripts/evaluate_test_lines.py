"""Score line building on the TEST fold: final U-Net shafts -> linked lines vs reference khettaras.

  python scripts/evaluate_test_lines.py --heatmap configs/heatmap.yaml --lines configs/lines_round1.yaml \
      --model data/interim/heatmap/model_final.pt --confirm-test

Everything is fixed in config beforehand (U-Net threshold, line params tuned on dev units).
Also scores linking on the reference shafts (upper bound). Appends a [TEST] line to docs/experiments.md.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import torch
import yaml
from rasterio.windows import Window

from khettara.data.annotations import STRIP_STRIDE, window_points
from khettara.data.splits import load_scoring_units
from khettara.eval.metrics import line_metrics
from khettara.lines.build import LineParams, chains_to_lines, link_shafts
from khettara.models.blob import normalise
from khettara.models.heatmap import UNetSmall, extract_peaks, predict_heatmap, torch_predictor


def to_frame(r, rc: np.ndarray) -> np.ndarray:
    return np.column_stack([r.strip_idx * STRIP_STRIDE + r.col0 + rc[:, 1], -(r.row0 + rc[:, 0])])


def clip_lines(lines, area):
    out = []
    for ln in lines:
        g = ln.intersection(area)
        out += [p for p in getattr(g, "geoms", [g]) if p.geom_type == "LineString" and p.length > 0]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heatmap", required=True)
    ap.add_argument("--lines", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--out-dir", default="data/interim/test")
    args = ap.parse_args()
    if not args.confirm_test:
        raise SystemExit("refusing to touch the test fold without --confirm-test")
    hc = yaml.safe_load(Path(args.heatmap).read_text(encoding="utf-8"))
    lc = yaml.safe_load(Path(args.lines).read_text(encoding="utf-8"))
    scfg = yaml.safe_load(Path(hc["splits_config"]).read_text(encoding="utf-8"))
    ck = torch.load(args.model, map_location="cpu", weights_only=False)
    if ck["config"]["model"] != hc["model"] or ck["config"]["data"] != hc["data"]:
        raise SystemExit("model checkpoint was trained with a different model/data config")
    model = UNetSmall(**hc["model"])
    model.load_state_dict(ck["state_dict"])
    fn = torch_predictor(model)
    ic, th, cz = hc["infer"], float(hc["infer"]["threshold"]), hc["data"]["clip_z"]
    lp, ev, px_m = LineParams(**lc["params"]), lc["eval"], float(lc["pixel_size_m"])

    gpkg = Path("data/annotations") / f"{scfg['frame_id']}.gpkg"
    units, sh = load_scoring_units(scfg, gpkg)
    ref_lines = gpd.read_file(gpkg, layer="khettaras")
    te = units[(units.fold == scfg["blocks"]["test_fold"]) & (units.status == "done")
               & units["mode"].isin(hc["data"]["eval_modes"])].sort_values("unit_id")
    print(f"test units ({len(te)}): {', '.join(te.unit_id)}")

    per = {("unet", t): [] for t in ev["tolerances_m"]} | {("reference_shafts", t): [] for t in ev["tolerances_m"]}
    out_recs = []
    srcs = {k: rasterio.open(p) for k, p in enumerate(scfg["strips"])}
    for r in te.itertuples():
        a = srcs[r.strip_idx].read(1, window=Window(r.col0, r.row0, r.width, r.height))
        z = (np.clip(normalise(a, hc["nodata"]), -cz, cz) / cz).astype(np.float32)
        shafts = {"unet": extract_peaks(predict_heatmap(fn, z, ic["tile"], ic["margin"]), th, ic["nms_px"])[:, :2],
                  "reference_shafts": window_points(r, sh)}
        refs = [g for g in clip_lines(ref_lines.geometry, r.geometry) if g.length >= ev["min_ref_len_px"]]
        for src, rc in shafts.items():
            chains = link_shafts(rc, lp) if len(rc) else []
            lines = clip_lines([chains_to_lines(to_frame(r, rc[c]), [np.arange(len(c))])[0] for c in chains], r.geometry)
            if src == "unet":
                out_recs += [{"unit_id": r.unit_id, "geometry": g} for g in lines]
            for t in ev["tolerances_m"]:
                per[(src, t)].append(line_metrics(lines, refs, t / px_m))
    for s in srcs.values():
        s.close()

    summ = {"date": str(date.today()), "git": subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip(),
            "model": args.model, "line_params": lc["params"]}
    for (src, t), ms in per.items():
        ref_len = sum(m["ref_length"] for m in ms)
        pred_len = sum(m["pred_length"] for m in ms)
        R = sum(m["length_recall"] * m["ref_length"] for m in ms if m["ref_length"]) / ref_len
        P = sum(m["length_precision"] * m["pred_length"] for m in ms if m["pred_length"] and m["ref_length"]) / pred_len if pred_len else float("nan")
        n_ref = sum(m["n_ref"] for m in ms)
        summ[f"{src}@{t:g}m"] = {"n_ref": n_ref, "n_pred": sum(m["n_pred"] for m in ms),
                                 "frac_recovered": sum(m["n_recovered"] for m in ms) / n_ref,
                                 "length_recall": R, "length_precision": P, "length_f1": 2 * P * R / (P + R) if P + R else 0.0}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "test_lines_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    gpd.GeoDataFrame(out_recs, geometry="geometry", crs=sh.crs).to_file(out / "test_lines.gpkg", layer="khettaras_pred")
    print(json.dumps(summ, indent=2))

    u = summ["unet@10m"]
    line = (f"\n- **[TEST]** {summ['date']}, git {summ['git']}, `scripts/evaluate_test_lines.py` ({args.model}, configs/lines_round1.yaml): "
            f"lines from U-Net shafts @10m: {u['frac_recovered']:.0%} of khettaras recovered, length R/P/F1 "
            f"{u['length_recall']:.3f}/{u['length_precision']:.3f}/{u['length_f1']:.3f}.\n")
    log = Path("docs/experiments.md")
    s = log.read_text(encoding="utf-8")
    if "## Test-fold touches" not in s:
        s = s.rstrip("\n") + "\n\n## Test-fold touches\n"
    log.write_text(s.rstrip("\n") + "\n" + line, encoding="utf-8")


if __name__ == "__main__":
    main()
