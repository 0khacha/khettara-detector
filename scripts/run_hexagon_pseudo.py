"""More HEXAGON windows (lower Todgha) with semi-automatic labels, and the evaluation with and without them.

  python scripts/run_hexagon_pseudo.py --config configs/hexagon_pseudo.yaml --select        # choose windows only
  python scripts/run_hexagon_pseudo.py --config configs/hexagon_pseudo.yaml --confirm-test  # labels + scores

Window choice (--select): squares of candidates.size_m on a grid with gaps of candidates.gap_m, inside the AOI and
the HEXAGON coverage, at least candidates.exclude_buffer_m from every manual window. Each candidate is scored with
the model adapted on all 4 manual folds (detections >= selection.density_threshold per km2); candidates are split
into density classes at selection.strata_edges (none / low / high) and selection.per_stratum windows are drawn per
class with the seed. Folds are assigned in turn within each class. Every window is at least gap_m from every other window, so each window is its own spatial
block (the rule already used for the manual random windows), and no new window overlaps a manual one.

Evaluation (--confirm-test), for each outer fold k of the manual windows (no fold-k label is used before scoring):
  * labelling model L_k = the adapted model trained on the manual windows of the other folds (M1_k below);
  * t_hi_k = lowest pseudo.thresholds value whose pooled precision at eval.select_tol_m on the inner out-of-fold
    predictions (manual windows of the other folds) is >= pseudo.min_precision, else the most precise value;
    pseudo labels = L_k peaks >= t_hi_k on every new window; peaks in [pseudo.low_conf_min, t_hi_k) are flagged
    as low-confidence discs, ignored in training and in scoring;
  * M1_k = trained on manual windows only (as run_hexagon_transfer.py); M2_k = trained on manual + pseudo windows
    of the other folds. Each model's detection threshold is chosen on inner out-of-fold predictions on the manual
    windows of the other folds only;
  * both are scored on fold k with (a) manual labels only (manual windows) and (b) manual + pseudo labels (manual
    and new windows of fold k).
(b) scores a model against labels made by a model of the same kind on the same image: it measures agreement, not
accuracy. M1_k is L_k itself, so its detections contain every fold-k pseudo label whenever its threshold is at or
below t_hi_k.
Outputs: out_gpkg with layers candidates, windows_pseudo, shafts_pseudo, low_confidence (all source = 'pseudo';
the manual annotation file is only read) and out_dir/results.json. Each scoring run is logged as [TEST].
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import torch
import yaml
from rasterio.windows import from_bounds
from shapely.geometry import Point, box
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_hexagon_transfer as T  # noqa: E402

from khettara.data.aoi import load_aoi  # noqa: E402
from khettara.eval.metrics import block_bootstrap_mean_f1, mean_ci, shaft_prf  # noqa: E402
from khettara.models.heatmap import gaussian_heatmap  # noqa: E402

CRS = "EPSG:32630"


def valid_frac(raster: str, geom) -> float:
    with rasterio.open(raster) as r:
        x0, y0, x1, y1 = geom.bounds
        a = r.read(1, window=from_bounds(x0, y0, x1, y1, r.transform), out_shape=(50, 50), boundless=True, fill_value=0)
    return float((a > 0).mean())


def candidates(cfg: dict, tcfg: dict) -> gpd.GeoDataFrame:
    cc = cfg["candidates"]
    scfg = yaml.safe_load(Path(tcfg["splits_config"]).read_text(encoding="utf-8"))
    aoi = load_aoi(cfg["aoi_file"], cfg["aoi_name"], CRS)
    manual = gpd.read_file(tcfg["annotations"], layer="windows").to_crs(CRS)
    excl = unary_union(list(manual.geometry)).buffer(cc["exclude_buffer_m"])
    s, pitch = cc["size_m"], cc["size_m"] + cc["gap_m"]
    x0, y0, x1, y1 = aoi.bounds
    rows = []
    for y in np.arange(np.floor(y0 / 100) * 100, y1 - s + 1e-6, pitch):
        for x in np.arange(np.floor(x0 / 100) * 100, x1 - s + 1e-6, pitch):
            g = box(x, y, x + s, y + s)
            if g.intersection(aoi).area / g.area < cc["min_aoi_frac"] or g.intersects(excl):
                continue
            fr = {Path(p).stem: valid_frac(p, g) for p in scfg["rasters"]}
            src = max(fr, key=fr.get)
            if fr[src] >= cc["min_valid_frac"]:
                rows.append({"source_image": src, "valid_frac": round(fr[src], 3), "geometry": g})
    gdf = gpd.GeoDataFrame(rows, crs=CRS)
    gdf.insert(0, "cand_id", [f"c{i:03d}" for i in range(len(gdf))])
    return gdf


def rasters_of(tcfg: dict) -> dict[str, str]:
    scfg = yaml.safe_load(Path(tcfg["splits_config"]).read_text(encoding="utf-8"))
    return {Path(p).stem: p for p in scfg["rasters"]}


def select(cfg: dict, tcfg: dict, manual: list[T.Win], cache: Path) -> None:
    sc = cfg["selection"]
    cand = candidates(cfg, tcfg)
    model = T.finetune(manual, tcfg, (0, 1, 2, 3), cache)
    ras = rasters_of(tcfg)
    dens = []
    for c in cand.itertuples():
        w = T.make_win(c.cand_id, -1, "pseudo", "pseudo", c.geometry, ras[c.source_image], np.zeros((0, 2)), tcfg)
        p = T.predict(model, w, tcfg)
        dens.append(float((p[:, 2] >= sc["density_threshold"]).sum() / w.area_km2))
    cand["density_per_km2"] = np.round(dens, 1)
    rng = np.random.default_rng(sc["seed"])
    n, k = len(cand), len(sc["strata_edges"]) + 1
    stratum = np.digitize(cand["density_per_km2"].to_numpy(), sc["strata_edges"])
    cand["stratum"] = stratum
    cand["fold"] = -1
    chosen, nf = [], sc["n_folds"]
    for s in range(k):
        idx = rng.choice(np.flatnonzero(stratum == s), sc["per_stratum"], replace=False)
        off = (s * sc["per_stratum"]) % nf
        for i, j in enumerate(idx):
            cand.loc[j, "fold"] = (off + i) % nf
        chosen += list(idx)
    cand["selected"] = False
    cand.loc[chosen, "selected"] = True
    sel = cand[cand.selected].sort_values(["fold", "cand_id"]).reset_index(drop=True)
    sel.insert(0, "window_id", [f"p{f}_{i:03d}" for i, f in enumerate(sel.fold)])
    sel["source"] = "pseudo"
    out = Path(cfg["out_gpkg"])
    out.parent.mkdir(parents=True, exist_ok=True)
    cand.to_file(out, layer="candidates", driver="GPKG")
    sel[["window_id", "cand_id", "fold", "stratum", "density_per_km2", "source_image", "valid_frac", "source",
         "geometry"]].to_file(out, layer="windows_pseudo", driver="GPKG")
    print(f"{n} candidates; selected {len(sel)}; per fold {sel.fold.value_counts().sort_index().to_dict()}; "
          f"candidates per density class {np.bincount(stratum, minlength=k).tolist()} -> {out}")


def mask_discs(mask: np.ndarray, centres: np.ndarray, r_px: float, keep: np.ndarray) -> np.ndarray:
    """mask with discs around `centres` (row, col) set False, except pixels within r_px of a `keep` point."""
    m = mask.copy()
    H, W = m.shape
    rr = int(np.ceil(r_px))
    yy, xx = np.mgrid[-rr:rr + 1, -rr:rr + 1]
    disc = yy ** 2 + xx ** 2 <= r_px ** 2
    kept = np.zeros_like(m)
    for pts, target in ((keep, kept), (centres, None)):
        for r0, c0 in np.round(pts).astype(int):
            a0, a1, b0, b1 = max(r0 - rr, 0), min(r0 + rr + 1, H), max(c0 - rr, 0), min(c0 + rr + 1, W)
            if a0 >= a1 or b0 >= b1:
                continue
            d = disc[a0 - r0 + rr:a1 - r0 + rr, b0 - c0 + rr:b1 - c0 + rr]
            if target is not None:
                target[a0:a1, b0:b1] |= d
            else:
                m[a0:a1, b0:b1] &= ~(d & ~kept[a0:a1, b0:b1])
    return m


def pooled(preds: dict[str, np.ndarray], wins: list[T.Win], th: float, tol_px: float) -> dict[str, float]:
    tp = fp = fn = 0
    for w in wins:
        p = preds[w.window_id]
        m = shaft_prf(p[p[:, 2] >= th, :2], w.ref, tol_px)
        tp, fp, fn = tp + m.tp, fp + m.fp, fn + m.fn
    return {"precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0, "n_pred": tp + fp}


def oof_preds(wins: list[T.Win], tcfg: dict, others: tuple[int, ...], cache: Path, scored: list[T.Win]) -> dict:
    """Inner out-of-fold predictions on the `scored` windows of each inner fold j (model trained without j)."""
    out = {}
    for j in others:
        mdl = T.finetune(wins, tcfg, tuple(f for f in others if f != j), cache)
        for w in scored:
            if w.fold == j:
                out[w.window_id] = T.predict(mdl, w, tcfg)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--select", action="store_true", help="choose the new windows (no label, no score)")
    ap.add_argument("--confirm-test", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tcfg = yaml.safe_load(Path(cfg["transfer_config"]).read_text(encoding="utf-8"))
    init_sha = hashlib.sha256(Path(tcfg["init_model"]).read_bytes()).hexdigest()
    cache = Path(tcfg["out_dir"]) / f"init_{init_sha[:12]}"
    cache.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True)
    manual = T.load(tcfg)
    if args.select:
        select(cfg, tcfg, manual, cache)
        return
    if not args.confirm_test:
        raise SystemExit("this run scores every manual fold (the test fold included): pass --confirm-test")

    pc, ev, res = cfg["pseudo"], tcfg["eval"], float(tcfg["res_m"])
    tol_sel = ev["select_tol_m"] / res
    pwg = gpd.read_file(cfg["out_gpkg"], layer="windows_pseudo")
    ras = rasters_of(tcfg)
    base = [T.make_win(r.window_id, r.fold, "pseudo", "pseudo", r.geometry, ras[r.source_image], np.zeros((0, 2)), tcfg)
            for r in pwg.itertuples()]
    key = hashlib.sha256(json.dumps([cfg["pseudo"], cfg["selection"], cfg["candidates"]], sort_keys=True).encode()
                         ).hexdigest()[:10]
    folds = sorted({w.fold for w in manual})
    print(f"{len(manual)} manual windows ({sum(len(w.ref) for w in manual)} shafts); {len(base)} new windows; "
          f"folds {folds}", flush=True)
    results, shafts_rows, low_rows = {}, [], []
    for k in folds:
        others = tuple(f for f in folds if f != k)
        inner_man = [w for w in manual if w.fold in others]
        oof1 = oof_preds(manual, tcfg, others, cache, manual)
        f1s_1 = {th: pooled(oof1, inner_man, th, tol_sel)["f1"] for th in tcfg["infer"]["thresholds"]}
        th1 = max(f1s_1, key=f1s_1.get)
        prec = {th: pooled(oof1, inner_man, th, tol_sel) for th in pc["thresholds"]}
        ok = [th for th in pc["thresholds"] if prec[th]["precision"] >= pc["min_precision"] and prec[th]["n_pred"]]
        t_hi = min(ok) if ok else max(pc["thresholds"], key=lambda t: prec[t]["precision"])
        m1 = T.finetune(manual, tcfg, others, cache)          # = L_k
        pk = []
        for w in base:
            p = T.predict(m1, w, tcfg)
            hi, lo = p[p[:, 2] >= t_hi], p[(p[:, 2] >= pc["low_conf_min"]) & (p[:, 2] < t_hi)]
            m = mask_discs(w.mask, lo[:, :2], pc["low_conf_radius_m"] / res, hi[:, :2])
            pk.append(dataclasses.replace(w, ref=hi[:, :2], mask=m,
                                          target=gaussian_heatmap(w.img.shape, hi[:, :2], tcfg["target"]["sigma_px"])))
            for (x, y), s in zip(T.to_map(w, hi[:, :2]), hi[:, 2]):
                shafts_rows.append({"window_id": w.window_id, "fold": w.fold, "label_model_outer_fold": k,
                                    "score": round(float(s), 3), "t_hi": t_hi, "source": "pseudo", "geometry": Point(x, y)})
            if len(lo):
                g = unary_union([Point(x, y).buffer(pc["low_conf_radius_m"]) for x, y in T.to_map(w, lo[:, :2])])
                low_rows.append({"window_id": w.window_id, "fold": w.fold, "label_model_outer_fold": k,
                                 "n_peaks": len(lo), "score_range": f"[{pc['low_conf_min']}, {t_hi})",
                                 "source": "pseudo", "geometry": g})
        both = manual + pk
        cache2 = cache / f"pseudo_{key}" / f"k{k}"
        cache2.mkdir(parents=True, exist_ok=True)
        oof2 = oof_preds(both, tcfg, others, cache2, manual)
        f1s_2 = {th: pooled(oof2, inner_man, th, tol_sel)["f1"] for th in tcfg["infer"]["thresholds"]}
        th2 = max(f1s_2, key=f1s_2.get)
        m2 = T.finetune(both, tcfg, others, cache2)
        sm, sp = [w for w in manual if w.fold == k], [w for w in pk if w.fold == k]
        r = {"t_hi": t_hi, "pseudo_inner_oof": prec[t_hi], "n_pseudo_labels": int(sum(len(w.ref) for w in pk)),
             "n_pseudo_labels_fold": int(sum(len(w.ref) for w in sp)), "n_pseudo_windows_fold": len(sp)}
        for name, mdl, th, f1s in (("M1_manual_trained", m1, th1, f1s_1), ("M2_manual_plus_pseudo_trained", m2, th2, f1s_2)):
            pr = {w.window_id: (lambda p: p[p[:, 2] >= th, :2])(T.predict(mdl, w, tcfg)) for w in sm + sp}
            r[name] = {"threshold": th, "inner_f1": f1s, "eval_manual": T.score(sm, pr, tcfg),
                       "eval_manual_plus_pseudo": T.score(sm + sp, pr, tcfg),
                       "_pairs": {lab: ([T.to_map(w, pr[w.window_id]) for w in ws], [T.to_map(w, w.ref) for w in ws])
                                  for lab, ws in (("eval_manual", sm), ("eval_manual_plus_pseudo", sm + sp))}}
        results[k] = r
        print(f"fold {k}: t_hi {t_hi} (inner P {prec[t_hi]['precision']:.2f}), {r['n_pseudo_labels_fold']} pseudo labels "
              f"in {len(sp)} windows; F1@5m M1 a {r['M1_manual_trained']['eval_manual']['5m']['f1']:.3f} "
              f"b {r['M1_manual_trained']['eval_manual_plus_pseudo']['5m']['f1']:.3f}; "
              f"M2 a {r['M2_manual_plus_pseudo_trained']['eval_manual']['5m']['f1']:.3f} "
              f"b {r['M2_manual_plus_pseudo_trained']['eval_manual_plus_pseudo']['5m']['f1']:.3f}", flush=True)

    bs = ev["bootstrap"]
    summary = {}
    for name in ("M1_manual_trained", "M2_manual_plus_pseudo_trained"):
        for lab in ("eval_manual", "eval_manual_plus_pseudo"):
            v = [results[k][name][lab]["5m"]["f1"] for k in folds]
            pairs = []
            for k in folds:
                P, R = results[k][name]["_pairs"][lab]
                pairs.append((np.vstack(P or [np.zeros((0, 2))]), np.vstack(R or [np.zeros((0, 2))])))
            mb = block_bootstrap_mean_f1(pairs, 5.0, bs["tile_m"], bs["n_resamples"], tcfg["seed"], bs["level"])
            summary[f"{name}/{lab}"] = {"per_fold_f1_5m": v, "per_fold_f1_ci": [results[k][name][lab]["5m"]["f1_ci"] for k in folds],
                                        "per_fold_n_ref": [results[k][name][lab]["n_ref"] for k in folds],
                                        "mean_f1_5m": mb["mean_f1"], "mean_f1_ci_bootstrap": mb["mean_f1_ci"],
                                        "mean_ci_t": mean_ci(v)}
    for k in folds:
        for name in ("M1_manual_trained", "M2_manual_plus_pseudo_trained"):
            results[k][name].pop("_pairs")
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    git = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    test_fold = int(next(w.fold for w in manual if w.role == "test"))
    (out / "results.json").write_text(json.dumps({"date": str(date.today()), "git": git, "init_model_sha256": init_sha,
                                                  "test_fold": test_fold, "n_manual_windows": len(manual),
                                                  "n_pseudo_windows": len(base), "folds": results, "summary": summary},
                                                 indent=1, default=float), encoding="utf-8")
    gpd.GeoDataFrame(shafts_rows, crs=CRS).to_file(cfg["out_gpkg"], layer="shafts_pseudo", driver="GPKG")
    if low_rows:
        gpd.GeoDataFrame(low_rows, crs=CRS).to_file(cfg["out_gpkg"], layer="low_confidence", driver="GPKG")
    f = lambda s: (f"{s['mean_f1_5m']:.3f} (bootstrap 95% CI {s['mean_f1_ci_bootstrap'][0]:.2f}-"
                   f"{s['mean_f1_ci_bootstrap'][1]:.2f}; per fold {[round(x, 3) for x in s['per_fold_f1_5m']]})")
    line = (f"\n- **[TEST]** {date.today()}, git {git}, `scripts/run_hexagon_pseudo.py --config configs/hexagon_pseudo.yaml`: "
            f"{len(base)} new windows with pseudo labels; mean F1@5m over folds {folds} (all scored): "
            f"manual-trained on manual labels {f(summary['M1_manual_trained/eval_manual'])}; "
            f"manual+pseudo-trained on manual labels {f(summary['M2_manual_plus_pseudo_trained/eval_manual'])}; "
            f"on manual+pseudo labels: manual-trained {f(summary['M1_manual_trained/eval_manual_plus_pseudo'])}, "
            f"manual+pseudo-trained {f(summary['M2_manual_plus_pseudo_trained/eval_manual_plus_pseudo'])}.\n")
    log = Path("docs/experiments.md")
    log.write_text(log.read_text(encoding="utf-8").rstrip("\n") + "\n" + line, encoding="utf-8")
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
