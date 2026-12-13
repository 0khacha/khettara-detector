"""Single source of every reported number: recompute them and write results/results.json.

  python scripts/build_results.py                 # recompute results/results.json
  python scripts/build_results.py --render        # also fill README.md and every *.template.* file from templates
  python scripts/build_results.py --render-only   # fill the templates from the existing results/results.json

The numbers are recomputed from the annotations (data/annotations/), the GCP files and the outputs of the
pipeline steps listed in README "Reproduce"; each section of results.json names the command that produces
its inputs (`commands`). Templates use {{path.to.value:format}} placeholders (Python format spec), e.g.
{{change.jorf.lines.share_with_late:.1%}}; tests/test_results.py checks that README.md matches.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from scipy.interpolate import RBFInterpolator

from khettara.data.annotations import ADDED_AFTER_CHECK, PREFILL_UNCHECKED, STRIP_STRIDE, window_points
from khettara.data.georef import block_cv_errors, gcp_errors, read_qgis_points
from khettara.data.splits import load_scoring_units
from khettara.eval.metrics import match_points, shaft_prf

ROOT = Path(__file__).resolve().parent.parent
ANN = {"jorf_1970": "data/annotations/DS1110-2221DF004.gpkg",
       "todgha_1980": "data/annotations/D3C1216-100126A022.gpkg",
       "jorf_1980": "data/annotations/D3C1216-100126A021_jorf1980.gpkg"}
GCP_SETS = {  # name: (points file, what it georeferences)
    "corona_c": ("data/raw/corona/gcps/DS1110-2221DF004_c.points", "CORONA 1970 strip c (Jorf) vs Sentinel-2 2026"),
    "corona_d_local": ("data/raw/corona/gcps/DS1110-2221DF004_d_local.points", "CORONA 1970 strip d (Todgha) vs HEXAGON 1980"),
    "hexagon_a022_e": ("data/raw/hexagon/gcps/D3C1216-100126A022_e.points", "HEXAGON 1980 A022 e (Todgha) vs Sentinel-2 2026"),
    "hexagon_a022_f": ("data/raw/hexagon/gcps/D3C1216-100126A022_f.points", "HEXAGON 1980 A022 f (Todgha) vs Sentinel-2 2026"),
    "hexagon_a022_b": ("data/raw/hexagon/gcps/D3C1216-100126A022_b.points", "HEXAGON 1980 A022 b (Jorf region D) vs Sentinel-2 2026"),
    "hexagon_a021_c": ("data/raw/hexagon/gcps/D3C1216-100126A021_c_merged.points", "HEXAGON 1980 A021 c (Jorf) vs Sentinel-2 2026"),
}
BLOCK_CV_BAND_PX = 2000
SEED = 20261208


def _yaml(p):
    return yaml.safe_load((ROOT / p).read_text(encoding="utf-8"))


def _json(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def _tps(points):
    g, _ = read_qgis_points(ROOT / points)
    A = np.array([[q.col, q.row, q.x, q.y] for q in g])
    return RBFInterpolator(A[:, :2], A[:, 2:], kernel="thin_plate_spline")


# ---------------------------------------------------------------- annotations

def annotations() -> dict:
    out = {}
    w = gpd.read_file(ROOT / ANN["jorf_1970"], layer="windows")
    s = gpd.read_file(ROOT / ANN["jorf_1970"], layer="shafts")
    ln = gpd.read_file(ROOT / ANN["jorf_1970"], layer="khettaras")
    tod = w[w.selection == "todgha_1970"]
    in_tod = s.within(tod.union_all())
    ln_tod = ln.intersects(tod.union_all())
    utm = gpd.read_file(ROOT / "data/processed/annotations/DS1110-2221DF004_utm.gpkg", layer="khettaras")
    out["jorf_1970"] = {"n_shafts": int((~in_tod).sum()), "n_lines": int((~ln_tod).sum()),
                        "n_windows": int(len(w) - len(tod)), "lines_km": round(float(utm.geometry.length.sum()) / 1000, 1),
                        "n_windows_preannotated": int((w["mode"] == "preannotated").sum() - len(tod))}
    out["todgha_1970"] = {"n_shafts": int(in_tod.sum()), "n_lines": int(ln_tod.sum()), "n_windows": int(len(tod))}
    w = gpd.read_file(ROOT / ANN["todgha_1980"], layer="windows")
    s = gpd.read_file(ROOT / ANN["todgha_1980"], layer="shafts")
    ln = gpd.read_file(ROOT / ANN["todgha_1980"], layer="khettaras")
    out["todgha_1980"] = {"n_shafts": len(s), "n_lines": len(ln), "n_windows": len(w),
                          "n_zone_windows": int((w.selection == "zone").sum()), "n_random_windows": int((w.selection == "random").sum()),
                          "lines_km": round(float(ln.geometry.length.sum()) / 1000, 1)}
    w = gpd.read_file(ROOT / ANN["jorf_1980"], layer="windows")
    s = gpd.read_file(ROOT / ANN["jorf_1980"], layer="shafts")
    ln = gpd.read_file(ROOT / ANN["jorf_1980"], layer="khettaras")
    out["jorf_1980"] = {"n_shafts": len(s), "n_unchecked": int((s.annotator == PREFILL_UNCHECKED).sum()),
                        "n_added_after_check": int(s.notes.fillna("").str.startswith(ADDED_AFTER_CHECK).sum()),
                        "n_validated": int((s.annotator != PREFILL_UNCHECKED).sum()),
                        "n_lines": len(ln), "n_lines_added_after_check": int(ln.notes.fillna("").str.startswith(ADDED_AFTER_CHECK).sum()),
                        "lines_km": round(float(ln.geometry.length.sum()) / 1000, 1),
                        "n_windows": len(w), "n_windows_in_progress": int((w.status == "in_progress").sum()),
                        "area_km2": round(float(w.geometry.area.sum()) / 1e6, 1)}
    return out


# ---------------------------------------------------------------- georeferencing

def georef() -> dict:
    out = {}
    for name, (pts, what) in GCP_SETS.items():
        g, _ = read_qgis_points(ROOT / pts)
        loo = gcp_errors(g, "tps")
        out[name] = {"what": what, "points": pts, "n_gcps": loo["n_gcps"], "tps_loo_rmse_m": round(loo["loo_rmse"], 1),
                     "block_cv": block_cv_errors(g, "tps", BLOCK_CV_BAND_PX)}
    return out


def scan_scale(units, sh, fold) -> dict:
    """Ground size of one strip-c scan pixel (m) at the reference shafts of the scored units of `fold` (TPS)."""
    f = _tps(GCP_SETS["corona_c"][0])
    sc, sr = [], []
    for r in units[(units.fold == fold) & (units.strip_idx == 1)].itertuples():
        p = window_points(r, sh)
        if not len(p):
            continue
        cr = np.column_stack([p[:, 1] + r.col0, p[:, 0] + r.row0])
        m0 = f(cr)
        sc.append(np.linalg.norm(f(cr + [1, 0]) - m0, axis=1))
        sr.append(np.linalg.norm(f(cr + [0, 1]) - m0, axis=1))
    sc, sr = np.concatenate(sc), np.concatenate(sr)
    return {"n_shafts": int(len(sc)), "m_per_px_along_scan": round(float(np.median(sc)), 2),
            "m_per_px_across_scan": round(float(np.median(sr)), 2)}


# ---------------------------------------------------------------- detection and lines (CORONA, Jorf)

def detection() -> dict:
    hc = _yaml("configs/heatmap.yaml")
    scfg = _yaml(hc["splits_config"])
    units, sh = load_scoring_units(scfg, ROOT / ANN["jorf_1970"])
    px_m = float(hc["pixel_size_m"])
    th = float(hc["infer"]["threshold"])
    out = {"pixel_size_m_nominal": px_m, "threshold": th, "test_fold": scfg["blocks"]["test_fold"]}
    # dev cross-validation (out-of-fold)
    cv = _json(Path(hc["out_dir"]) / "cv_summary.json")
    folds = pd.read_csv(ROOT / hc["out_dir"] / "cv_folds.csv")
    out["cv"] = {"threshold_chosen": cv["threshold"],
                 "pooled_5m": {k: round(cv["5m"][f"pooled_{k}"], 3) for k in ("P", "R", "F1")},
                 "fold_f1_5m": {int(r.fold): round(r.f1, 3) for r in folds[(folds.tol_m == 5.0) & (folds.n_ref > 0)].itertuples()},
                 "n_ref": int(folds[folds.tol_m == 5.0].n_ref.sum())}
    # test band
    t = _json("data/interim/test/test_summary.json")
    out["test"] = {"n_ref": t["n_ref"], "fp_per_mpx_empty_unet": round(t["unet_fp_per_Mpx_empty"], 1),
                   "fp_per_mpx_empty_baseline": round(t["baseline_fp_per_Mpx_empty"], 1)}
    for name in ("unet", "baseline"):
        for tol in (3, 5, 10):
            d = t[f"{name}@{tol}m"]
            out["test"][f"{name}_{tol}m"] = {"tp": d["tp"], "fp": d["fp"], "fn": d["fn"], "P": round(d["P"], 3),
                                             "R": round(d["R"], 3), "F1": round(d["F1"], 3),
                                             "F1_ci95": [round(v, 3) for v in d["F1_ci95"]]}
    scale = scan_scale(units, sh, scfg["blocks"]["test_fold"])
    tol_px = 5.0 / px_m
    scale["tol_5m_in_px"] = round(tol_px, 2)
    scale["tol_5m_on_ground_m"] = [round(tol_px * scale["m_per_px_along_scan"], 1), round(tol_px * scale["m_per_px_across_scan"], 1)]
    out["test_band_scale"] = scale
    # region B, out-of-fold (README detection image)
    oof = pd.read_csv(ROOT / hc["out_dir"] / "cv_predictions.csv")
    fc = _yaml("configs/figures.yaml")["detections"]
    r = units[units.unit_id == fc["unit"]].iloc[0]
    ref = window_points(r, sh)
    p = oof[(oof.window_id == fc["unit"]) & (oof.score >= th)][["row", "col"]].to_numpy()
    m = {tol: shaft_prf(p, ref, tol / px_m) for tol in (5, 10)}
    out["region_b"] = {"unit": fc["unit"], "fold": int(r.fold), "n_ref": int(len(ref)),
                       **{f"{tol}m": {"tp": v.tp, "fp": v.fp, "fn": v.fn, "F1": round(v.f1, 3)} for tol, v in m.items()}}
    # counts inside the zoom of the README image (matching on the whole unit, in scan pixels)
    f = _tps(GCP_SETS["corona_c"][0])
    to_map = lambda rc: f(np.column_stack([rc[:, 1] + r.col0, rc[:, 0] + r.row0]))
    cx, cy, half = fc["zoom"]
    inside = lambda xy: (np.abs(xy[:, 0] - cx) <= half) & (np.abs(xy[:, 1] - cy) <= half)
    pi, ri = match_points(p, ref, 5.0 / px_m)
    tp = np.zeros(len(p), bool)
    tp[pi] = True
    fn = np.ones(len(ref), bool)
    fn[ri] = False
    ip, ir = inside(to_map(p)), inside(to_map(ref))
    out["region_b"]["zoom"] = {"tp": int((tp & ip).sum()), "fp": int((~tp & ip).sum()), "fn": int((fn & ir).sum()),
                               "n_ref": int(ir.sum())}
    return out


def lines() -> dict:
    """Test-band line results. Headline = the clean held-out scoring (round-1 linking, before the row-direction
    rule); the rule was added after a test-band image was seen, so its scores are secondary."""
    def block(s: dict) -> dict:
        out = {}
        for t in ("10m", "5m"):
            u = s[f"unet@{t}"]
            n_rec = round(u["frac_recovered"] * u["n_ref"])
            out[t] = {"n_ref": u["n_ref"], "n_pred": u["n_pred"], "n_recovered": n_rec,
                      "frac_recovered": round(n_rec / u["n_ref"], 4), "length_R": round(u["length_recall"], 3),
                      "length_P": round(u["length_precision"], 3), "length_F1": round(u["length_f1"], 3)}
        return out
    d = pd.read_csv(ROOT / "data/interim/lines_round1/tuning.csv")
    d = d[d.shafts == "unet_oof"].iloc[0]
    return {"test_heldout": block(_json("data/interim/test_lines_round1/test_lines_summary_before_row_rule.json")),
            "test_after_fix": block(_json("data/interim/test_lines_round1/test_lines_summary.json")),
            "dev_round1_10m": {"frac_recovered": round(float(d["frac_recovered@10m"]), 3),
                               "length_F1": round(float(d["length_f1@10m"]), 3),
                               "fragments_per_ref": round(float(d["fragments_per_ref"]), 2)}}


# ---------------------------------------------------------------- flow direction (DEM)

def flow(path: str) -> dict:
    g = gpd.read_file(ROOT / path, layer="khettaras")
    d = g[g.flow_status == "downslope"]
    a, w = np.radians(d.azimuth_deg), d.length_m
    sx, sy = float((np.sin(a) * w).sum()), float((np.cos(a) * w).sum())
    return {"n_lines": len(g), "n_downslope": len(d), "n_flat": int((g.flow_status == "flat").sum()),
            "n_no_dem": int((g.flow_status == "no_dem").sum()),
            "slope_permil_median": round(float(d.slope_permil.median()), 1),
            "slope_permil_iqr": [round(float(d.slope_permil.quantile(q)), 1) for q in (0.25, 0.75)],
            "azimuth_deg_weighted": round(float(np.degrees(np.arctan2(sx, sy)) % 360)),
            "resultant_length": round(float(np.hypot(sx, sy) / w.sum()), 2),
            "flat_length_m_median": round(float(g[g.flow_status == "flat"].length_m.median()))}


# ---------------------------------------------------------------- change 1970 -> 1980

def _share(a, b):
    return round(a / b, 4) if b else None


def change() -> dict:
    out = {}
    j = _json("data/processed/change/jorf_1970_1980.json")
    ja = _json("data/processed/change/jorf_1970_1980_all.json")
    t, ta = j["total"], ja["total"]
    pieces = j["early_without_late"]
    shifts = [r["shift_m"] for k, r in j.items() if isinstance(r, dict) and "shift_m" in r and "dx" in r["shift_m"]]
    out["jorf"] = {
        "n_windows": t["n_windows"], "area_km2": round(t["area_km2"], 1),
        "lines": {"early_km": round(t["lines"]["early_length_m"] / 1000, 1),
                  "share_with_late": _share(t["lines"]["early_with_late_m"], t["lines"]["early_length_m"]),
                  "without_late_m": round(t["lines"]["early_length_m"] - t["lines"]["early_with_late_m"], 1),
                  "late_km": round(t["lines"]["late_length_m"] / 1000, 1),
                  "late_share_with_early": _share(t["lines"]["late_with_early_m"], t["lines"]["late_length_m"])},
        "pieces_without_late": {"n": len(pieces), "total_m": round(sum(q["length_m"] for q in pieces), 1),
                                "n_ge_20m": sum(q["length_m"] >= 20 for q in pieces),
                                "ge_20m_range_m": [round(min(q["length_m"] for q in pieces if q["length_m"] >= 20)),
                                                   round(max(q["length_m"] for q in pieces if q["length_m"] >= 20))],
                                "list": pieces},
        "shafts_validated": {"n_early": t["n_early"], "n_late": t["n_late"],
                             **{f"{k}m": _share(t[f"{k}m"]["persisting"], t["n_early"]) for k in (5, 10, 15, 20)}},
        "shafts_incl_unchecked": {"n_early": ta["n_early"], "n_late": ta["n_late"],
                                   **{f"{k}m": _share(ta[f"{k}m"]["persisting"], ta["n_early"]) for k in (5, 10, 15, 20)}},
        "residual_shift_m": {"n_windows_estimated": len(shifts),
                             "norm_range": [round(min(np.hypot(s["dx"], s["dy"]) for s in shifts), 1),
                                            round(max(np.hypot(s["dx"], s["dy"]) for s in shifts), 1)],
                             "n_applied": sum(s["applied"] for s in shifts)},
        "late_windows_in_progress": len(j["late_windows_in_progress"]),
    }
    td = _json("data/processed/change/todgha_1970_1980.json")
    tt = td["total"]
    per = [dict(zone=z, **q) for z in ("zt1", "zt2") for q in td[z]["lines"]["per_early_line"]]
    partial = [q for q in per if q["with_late_m"] < q["length_m"]]
    out["todgha"] = {
        "area_km2": round(sum(td[z]["area_km2"] for z in ("zt1", "zt2")), 2),
        "n_early": tt["n_early"], "n_late": tt["n_late"],
        "shift_zt1_m": td["zt1"]["shift_m"],
        "shafts_10m": _share(tt["10m"]["persisting"], tt["n_early"]),
        "lines": {"n_early_lines": len(per), "early_m": round(tt["lines"]["early_length_m"]),
                  "early_km": round(tt["lines"]["early_length_m"] / 1000, 1),
                  "without_late_m": round(tt["lines"]["early_length_m"] - tt["lines"]["early_with_late_m"]),
                  "share_without_late": _share(tt["lines"]["early_length_m"] - tt["lines"]["early_with_late_m"],
                                               tt["lines"]["early_length_m"]),
                  "n_lines_partial": len(partial), "partial": partial, "per_line": per},
    }
    return out


# ---------------------------------------------------------------- Sentinel-2 2026

def s2(path: str, n_boot: int = 2000) -> dict:
    seg = gpd.read_file(ROOT / path, layer="segments")
    ctl = gpd.read_file(ROOT / path, layer="controls")
    share = lambda d: float(d.loc[d["class"] == "visible", "length_m"].sum() / d.length_m.sum())
    # CI: lines resampled with replacement (segments of one line are not independent)
    by = {k: (float(d.loc[d["class"] == "visible", "length_m"].sum()), float(d.length_m.sum())) for k, d in seg.groupby("line_id")}
    V = np.array(list(by.values()))
    rng = np.random.default_rng(SEED)
    bs = [V[i, 0].sum() / V[i, 1].sum() for i in (rng.integers(0, len(V), len(V)) for _ in range(n_boot))]
    out = {"n_segments": len(seg), "km": round(float(seg.length_m.sum()) / 1000, 1), "n_lines": len(by),
           "visible_share": round(share(seg), 3), "visible_share_ci95": [round(float(np.quantile(bs, q)), 3) for q in (0.025, 0.975)],
           "control_visible_share": round(share(ctl), 3),
           "under_vegetation_share": round(float(seg.loc[seg["class"] == "under_vegetation", "length_m"].sum() / seg.length_m.sum()), 3),
           "contrast_median": round(float(seg.contrast_z.median()), 2), "control_contrast_median": round(float(ctl.contrast_z.median()), 2)}
    return out


def landcover() -> dict:
    lc = _json("data/processed/change/landcover_s2_2026.json")
    return {k: {"s2_date": v["s2_date"], **{a: {kk: vv for kk, vv in v[a].items()} for a in ("study_area", "line_corridor_50m")}}
            for k, v in lc.items()}


# ---------------------------------------------------------------- HEXAGON transfer

def hexagon() -> dict:
    r = _json("data/interim/heatmap_hexagon/results.json")
    k = str(r["test_fold"])
    t = r["folds"][k]
    sw = gpd.read_file(ROOT / ANN["todgha_1980"], layer="windows")
    out = {"test_fold": r["test_fold"], "threshold": t["threshold"], "init_model_sha256": r.get("init_model_sha256"),
           "n_ref_test": t["adapted"]["n_ref"], "n_windows": len(sw), "n_shafts": int(sum(r["folds"][f]["adapted"]["n_ref"] for f in r["folds"]))}
    for name in ("adapted", "zero_shot", "baseline"):
        d = t[name]["5m"]
        out[f"test_{name}_5m"] = {"tp": d["tp"], "fp": d["fp"], "fn": d["fn"], "P": round(d["precision"], 3),
                                  "R": round(d["recall"], 3), "F1": round(d["f1"], 3),
                                  "F1_ci95": [round(v, 2) for v in d["f1_ci"]]}
        m, lo, hi = r["rotation"][name]["mean_ci"]
        out[f"rotation_{name}_5m"] = {"per_fold_F1": [round(v, 3) for v in r["rotation"][name]["per_fold_f1_5m"]],
                                      "mean": round(m, 3), "mean_ci95_t": [round(lo, 2), round(hi, 2)]}
    # same procedure started from the Jorf model of 2026-11-08 (trained before 6 duplicate shafts were deleted)
    o = _json("data/interim/heatmap_hexagon_init20261108/results.json")
    d = o["folds"][str(o["test_fold"])]["adapted"]["5m"]
    out["init_20261108"] = {"init_model_sha256": o.get("init_model_sha256"), "test_F1_5m": round(d["f1"], 3),
                            "test_F1_ci95": [round(v, 2) for v in d["f1_ci"]],
                            "rotation_mean_F1_5m": round(o["rotation"]["adapted"]["mean_ci"][0], 3)}
    out["pseudo"] = hexagon_pseudo()
    return out


def hexagon_pseudo() -> dict:
    """Manual folds plus new windows with pseudo labels (scripts/run_hexagon_pseudo.py)."""
    r = _json("data/interim/heatmap_hexagon_pseudo/results.json")
    cfg = yaml.safe_load((ROOT / "configs/hexagon_pseudo.yaml").read_text(encoding="utf-8"))
    pw = gpd.read_file(ROOT / cfg["out_gpkg"], layer="windows_pseudo")
    folds = sorted(r["folds"], key=int)
    out = {"n_windows_new": int(r["n_pseudo_windows"]), "n_windows_manual": int(r["n_manual_windows"]),
           "n_windows_new_by_class": [int((pw.stratum == s).sum()) for s in range(len(cfg["selection"]["strata_edges"]) + 1)],
           "density_edges_per_km2": cfg["selection"]["strata_edges"],
           "t_hi": [r["folds"][k]["t_hi"] for k in folds],
           "pseudo_inner_precision": [round(r["folds"][k]["pseudo_inner_oof"]["precision"], 2) for k in folds],
           "n_pseudo_labels_scored": int(sum(r["folds"][k]["n_pseudo_labels_fold"] for k in folds))}
    names = {"M1_manual_trained": "manual_trained", "M2_manual_plus_pseudo_trained": "pseudo_trained"}
    labs = {"eval_manual": "on_manual", "eval_manual_plus_pseudo": "on_manual_plus_pseudo"}
    for n, nn in names.items():
        for lab, ll in labs.items():
            s = r["summary"][f"{n}/{lab}"]
            lo, hi = s["mean_f1_ci_bootstrap"]
            out[f"{nn}_{ll}"] = {
                "per_fold_F1": [round(v, 2) for v in s["per_fold_f1_5m"]],
                "per_fold_ci95": [[round(a, 2), round(b, 2)] for a, b in s["per_fold_f1_ci"]],
                "per_fold_n_ref": s["per_fold_n_ref"],
                "mean_F1": round(s["mean_f1_5m"], 2), "mean_ci95": [round(lo, 2), round(hi, 2)],
                "mean_ci_halfwidth": round((hi - lo) / 2, 2),
                "per_fold_ci_halfwidth_max": round(max((b - a) / 2 for a, b in s["per_fold_f1_ci"]), 2),
                "mean_ci95_t": [round(v, 2) for v in s["mean_ci_t"][1:]],
                "mean_ci_t_halfwidth": round((s["mean_ci_t"][2] - s["mean_ci_t"][1]) / 2, 2)}
    out["ci_halfwidth_target"] = cfg["report"]["ci_halfwidth_target"]
    out["window_km2"] = round(cfg["candidates"]["size_m"] ** 2 / 1e6, 2)
    out["buffer_m"] = cfg["candidates"]["exclude_buffer_m"]
    return out


# ---------------------------------------------------------------- descriptive statistics and image contents

def spacing() -> dict:
    """Nearest-neighbour shaft spacing (m): Jorf dev units (test band excluded), mapped with the strip-c TPS;
    Todgha HEXAGON adaptation folds (test fold excluded), already in metres."""
    from scipy.spatial import cKDTree

    hc = _yaml("configs/heatmap.yaml")
    scfg = _yaml(hc["splits_config"])
    units, sh = load_scoring_units(scfg, ROOT / ANN["jorf_1970"])
    f = _tps(GCP_SETS["corona_c"][0])
    d = []
    for r in units[(units.fold != scfg["blocks"]["test_fold"]) & (units.strip_idx == 1)].itertuples():
        p = window_points(r, sh)
        if len(p) > 1:
            xy = f(np.column_stack([p[:, 1] + r.col0, p[:, 0] + r.row0]))
            d.append(cKDTree(xy).query(xy, k=2)[0][:, 1])
    d = np.concatenate(d)
    w = gpd.read_file(ROOT / ANN["todgha_1980"], layer="windows")
    s = gpd.read_file(ROOT / ANN["todgha_1980"], layer="shafts")
    test_fold = int(w.loc[w.role == "test", "fold"].iloc[0])
    e = []
    for wid in w.loc[w.fold != test_fold, "window_id"]:
        q = s[s.within(w.loc[w.window_id == wid].geometry.iloc[0])]
        if len(q) > 1:
            xy = np.column_stack([q.geometry.x, q.geometry.y])
            e.append(cKDTree(xy).query(xy, k=2)[0][:, 1])
    e = np.concatenate(e)
    stat = lambda v: {"n": int(len(v)), "median_m": round(float(np.median(v)), 1),
                      "iqr_m": [round(float(np.quantile(v, q)), 1) for q in (0.25, 0.75)]}
    return {"jorf_dev": stat(d), "todgha_adaptation": stat(e)}


def late_only() -> dict:
    """Jorf 1980 lines with no 1970 line within the line buffer (main run)."""
    j = _json("data/processed/change/jorf_1970_1980.json")["total"]["lines"]
    lo = gpd.read_file(ROOT / "data/processed/change/jorf_1970_1980.gpkg", layer="late_only_lines")
    s = gpd.read_file(ROOT / ANN["jorf_1980"], layer="shafts")
    ln = gpd.read_file(ROOT / ANN["jorf_1980"], layer="khettaras")
    unrev = s[s.annotator == PREFILL_UNCHECKED]
    dist = unrev.geometry.apply(lambda p: ln.distance(p).min())
    return {"km": round((j["late_length_m"] - j["late_with_early_m"]) / 1000, 1),
            "n_pieces_gt_50m": len(lo), "pieces_gt_50m_km": round(float(lo.length_m.sum()) / 1000, 1),
            "pieces_gt_50m_without_1970_shaft_km": round(float(lo.loc[lo.n_early_shafts == 0, "length_m"].sum()) / 1000, 1),
            "unchecked_within_10m_of_a_line": int((dist <= 10).sum()), "unchecked_n": len(unrev),
            "unchecked_line_distance_median_m": round(float(dist.median()), 1)}


def figures() -> dict:
    fc = _yaml("configs/figures.yaml")
    from shapely.geometry import box

    cx, cy, h = fc["change_banner"]
    bb = box(cx - h, cy - h, cx + h, cy + h)
    el = gpd.read_file(ROOT / "data/processed/change/jorf_1970_1980.gpkg", layer="early_lines")
    un = gpd.read_file(ROOT / "data/processed/change/jorf_1970_1980.gpkg", layer="early_without_late")
    red = [g.intersection(bb).length for g in un.geometry if g.intersects(bb)]
    banner = {"side_m": 2 * h, "early_km": round(float(el.geometry.intersection(bb).length.sum()) / 1000, 2),
              "red_pieces_m": [round(v) for v in red if v > 0], "n_red_pieces": int(sum(v > 0 for v in red)), "red_line_ids": un.loc[un.intersects(bb), "line_id"].tolist()}
    cx, cy, h = fc["hexagon_rings"]
    s = gpd.read_file(ROOT / ANN["todgha_1980"], layer="shafts")
    rings = {"side_m": 2 * h, "n_shafts": int(s.within(box(cx - h, cy - h, cx + h, cy + h)).sum())}
    return {"change_banner": banner, "hexagon_rings": rings, "detections_side_m": 2 * fc["detections"]["zoom"][2]}


def params() -> dict:
    """Parameters quoted in the text, read from the configs that use them."""
    from khettara.lines.flow import FlowParams

    c = _yaml("configs/compare_jorf_1970_1980.yaml")
    t = _yaml("configs/compare_todgha_1970_1980.yaml")
    if c["line_buffer_m"] != t["line_buffer_m"]:
        raise SystemExit("Jorf and Todgha comparisons use different line buffers")
    return {"line_buffer_m": c["line_buffer_m"], "main_tol_m": c["main_tol_m"], "shift_from_matches_m": c["shift_from_matches_m"],
            "shift_min_pairs": c["shift_min_pairs"], "shift_apply_above_m": c["shift_apply_above_m"],
            "flat_drop_m": FlowParams().min_drop_m, "min_piece_m": c["min_piece_m"],
            "row_dev_max_deg": _yaml("configs/lines_round1.yaml")["params"]["row_dev_max_deg"]}


COMMANDS = {
    "annotations": "QGIS annotation; python scripts/check_annotations.py <file>",
    "georef": "python scripts/auto_gcps.py --config configs/auto_gcps*.yaml; python scripts/merge_gcps.py (A021 c)",
    "detection": "python scripts/train_heatmap.py --config configs/heatmap.yaml --cv / --final; "
                 "python scripts/evaluate_test.py --config configs/heatmap.yaml --model data/interim/heatmap/model_final.pt --confirm-test",
    "lines": "python scripts/tune_lines.py --config configs/lines_round1.yaml; python scripts/evaluate_test_lines.py "
             "--heatmap configs/heatmap.yaml --lines configs/lines_round1.yaml --model data/interim/heatmap/model_final.pt "
             "--out-dir data/interim/test_lines_round1 --confirm-test",
    "flow": "python scripts/orient_lines.py (see README)",
    "change": "python scripts/compare_dates.py --config configs/compare_todgha_1970_1980.yaml; "
              "python scripts/compare_dates_windows.py --config configs/compare_jorf_1970_1980.yaml (and _all.yaml)",
    "s2": "python scripts/change_s2.py --config configs/change_s2.yaml (and change_s2_todgha.yaml)",
    "landcover": "python scripts/landcover_s2.py --config configs/landcover_s2.yaml",
    "hexagon": "python scripts/run_hexagon_transfer.py --config configs/heatmap_hexagon.yaml --confirm-test; "
               "python scripts/run_hexagon_pseudo.py --config configs/hexagon_pseudo.yaml --select, then --confirm-test",
}


def build() -> dict:
    return {
        "annotations": annotations(),
        "georef": georef(),
        "detection": detection(),
        "lines": lines(),
        "flow": {"jorf": flow("data/processed/lines/DS1110-2221DF004_khettaras_oriented.gpkg"),
                 "todgha": flow("data/processed/lines/D3C1216-100126A022_khettaras_oriented.gpkg")},
        "change": change(),
        "s2": {"jorf": s2("data/processed/change/DS1110-2221DF004_change_s2.gpkg"),
               "todgha": s2("data/processed/change/D3C1216-100126A022_change_s2.gpkg")},
        "landcover": landcover(),
        "hexagon": hexagon(),
        "spacing": spacing(),
        "late_only": late_only(),
        "figures": figures(),
        "params": params(),
        "commands": COMMANDS,
    }


# ---------------------------------------------------------------- templates

PLACEHOLDER = re.compile(r"\{\{([A-Za-z0-9_.]+)(?::([^}]*))?\}\}")


def lookup(res: dict, path: str):
    v = res
    for k in path.split("."):
        v = v[int(k)] if isinstance(v, list) else (v[k] if k in v else v[int(k)])
    return v


def render(text: str, res: dict, tex: bool = False) -> str:
    """Fill {{path:format}} placeholders; in LaTeX, '%' produced by a format is escaped."""
    def one(m):
        v = format(lookup(res, m.group(1)), m.group(2) or "")
        return v.replace("%", r"\%") if tex else v
    return PLACEHOLDER.sub(one, text)


def templates() -> dict[Path, Path]:
    """docs/templates/README.md -> README.md, and any <name>.template.<ext> -> <name>.<ext> in the repository."""
    out = {ROOT / "docs/templates/README.md": ROOT / "README.md"}
    for src in ROOT.rglob("*.template.*"):
        if not {".venv", "data", ".git"} & set(src.relative_to(ROOT).parts):
            out[src] = src.with_name(src.name.replace(".template", ""))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/results.json")
    ap.add_argument("--render", action="store_true", help="fill README.md and the *.template.* files")
    ap.add_argument("--render-only", action="store_true", help="render the templates from the existing --out file")
    a = ap.parse_args()
    out = ROOT / a.out
    if a.render_only:
        res = json.loads(out.read_text(encoding="utf-8"))
    else:
        res = build()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1, ensure_ascii=False, allow_nan=False) +"\n", encoding="utf-8")
        print(f"-> {out}")
    if a.render or a.render_only:
        for src, dst in templates().items():
            dst.write_text(render(src.read_text(encoding="utf-8"), res, tex=dst.suffix == ".tex"), encoding="utf-8")
            print(f"-> {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
