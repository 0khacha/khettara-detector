"""Tune shaft->line linking on the development units (never the test fold).

  python scripts/tune_lines.py --config configs/lines_round1.yaml

Shafts: U-Net out-of-fold predictions (each dev unit predicted by a model that never saw its fold)
and, as an upper bound, the reference shafts themselves. Reference: the `khettaras` layer clipped to
each unit. Objective: pooled length-F1 (length recall x length precision) at eval.objective_tol_m.
Also reported: fraction of reference khettaras recovered (>= 50% of length matched).
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml

from khettara.data.annotations import STRIP_STRIDE, window_points
from khettara.data.splits import load_scoring_units
from khettara.eval.metrics import line_metrics, line_topology
from khettara.lines.build import LineParams, chains_to_lines, link_shafts


def to_frame(r, rc: np.ndarray) -> np.ndarray:
    """Unit-relative [row, col] -> frame (x, y)."""
    return np.column_stack([r.strip_idx * STRIP_STRIDE + r.col0 + rc[:, 1], -(r.row0 + rc[:, 0])])


def pooled(ms: list[dict]) -> dict:
    ref_len = sum(m["ref_length"] for m in ms)
    pred_len = sum(m["pred_length"] for m in ms)
    matched = sum(m["length_recall"] * m["ref_length"] for m in ms if m["ref_length"])
    ok = sum(m["length_precision"] * m["pred_length"] for m in ms if m["pred_length"] and m["ref_length"])
    R = matched / ref_len if ref_len else float("nan")
    P = ok / pred_len if pred_len else float("nan")
    n_ref = sum(m["n_ref"] for m in ms)
    return {"n_ref": n_ref, "n_pred": sum(m["n_pred"] for m in ms),
            "frac_recovered": sum(m["n_recovered"] for m in ms) / n_ref if n_ref else float("nan"),
            "length_recall": R, "length_precision": P,
            "length_f1": 2 * P * R / (P + R) if P + R else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--write", action="store_true", help="also write lines for the chosen params to out_dir/dev_lines.gpkg")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    scfg = yaml.safe_load(Path(cfg["splits_config"]).read_text(encoding="utf-8"))
    gpkg = Path("data/annotations") / f"{scfg['frame_id']}.gpkg"
    units, sh = load_scoring_units(scfg, gpkg)
    ref_lines = gpd.read_file(gpkg, layer="khettaras")
    test_fold = scfg["blocks"]["test_fold"]
    dev = units[(units.status == "done") & (units["mode"] == "from_scratch") & (units.fold != test_fold)]
    oof = pd.read_csv(cfg["shafts"]["oof_predictions"])
    oof = oof[oof.score >= cfg["shafts"]["threshold"]]
    px_m, ev = float(cfg["pixel_size_m"]), cfg["eval"]

    data = []  # (unit, {source: shaft rc}, clipped reference lines)
    for r in dev.sort_values("unit_id").itertuples():
        refs = [g for g in ref_lines.intersection(r.geometry).explode(index_parts=False)
                if g.geom_type == "LineString" and g.length >= ev["min_ref_len_px"]]
        p = oof[oof.window_id == r.unit_id]
        data.append((r, {"unet_oof": p[["row", "col"]].to_numpy(), "reference_shafts": window_points(r, sh)}, refs))
    print(f"dev units {len(data)}, reference line pieces {sum(len(d[2]) for d in data)}, "
          f"ref length {sum(g.length for d in data for g in d[2]):.0f} px")

    base = cfg["params"]
    rows = []
    grid = cfg["grid"]
    for vals in itertools.product(*grid.values()):
        lp = LineParams(**{**base, **dict(zip(grid.keys(), vals))})
        for src in ("unet_oof", "reference_shafts"):
            per_tol = {t: [] for t in ev["tolerances_m"]}
            topo = []
            for r, shafts, refs in data:
                rc = shafts[src]
                lines = chains_to_lines(to_frame(r, rc), link_shafts(rc, lp)) if len(rc) else []
                lines = [g for ln in lines for g in getattr(ln.intersection(r.geometry), "geoms", [ln.intersection(r.geometry)])
                         if g.geom_type == "LineString" and g.length > 0]
                for t in ev["tolerances_m"]:
                    per_tol[t].append(line_metrics(lines, refs, t / px_m))
                topo.append(line_topology(lines, refs, ev["objective_tol_m"] / px_m, ev["topology"]["min_overlap_px"],
                                          ev["topology"]["merge_lateral_px"]))
            rec = {"shafts": src, **dict(zip(grid.keys(), vals))}
            nc = sum(t_["n_covered"] for t_ in topo)
            rec["fragments_per_ref"] = sum(t_["fragments_sum"] for t_ in topo) / nc if nc else float("nan")
            rec["merging_lines"] = sum(t_["n_merging_pred"] for t_ in topo)
            for t, ms in per_tol.items():
                for k, v in pooled(ms).items():
                    rec[f"{k}@{t:g}m"] = v
            rows.append(rec)
    df = pd.DataFrame(rows)
    obj = f"length_f1@{ev['objective_tol_m']:g}m"
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    df.sort_values(["shafts", obj], ascending=[True, False]).to_csv(out / "tuning.csv", index=False)
    pd.set_option("display.width", 250)
    t = f"{ev['objective_tol_m']:g}m"
    cols = list(grid.keys()) + [f"n_pred@{t}", f"frac_recovered@{t}", f"length_recall@{t}", f"length_precision@{t}", obj,
                                "frac_recovered@5m", "length_f1@5m", "fragments_per_ref", "merging_lines"]
    for src in ("unet_oof", "reference_shafts"):
        print(f"\n{src}: top 5 by {obj}")
        print(df[df.shafts == src].sort_values(obj, ascending=False)[cols].head(5).round(3).to_string(index=False))
    print("\ncurrent params:")
    cur = df[np.logical_and.reduce([df[k] == base[k] for k in grid])]
    print(cur[["shafts"] + cols].round(3).to_string(index=False))

    if args.write:
        lp = LineParams(**base)
        recs = []
        for r, shafts, _ in data:
            rc = shafts["unet_oof"]
            for c in link_shafts(rc, lp):
                recs.append({"unit_id": r.unit_id, "fold": r.fold, "n_shafts": len(c),
                             "geometry": chains_to_lines(to_frame(r, rc[c]), [np.arange(len(c))])[0]})
        gpd.GeoDataFrame(recs, geometry="geometry", crs=sh.crs).to_file(out / "dev_lines.gpkg", layer="khettaras_pred")
        print(f"{len(recs)} lines -> {out / 'dev_lines.gpkg'} (layer khettaras_pred)")


if __name__ == "__main__":
    main()
