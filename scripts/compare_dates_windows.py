"""Shaft- and line-level change between two dates, window by window, from owner annotations (no model in the loop).

  python scripts/compare_dates_windows.py --config configs/compare_jorf_1970_1980.yaml

Same protocol as scripts/compare_dates.py (Todgha), for a late annotation file whose windows are already in map
coordinates and each name the early unit they come from (`unit_1970`):
- early shafts / lines (raw scan, frame pixel space) are mapped with the scan's GCPs (TPS);
- per late window, one residual translation is estimated from one-to-one pairs within `shift_from_matches_m`
  (if >= `shift_min_pairs`; else the region's pairs are used) and applied if larger than `shift_apply_above_m`;
- compared area = the late window (already clipped to ground annotated on both dates);
- shafts: Hungarian matching per tolerance -> persisting / early-only / late-only;
- lines: length of each early line inside the area with / without a late line within `line_buffer_m`, and the
  reverse (late line length without an early line nearby).
`late.exclude_unchecked: true` counts only annotator-validated late shafts (pre-fill points still marked
`baseline_prefill_unchecked` are dropped); `false` counts every point left in a done window (reported separately, never as
validated). Lines are owner-drawn in both cases.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import yaml
from scipy.interpolate import RBFInterpolator
from shapely import contains_xy
from shapely.affinity import translate
from shapely.geometry import LineString, MultiLineString

from khettara.data.annotations import STRIP_STRIDE, PREFILL_UNCHECKED
from khettara.change.compare import densify, line_cover, pair_offsets, residual_shift, shaft_change, shaft_classes
from khettara.data.georef import read_qgis_points


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text(encoding="utf-8"))
    e, l = cfg["early"], cfg["late"]
    g, _ = read_qgis_points(e["gcps"])
    A = np.array([[q.col, q.row, q.x, q.y] for q in g])
    fwd = RBFInterpolator(A[:, :2], A[:, 2:], kernel="thin_plate_spline")
    si = e["strip_idx"]
    to_map = lambda xy: fwd(np.column_stack([xy[:, 0] - si * STRIP_STRIDE, -xy[:, 1]]))

    ew = gpd.read_file(e["gpkg"], layer="windows")
    ew = ew[ew.strip_idx == si]
    es = gpd.read_file(e["gpkg"], layer="shafts")
    el = gpd.read_file(e["gpkg"], layer="khettaras")
    lw = gpd.read_file(l["gpkg"], layer="windows")
    ls = gpd.read_file(l["gpkg"], layer="shafts")
    ll = gpd.read_file(l["gpkg"], layer="khettaras")
    crs = lw.crs
    if l.get("exclude_unchecked", True):
        ls = ls[ls.annotator != PREFILL_UNCHECKED]
    # 'in_progress' is accepted: the annotator's own points are complete there, only the
    # baseline_prefill_unchecked pre-fill is left (kept out unless exclude_unchecked is false).
    bad = lw[~lw.status.isin(["done", "in_progress"])].window_id.tolist()
    if bad:
        raise SystemExit(f"late windows not annotated: {bad}")
    in_progress = lw[lw.status == "in_progress"].window_id.tolist()
    if in_progress:
        print(f"note: {len(in_progress)} late windows in_progress (unchecked pre-fill left): {in_progress}")

    # early shafts and lines in map coordinates (strip only; frame x range of the strip)
    in_strip = lambda gs: (gs.bounds.minx >= si * STRIP_STRIDE) & (gs.bounds.maxx < (si + 1) * STRIP_STRIDE)
    es = es[in_strip(es.geometry)]
    el = el[in_strip(el.geometry)]
    E_all = to_map(np.column_stack([es.geometry.x, es.geometry.y]))
    E_lines = [LineString(to_map(densify(gm, e.get("densify_px", 5.0)))) for gm in el.geometry]
    L_all = np.column_stack([ls.geometry.x, ls.geometry.y])
    L_lines = MultiLineString([gm for gm in ll.geometry if gm is not None and not gm.is_empty])

    def in_area(P, area):
        return contains_xy(area, P[:, 0], P[:, 1]) if len(P) else np.zeros(0, bool)

    d_win = {}
    for w in lw.itertuples():
        reach = w.geometry.buffer(cfg["shift_from_matches_m"])
        d_win[w.window_id] = pair_offsets(E_all[in_area(E_all, reach)], L_all[in_area(L_all, w.geometry)],
                                         cfg["shift_from_matches_m"])
    res, rows_s, rows_l, rows_lo, rows_un = {}, [], [], [], []
    for w in lw.itertuples():
        area = w.geometry
        r = {"region": w.region, "unit_1970": w.unit_1970, "area_km2": round(area.area / 1e6, 3)}
        d = d_win[w.window_id]
        src = "window"
        if len(d) < cfg["shift_min_pairs"]:
            d = np.vstack([d_win[o.window_id] for o in lw.itertuples() if o.region == w.region])
            src = "region"
        shift, r["shift_m"] = residual_shift(d, cfg["shift_min_pairs"], cfg["shift_apply_above_m"])
        r["shift_m"]["from"] = src
        E = E_all + shift
        E = E[in_area(E, area)]
        L = L_all[in_area(L_all, area)]
        r["n_early"], r["n_late"] = int(len(E)), int(len(L))
        for t in cfg["tolerances_m"]:
            r[f"{t}m"] = shaft_change(E, L, t)
        # lines
        buf = cfg["line_buffer_m"]
        late_in = L_lines.intersection(area)
        early_in = [translate(ln, *shift).intersection(area) for ln in E_lines]
        early_union = MultiLineString([]) if not early_in else gpd.GeoSeries(early_in).union_all()
        lines = []
        for i, ln in enumerate(early_in):
            cov, tot = line_cover(ln, late_in, buf)
            if tot > 0:
                lines.append({"early_line": int(el.iloc[i].id), "length_m": round(tot, 1), "with_late_m": round(cov, 1)})
                rows_l.append({"window_id": w.window_id, "region": w.region, "date": e["label"], "line_id": int(el.iloc[i].id),
                               "length_m": tot, "with_other_m": cov, "geometry": ln})
                # contiguous stretches of this early line with no late line within buf
                miss = ln.difference(late_in.buffer(buf)) if not late_in.is_empty else ln
                for q in getattr(miss, "geoms", [miss]):
                    if q.length >= cfg["min_piece_m"]:
                        c = q.interpolate(0.5, normalized=True)
                        rows_un.append({"window_id": w.window_id, "region": w.region, "line_id": int(el.iloc[i].id),
                                        "length_m": q.length, "x": c.x, "y": c.y, "geometry": q})
        cov_l, tot_l = line_cover(late_in, early_union, buf)
        late_only = late_in.difference(early_union.buffer(buf)) if not early_union.is_empty else late_in
        for p in getattr(late_only, "geoms", [late_only]):
            if p.length > 50:
                zone = p.buffer(buf)
                rows_lo.append({"window_id": w.window_id, "region": w.region, "length_m": p.length,
                                "n_early_shafts": int(in_area(E, zone).sum()), "n_late_shafts": int(in_area(L, zone).sum()),
                                "geometry": p})
        r["lines"] = {"early_length_m": round(sum(x["length_m"] for x in lines), 1),
                      "early_with_late_m": round(sum(x["with_late_m"] for x in lines), 1),
                      "late_length_m": round(tot_l, 1), "late_with_early_m": round(cov_l, 1), "per_early_line": lines}
        ce, cl = shaft_classes(E, L, cfg["main_tol_m"])
        rows_s += [{"window_id": w.window_id, "region": w.region, "date": e["label"], "class": c, "x": p[0], "y": p[1]}
                   for p, c in zip(E, ce)]
        rows_s += [{"window_id": w.window_id, "region": w.region, "date": l["label"], "class": c, "x": p[0], "y": p[1]}
                   for p, c in zip(L, cl)]
        res[w.window_id] = r
        print(f"{w.window_id}: early {len(E)} late {len(L)}; {cfg['main_tol_m']} m persisting {int((ce == 'persisting').sum())}; "
              f"lines early {r['lines']['early_length_m']:.0f} m ({r['lines']['early_with_late_m']:.0f} with late)", flush=True)

    out = Path(cfg["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    s = gpd.GeoDataFrame(rows_s, geometry=gpd.points_from_xy([q["x"] for q in rows_s], [q["y"] for q in rows_s]), crs=crs)
    s.drop(columns=["x", "y"]).to_file(out, layer="shafts")
    gpd.GeoDataFrame(rows_l, crs=crs).to_file(out, layer="early_lines")
    gpd.GeoDataFrame(rows_lo, geometry="geometry", crs=crs).to_file(out, layer="late_only_lines")
    gpd.GeoDataFrame(rows_un, geometry="geometry", crs=crs).to_file(out, layer="early_without_late")
    lw[["window_id", "region", "geometry"]].to_file(out, layer="areas")

    def total(keys):
        sel = [res[k] for k in keys]
        t = {"n_windows": len(sel), "area_km2": round(sum(r["area_km2"] for r in sel), 3),
             "n_early": sum(r["n_early"] for r in sel), "n_late": sum(r["n_late"] for r in sel)}
        for tol in cfg["tolerances_m"]:
            t[f"{tol}m"] = {k: sum(r[f"{tol}m"][k] for r in sel) for k in ("persisting", "early_only", "late_only")}
            t[f"{tol}m"]["share_early_persisting"] = round(t[f"{tol}m"]["persisting"] / t["n_early"], 3) if t["n_early"] else None
        t["lines"] = {k: round(sum(r["lines"][k] for r in sel), 1)
                      for k in ("early_length_m", "early_with_late_m", "late_length_m", "late_with_early_m")}
        return t

    res["by_region"] = {g_: total([w.window_id for w in lw.itertuples() if w.region == g_]) for g_ in sorted(lw.region.unique())}
    res["total"] = total(list(lw.window_id))
    res["late_windows_in_progress"] = in_progress
    res["early_without_late"] = sorted(({"window_id": q["window_id"], "line_id": q["line_id"], "length_m": round(q["length_m"], 1),
                                         "x": round(q["x"], 1), "y": round(q["y"], 1)} for q in rows_un),
                                        key=lambda q: -q["length_m"])
    out.with_suffix(".json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({"by_region": res["by_region"], "total": res["total"]}, indent=1))


if __name__ == "__main__":
    main()
