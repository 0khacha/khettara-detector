"""Shaft-level change between two dates from owner annotations (no model in the loop).

  python scripts/compare_dates.py --config configs/compare_todgha_1970_1980.yaml

Early shafts (raw scan, frame pixel space) are mapped to the map CRS with the scan's GCPs (TPS). The comparison
area is the early windows (mapped) intersected with the late zone windows, i.e. ground annotated on both dates.
One-to-one matching within a tolerance gives: persisting (matched), early-only (not seen at the late date) and
late-only (not seen at the early date). Lines: length of each early line inside the area with / without a late line
within `line_buffer_m`. Results per zone and per tolerance; shafts and early lines written with classes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import yaml
from scipy.interpolate import RBFInterpolator
from shapely.affinity import translate
from shapely.geometry import LineString, MultiLineString, Point, Polygon

from khettara.data.annotations import STRIP_STRIDE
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
    to_map = lambda xy_frame: fwd(np.column_stack([xy_frame[:, 0] - e["strip_idx"] * STRIP_STRIDE, -xy_frame[:, 1]]))

    ew = gpd.read_file(e["gpkg"], layer="windows")
    es = gpd.read_file(e["gpkg"], layer="shafts")
    lw = gpd.read_file(l["gpkg"], layer="windows")
    ls = gpd.read_file(l["gpkg"], layer="shafts")
    el = gpd.read_file(e["gpkg"], layer="khettaras")
    ll = gpd.read_file(l["gpkg"], layer="khettaras")
    L_lines = MultiLineString([gm for gm in ll.geometry if gm is not None and not gm.is_empty])
    zones = gpd.read_file(l["zones_geojson"]).to_crs(ls.crs)
    crs = ls.crs
    res, rows_e, rows_l, rows_ln = {}, [], [], []
    out = Path(cfg["out"])
    out.unlink(missing_ok=True)
    for wid, zid in zip(e["windows"], l["zones"]):
        w = ew[ew.window_id == wid].iloc[0]
        ring = np.array(w.geometry.exterior.coords)
        dense = np.vstack([np.linspace(ring[i], ring[i + 1], 50) for i in range(len(ring) - 1)])
        early_area = Polygon(to_map(dense))
        late_area = lw[(lw.selection == "zone") & (lw.zone_id == zid)].union_all()
        area = early_area.intersection(late_area)
        pe = es[es.within(w.geometry)]
        E = to_map(np.column_stack([pe.geometry.x, pe.geometry.y])) if len(pe) else np.zeros((0, 2))
        E = E[[area.contains(Point(p)) for p in E]] if len(E) else E
        L = np.column_stack([ls.geometry.x, ls.geometry.y])
        L = L[[area.contains(Point(p)) for p in L]]
        r = {"area_km2": round(area.area / 1e6, 3), "n_early": int(len(E)), "n_late": int(len(L))}
        shift = np.zeros(2)
        if len(E) and len(L):
            # residual co-registration: one translation from one-to-one pairs within shift_from_matches_m
            shift, r["shift_m"] = residual_shift(pair_offsets(E, L, cfg["shift_from_matches_m"]),
                                                 cfg["shift_min_pairs"], cfg["shift_apply_above_m"])
            E = E + shift
        for t in cfg["tolerances_m"]:
            r[f"{t}m"] = shaft_change(E, L, t)
        ce, cl = shaft_classes(E, L, cfg["main_tol_m"])
        # lines: early lines of this window, mapped, shifted and clipped to the compared area
        buf = cfg["line_buffer_m"]
        late_in = L_lines.intersection(area)
        mapped = []
        for lid, gm in zip(el.id, el.geometry):
            if gm.intersects(w.geometry):
                ln = translate(LineString(to_map(densify(gm, e.get("densify_px", 5.0)))), *shift).intersection(area)
                if ln.length > 0:
                    mapped.append((int(lid), ln))
        # each early shaft goes to its nearest early line within shaft_to_line_m
        if mapped and len(E):
            dist = np.array([[ln.distance(Point(p)) for _, ln in mapped] for p in E])
            near = np.where(dist.min(1) <= cfg["shaft_to_line_m"], dist.argmin(1), -1)
        else:
            near = np.full(len(E), -1)
        per_line = []
        for k, (lid, ln) in enumerate(mapped):
            cov, tot = line_cover(ln, late_in, buf)
            per_line.append({"early_line": lid, "length_m": round(tot, 1), "with_late_m": round(cov, 1),
                             "n_early_shafts": int((near == k).sum()),
                             "n_early_shafts_found": int(((near == k) & (ce == "persisting")).sum())})
            rows_ln.append({"zone": zid, "line_id": lid, "length_m": tot, "with_other_m": cov, "geometry": ln})
        r["lines"] = {"early_length_m": round(sum(x["length_m"] for x in per_line), 1),
                      "early_with_late_m": round(sum(x["with_late_m"] for x in per_line), 1), "per_early_line": per_line}
        res[zid] = r
        rows_e += [{"zone": zid, "date": e["label"], "class": c, "geometry": Point(p)} for p, c in zip(E, ce)]
        rows_l += [{"zone": zid, "date": l["label"], "class": c, "geometry": Point(p)} for p, c in zip(L, cl)]
        gpd.GeoDataFrame([{"zone": zid, "geometry": area}], crs=crs).to_file(cfg["out"], layer=f"area_{zid}")
    gpd.GeoDataFrame(rows_e + rows_l, crs=crs).to_file(out, layer="shafts")
    gpd.GeoDataFrame(rows_ln, crs=crs).to_file(out, layer="early_lines")
    tot = {"n_early": sum(r["n_early"] for r in res.values()), "n_late": sum(r["n_late"] for r in res.values())}
    for t in cfg["tolerances_m"]:
        tot[f"{t}m"] = {k: sum(r[f"{t}m"][k] for r in res.values()) for k in ("persisting", "early_only", "late_only")}
        tot[f"{t}m"]["share_early_persisting"] = round(tot[f"{t}m"]["persisting"] / tot["n_early"], 3) if tot["n_early"] else None
    tot["lines"] = {k: round(sum(r["lines"][k] for r in res.values()), 1) for k in ("early_length_m", "early_with_late_m")}
    res["total"] = tot
    out.with_suffix(".json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
