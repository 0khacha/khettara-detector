"""Load and validate shaft annotations made on raw scans (frame pixel space)."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd

PREFILL_UNCHECKED = "baseline_prefill_unchecked"   # model pre-fill, not checked by the annotator
ADDED_AFTER_CHECK = "added after a check by the annotator"   # start of the note of Jorf 1980 additions
WINDOW_STATUS = {"todo", "in_progress", "done", "unusable"}
DUPLICATE_PX = 1.0  # two shaft points closer than this are a double click (real spacing ~10 px)
LINE_OUTSIDE_MAX = 1.0  # line length allowed outside every window (layer units: scan px or m)
LINE_SHAFT_MAX = 10.0   # a line must pass within this distance of at least one shaft (layer units)


def check(gpkg: str | Path) -> list[str]:
    """Return a list of problems (empty = OK). Never modifies the file."""
    errs: list[str] = []
    win = gpd.read_file(gpkg, layer="windows")
    sh = gpd.read_file(gpkg, layer="shafts")
    ln = gpd.read_file(gpkg, layer="khettaras")

    for name, layer in (("windows", win), ("shafts", sh), ("khettaras", ln)):
        if layer.crs is None:
            errs.append(f"{name}: no CRS")
    if not (win.crs == sh.crs == ln.crs):
        errs.append("layers have different CRS")

    for name, layer in (("windows", win), ("shafts", sh), ("khettaras", ln)):
        if layer.crs is not None and not (layer.crs.is_projected or "scan pixels" in layer.crs.to_wkt()):
            errs.append(f"{name}: CRS is neither projected nor a frame pixel CRS")
        geom = layer.geometry
        bad = geom.isna() | geom.is_empty | ~geom.is_valid
        if bad.any():
            errs.append(f"{name}: {int(bad.sum())} missing, empty or invalid geometries")
    if any("invalid geometries" in e for e in errs):
        return errs          # spatial checks below are unreliable on invalid geometries
    if win["window_id"].duplicated().any():
        errs.append("windows: duplicate window_id")
    if win["status"].isna().any():
        errs.append("windows: window without status")
    bad_status = set(win["status"].dropna()) - WINDOW_STATUS
    if bad_status:
        errs.append(f"windows: unknown status {sorted(bad_status)}")

    if len(ln):
        if ln["id"].isna().any() or ln["id"].duplicated().any():
            errs.append("khettaras: missing or duplicate ids")
        # lines are drawn inside the annotated windows
        outside = ln.geometry.difference(win.union_all()).length
        if (outside > LINE_OUTSIDE_MAX).any():
            errs.append(f"khettaras: {int((outside > LINE_OUTSIDE_MAX).sum())} lines extend outside every window "
                        f"(ids {ln.loc[outside > LINE_OUTSIDE_MAX, 'id'].tolist()[:10]})")
        # a line runs through shafts: at least one shaft within LINE_SHAFT_MAX of it
        if len(sh):
            near = [bool(sh.geometry.distance(g).min() <= LINE_SHAFT_MAX) for g in ln.geometry]
            if not all(near):
                ids = ln.loc[[not n for n in near], "id"].tolist()
                errs.append(f"khettaras: {len(ids)} lines without any shaft within {LINE_SHAFT_MAX} units (ids {ids[:10]})")

    if len(sh):
        if sh["id"].duplicated().any():
            errs.append(f"shafts: duplicate ids {sorted(sh.loc[sh['id'].duplicated(), 'id'].tolist())[:10]}")
        conf = sh["confidence"].dropna()
        if not conf.isin([1, 2, 3]).all():
            errs.append("shafts: confidence must be 1, 2 or 3")
        # points must fall inside a window, and the window_id must match
        j = gpd.sjoin(sh, win[["window_id", "mode", "status", "geometry"]], how="left", predicate="within",
                      lsuffix="pt", rsuffix="win")
        outside = j["window_id_win"].isna()
        if outside.any():
            errs.append(f"shafts: {int(outside.sum())} points outside every window (ids {j.loc[outside, 'id'].tolist()[:10]})")
        wrong = (~outside) & j["window_id_pt"].notna() & (j["window_id_pt"] != j["window_id_win"])
        if wrong.any():
            errs.append(f"shafts: {int(wrong.sum())} points with window_id not matching their location")
        unrev = j["annotator"] == PREFILL_UNCHECKED
        leak = unrev & (j["mode"] == "from_scratch")
        if leak.any():
            errs.append(f"shafts: {int(leak.sum())} baseline points inside from_scratch windows (evaluation leak)")
        # a window may only be "done" once every pre-fill point in it was checked (kept with an annotator, or deleted);
        # checked by location and by the window_id attribute, so points just outside the polygon are caught too
        done_ids = set(win.loc[win["status"] == "done", "window_id"])
        done_unrev = unrev & ((j["status"] == "done") | j["window_id_pt"].isin(done_ids))
        if done_unrev.any():
            bad = sorted(set(j.loc[done_unrev, "window_id_win"].dropna()) | set(j.loc[done_unrev, "window_id_pt"].dropna()))
            errs.append(f"shafts: {int(done_unrev.sum())} unchecked baseline points in windows marked done "
                        f"({', '.join(map(str, bad[:10]))}); check them or set the window back to in_progress")
        import numpy as np
        from scipy.spatial import cKDTree

        xy = np.column_stack([sh.geometry.x, sh.geometry.y])
        pairs = sorted(cKDTree(xy).query_pairs(DUPLICATE_PX))
        if pairs:
            ids = [(int(sh["id"].iloc[a]), int(sh["id"].iloc[b])) for a, b in pairs]
            errs.append(f"shafts: {len(pairs)} duplicate pairs closer than {DUPLICATE_PX} px (ids {ids[:10]})")
        no_ann = sh["annotator"].isna() | (sh["annotator"].astype(str).str.strip() == "")
        if no_ann.any():
            errs.append(f"shafts: {int(no_ann.sum())} points without annotator")
    return errs


def summary(gpkg: str | Path) -> dict[str, object]:
    """Counts per window for the progress report."""
    win = gpd.read_file(gpkg, layer="windows")
    sh = gpd.read_file(gpkg, layer="shafts")
    j = gpd.sjoin(sh, win[["window_id", "geometry"]], predicate="within", rsuffix="win") if len(sh) else sh
    counts = j.groupby("window_id_win").size() if len(sh) else {}
    return {
        "windows_done": int((win["status"] == "done").sum()),
        "windows_total": len(win),
        "shafts_checked": int((sh["annotator"] != PREFILL_UNCHECKED).sum()) if len(sh) else 0,
        "shafts_unchecked": int((sh["annotator"] == PREFILL_UNCHECKED).sum()) if len(sh) else 0,
        "per_window": {w: int(counts.get(w, 0)) for w in win["window_id"]},
    }


STRIP_STRIDE = 40_000  # frame pixel CRS: x = strip_idx * STRIP_STRIDE + col, y = -row


def window_points(window, shafts: gpd.GeoDataFrame) -> "np.ndarray":
    """Shafts inside one window row -> (n, 2) [row, col] relative to the window origin (pixel-corner units)."""
    import numpy as np

    pts = shafts[shafts.within(window.geometry)]
    rows = -pts.geometry.y.to_numpy() - window.row0
    cols = pts.geometry.x.to_numpy() - window.strip_idx * STRIP_STRIDE - window.col0
    return np.column_stack([rows, cols]).astype(float)
