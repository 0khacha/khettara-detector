"""Annotator decisions of 2026-12-08 applied to the annotation files (run once; re-running changes nothing).

  python scripts/fill_and_rename_annotations.py

1. Jorf 1980 (`D3C1216-100126A021_jorf1980.gpkg`): lines without `window_id` / `source_image` get those of the
   window holding the largest part of their length; shafts without `source_image` get that of the window that
   contains them (it must agree with their `window_id`).
2. All annotation files: annotator value of model pre-fill points -> `baseline_prefill_unchecked` (still not checked
   by the annotator); value of the shafts and lines added after the annotator's check of the 1980 image -> `MK`
   (they keep their note, "added after a check by the annotator ..."), and that note's wording updated.

Attributes are changed with SQL UPDATE statements; geometries are not touched. Each changed file is first copied to
`data/annotations/_old/<name>_before_<tag>.gpkg`.
"""
from __future__ import annotations

import shutil
import sqlite3
import warnings
from pathlib import Path

import geopandas as gpd
import shapely

warnings.filterwarnings("ignore", category=RuntimeWarning)

ANN = Path("data/annotations")
FILES = ["DS1110-2221DF004.gpkg", "D3C1216-100126A022.gpkg", "D3C1216-100126A021_jorf1980.gpkg"]
FILL = "D3C1216-100126A021_jorf1980.gpkg"
OLD_PREFILL, NEW_PREFILL = "baseline_unreviewed", "baseline_prefill_unchecked"
OLD_ADDED, NEW_ADDED = "added_after_review", "MK"
OLD_NOTE, NEW_NOTE = "added after review by the annotator", "added after a check by the annotator"
TAG = "rename_20261208"
ENVELOPE_BYTES = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}


def _geom(blob):
    """Shapely geometry of a GeoPackage binary geometry (header + WKB), None if empty."""
    if blob is None or blob[3] >> 4 & 1:
        return None
    g = shapely.from_wkb(bytes(blob[8 + ENVELOPE_BYTES[blob[3] >> 1 & 7]:]))
    return None if g.is_empty else g


def connect(path: Path) -> sqlite3.Connection:
    """sqlite3 connection with the spatial functions the GeoPackage R-tree triggers call."""
    con = sqlite3.connect(path)
    con.create_function("ST_IsEmpty", 1, lambda b: int(_geom(b) is None), deterministic=True)
    for i, name in enumerate(("ST_MinX", "ST_MinY", "ST_MaxX", "ST_MaxY")):
        con.create_function(name, 1, lambda b, i=i: None if _geom(b) is None else _geom(b).bounds[i], deterministic=True)
    return con


def fill_updates(path: Path) -> list[tuple[str, str, str, int]]:
    """(layer, column, value, id) updates for the missing window attributes."""
    win = gpd.read_file(path, layer="windows")
    out = []
    lines = gpd.read_file(path, layer="khettaras")
    for r in lines[lines.window_id.isna() | lines.source_image.isna()].itertuples():
        lengths = win.geometry.intersection(r.geometry).length
        if lengths.max() <= 0:
            raise SystemExit(f"line {r.id} lies in no window")
        w = win.loc[lengths.idxmax()]
        print(f"line {r.id}: {lengths.max():.1f} of {r.geometry.length:.1f} m in {w.window_id} -> {w.source_image}")
        out += [("khettaras", "window_id", w.window_id, r.id), ("khettaras", "source_image", w.source_image, r.id)]
    shafts = gpd.read_file(path, layer="shafts")
    for r in shafts[shafts.source_image.isna()].itertuples():
        inside = win[win.geometry.covers(r.geometry)]
        if len(inside) != 1 or (isinstance(r.window_id, str) and inside.iloc[0].window_id != r.window_id):
            raise SystemExit(f"shaft {r.id}: containing windows {inside.window_id.tolist()}, window_id {r.window_id}")
        w = inside.iloc[0]
        print(f"shaft {r.id}: in {w.window_id} -> {w.source_image}")
        out += [("shafts", "source_image", w.source_image, r.id)]
        if not isinstance(r.window_id, str):
            out += [("shafts", "window_id", w.window_id, r.id)]
    return out


def main() -> None:
    for name in FILES:
        path = ANN / name
        updates = fill_updates(path) if name == FILL else []
        con = connect(path)
        layers = [t for (t,) in con.execute("SELECT table_name FROM gpkg_contents") if t in ("shafts", "khettaras")]
        n_old = sum(con.execute(f'SELECT COUNT(*) FROM "{t}" WHERE annotator IN (?, ?) OR notes LIKE ?',
                                (OLD_PREFILL, OLD_ADDED, f"%{OLD_NOTE}%")).fetchone()[0] for t in layers)
        con.close()
        if not updates and not n_old:
            print(f"{name}: nothing to change")
            continue
        bak = ANN / "_old" / f"{path.stem}_before_{TAG}.gpkg"
        if not bak.exists():
            shutil.copy2(path, bak)
        con = connect(path)
        with con:
            for layer, col, value, fid in updates:
                con.execute(f'UPDATE "{layer}" SET "{col}" = ? WHERE id = ?', (value, fid))
            for t in layers:
                con.execute(f'UPDATE "{t}" SET annotator = ? WHERE annotator = ?', (NEW_PREFILL, OLD_PREFILL))
                con.execute(f'UPDATE "{t}" SET annotator = ? WHERE annotator = ?', (NEW_ADDED, OLD_ADDED))
                con.execute(f'UPDATE "{t}" SET notes = REPLACE(notes, ?, ?) WHERE notes LIKE ?',
                            (OLD_NOTE, NEW_NOTE, f"%{OLD_NOTE}%"))
        con.close()
        print(f"{name}: {len(updates)} attribute fills, {n_old} renamed features; backup {bak}")


if __name__ == "__main__":
    main()
