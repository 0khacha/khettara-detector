"""Remove the parts of annotated lines that pass over no visible shaft (annotator correction of 2026-12-08).

  python scripts/cut_unsupported_lines.py --config configs/cut_lines.yaml [--out-dir <dir>] [--only <name>]

Candidates: for each selected line, sampled every metre in map coordinates, the runs farther than `max_gap_m` from
every annotated shaft of the same file (a gap of more than 2 x max_gap_m), from the shaft before the run to the
shaft after it (or to the line end).

Image test (entry `image`): shafts show as small dark or bright mounds. The image is smoothed at the mound scale
(sigma 2 m) minus a 60 m median background (computed on a grid of about 4 m); its sign is set so that the annotated shafts of the area are peaks
(AUC of the annotated shafts against random points at least 15 m from any shaft). If that AUC is within
`min_auc_margin` of 0.5 the image does not show the shafts and the entry falls back to `max_gap_no_image_m`. A
candidate is kept only if (1) it has more mound peaks (above the 10th percentile at the annotated shafts) than each of
two parallel controls `control_offset_m` away, and (2) with those peaks added, no interval between consecutive mounds
along it is longer than 2 x max_gap_m. Otherwise it is removed.

The cut is made at the bounding shafts' positions along the line in the file's own coordinates (scan pixels for
CORONA), so both spaces cut at the same shafts. The first piece keeps the line id, the others get new ids; pieces
holding fewer than `min_shafts` shafts are dropped. An entry's `keep` list ({line, at: map point on the stretch, reason}) keeps
the stretches passing within 10 m of `at` (annotator decisions; matched by place, as a cut renumbers pieces). Shafts are never changed. The annotation file is changed in place
(copy first in data/annotations/_old/) unless --out-dir is given; a second run changes nothing.
"""
from __future__ import annotations

import argparse
import shutil
import sqlite3
import struct
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import shapely
import yaml
from rasterio.windows import Window, from_bounds
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter, median_filter
from scipy.signal import find_peaks
from scipy.stats import mannwhitneyu
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import substring

from khettara.change.compare import densify
from khettara.data.annotations import STRIP_STRIDE
from khettara.data.georef import read_qgis_points

warnings.filterwarnings("ignore", category=RuntimeWarning)
ENVELOPE_BYTES = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}


def _geom(blob):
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


def gpkg_blob(g, srs_id: int) -> bytes:
    """GeoPackage binary geometry: little-endian header with an xy envelope, then WKB."""
    x0, y0, x1, y1 = g.bounds
    return b"GP" + bytes([0, 0b011]) + struct.pack("<i4d", srs_id, x0, x1, y0, y1) + shapely.to_wkb(g, byte_order=1)


def gaps(line, tree, pts, max_gap: float, at_shaft: float) -> list[tuple[float, float]]:
    """(start, end) distances along `line` of the runs farther than max_gap from every shaft, widened to the
    samples within at_shaft of a shaft (or to the line ends)."""
    t = np.arange(0.0, line.length, 1.0)
    d = np.array([pts[tree.nearest(line.interpolate(x))].distance(line.interpolate(x)) for x in t])
    out, i = [], 0
    while i < len(t):
        if d[i] <= max_gap:
            i += 1
            continue
        j = i
        while j < len(t) and d[j] > max_gap:
            j += 1
        a = i
        while a > 0 and d[a] > at_shaft:
            a -= 1
        b = j - 1
        while b < len(t) - 1 and d[b] > at_shaft:
            b += 1
        out.append((t[a] if d[a] <= at_shaft else 0.0, t[b] if d[b] <= at_shaft else line.length))
        i = j
    return out


class MoundImage:
    """Mound-scale contrast of an image, sampled at map coordinates. `to_px` maps map xy (n, 2) to (col, row) of
    the raster read; `px_m` is its pixel size in metres."""

    def __init__(self, img: np.ndarray, to_px, px_m: float):
        sm = gaussian_filter(img, 2.0 / px_m)
        k = max(1, int(60.0 / px_m // 15))          # background: 60 m median on a grid of about 4 m
        bg = median_filter(sm[::k, ::k], size=int(round(60.0 / px_m / k)))
        d = sm - np.repeat(np.repeat(bg, k, 0), k, 1)[:sm.shape[0], :sm.shape[1]]
        self.z, self.to_px, self.sign, self.threshold = d / np.std(d[img > 0]), to_px, 1.0, None

    @classmethod
    def from_map_raster(cls, path: str, bounds):
        with rasterio.open(path) as r:
            w = from_bounds(*bounds, r.transform)
            img, inv, res = r.read(1, window=w).astype(float), ~r.window_transform(w), r.res[0]
        return cls(img, lambda xy: np.column_stack(inv * (xy[:, 0], xy[:, 1])), res)

    @classmethod
    def from_scan(cls, path: str, to_scan, px_bounds, px_m: float):
        c0, r0, c1, r1 = (int(v) for v in px_bounds)
        with rasterio.open(path) as r:
            img = r.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(float)
        return cls(img, lambda xy: to_scan(xy) - [c0, r0], px_m)

    def values(self, xy: np.ndarray) -> np.ndarray:
        cr = np.rint(self.to_px(np.atleast_2d(xy))).astype(int)
        return self.sign * self.z[cr[:, 1], cr[:, 0]]

    def peaks(self, line, end_m: float = 8.0) -> np.ndarray:
        """Distances along `line` of the mound peaks, excluding `end_m` at each end (the bounding shafts)."""
        t = np.arange(0.0, line.length, 1.0)
        v = self.values(np.array([line.interpolate(x).coords[0] for x in t]))
        i, _ = find_peaks(v, height=self.threshold, distance=10)
        return t[i][(t[i] > end_m) & (t[i] < line.length - end_m)]


def calibrate(images: list, regions: list, shafts, n_random: int = 300, seed: int = 0) -> tuple[float, int]:
    """Sign and threshold shared by `images` (one per line), from the annotated shafts in `regions` (annotated windows
    near each line) against random points of the same regions at least 15 m from any shaft. Returns (AUC with the
    bright polarity, number of shafts)."""
    rng, tree, sv, rv = np.random.default_rng(seed), shapely.STRtree(shafts), [], []
    for img, reg in zip(images, regions):
        img.sign = 1.0
        inside = [p.coords[0] for p in shafts[tree.query(reg, predicate="contains")]]
        if not inside:
            continue
        sv += list(img.values(np.array(inside)))
        b, rnd, tries = reg.bounds, [], 0
        while len(rnd) < n_random and tries < 100 * n_random:
            tries += 1
            p = Point(rng.uniform(b[0], b[2]), rng.uniform(b[1], b[3]))
            if reg.contains(p) and p.distance(shafts[tree.nearest(p)]) > 15:
                rnd.append(p.coords[0])
        rv += list(img.values(np.array(rnd)))
    sv, rv = np.array(sv), np.array(rv)
    auc = float(mannwhitneyu(sv, rv).statistic / (len(sv) * len(rv)))
    sign = 1.0 if auc >= 0.5 else -1.0
    threshold = float(np.percentile(sign * sv, 10))
    for img in images:
        img.sign, img.threshold = sign, threshold
    return auc, len(sv)


def pieces(line, cuts: list[tuple[float, float]]):
    keep, start = [], 0.0
    for a, b in sorted(cuts):
        if a > start:
            keep.append((start, a))
        start = max(start, b)
    if start < line.length:
        keep.append((start, line.length))
    return [substring(line, a, b) for a, b in keep if b - a > 0]


def map_layers(entry: dict, la, sa):
    """Lines and shafts in map coordinates with the same ids, and the map -> scan (col, row) function if any."""
    if "projected" in entry:
        proj, ann = Path(entry["projected"]), Path(entry["annotations"])
        if proj.stat().st_mtime < ann.stat().st_mtime:
            raise SystemExit(f"{proj} is older than {ann}: run scripts/project_annotations.py first")
        return (gpd.read_file(proj, layer="khettaras"), gpd.read_file(proj, layer="shafts"),
                gpd.read_file(proj, layer="windows"), None)
    if "gcps" in entry:
        g, _ = read_qgis_points(entry["gcps"])
        a = np.array([[q.col, q.row, q.x, q.y] for q in g])
        fwd = RBFInterpolator(a[:, :2], a[:, 2:], kernel="thin_plate_spline")
        inv = RBFInterpolator(a[:, 2:], a[:, :2], kernel="thin_plate_spline")
        off = entry["strip_idx"] * STRIP_STRIDE
        to_map = lambda xy: fwd(np.column_stack([xy[:, 0] - off, -xy[:, 1]]))
        lm = gpd.GeoDataFrame(la.drop(columns="geometry"),
                              geometry=[LineString(to_map(densify(gm, 5.0))) for gm in la.geometry])
        sm = gpd.GeoDataFrame(sa.drop(columns="geometry"),
                              geometry=gpd.points_from_xy(*to_map(np.column_stack([sa.geometry.x, sa.geometry.y])).T))
        wa = gpd.read_file(entry["annotations"], layer="windows")
        wm = gpd.GeoDataFrame(wa.drop(columns="geometry"), geometry=[
            Polygon(to_map(densify(LineString(gm.exterior.coords), 5.0))) for gm in wa.geometry])
        return lm, sm, wm, inv
    return la, sa, gpd.read_file(entry["annotations"], layer="windows"), None


def process(cfg: dict, entry: dict, out_dir: Path | None) -> None:
    ann = Path(entry["annotations"])
    la, sa = gpd.read_file(ann, layer="khettaras"), gpd.read_file(ann, layer="shafts")
    lm, sm, wm, to_scan = map_layers(entry, la, sa)
    if "zone" in entry:
        zone = box(*entry["zone"])
        sel = lm[lm.intersects(zone)]
    else:
        zone = None
        win = gpd.read_file(ann, layer="windows")
        wsel = win[win.window_id.isin(entry["windows"])] if "windows" in entry else win
        sel = lm[la.intersects(wsel.union_all()).values]
    max_gap = cfg["max_gap_m"]
    pts = np.array(sm.geometry.values)
    tree = shapely.STRtree(pts)
    sm_by_id, sa_by_id = dict(zip(sm.id, sm.geometry)), dict(zip(sa.id, sa.geometry))
    img, test = {}, "spacing only"
    if entry.get("image"):
        annotated = wm.geometry.union_all()
        for r in sel.itertuples():
            b = r.geometry.buffer(250.0).bounds
            if to_scan is None:
                img[r.id] = MoundImage.from_map_raster(entry["image"], b)
            else:
                corners = to_scan(np.array([[b[0], b[1]], [b[2], b[3]], [b[0], b[3]], [b[2], b[1]]]))
                lo, hi = corners.min(0) - 20, corners.max(0) + 20
                ctr = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]])
                px_m = 100.0 / np.linalg.norm(to_scan(ctr + [100.0, 0.0]) - to_scan(ctr))
                img[r.id] = MoundImage.from_scan(entry["image"], to_scan, (lo[0], lo[1], hi[0], hi[1]), px_m)
        regions = [r.geometry.buffer(200.0).intersection(annotated) for r in sel.itertuples()]
        auc, n_sh = calibrate([img[r.id] for r in sel.itertuples()], regions, pts)
        polarity = "bright" if auc >= 0.5 else "dark"
        if abs(auc - 0.5) < cfg["min_auc_margin"]:
            print(f"annotated shafts vs random points of the windows: AUC {auc:.2f}; the image test is not used")
            img = {}
        else:
            test = (f"image, {polarity} mounds (AUC {auc:.2f} on {n_sh} shafts), "
                    f"threshold {next(iter(img.values())).threshold:.2f}")
    if not img:
        max_gap = entry.get("max_gap_no_image_m", max_gap)
        test = f"spacing only, gaps > {2 * max_gap:.0f} m"
    print(f"{ann.name}: {len(sel)} lines selected; test: {test}")
    updates, inserts, deletes = [], [], []
    next_id = int(la.id.max()) + 1
    for r in sel.itertuples():
        runs = []
        for a, b in gaps(r.geometry, tree, pts, max_gap, cfg["at_shaft_m"]):
            seg = substring(r.geometry, a, b)
            if zone is not None and not seg.intersects(zone):
                continue
            kept_by = [k for k in entry.get("keep", []) if seg.distance(Point(k["at"])) <= 10]   # by place: ids change
            if kept_by:
                print(f"  line {r.id}: {b - a:.0f} m without annotated shaft -> kept ({kept_by[0]['reason']})")
                continue
            if img:
                im = img[r.id]
                pk = im.peaks(seg)
                off = cfg["control_offset_m"]
                ctl = max(len(im.peaks(seg.parallel_offset(o, "left"))) for o in (off, -off))
                longest = float(np.diff(np.r_[0.0, pk, seg.length]).max())
                keep = len(pk) > ctl and longest <= 2 * cfg["max_gap_m"]
                print(f"  line {r.id}: {b - a:.0f} m without annotated shaft: {len(pk)} mound peaks vs {ctl} on the "
                      f"controls, longest interval {longest:.0f} m -> {'kept (mounds visible)' if keep else 'removed'}")
                if keep:
                    continue
            else:
                print(f"  line {r.id}: {b - a:.0f} m without annotated shaft -> removed")
            runs.append((a, b))
        if not runs:
            continue
        ga = la[la.id == r.id].geometry.iloc[0]
        cuts_m, cuts_a = [], []
        for a, b in runs:
            ends_m, ends_a = [], []
            for t, at_end in ((a, a == 0.0), (b, b == r.geometry.length)):
                if at_end:
                    ends_m.append(t)
                    ends_a.append(0.0 if t == 0.0 else ga.length)
                    continue
                sid = int(sm.id.iloc[tree.nearest(r.geometry.interpolate(t))])
                ends_m.append(r.geometry.project(sm_by_id[sid]))
                ends_a.append(ga.project(sa_by_id[sid]))
            cuts_m.append(tuple(ends_m))
            cuts_a.append(tuple(ends_a))
        pm, pa = pieces(r.geometry, cuts_m), pieces(ga, cuts_a)
        if len(pm) != len(pa):
            raise SystemExit(f"line {r.id}: {len(pm)} map pieces vs {len(pa)} annotation pieces")
        kept = []
        for gm, g_ann in zip(pm, pa):
            n = int((sm.distance(gm) <= cfg["shaft_to_line_m"]).sum())
            if n >= cfg["min_shafts"]:
                kept.append((gm, g_ann, n))
        removed = r.geometry.length - sum(k[0].length for k in kept)
        print(f"  line {r.id}: {r.geometry.length:.0f} m -> pieces "
              f"{[f'{k[0].length:.0f} m / {k[2]} shafts' for k in kept]}, {removed:.0f} m removed")
        if not kept:
            deletes.append(r.id)
            continue
        updates.append((r.id, kept[0][1]))
        for _, g_ann, _ in kept[1:]:
            inserts.append((r.id, next_id, g_ann))
            print(f"  new line {next_id} (from line {r.id})")
            next_id += 1
    path = ann if out_dir is None else out_dir / ann.name
    if out_dir is not None:
        if not path.exists():
            shutil.copy2(ann, path)
    elif updates or inserts or deletes:
        bak = ann.parent / "_old" / f"{ann.stem}_before_cut_{cfg['tag']}.gpkg"
        if not bak.exists():
            shutil.copy2(ann, bak)
    con = connect(path)
    srs, gcol = con.execute("SELECT srs_id, column_name FROM gpkg_geometry_columns WHERE table_name = 'khettaras'").fetchone()
    note = cfg["note"]
    with con:
        for lid, g in updates:
            con.execute(f'UPDATE khettaras SET "{gcol}" = ?, notes = CASE WHEN notes IS NULL OR notes = \'\' THEN ? '
                        f"ELSE notes || '; ' || ? END WHERE id = ?", (gpkg_blob(g, srs), note, note, lid))
        for src, new, g in inserts:
            n2 = f"{note} (from line {src})"
            con.execute(f'INSERT INTO khettaras (id, source_image, window_id, annotator, name, notes, "{gcol}") '
                        f"SELECT ?, source_image, window_id, annotator, name, "
                        f"CASE WHEN notes IS NULL OR notes = '' THEN ? ELSE notes || '; ' || ? END, ? "
                        f"FROM khettaras WHERE id = ?", (new, n2, n2, gpkg_blob(g, srs), src))
        for lid in deletes:
            con.execute("DELETE FROM khettaras WHERE id = ?", (lid,))
    con.close()
    print(f"-> {path}: {len(updates)} lines shortened, {len(inserts)} new lines, {len(deletes)} deleted")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir", help="write changed copies here instead of changing the annotation files")
    ap.add_argument("--only", help="process only the entry with this `name`")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out_dir) if args.out_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    for entry in cfg["files"]:
        if args.only and entry["name"] != args.only:
            continue
        print(f"== {entry['name']}")
        process(cfg, entry, out)


if __name__ == "__main__":
    main()
