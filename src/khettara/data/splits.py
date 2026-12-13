"""Spatial blocks and annotation windows for a scanned (not yet georeferenced) frame.

Blocks live in "frame pixel space": strip k of a frame is placed at
x = k * STRIP_STRIDE + col, y = -row, so one CRS covers the whole frame and
QGIS shows strips side by side. Once the frame is georeferenced, blocks and
annotations are mapped to EPSG:32630 through the GCP transform.

Leakage rules (SKILL.md section 6):
  * bands of fixed width along each strip, separated by a buffer that
    belongs to no fold;
  * both strip ends are excluded (scan segments overlap by an uncertain amount);
  * folds assigned round-robin along the frame; test fold fixed in config.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pyproj import CRS

STRIP_STRIDE = 40_000  # px between strip origins in frame pixel space (> strip width)


def frame_pixel_crs(frame_id: str) -> CRS:
    """Engineering CRS for annotating raw scans: 1 unit = 1 scan pixel, y = -row."""
    return CRS.from_wkt(
        f'ENGCRS["{frame_id} scan pixels (x=strip*{STRIP_STRIDE}+col, y=-row)",'
        'EDATUM["scan"],CS[Cartesian,2],'
        'AXIS["x",east,ORDER[1],LENGTHUNIT["metre",1]],'
        'AXIS["y",north,ORDER[2],LENGTHUNIT["metre",1]]]'
    )


def to_frame_xy(strip_idx: int, col, row):
    return strip_idx * STRIP_STRIDE + np.asarray(col, float), -np.asarray(row, float)


def from_frame_xy(x, y) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """frame (x, y) -> (strip_idx, col, row)."""
    x = np.asarray(x, float)
    k = np.floor(x / STRIP_STRIDE).astype(int)
    return k, x - k * STRIP_STRIDE, -np.asarray(y, float)


@dataclass(frozen=True)
class Block:
    block_id: str
    strip_idx: int
    col0: int
    col1: int  # exclusive
    fold: int


def ground_extent(col_valid_frac: np.ndarray, scale: int = 1, min_frac: float = 0.5) -> tuple[int, int]:
    """Longest run of columns with mostly valid pixels -> (c_start, c_end) in full-res columns.

    Excludes film margins, labels and the horizon-camera image at the frame ends.
    """
    good = np.asarray(col_valid_frac) >= min_frac
    best, start = (0, 0), None
    for i, g in enumerate(np.append(good, False)):
        if g and start is None:
            start = i
        elif not g and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return best[0] * scale, best[1] * scale


def strip_bands(extent: tuple[int, int], block_w: int, buffer: int, end_buffer: int) -> list[tuple[int, int]]:
    """Column ranges [c0, c1) of bands inside a strip's ground extent, with gaps and end buffers excluded."""
    out = []
    lo, hi = extent
    c = lo + end_buffer
    while c + block_w <= hi - end_buffer:
        out.append((c, c + block_w))
        c += block_w + buffer
    return out


def make_blocks(extents: list[tuple[int, int]], block_w: int, buffer: int, end_buffer: int, n_folds: int) -> list[Block]:
    """Bands for every strip (in frame order), folds assigned round-robin along the frame."""
    blocks, i = [], 0
    for k, ext in enumerate(extents):
        for c0, c1 in strip_bands(ext, block_w, buffer, end_buffer):
            blocks.append(Block(f"s{k}b{c0:05d}", k, c0, c1, i % n_folds))
            i += 1
    return blocks


@dataclass(frozen=True)
class AnnWindow:
    window_id: str
    block_id: str
    strip_idx: int
    col0: int
    row0: int
    size: int
    fold: int
    selection: str  # "top_density" | "random"


def candidate_windows(block: Block, height: int, size: int, n: int, rng: np.random.Generator,
                      valid_frac_fn=None, min_valid: float = 0.9, max_tries: int = 200) -> list[tuple[int, int]]:
    """Random window origins fully inside the block (and optionally mostly valid pixels)."""
    if block.col1 - block.col0 < size or height < size:
        return []
    out: list[tuple[int, int]] = []
    tries = 0
    while len(out) < n and tries < max_tries:
        tries += 1
        c = int(rng.integers(block.col0, block.col1 - size + 1))
        r = int(rng.integers(0, height - size + 1))
        if any(abs(c - c2) < size and abs(r - r2) < size for c2, r2 in out):
            continue  # no overlapping windows
        if valid_frac_fn is not None and valid_frac_fn(c, r, size) < min_valid:
            continue
        out.append((c, r))
    return out


@dataclass(frozen=True)
class Zone:
    """Rectangle (strip pixels) where khettara lines are visible on an overview; drawn by eye, not by a model."""
    zone_id: str
    strip_idx: int
    col0: int
    row0: int
    col1: int  # exclusive
    row1: int  # exclusive


def zone_windows(zone: Zone, blocks: list[Block], max_side: int = 1500) -> list[tuple[Block, int, int, int, int]]:
    """Cut a zone into windows that each lie inside one block (buffers dropped), sides <= max_side.

    Returns (block, col0, row0, col1, row1) per window; windows tile zone ∩ block exactly, without overlap.
    """
    out = []
    for b in blocks:
        if b.strip_idx != zone.strip_idx:
            continue
        c0, c1 = max(zone.col0, b.col0), min(zone.col1, b.col1)
        if c1 <= c0:
            continue
        nx = int(np.ceil((c1 - c0) / max_side))
        ny = int(np.ceil((zone.row1 - zone.row0) / max_side))
        xs = np.linspace(c0, c1, nx + 1).round().astype(int)
        ys = np.linspace(zone.row0, zone.row1, ny + 1).round().astype(int)
        for i in range(nx):
            for j in range(ny):
                out.append((b, int(xs[i]), int(ys[j]), int(xs[i + 1]), int(ys[j + 1])))
    return out


def overlaps_any(strip_idx: int, c0: int, r0: int, c1: int, r1: int, zones: list[Zone]) -> bool:
    return any(z.strip_idx == strip_idx and c0 < z.col1 and z.col0 < c1 and r0 < z.row1 and z.row0 < r1
               for z in zones)


def select_windows(cands: list[tuple[int, int]], scores: list[float], n_top: int, n_random: int,
                   rng: np.random.Generator) -> list[tuple[int, int, str]]:
    """Take the n_top highest-scoring candidates, then n_random at random from the rest."""
    order = np.argsort(scores)[::-1]
    top = [(*cands[i], "top_density") for i in order[:n_top]]
    rest = [cands[i] for i in order[n_top:]]
    pick = rng.choice(len(rest), size=min(n_random, len(rest)), replace=False) if rest else []
    return top + [(*rest[i], "random") for i in pick]


@dataclass(frozen=True)
class FoldRegion:
    """Rectangle (strip pixels) whose annotated area belongs to one fold (fold regions v2)."""
    region_id: str
    strip_idx: int
    col0: int
    row0: int
    col1: int  # exclusive
    row1: int  # exclusive
    fold: int


def read_fold_regions(path) -> list[FoldRegion]:
    import pandas as pd

    return [FoldRegion(str(r.region_id), int(r.strip_idx), int(r.col0), int(r.row0), int(r.col1), int(r.row1),
                       int(r.fold)) for r in pd.read_csv(path).itertuples()]


def scoring_units(windows, regions: list[FoldRegion], frame_crs=None):
    """Cut annotation windows into scoring units by fold region.

    `windows` is the annotation `windows` layer (needs window_id, strip_idx, col0, row0, width,
    height, fold, mode, status, selection). Each window ∩ region becomes one unit with the
    region's fold and id `<window_id>_<region_id>`. Random windows that touch no region keep
    their window-level fold; parts of zone windows outside every region (buffers) are dropped.
    Returns a GeoDataFrame in frame pixel space with the same columns plus `unit_id`.
    """
    import geopandas as gpd
    from shapely.geometry import box

    rows = []
    for w in windows.itertuples(index=False):
        d = w._asdict()
        c0, r0, c1, r1 = w.col0, w.row0, w.col0 + w.width, w.row0 + w.height
        hit = False
        for g in regions:
            if g.strip_idx != w.strip_idx:
                continue
            a0, b0, a1, b1 = max(c0, g.col0), max(r0, g.row0), min(c1, g.col1), min(r1, g.row1)
            if a1 <= a0 or b1 <= b0:
                continue
            hit = True
            rows.append({**d, "unit_id": f"{w.window_id}_{g.region_id}", "fold": g.fold,
                         "col0": a0, "row0": b0, "width": a1 - a0, "height": b1 - b0})
        if not hit and w.selection == "random":
            rows.append({**d, "unit_id": w.window_id})
    for r in rows:
        x0, y0 = to_frame_xy(r["strip_idx"], r["col0"], r["row0"])
        x1, y1 = to_frame_xy(r["strip_idx"], r["col0"] + r["width"], r["row0"] + r["height"])
        r["geometry"] = box(float(x0), float(y1), float(x1), float(y0))
    crs = frame_crs if frame_crs is not None else getattr(windows, "crs", None)
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=crs)


def load_scoring_units(splits_cfg: dict, gpkg) -> "tuple":
    """(units, shafts) for a frame: units from fold regions if configured, else the windows themselves."""
    import geopandas as gpd

    win = gpd.read_file(gpkg, layer="windows")
    sh = gpd.read_file(gpkg, layer="shafts")
    if win.columns.str.contains("geometry").any():
        win = win.drop(columns="geometry")
    if splits_cfg.get("fold_regions_csv"):
        units = scoring_units(win, read_fold_regions(splits_cfg["fold_regions_csv"]), sh.crs)
    else:
        units = gpd.read_file(gpkg, layer="windows")
        units["unit_id"] = units["window_id"]
    return units, sh
