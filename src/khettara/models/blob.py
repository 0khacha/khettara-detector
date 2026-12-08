"""Classical baseline: LoG blob detection + regular-spacing / collinearity filter.

Shaft spoil mounds appear as small bright blobs on positive CORONA scans.
Isolated blobs are mostly not shafts; the khettara signal is a chain of blobs
at regular spacing along a nearly straight line. The filter keeps a blob only
if it is the middle of (or an end of) such a triplet, then drops chains with
too few members.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from skimage.feature import blob_log


@dataclass(frozen=True)
class BlobParams:
    """All lengths in pixels. Initial values are guesses until measured from annotations."""

    min_sigma: float = 1.0
    max_sigma: float = 3.0
    num_sigma: int = 5
    threshold: float = 3.0  # scale-normalised LoG response, in background-noise sigmas
    bright: bool = True  # mounds bright on positive scans


@dataclass(frozen=True)
class ChainParams:
    """Spacing/collinearity filter. Lengths in pixels, angle in degrees."""

    min_spacing: float = 4.0
    max_spacing: float = 15.0
    max_turn_deg: float = 25.0  # max deviation from a straight line at the middle blob
    min_chain: int = 4  # minimum blobs in a connected chain
    max_gap_ratio: float = 2.0  # longer / shorter gap at the middle blob (shafts are regularly spaced)


def normalise(img: np.ndarray, nodata: float | None = 0) -> np.ndarray:
    """Robust z-score: (img - median) / (1.4826 * MAD) over valid pixels; nodata -> 0.

    Mounds are a tiny fraction of pixels, so percentile stretches would amplify
    background noise; z-scores keep the LoG threshold in noise-sigma units.
    """
    a = img.astype(np.float32)
    valid = np.ones(a.shape, bool) if nodata is None else a != nodata
    if not valid.any():
        return np.zeros_like(a)
    med = np.median(a[valid])
    mad = 1.4826 * np.median(np.abs(a[valid] - med)) or 1.0
    out = (a - med) / mad
    out[~valid] = 0
    return out


def detect_blobs(z: np.ndarray, p: BlobParams = BlobParams()) -> np.ndarray:
    """Blobs on a z-scored image. Returns (n, 3) array of [row, col, sigma]."""
    a = z if p.bright else -z
    blobs = blob_log(a, min_sigma=p.min_sigma, max_sigma=p.max_sigma, num_sigma=p.num_sigma, threshold=p.threshold)
    return blobs.reshape(-1, 3)


def chain_filter(pts: np.ndarray, p: ChainParams = ChainParams()) -> np.ndarray:
    """Boolean mask over `pts` (n, 2 [row, col]) keeping blobs that belong to regular straight chains."""
    n = len(pts)
    keep = np.zeros(n, bool)
    if n < 3:
        return keep
    tree = cKDTree(pts)
    cos_min = np.cos(np.deg2rad(180.0 - p.max_turn_deg))  # angle a-b-c must be >= 180 - turn
    edges: list[tuple[int, int]] = []
    for i, nbrs in enumerate(tree.query_ball_point(pts, p.max_spacing)):
        nb = [j for j in nbrs if j != i and np.linalg.norm(pts[j] - pts[i]) >= p.min_spacing]
        if len(nb) < 2:
            continue
        v = pts[nb] - pts[i]
        d = np.linalg.norm(pts[nb] - pts[i], axis=1)
        v = v / d[:, None]
        cos = v @ v.T  # cos of angle between neighbour directions; ~ -1 when opposite
        ratio = np.maximum.outer(d, d) / np.minimum.outer(d, d)
        a_idx, b_idx = np.where(np.triu((cos <= cos_min) & (ratio <= p.max_gap_ratio), 1))
        for a, b in zip(a_idx, b_idx):
            keep[[i, nb[a], nb[b]]] = True
            edges += [(i, nb[a]), (i, nb[b])]
    if not edges:
        return keep
    e = np.array(edges)
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, labels = connected_components(g, directed=False)
    sizes = np.bincount(labels[keep], minlength=labels.max() + 1)
    return keep & (sizes[labels] >= p.min_chain)


def dedupe(pts: np.ndarray, radius: float) -> np.ndarray:
    """Merge detections closer than `radius` (from tile overlaps); keeps the first of each cluster."""
    if len(pts) == 0:
        return np.zeros(0, int)
    tree = cKDTree(pts)
    taken = np.zeros(len(pts), bool)
    out = []
    for i in range(len(pts)):
        if taken[i]:
            continue
        taken[tree.query_ball_point(pts[i], radius)] = True
        out.append(i)
    return np.array(out, int)


def detect_shafts(img: np.ndarray, bp: BlobParams = BlobParams(), cp: ChainParams = ChainParams(),
                  nodata: float | None = 0) -> tuple[np.ndarray, np.ndarray]:
    """Full baseline on one image. Returns (all_blobs (n,3), keep mask (n,))."""
    blobs = detect_blobs(normalise(img, nodata), bp)
    return blobs, chain_filter(blobs[:, :2], cp)


def run_window(src, col0: int, row0: int, width: int, height: int, bp: BlobParams, cp: ChainParams,
               tile: int = 1024, overlap: int = 64, nodata: float | None = 0) -> np.ndarray:
    """Baseline over a window of an open rasterio dataset, tiled to bound memory.

    Returns (n, 4) [row, col, sigma, kept] in full-raster pixel coords (pixel corners; +0.5 = centre).
    """
    from rasterio.windows import Window

    from khettara.data.tiling import tile_windows

    parts = []
    for win in tile_windows(width, height, tile, overlap):
        a = src.read(1, window=Window(col0 + win.col_off, row0 + win.row_off, win.width, win.height))
        b = detect_blobs(normalise(a, nodata), bp)
        b[:, 0] += row0 + win.row_off
        b[:, 1] += col0 + win.col_off
        parts.append(b)
    blobs = np.vstack(parts) if parts else np.zeros((0, 3))
    blobs = blobs[dedupe(blobs[:, :2], radius=1.5)]
    keep = chain_filter(blobs[:, :2], cp)  # whole window, so chains cross tile borders
    return np.column_stack([blobs, keep.astype(float)])
