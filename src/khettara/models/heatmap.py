"""Heatmap shaft detector: small U-Net on one panchromatic channel + peak extraction.

Targets are Gaussian bumps centred on annotated shafts (peak 1 at the shaft
pixel), trained with the penalty-reduced focal loss of CenterNet. Detections are
local maxima of the predicted heatmap above a threshold, refined to sub-pixel
by a 3x3 weighted centroid.

Coordinates follow the annotation convention: (row, col) in pixel-corner units,
so the centre of pixel (i, j) is (i + 0.5, j + 0.5).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from scipy.ndimage import maximum_filter
from torch import nn
from torch.nn import functional as F

from khettara.data.tiling import tile_offsets


# ------------------------------------------------------------------ targets

def gaussian_heatmap(shape: tuple[int, int], pts: np.ndarray, sigma: float) -> np.ndarray:
    """Max of Gaussians centred on pts (n, 2 [row, col]); exactly 1 at each shaft's pixel."""
    h, w = shape
    out = np.zeros(shape, np.float32)
    pts = np.asarray(pts, float).reshape(-1, 2)
    rad = int(np.ceil(3 * sigma))
    for r, c in pts:
        i, j = int(np.floor(r)), int(np.floor(c))
        if not (0 <= i < h and 0 <= j < w):
            continue
        r0, r1, c0, c1 = max(i - rad, 0), min(i + rad + 1, h), max(j - rad, 0), min(j + rad + 1, w)
        yy, xx = np.mgrid[r0:r1, c0:c1] + 0.5
        g = np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / (2 * sigma**2)).astype(np.float32)
        np.maximum(out[r0:r1, c0:c1], g, out=out[r0:r1, c0:c1])
        out[i, j] = 1.0
    return out


def focal_loss(logits: torch.Tensor, target: torch.Tensor, alpha: float = 2.0, beta: float = 4.0,
               mask: torch.Tensor | None = None) -> torch.Tensor:
    """CenterNet penalty-reduced focal loss, normalised by the number of shafts (min 1).

    `mask` (same shape, 1 = annotated) excludes unannotated pixels, e.g. outside a non-rectangular window.
    """
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    m = torch.ones_like(target) if mask is None else mask
    pos = target.eq(1).float() * m
    pos_l = -((1 - p) ** alpha) * torch.log(p) * pos
    neg_l = -((1 - target) ** beta) * (p**alpha) * torch.log(1 - p) * (1 - target.eq(1).float()) * m
    return (pos_l.sum() + neg_l.sum()) / pos.sum().clamp(min=1.0)


# ------------------------------------------------------------------ model

def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class UNetSmall(nn.Module):
    """U-Net with `depth` poolings; input (B, 1, H, W) with H, W divisible by 2**depth; output logits (B, 1, H, W)."""

    def __init__(self, base: int = 16, depth: int = 3, prior: float = 0.01) -> None:
        super().__init__()
        ch = [base * 2**k for k in range(depth + 1)]
        self.down = nn.ModuleList([_block(1, ch[0])] + [_block(ch[k - 1], ch[k]) for k in range(1, depth + 1)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[k], ch[k - 1], 2, stride=2) for k in range(depth, 0, -1)])
        self.dec = nn.ModuleList([_block(2 * ch[k - 1], ch[k - 1]) for k in range(depth, 0, -1)])
        self.head = nn.Conv2d(ch[0], 1, 1)
        nn.init.constant_(self.head.bias, float(np.log(prior / (1 - prior))))  # start near-empty heatmap
        self.depth = depth

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for k, blk in enumerate(self.down):
            x = blk(x if k == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for up, dec, s in zip(self.up, self.dec, reversed(skips[:-1])):
            x = dec(torch.cat([up(x), s], 1))
        return self.head(x)


# ------------------------------------------------------------------ inference

def predict_heatmap(fn: Callable[[np.ndarray], np.ndarray], img: np.ndarray, tile: int = 256,
                    margin: int = 32) -> np.ndarray:
    """Run `fn` (array (h, w) -> probability array (h, w)) over `img` in overlapping tiles.

    Each tile contributes only its central part (`margin` px trimmed on inner edges), so the
    stitched map has no seams and maps 1:1 onto `img` pixels. Every call gets a full
    tile x tile array (images smaller than a tile are reflect-padded), so `tile` only has to
    suit the model (divisible by 2**depth for the U-Net).
    """
    h, w = img.shape
    ph, pw = max(tile - h, 0), max(tile - w, 0)
    a = np.pad(img, ((0, ph), (0, pw)), mode="reflect") if ph or pw else img
    H, W = a.shape
    out = np.zeros((H, W), np.float32)
    rows, cols = tile_offsets(H, tile, 2 * margin), tile_offsets(W, tile, 2 * margin)
    for r in rows:
        for c in cols:
            p = fn(a[r:r + tile, c:c + tile])
            # keep [lo, hi) of this tile: trim margins except at the image border
            r_lo = 0 if r == rows[0] else margin
            c_lo = 0 if c == cols[0] else margin
            r_hi = tile if r == rows[-1] else tile - margin
            c_hi = tile if c == cols[-1] else tile - margin
            out[r + r_lo:r + r_hi, c + c_lo:c + c_hi] = p[r_lo:r_hi, c_lo:c_hi]
    return out[:h, :w]


def torch_predictor(model: nn.Module, device: str = "cpu") -> Callable[[np.ndarray], np.ndarray]:
    """Wrap a model as array -> probability array for `predict_heatmap`."""
    model.eval()

    @torch.no_grad()
    def fn(a: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(a, np.float32))[None, None].to(device)
        return torch.sigmoid(model(x))[0, 0].cpu().numpy()

    return fn


def extract_peaks(heat: np.ndarray, threshold: float, min_dist: int = 2) -> np.ndarray:
    """Local maxima above threshold -> (n, 3) [row, col, score], sub-pixel via 3x3 weighted centroid.

    `min_dist` is the NMS radius in pixels (maxima closer than this are suppressed).
    """
    mx = maximum_filter(heat, size=2 * min_dist + 1, mode="constant", cval=-np.inf)
    ii, jj = np.nonzero((heat == mx) & (heat >= threshold))
    if len(ii) == 0:
        return np.zeros((0, 3))
    pad = np.pad(heat, 1, mode="edge")
    dy, dx = np.mgrid[-1:2, -1:2]
    rows, cols = np.empty(len(ii)), np.empty(len(ii))
    for k, (i, j) in enumerate(zip(ii, jj)):
        win = pad[i:i + 3, j:j + 3]
        wgt = np.clip(win - win.min(), 0, None)
        s = wgt.sum()
        oy, ox = ((wgt * dy).sum() / s, (wgt * dx).sum() / s) if s > 0 else (0.0, 0.0)
        rows[k], cols[k] = i + 0.5 + oy, j + 0.5 + ox
    return np.column_stack([rows, cols, heat[ii, jj]])
