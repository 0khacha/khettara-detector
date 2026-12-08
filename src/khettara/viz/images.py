"""Drawing helpers for the README images and figures (PIL only, map coordinates in metres)."""

from __future__ import annotations

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

FONT = ImageFont.load_default(size=15)   # Pillow's built-in scalable font: same glyphs on every system
FONT_BOLD = ImageFont.load_default(size=17)


def grey(path, b, n: int, h: int | None = None) -> Image.Image:
    """Single-band raster over bounds b = (x0, y0, x1, y1), n x h pixels, 1-99.5 % stretch, as RGB."""
    h = h or n
    with rasterio.open(path) as r:
        a = r.read(1, window=from_bounds(*b, r.transform), out_shape=(h, n), boundless=True, fill_value=0,
                   resampling=Resampling.bilinear).astype(float)
    v = a[a > 0]
    lo, hi = np.percentile(v, 1), np.percentile(v, 99.5)
    return Image.fromarray((np.clip((a - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8)).convert("RGB")


def rgb(path, b, n: int) -> Image.Image:
    with rasterio.open(path) as r:
        a = r.read([1, 2, 3], window=from_bounds(*b, r.transform), out_shape=(3, n, n), boundless=True, fill_value=0,
                   resampling=Resampling.bilinear).astype(float)
    lo, hi = np.percentile(a, 1), np.percentile(a, 99.5)
    return Image.fromarray((np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8).transpose(1, 2, 0))


def mapper(b, width: int):
    """Map (x, y) in metres to image pixels for bounds b drawn `width` pixels wide (north up)."""
    s = width / (b[2] - b[0])
    return lambda x, y: ((x - b[0]) * s, (b[3] - y) * s)


def draw_lines(img, b, geoms, col, width: int = 2):
    d, f = ImageDraw.Draw(img), mapper(b, img.width)
    for g in geoms:
        for p in getattr(g, "geoms", [g]):
            if not p.is_empty and p.length:
                d.line([f(*c) for c in p.coords], fill=col, width=width)
    return img


def draw_points(img, b, pts, r: int = 5):
    d, f = ImageDraw.Draw(img), mapper(b, img.width)
    for x, y, col in pts:
        X, Y = f(x, y)
        d.ellipse([X - r, Y - r, X + r, Y + r], outline=col, width=2)
    return img


def scale_px(img_width: int, b, metres: float) -> float:
    """Length in image pixels of `metres` on the ground."""
    return metres * img_width / (b[2] - b[0])


def scalebar(img, b, metres: float, label: str | None = None):
    """Black bar of `metres` (with end ticks) on a white box, label above it, bottom-left corner."""
    d = ImageDraw.Draw(img)
    px = scale_px(img.width, b, metres)
    label = label or f"{metres:g} m"
    tw = d.textlength(label, font=FONT)
    x0, y = 14, img.height - 14
    d.rectangle([x0 - 8, y - 30, x0 + max(px, tw) + 8, y + 6], fill=(255, 255, 255))
    d.line([x0, y, x0 + px, y], fill=(0, 0, 0), width=3)
    for x in (x0, x0 + px):
        d.line([x, y - 6, x, y + 2], fill=(0, 0, 0), width=2)
    d.text((x0, y - 28), label, font=FONT, fill=(0, 0, 0))
    return img


def grid(panels, cols: int, pad: int = 8):
    w, h = panels[0].size
    rows = (len(panels) + cols - 1) // cols
    out = Image.new("RGB", (cols * w + (cols - 1) * pad, rows * h + (rows - 1) * pad), (255, 255, 255))
    for i, p in enumerate(panels):
        out.paste(p, ((i % cols) * (w + pad), (i // cols) * (h + pad)))
    return out


def save(img, path) -> None:
    """Palette PNG (256 colours, no text metadata): keeps each image well under 1 MB."""
    img.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT).save(path, optimize=True)


def header(img, text: str, items=(), kind: str = "circle"):
    """New image with a white band above `img` holding the title and an optional legend (nothing drawn over the data)."""
    d0 = ImageDraw.Draw(img)
    rows = [items[i:i + 3] for i in range(0, len(items), 3)]
    h = 26 + 22 * len(rows) + (4 if rows else 0)
    out = Image.new("RGB", (img.width, img.height + h), (255, 255, 255))
    out.paste(img, (0, h))
    d = ImageDraw.Draw(out)
    d.text((6, 4), text, font=FONT, fill=(0, 0, 0))
    for r, row in enumerate(rows):
        x, yy = 8, 26 + 22 * r + 9
        for t, col in row:
            if kind == "circle":
                d.ellipse([x + 4, yy - 6, x + 16, yy + 6], outline=col, width=3)
            else:
                d.line([x, yy, x + 28, yy], fill=col, width=4)
            d.text((x + 34, yy - 9), t, font=FONT, fill=(0, 0, 0))
            x += 34 + d0.textlength(t, font=FONT) + 24
    return out
