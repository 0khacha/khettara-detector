"""Images of the annotation guide (docs/img/annotation/), from the raw scans; crops in configs/figures.yaml.

  python scripts/make_guide_images.py --out docs/img/annotation

pos_lines.png, pos_closeup.png, hard_faint.png, neg_oasis.png, neg_wadi_trees.png
    CORONA 1970 crops of the raw scan (frame pixel space), enlarged by nearest neighbour.
hexagon_dark_dots.png
    Four 250 m squares of HEXAGON 1980 (A022 e, georeferenced, 1 m) with dark dots of different arrangements.
Imagery credit: USGS EROS (declassified CORONA / HEXAGON).
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import rasterio
import yaml
from PIL import Image, ImageDraw
from pyproj import Transformer

from khettara.viz.images import FONT, FONT_BOLD, grey, save, scalebar

STRIPS = "data/annotations/DS1110-2221DF004/strip_*.vrt"
HEX_A022E = "data/interim/hexagon_georef/D3C1216-100126A022_e.tif"
SIDE_M, PANEL_PX = 250, 500


def corona_crop(c) -> Image.Image:
    path = sorted(glob.glob(STRIPS))[c["strip_idx"]]
    with rasterio.open(path) as r:
        a = r.read(1, window=((c["row"], c["row"] + c["h"]), (c["col"], c["col"] + c["w"]))).astype(float)
    lo, hi = np.percentile(a, c["stretch"])
    g = (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(g).resize((c["w"] * c["zoom"], c["h"] * c["zoom"]), Image.NEAREST)


def hexagon_panels(items) -> Image.Image:
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32630", always_xy=True)
    pad, text_h = 10, 70
    out = Image.new("RGB", (len(items) * PANEL_PX + (len(items) - 1) * pad, PANEL_PX + text_h + 26), (255, 255, 255))
    d = ImageDraw.Draw(out)
    for i, it in enumerate(items):
        x, y = to_utm.transform(it["lon"], it["lat"])
        b = (x - SIDE_M / 2, y - SIDE_M / 2, x + SIDE_M / 2, y + SIDE_M / 2)
        x0 = i * (PANEL_PX + pad)
        out.paste(scalebar(grey(HEX_A022E, b, PANEL_PX), b, 50), (x0, 0))
        d.text((x0 + 4, PANEL_PX + 6), f"{it['label']}.", font=FONT_BOLD, fill=(0, 0, 0))
        d.text((x0 + 26, PANEL_PX + 7), it["text"], font=FONT, fill=(0, 0, 0))
        d.text((x0 + 4, PANEL_PX + 32), f"{it['lat']:.4f} N, {-it['lon']:.4f} W; {SIDE_M} x {SIDE_M} m",
               font=FONT, fill=(90, 90, 90))
    d.text((4, PANEL_PX + text_h + 4), "HEXAGON D3C1216-100126A022 segment e (KH-9, 1980-07-02), EPSG:32630. "
           "Credit: USGS EROS, declassified imagery.", font=FONT, fill=(90, 90, 90))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/img/annotation")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    fc = yaml.safe_load(Path("configs/figures.yaml").read_text(encoding="utf-8"))
    for name, c in fc["guide_corona"].items():
        corona_crop(c).save(out / f"{name}.png", optimize=True)
    save(hexagon_panels(fc["guide_hexagon"]), out / "hexagon_dark_dots.png")
    for p in sorted(out.glob("*.png")):
        print(p.name, f"{p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
