"""Propose map-based spatial blocks and candidate annotation windows for a georeferenced frame.

  python scripts/propose_splits_map.py --config configs/splits_hexagon.yaml [--flag x,y ...]

Bands of equal width across the AOI (cut along x) separated by buffers; candidate windows tile each
band (never a buffer) with squares of windows.size_m, kept if >= min_valid_frac covered by the rasters.
`--flag x,y` marks candidates containing a point where lines were seen (map coords). Writes a GeoPackage
(layers `blocks`, `buffers`, `candidates`) and a PNG overview with candidate ids. Nothing is final:
zone windows, random windows and the test block are fixed later (see config).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import yaml
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from shapely.geometry import Point, box

from khettara.data.aoi import load_aoi


def coverage(rasters: list[str], b: tuple[float, float, float, float]) -> float:
    """Share of the box covered by valid pixels of any raster (read at 30 m)."""
    n = 50
    cov = np.zeros((n, n), bool)
    for p in rasters:
        with rasterio.open(p) as r:
            w = from_bounds(*b, r.transform)
            a = r.read(1, window=w, out_shape=(n, n), boundless=True, fill_value=0, resampling=Resampling.nearest)
            cov |= a > 0
    return float(cov.mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--flag", nargs="*", default=[], help="x,y map points where lines were seen")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    crs, bc, wc = cfg["crs"], cfg["blocks"], cfg["windows"]
    x0, y0, x1, y1 = load_aoi(cfg["aoi_file"], cfg["aoi_name"], crs=crs).bounds
    nb, buf, S = bc["n_bands"], bc["buffer_m"], wc["size_m"]
    bw = (x1 - x0 - (nb - 1) * buf) / nb
    blocks, buffers, cands = [], [], []
    flags = [Point(*map(float, f.split(","))) for f in args.flag]
    for k in range(nb):
        bx0 = x0 + k * (bw + buf)
        bx1 = bx0 + bw
        blocks.append({"block_id": f"B{k}", "fold": k, "geometry": box(bx0, y0, bx1, y1)})
        if k < nb - 1:
            buffers.append({"geometry": box(bx1, y0, bx1 + buf, y1)})
        nx, ny = int(bw // S), int((y1 - y0) // S)
        ox, oy = bx0 + (bw - nx * S) / 2, y0 + ((y1 - y0) - ny * S) / 2
        for i in range(nx):
            for j in range(ny):
                g = box(ox + i * S, oy + j * S, ox + (i + 1) * S, oy + (j + 1) * S)
                cv = coverage(cfg["rasters"], g.bounds)
                if cv >= wc["min_valid_frac"]:
                    cands.append({"cand_id": f"B{k}-{i}{chr(65 + ny - 1 - j)}", "block_id": f"B{k}", "fold": k,
                                  "coverage": round(cv, 3), "lines_seen": any(g.contains(f) for f in flags),
                                  "geometry": g})
    out = Path(cfg["output"]["proposal_gpkg"])
    out.parent.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame(blocks, crs=crs).to_file(out, layer="blocks")
    gpd.GeoDataFrame(buffers, crs=crs).to_file(out, layer="buffers")
    cg = gpd.GeoDataFrame(cands, crs=crs)
    cg.to_file(out, layer="candidates")
    print(f"{nb} bands of {bw:.0f} m (+{buf} m buffers); {len(cg)} candidate windows "
          f"({int(cg.lines_seen.sum())} flagged) -> {out}")

    # PNG overview (Pillow): rasters at ~15 m with blocks, buffers and candidate ids
    from PIL import Image, ImageDraw, ImageFont

    res = 15.0
    W, H = int((x1 - x0) / res), int((y1 - y0) / res)
    img = np.zeros((H, W))
    for p in cfg["rasters"]:
        with rasterio.open(p) as r:
            a = r.read(1, window=from_bounds(x0, y0, x1, y1, r.transform), out_shape=(H, W), boundless=True,
                       fill_value=0, resampling=Resampling.average).astype(float)
            img = np.where(a > 0, a, img)
    v = img[img > 0]
    lo, hi = np.percentile(v, 2), np.percentile(v, 98)
    g8 = (np.clip((img - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    im = Image.fromarray(g8).convert("RGB")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    px = lambda x, y: ((x - x0) / res, (y1 - y) / res)
    try:
        font, big = ImageFont.truetype("arial.ttf", 11), ImageFont.truetype("arialbd.ttf", 26)
    except OSError:
        font = big = ImageFont.load_default()
    for b in buffers:
        bb = b["geometry"].bounds
        d.rectangle([px(bb[0], bb[3]), px(bb[2], bb[1])], fill=(255, 220, 0, 80))
    for c in cands:
        bb = c["geometry"].bounds
        col = (255, 40, 40, 255) if c["lines_seen"] else (0, 220, 255, 200)
        d.rectangle([px(bb[0], bb[3]), px(bb[2], bb[1])], outline=col, width=3 if c["lines_seen"] else 1)
        d.text(np.add(px(bb[0], bb[3]), (4, 3)), c["cand_id"], fill=col, font=font)
    for b in blocks:
        bb = b["geometry"].bounds
        d.rectangle([px(bb[0], bb[3]), px(bb[2], bb[1])], outline=(255, 220, 0, 255), width=3)
        d.text(np.add(px(bb[0], bb[3]), (8, 8)), b["block_id"], fill=(255, 220, 0, 255), font=big)
    out_im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
    cap = Image.new("RGB", (out_im.width, 30), (255, 255, 255))
    ImageDraw.Draw(cap).text((8, 7), f"{cfg['frame_id']} (HEXAGON 1980), {cfg['aoi_name']}: bands B0-B{nb - 1} "
                             f"(yellow), buffers (shaded), candidate windows {S:.0f} m (cyan; red = lines seen). "
                             f"EPSG:32630, north up, {res:.0f} m/px", fill=(0, 0, 0), font=font)
    fin = Image.new("RGB", (out_im.width, out_im.height + 30), (255, 255, 255))
    fin.paste(out_im, (0, 0))
    fin.paste(cap, (0, out_im.height))
    png = Path(cfg["output"]["proposal_png"])
    fin.save(png)
    print(f"-> {png}")


if __name__ == "__main__":
    main()
