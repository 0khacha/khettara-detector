"""Proposal v2: cut khettara zones into sections (blocks) separated by buffers, one fold per section.

  python scripts/propose_zone_blocks.py --config configs/splits_hexagon.yaml

Each zone polygon (zones.geojson) is cut along x into `n_sections` equal sections with `buffer_m` gaps;
section k -> fold k (so every fold has khettaras). Zone windows = section ∩ zone, split so no side exceeds
window_max_m. Writes layers `zones`, `blocks` (sections), `buffers`, `zone_windows` and a PNG overview.
Random windows and the test block are drawn later (seed in config), before any result.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import yaml
from PIL import Image, ImageDraw, ImageFont
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from shapely.geometry import box


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text(encoding="utf-8"))
    zc, crs = cfg["zones"], cfg["crs"]
    zones = gpd.read_file(zc["geojson"]).to_crs(crs)
    blocks, buffers, wins = [], [], []
    for z in zones.itertuples():
        x0, y0, x1, y1 = z.geometry.bounds
        n, buf = int(getattr(z, "n_sections", None) or zc["n_sections"]), zc["buffer_m"]
        folds = getattr(z, "folds", None)
        folds = list(folds) if folds is not None and len(folds) == n else list(range(n))
        w = (x1 - x0 - (n - 1) * buf) / n
        for k in range(n):
            sx0 = x0 + k * (w + buf)
            sec = z.geometry.intersection(box(sx0, y0 - 1, sx0 + w, y1 + 1))
            blocks.append({"block_id": f"{z.zone_id}-s{k}", "zone_id": z.zone_id, "fold": int(folds[k]), "width_m": round(w),
                           "geometry": sec})
            if k < n - 1:
                buffers.append({"zone_id": z.zone_id, "geometry": z.geometry.intersection(
                    box(sx0 + w, y0 - 1, sx0 + w + buf, y1 + 1))})
            # windows: split the section's bounding box into <= window_max_m pieces, keep the part inside the zone
            bx0, by0, bx1, by1 = sec.bounds
            nx = int(np.ceil((bx1 - bx0) / zc["window_max_m"]))
            ny = int(np.ceil((by1 - by0) / zc["window_max_m"]))
            xs, ys = np.linspace(bx0, bx1, nx + 1), np.linspace(by0, by1, ny + 1)
            for i in range(nx):
                for j in range(ny):
                    g = sec.intersection(box(xs[i], ys[j], xs[i + 1], ys[j + 1]))
                    if g.area > 0.05 * zc["window_max_m"] ** 2:
                        wins.append({"window_id": f"h{int(folds[k])}_{len(wins):03d}", "block_id": f"{z.zone_id}-s{k}",
                                     "fold": int(folds[k]),
                                     "selection": "zone", "zone_id": z.zone_id, "area_km2": round(g.area / 1e6, 2),
                                     "geometry": g})
    out = Path(cfg["output_v2"]["gpkg"])
    out.parent.mkdir(parents=True, exist_ok=True)
    zones.to_file(out, layer="zones")
    gpd.GeoDataFrame(blocks, crs=crs).to_file(out, layer="blocks")
    gpd.GeoDataFrame(buffers, crs=crs).to_file(out, layer="buffers")
    wg = gpd.GeoDataFrame(wins, crs=crs)
    wg.to_file(out, layer="zone_windows")
    for b in blocks:
        print(f"  {b['block_id']}: fold {b['fold']}, {b['width_m']} m wide, {b['geometry'].area / 1e6:.2f} km2")
    print(f"{len(zones)} zone(s); {zc['buffer_m']} m buffers; {len(wg)} zone windows "
          f"({wg.area.sum() / 1e6:.1f} km2); per fold: {wg.assign(a=wg.area / 1e6).groupby('fold').a.sum().round(2).to_dict()} km2 -> {out}")

    # PNG
    X0, Y0, X1, Y1 = zones.total_bounds + np.array([-1500, -1200, 1500, 1200])
    res = 3.0
    W, H = int((X1 - X0) / res), int((Y1 - Y0) / res)
    img = np.zeros((H, W))
    for p in cfg["rasters"]:
        with rasterio.open(p) as r:
            a = r.read(1, window=from_bounds(X0, Y0, X1, Y1, r.transform), out_shape=(H, W), boundless=True,
                       fill_value=0, resampling=Resampling.average).astype(float)
            img = np.where(a > 0, a, img)
    v = img[img > 0]
    g8 = (np.clip((img - np.percentile(v, 1)) / (np.percentile(v, 99) - np.percentile(v, 1)), 0, 1) * 255).astype(np.uint8)
    im = Image.fromarray(g8).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    px = lambda c: [((x - X0) / res, (Y1 - y) / res) for x, y in c]
    font = ImageFont.truetype("arialbd.ttf", 20)
    for b in buffers:
        if not b["geometry"].is_empty:
            d.polygon(px(b["geometry"].exterior.coords), fill=(255, 220, 0, 110))
    for b in blocks:
        d.polygon(px(b["geometry"].exterior.coords), outline=(255, 220, 0, 255), width=3)
        c = b["geometry"].centroid
        d.text(px([(c.x, c.y)])[0], f"{b['block_id']} (pli {b['fold']})", fill=(255, 220, 0, 255), font=font)
    for wn in wins:
        d.polygon(px(wn["geometry"].exterior.coords), outline=(255, 40, 40, 255), width=1)
    for z in zones.itertuples():
        d.line(px(z.geometry.exterior.coords), fill=(0, 200, 255, 255), width=2)
    fin = Image.alpha_composite(im, ov).convert("RGB")
    cap = Image.new("RGB", (fin.width, 28), (255, 255, 255))
    ImageDraw.Draw(cap).text((8, 5), f"{cfg['frame_id']} HEXAGON 1980 - proposal v4: zones (cyan), sections = folds "
                             f"(yellow), buffers {buf} m (shaded), zone windows (red). EPSG:32630, north up, {res:.0f} m/px",
                             fill=(0, 0, 0), font=ImageFont.truetype("arial.ttf", 14))
    f2 = Image.new("RGB", (fin.width, fin.height + 28), (255, 255, 255))
    f2.paste(fin, (0, 0))
    f2.paste(cap, (0, fin.height))
    f2.save(cfg["output_v2"]["png"])
    print(f"-> {cfg['output_v2']['png']}")


if __name__ == "__main__":
    main()
