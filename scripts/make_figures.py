"""Result figures (PNG) from the pipeline outputs; extents in configs/figures.yaml.

  python scripts/make_figures.py --out docs/img/figures

fig_jorf_1970_1980.png  CORONA 1970 vs HEXAGON 1980 at Jorf (images on top, lines drawn on each date below).
fig_jorf_overview.png   Compared Jorf windows: 1970 lines with / without a 1980 line within the comparison buffer
                        (the comparison's own layers), 1980 line pieces > 50 m with no 1970 line.
fig_todgha_zt1.png      HEXAGON 1980 at Todgha zt1 with the 1970 shafts (matched in 1980 / not found).
fig_s2_jorf.png         Sentinel-2 2026 (true colour) at Jorf z1 with the 1970 line segments by indicator class.
Imagery credits: USGS EROS (declassified CORONA / HEXAGON); contains modified Copernicus Sentinel data 2026.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import rasterio
import yaml
from PIL import Image
from shapely.geometry import box

from khettara.viz.images import draw_lines, draw_points, grey, grid, header, rgb, save, scalebar

CORONA_C = "data/interim/corona_georef/DS1110-2221DF004_c.tif"
HEX_A021C = "data/interim/hexagon_georef/D3C1216-100126A021_c.tif"
HEX_A022E = "data/interim/hexagon_georef/D3C1216-100126A022_e.tif"
S2_TCI = "data/interim/sentinel2/T30RUV_20261009_TCI_clip.tif"
JORF = "data/processed/change/jorf_1970_1980.gpkg"
JORF80 = "data/annotations/D3C1216-100126A021_jorf1980.gpkg"
TODGHA = "data/processed/change/todgha_1970_1980.gpkg"
S2SEG = "data/processed/change/DS1110-2221DF004_change_s2.gpkg"


def bounds(c):
    cx, cy, h = c
    return (cx - h, cy - h, cx + h, cy + h)


def fig_jorf_pair(out, fc):
    b, n = bounds(fc["jorf_pair"]), 600
    bb = box(*b)
    l70 = gpd.read_file(JORF, layer="early_lines")
    l80 = gpd.read_file(JORF80, layer="khettaras")
    c, h = grey(CORONA_C, b, n), grey(HEX_A021C, b, n)
    clip = lambda g: [x.intersection(bb) for x in g.geometry if x.intersects(bb)]
    panels = [header(scalebar(c.copy(), b, 100), "CORONA 1970-06-03"), header(scalebar(h.copy(), b, 100), "HEXAGON 1980-07-02"),
              header(scalebar(draw_lines(c.copy(), b, clip(l70), (255, 190, 0), 3), b, 100), "lines drawn on 1970"),
              header(scalebar(draw_lines(h.copy(), b, clip(l80), (0, 200, 255), 3), b, 100), "lines drawn on 1980")]
    save(grid(panels, 2), out / "fig_jorf_1970_1980.png")


def fig_jorf_overview(out, fc):
    areas = gpd.read_file(JORF, layer="areas")
    el = gpd.read_file(JORF, layer="early_lines")
    red = gpd.read_file(JORF, layer="early_without_late")
    lo = gpd.read_file(JORF, layer="late_only_lines")
    x0, y0, x1, y1 = areas.total_bounds
    b = (x0 - 300, y0 - 300, x1 + 300, y1 + 300)
    n = 1400
    img = Image.new("RGB", (n, int(round(n * (b[3] - b[1]) / (b[2] - b[0])))), (255, 255, 255))
    draw_lines(img, b, [a.exterior for a in areas.geometry], (150, 150, 150), 1)
    draw_lines(img, b, lo.geometry, (200, 0, 200), 2)
    draw_lines(img, b, el.geometry, (0, 150, 0), 2)
    draw_lines(img, b, red.geometry, (230, 0, 0), 5)
    img = header(scalebar(img, b, 2000, "2 km"), "Jorf, compared windows 1970 / 1980",
                 [("1970 line, 1980 line within the buffer", (0, 150, 0)), ("1970 line, no 1980 line drawn", (230, 0, 0)),
                  ("1980 line, no 1970 line (pieces > 50 m)", (200, 0, 200)), ("compared window", (150, 150, 150))],
                 kind="line")
    save(img, out / "fig_jorf_overview.png")


def fig_todgha(out, fc):
    b, n = bounds(fc["todgha_zt1"]), 700
    s = gpd.read_file(TODGHA, layer="shafts")
    s = s[(s.date == "1970 CORONA") & s.within(box(*b))]
    col = {"persisting": (0, 220, 0), "early_only": (255, 0, 0)}
    h = grey(HEX_A022E, b, n)
    pts = [(p.x, p.y, col[c]) for p, c in zip(s.geometry, s["class"])]
    a = header(scalebar(draw_points(h.copy(), b, pts, 4), b, 100), "1970 shafts on HEXAGON 1980",
               [("1980 shaft within 10 m", col["persisting"]), ("no 1980 shaft within 10 m", col["early_only"])])
    r = header(scalebar(h, b, 100), "HEXAGON 1980-07-02, Todgha zt1", [("", (255, 255, 255))])
    save(grid([r, a], 2), out / "fig_todgha_zt1.png")


def fig_s2(out, fc):
    seg = gpd.read_file(S2SEG, layer="segments")
    b, n = bounds(fc["s2_jorf"]), 800
    with rasterio.open(S2_TCI) as r:
        seg = seg.to_crs(r.crs)
    img = rgb(S2_TCI, b, n)
    raw = img.copy()
    col = {"visible": (0, 255, 0), "not_visible": (255, 60, 60), "under_vegetation": (0, 160, 255), "no_data": (255, 255, 255)}
    unknown = set(seg["class"]) - set(col)
    if unknown:
        raise SystemExit(f"segment classes without a colour: {unknown}")
    for k, c in col.items():
        draw_lines(img, b, seg[(seg["class"] == k) & seg.intersects(box(*b))].geometry, c, 3)
    present = [k for k in col if ((seg["class"] == k) & seg.intersects(box(*b))).any()]
    img = header(scalebar(img, b, 500), "1970 line segments, Sentinel-2 indicator",
                 [(k.replace("_", " "), col[k]) for k in present], kind="line")
    raw = header(scalebar(raw, b, 500), "Sentinel-2 2026-10-09, true colour", [("", (255, 255, 255))], kind="line")
    save(grid([raw, img], 2), out / "fig_s2_jorf.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/img/figures")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    fc = yaml.safe_load(Path("configs/figures.yaml").read_text(encoding="utf-8"))
    for f in (fig_jorf_pair, fig_jorf_overview, fig_todgha, fig_s2):
        f(out, fc)
        print(f.__name__, "ok")


if __name__ == "__main__":
    main()
