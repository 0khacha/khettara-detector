"""README images (PNG, < 1 MB each), drawn from the annotations, the pipeline outputs and results/results.json.

  python scripts/make_readme_images.py --out docs/img

change_1970_1980.png      Jorf: CORONA 1970 vs HEXAGON 1980 (banner); 1970 lines green if a 1980 line lies within the
                          comparison buffer, red stretches = the comparison's `early_without_late` pieces.
corona_annotations.png    Jorf (region B): CORONA 1970 with the annotated shafts and lines.
model_detections.png      Same square: out-of-fold U-Net detections as true positives, false positives and missed
                          shafts, matched exactly as in the scoring (whole unit, tolerance in scan pixels).
flow_directions.png       Jorf: annotated 1970 lines oriented head -> mouth from the Copernicus DEM, over a hillshade.
hexagon_todgha_rings.png  Lower Todgha zt2: ring-shaped shaft mounds on HEXAGON 1980 with the annotated shafts.
key_numbers.png           Table of the key results, filled from results/results.json.
Every count written on an image is checked against results/results.json; the script stops on any difference.
Extents: configs/figures.yaml. Imagery credits: USGS EROS (declassified CORONA / HEXAGON); Copernicus DEM.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import yaml
from PIL import Image, ImageDraw
from rasterio.windows import from_bounds
from shapely.geometry import LineString, box

sys.path.insert(0, str(Path(__file__).parent))
from build_results import GCP_SETS, _tps, render  # noqa: E402

from khettara.change.compare import densify  # noqa: E402
from khettara.data.annotations import STRIP_STRIDE, window_points  # noqa: E402
from khettara.data.splits import load_scoring_units  # noqa: E402
from khettara.eval.metrics import match_points  # noqa: E402
from khettara.viz.images import (FONT, FONT_BOLD, draw_lines, draw_points, grey, grid, header,  # noqa: E402
                                 mapper, save, scalebar)

CORONA_C = "data/interim/corona_georef/DS1110-2221DF004_c.tif"
HEX_A021C = "data/interim/hexagon_georef/D3C1216-100126A021_c.tif"
HEX_A022E = "data/interim/hexagon_georef/D3C1216-100126A022_e.tif"
JORF = "data/processed/change/jorf_1970_1980.gpkg"
JORF80 = "data/annotations/D3C1216-100126A021_jorf1980.gpkg"
ANN_1970 = "data/annotations/DS1110-2221DF004.gpkg"
ANN_TODGHA = "data/annotations/D3C1216-100126A022.gpkg"
LINES_OR = "data/processed/lines/DS1110-2221DF004_khettaras_oriented.gpkg"
DEM = "data/interim/dem/copernicus_glo30_pilot_jorf_utm30.tif"
STRIP_C = 1

KEY_ROWS = [  # (result, value) templates; every number is a placeholder filled from results/results.json
    ("Shaft detection, CORONA 1970, Jorf test band ({{detection.test.n_ref:,}} shafts)",
     "F1 {{detection.test.unet_5m.F1:.3f}} at 5 m (CI {{detection.test.unet_5m.F1_ci95.0:.2f}}-{{detection.test.unet_5m.F1_ci95.1:.2f}}); "
     "baseline {{detection.test.baseline_5m.F1:.3f}}"),
    ("Lines from detected shafts, held-out test band",
     "{{lines.test_heldout.10m.n_recovered}} of {{lines.test_heldout.10m.n_ref}} khettaras recovered; length F1 {{lines.test_heldout.10m.length_F1:.3f}} at 10 m"),
    ("Preliminary transfer to HEXAGON 1980, Todgha: mean over folds, scored on hand labels",
     "F1 {{hexagon.pseudo.pseudo_trained_on_manual.mean_F1:.2f}} at 5 m (CI {{hexagon.pseudo.pseudo_trained_on_manual.mean_ci95.0:.2f}}-"
     "{{hexagon.pseudo.pseudo_trained_on_manual.mean_ci95.1:.2f}}; across folds {{hexagon.pseudo.pseudo_trained_on_manual.mean_ci95_t.0:.2f}}-"
     "{{hexagon.pseudo.pseudo_trained_on_manual.mean_ci95_t.1:.2f}})"),
    ("Jorf 1970 -> 1980: 1970 line length with a 1980 line within {{params.line_buffer_m}} m",
     "{{change.jorf.lines.share_with_late:.1%}} of {{change.jorf.lines.early_km}} km"),
    ("Todgha 1970 -> 1980: 1970 line length with no 1980 line",
     "{{change.todgha.lines.share_without_late:.1%}} of {{change.todgha.lines.early_km}} km"),
    ("Sentinel-2 2026, Jorf: 1970 line length visible (shifted controls)",
     "{{s2.jorf.visible_share:.1%}} ({{s2.jorf.control_visible_share:.1%}})"),
    ("Sentinel-2 2026, vegetated share: Jorf area / Todgha zones",
     "{{landcover.jorf.study_area.vegetated:.1%}} / {{landcover.todgha.study_area.vegetated:.1%}}"),
]


def check(name: str, drawn, expected) -> None:
    if drawn != expected:
        raise SystemExit(f"{name}: drawn {drawn} != results.json {expected}")


def bounds(c):
    cx, cy, h = c
    return (cx - h, cy - h, cx + h, cy + h)


def img_change(out, res, fc):
    b = bounds(fc["change_banner"])
    bb, n = box(*b), 560
    el = gpd.read_file(JORF, layer="early_lines")
    red = gpd.read_file(JORF, layer="early_without_late")
    red = [g.intersection(bb) for g in red.geometry if g.intersects(bb)]
    check("banner red pieces (m)", [round(g.length) for g in red if g.length > 0], res["figures"]["change_banner"]["red_pieces_m"])
    l80 = gpd.read_file(JORF80, layer="khettaras")
    c, h = grey(CORONA_C, b, n), grey(HEX_A021C, b, n)
    draw_lines(c, b, [g.intersection(bb) for g in el.geometry if g.intersects(bb)], (0, 220, 0), 3)
    draw_lines(c, b, red, (255, 0, 0), 5)
    draw_lines(h, b, [g.intersection(bb) for g in l80.geometry if g.intersects(bb)], (0, 200, 255), 3)
    buf = res["params"]["line_buffer_m"]
    c = header(scalebar(c, b, 100), "CORONA 1970-06-03, 1970 lines",
               [(f"1980 line within {buf} m", (0, 220, 0)), ("no 1980 line drawn", (255, 0, 0))], kind="line")
    h = header(scalebar(h, b, 100), "HEXAGON 1980-07-02, 1980 lines", [("1980 line", (0, 200, 255))], kind="line")
    save(grid([c, h], 2), out / "change_1970_1980.png")


def unit_b(res, fc):
    hc = yaml.safe_load(Path("configs/heatmap.yaml").read_text(encoding="utf-8"))
    scfg = yaml.safe_load(Path(hc["splits_config"]).read_text(encoding="utf-8"))
    units, sh = load_scoring_units(scfg, Path(ANN_1970))
    r = units[units.unit_id == fc["detections"]["unit"]].iloc[0]
    ref = window_points(r, sh)
    oof = pd.read_csv(Path(hc["out_dir"]) / "cv_predictions.csv")
    p = oof[(oof.window_id == r.unit_id) & (oof.score >= float(hc["infer"]["threshold"]))][["row", "col"]].to_numpy()
    f = _tps(GCP_SETS["corona_c"][0])
    to_map = lambda rc: f(np.column_stack([rc[:, 1] + r.col0, rc[:, 0] + r.row0]))
    return ref, p, to_map, 5.0 / float(hc["pixel_size_m"])


def img_annotations_and_detections(out, res, fc):
    b = bounds(fc["detections"]["zoom"])
    bb, n = box(*b), 600
    inside = lambda xy: (xy[:, 0] >= b[0]) & (xy[:, 0] <= b[2]) & (xy[:, 1] >= b[1]) & (xy[:, 1] <= b[3])
    ref, p, to_map, tol_px = unit_b(res, fc)
    R, P = to_map(ref), to_map(p)
    f = _tps(GCP_SETS["corona_c"][0])
    ln = gpd.read_file(ANN_1970, layer="khettaras")
    lines = []
    for g in ln.geometry:
        xy = densify(g, 5.0)
        if xy[:, 0].min() >= STRIP_C * STRIP_STRIDE and xy[:, 0].max() < (STRIP_C + 1) * STRIP_STRIDE:
            m = LineString(f(np.column_stack([xy[:, 0] - STRIP_C * STRIP_STRIDE, -xy[:, 1]])))
            if m.intersects(bb):
                lines.append(m)
    base = grey(CORONA_C, b, n)
    a = draw_lines(base.copy(), b, lines, (255, 190, 0), 2)
    a = draw_points(a, b, [(x, y, (0, 220, 255)) for x, y in R[inside(R)]], 4)
    save(header(scalebar(a, b, 100), "CORONA 1970, Jorf region B: annotations",
                [("annotated shaft", (0, 220, 255)), ("annotated line", (255, 190, 0))]), out / "corona_annotations.png")

    pi, ri = match_points(p, ref, tol_px)            # same matching as the scoring: whole unit, scan pixels
    tp = np.zeros(len(p), bool)
    tp[pi] = True
    fn = np.ones(len(ref), bool)
    fn[ri] = False
    ip, ir = inside(P), inside(R)
    counts = {"tp": int((tp & ip).sum()), "fp": int((~tp & ip).sum()), "fn": int((fn & ir).sum())}
    z = res["detection"]["region_b"]["zoom"]
    check("detections in zoom", counts, {k: z[k] for k in ("tp", "fp", "fn")})
    pts = [(x, y, (0, 230, 0)) for x, y in P[tp & ip]] + [(x, y, (255, 0, 255)) for x, y in P[~tp & ip]] + \
          [(x, y, (255, 60, 0)) for x, y in R[fn & ir]]
    d = draw_points(base.copy(), b, pts, 4)
    save(header(scalebar(d, b, 100), "U-Net, out-of-fold, matched at 5 m",
                [(f"true positive ({counts['tp']})", (0, 230, 0)), (f"false positive ({counts['fp']})", (255, 0, 255)),
                 (f"missed shaft ({counts['fn']})", (255, 60, 0))]), out / "model_detections.png")


def hillshade(a, res, az=315, alt=45):
    gy, gx = np.gradient(a, res)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    z, azr = np.radians(90 - alt), np.radians(az)
    return np.clip(np.cos(z) * np.cos(slope) + np.sin(z) * np.sin(slope) * np.cos(azr - aspect), 0, 1)


def arrow(d, f, ln, col):
    (x0, y0), (x1, y1) = ln.coords[-2], ln.coords[-1]
    X1, Y1 = f(x1, y1)
    X0, Y0 = f(x0, y0)
    ang = np.arctan2(Y1 - Y0, X1 - X0)
    for s in (2.6, -2.6):
        d.line([X1, Y1, X1 - 12 * np.cos(ang + s / 2.2), Y1 - 12 * np.sin(ang + s / 2.2)], fill=col, width=3)


def img_flow(out, res):
    g = gpd.read_file(LINES_OR, layer="khettaras")
    x0, y0, x1, y1 = g.total_bounds
    b = (x0 - 500, y0 - 500, x1 + 500, y1 + 500)
    n = 1100
    H = int(round(n * (b[3] - b[1]) / (b[2] - b[0])))
    with rasterio.open(DEM) as r:
        a = r.read(1, window=from_bounds(*b, r.transform), out_shape=(H, n), boundless=True, fill_value=0).astype(float)
    hs = hillshade(a, (b[2] - b[0]) / n)
    img = Image.fromarray((150 + 100 * hs).clip(0, 255).astype(np.uint8)).convert("RGB")
    f = mapper(b, n)
    d = ImageDraw.Draw(img)
    for ln, st in zip(g.geometry, g.flow_status):
        col = (0, 90, 220) if st == "downslope" else (110, 110, 110)
        d.line([f(*c) for c in ln.coords], fill=col, width=2)
        if st == "downslope":
            arrow(d, f, ln, col)
    nd, nf = int((g.flow_status == "downslope").sum()), int((g.flow_status == "flat").sum())
    check("flow counts", (nd, nf), (res["flow"]["jorf"]["n_downslope"], res["flow"]["jorf"]["n_flat"]))
    img = header(scalebar(img, b, 1000, "1 km"), "Jorf, 1970 khettaras, flow direction from the Copernicus DEM GLO-30 (hillshade)",
                 [(f"drop >= {res['params']['flat_drop_m']:g} m ({nd}); arrow at the lower end", (0, 90, 220)),
                  (f"drop < {res['params']['flat_drop_m']:g} m, undecided ({nf})", (110, 110, 110))], kind="line")
    save(img, out / "flow_directions.png")


def img_hexagon(out, res, fc):
    b = bounds(fc["hexagon_rings"])
    n = 560
    s = gpd.read_file(ANN_TODGHA, layer="shafts")
    s = s[s.within(box(*b))]
    check("HEXAGON shafts in square", len(s), res["figures"]["hexagon_rings"]["n_shafts"])
    h = grey(HEX_A022E, b, n)
    a = draw_points(h.copy(), b, [(p.x, p.y, (255, 200, 0)) for p in s.geometry], 7)
    save(grid([header(scalebar(h, b, 50), "HEXAGON 1980-07-02, lower Todgha zt2"),
               header(scalebar(a, b, 50), f"annotated shafts ({len(s)})")], 2), out / "hexagon_todgha_rings.png")


def key_rows(res) -> list[tuple[str, str]]:
    return [(render(k, res), render(v, res)) for k, v in KEY_ROWS]


def img_table(out, res):
    rows = key_rows(res)
    tmp = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    c1 = max(tmp.textlength(k, font=FONT) for k, _ in rows) + 40
    W = int(c1 + max(tmp.textlength(v, font=FONT_BOLD) for _, v in rows) + 30)
    rh = 34
    img = Image.new("RGB", (W, rh * (len(rows) + 1) + 30), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, rh], fill=(40, 60, 90))
    d.text((14, 8), "Result", font=FONT_BOLD, fill=(255, 255, 255))
    d.text((c1, 8), "Value", font=FONT_BOLD, fill=(255, 255, 255))
    for i, (k, v) in enumerate(rows):
        y = rh * (i + 1)
        if i % 2:
            d.rectangle([0, y, W, y + rh], fill=(238, 242, 247))
        d.text((14, y + 8), k, font=FONT, fill=(0, 0, 0))
        d.text((c1, y + 7), v, font=FONT_BOLD, fill=(0, 0, 0))
    d.text((14, rh * (len(rows) + 1) + 6), "From annotations and image analysis; no field validation. "
           "CI = 95% block-bootstrap interval. Details: README, docs/experiments.md", font=FONT, fill=(90, 90, 90))
    save(img, out / "key_numbers.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/img")
    ap.add_argument("--results", default="results/results.json")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = json.loads(Path(a.results).read_text(encoding="utf-8"))
    fc = yaml.safe_load(Path("configs/figures.yaml").read_text(encoding="utf-8"))
    img_change(out, res, fc)
    img_annotations_and_detections(out, res, fc)
    img_flow(out, res)
    img_hexagon(out, res, fc)
    img_table(out, res)
    for p in sorted(out.glob("*.png")):
        print(p.name, f"{p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
