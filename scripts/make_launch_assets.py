"""README hero image, Sentinel-2 change figure, detection GIF and the quick-demo sample tile.

  python scripts/make_launch_assets.py --config configs/launch_assets.yaml

The shipped model (config `model`) runs on the test-fold units of strip c (raw scan, held out from training);
detected shafts are linked into lines with configs/lines_round1.yaml (as for the reported test-band line result).
  hero.png        raw CORONA scan, two panels of the same crop: the scan, and the scan with the detected shafts as
                  hollow circles; crop where detected shafts are densest; scale bar and north arrow from the
                  strip's GCPs (the raw scan is not north-up).
  change_2026.png georeferenced CORONA 1970 and Sentinel-2 2026 over the same ground, detected 1970 lines on both.
  detect.gif      the hero crop: scan -> detected shafts -> linked lines, revealed by a left-to-right sweep.
  sample tile     raw scan crop with the most detected shafts, for scripts/demo.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio
import yaml
from PIL import Image, ImageDraw, ImageFont
from rasterio.control import GroundControlPoint
from rasterio.enums import Resampling
from rasterio.transform import GCPTransformer
from rasterio.windows import Window, from_bounds
from shapely.geometry import LineString, Polygon, box

from khettara.data import georef
from khettara.data.splits import load_scoring_units
from khettara.detect import detect, load_model
from khettara.lines.build import LineParams

WHITE = (240, 246, 252)


def font(size: int):
    return ImageFont.load_default(size=size)


def stretch(a: np.ndarray, pct=(2, 98)) -> np.ndarray:
    v = a[a > 0] if (a > 0).any() else a.ravel()
    lo, hi = np.percentile(v, pct)
    return (np.clip((a - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8)


def overlay_box(img: Image.Image, xy, alpha: int = 150) -> None:
    """Semi-transparent dark box (keeps text legible on any image, in light and dark mode)."""
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(ov).rounded_rectangle(xy, radius=6, fill=(13, 17, 23, alpha))
    img.alpha_composite(ov)


def corner_label(img: Image.Image, text: str, size: int = 26) -> None:
    d, f = ImageDraw.Draw(img), font(size)
    w = d.textlength(text, font=f)
    overlay_box(img, (12, 12, 12 + w + 20, 12 + size + 16))
    ImageDraw.Draw(img).text((22, 19), text, font=f, fill=WHITE)


def scale_and_north(img: Image.Image, px_per_m: float, metres: float, north_deg: float, size: int = 22) -> None:
    """Small scale bar (bottom left) and north arrow above it; north_deg: angle of north clockwise from image up."""
    f, L = font(size), metres * px_per_m
    x0, yb = 24, img.height - 22
    overlay_box(img, (12, yb - 118, 24 + max(L, 60) + 14, yb + 12))
    d = ImageDraw.Draw(img)
    d.line([x0, yb, x0 + L, yb], fill=WHITE, width=3)
    for x in (x0, x0 + L):
        d.line([x, yb - 7, x, yb + 1], fill=WHITE, width=2)
    d.text((x0, yb - size - 12), f"{metres:g} m", font=f, fill=WHITE)
    cx, cy, r = x0 + 18, yb - 74, 22
    a = np.deg2rad(north_deg)
    tip = (cx + r * np.sin(a), cy - r * np.cos(a))
    left = (cx + 0.55 * r * np.sin(a - 2.5), cy - 0.55 * r * np.cos(a - 2.5))
    right = (cx + 0.55 * r * np.sin(a + 2.5), cy - 0.55 * r * np.cos(a + 2.5))
    d.polygon([tip, left, (cx, cy), right], fill=WHITE)
    d.text((cx + 26, cy - size / 2 - 2), "N", font=f, fill=WHITE)


def circles(img: Image.Image, rc: np.ndarray, s: float, r: int, col) -> None:
    d = ImageDraw.Draw(img)
    for y, x in rc * s:
        d.ellipse([x - r, y - r, x + r, y + r], outline=tuple(col), width=2)


def polylines(img: Image.Image, pts: list[np.ndarray], s: float, col, width: int) -> None:
    d = ImageDraw.Draw(img)
    for q in pts:
        d.line([(x * s, y * s) for y, x in q], fill=tuple(col), width=width, joint="curve")


def read_map(path: str, b, w: int, h: int, bands, pct, resampling=Resampling.lanczos) -> Image.Image:
    with rasterio.open(path) as r:
        a = r.read(bands, window=from_bounds(*b, r.transform), out_shape=(len(bands), h, w), boundless=True,
                   fill_value=0, resampling=resampling).astype(float)
    if len(bands) == 1:
        return Image.fromarray(stretch(a[0], pct)).convert("RGBA")
    return Image.fromarray(np.dstack([stretch(x, pct) for x in a])).convert("RGBA")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text(encoding="utf-8"))
    scfg = yaml.safe_load(Path(cfg["splits_config"]).read_text(encoding="utf-8"))
    hc = yaml.safe_load(Path(cfg["heatmap_config"]).read_text(encoding="utf-8"))
    lp = LineParams(**yaml.safe_load(Path(cfg["lines_config"]).read_text(encoding="utf-8"))["params"])
    gcfg = yaml.safe_load(Path(cfg["georef_config"]).read_text(encoding="utf-8"))
    st = cfg["style"]
    bg, pct = tuple(st["background"]), st["stretch_pct"]
    k = cfg["strip_idx"]
    fr = next(f for f in gcfg["frames"] if Path(f["raw"]).name == Path(scfg["strips"][k]).name)

    units, _ = load_scoring_units(scfg, Path("data/annotations") / f"{scfg['frame_id']}.gpkg")
    te = units[(units.fold == scfg["blocks"]["test_fold"]) & (units.strip_idx == k)]
    c0, r0 = int(te.col0.min()), int(te.row0.min())
    c1, r1 = int((te.col0 + te.width).max()), int((te.row0 + te.height).max())
    with rasterio.open(scfg["strips"][k]) as src:
        raw = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
    model, _ = load_model(cfg["model"])
    det = detect(raw, model, hc, lp)
    pk = det.shafts
    print(f"test units {list(te.unit_id)}: scan cols {c0}-{c1}, rows {r0}-{r1}; {len(pk)} shafts, {len(det.chains)} lines")

    gcps, crs = georef.read_qgis_points(fr["gcps"])
    gcps = georef.reproject_gcps(gcps, crs or gcfg["dst_crs"], gcfg["dst_crs"])
    tr = GCPTransformer([GroundControlPoint(row=g.row, col=g.col, x=g.x, y=g.y) for g in gcps], tps=True)
    to_map = lambda rc: np.column_stack(tr.xy(rc[:, 0] + r0 + 0.5, rc[:, 1] + c0 + 0.5, offset="ul"))
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    def densest(h: int, w: int, step: int) -> tuple[int, int]:
        rr, cc = pk[:, 0], pk[:, 1]
        return max((int(((rr >= r) & (rr < r + h) & (cc >= c) & (cc < c + w)).sum()), r, c)
                   for r in range(0, raw.shape[0] - h + 1, step) for c in range(0, raw.shape[1] - w + 1, step))[1:]

    # ---- hero: raw scan crop, scan | scan + shafts
    hcf = cfg["hero"]
    W, H = hcf["size_px"]
    m = hcf["margin_px"]
    pw, ph = (W - 3 * m) // 2, H - 2 * m
    mid = np.array([[raw.shape[0] / 2, raw.shape[1] / 2]])
    p0, px, py = to_map(mid), to_map(mid + [0, 100]), to_map(mid + [100, 0])
    m_per_col = float(np.hypot(*(px - p0)[0]) / 100)                 # ground metres per scan column
    cw = int(round(hcf["crop_width_m"] / m_per_col))
    chh = int(round(cw * ph / pw))
    gr, gc = densest(chh, cw, hcf["search_step_px"])
    crop = raw[gr:gr + chh, gc:gc + cw].astype(float)
    s = pw / cw
    base = Image.fromarray(stretch(crop, pct)).resize((pw, ph), Image.Resampling.LANCZOS).convert("RGBA")
    sel = (pk[:, 0] >= gr) & (pk[:, 0] < gr + chh) & (pk[:, 1] >= gc) & (pk[:, 1] < gc + cw)
    rc = pk[sel, :2] - [gr, gc] + 0.5
    right = base.copy()
    circles(right, rc, s, hcf["circle_radius_px"], st["shaft"])
    left = base.copy()
    corner_label(left, "1970 scan")
    corner_label(right, f"detected shafts ({int(sel.sum())})")
    # north: image direction of a step to the north, at the crop centre
    cen = np.array([[gr + chh / 2, gc + cw / 2]])
    x, y = to_map(cen)[0]
    nr, nc = tr.rowcol([x, x], [y, y + 100], op=float)
    v = np.array([nr[1] - nr[0], nc[1] - nc[0]])                    # (drow, dcol)
    north_deg = float(np.degrees(np.arctan2(v[1], -v[0])))
    scale_and_north(left, s / m_per_col, hcf["scalebar_m"], north_deg)
    hero = Image.new("RGBA", (W, H), bg + (255,))
    hero.paste(left, (m, m))
    hero.paste(right, (2 * m + pw, m))
    hero.convert("RGB").save(out / "hero.png", optimize=True)
    print(f"-> {out / 'hero.png'}: crop {cw}x{chh} scan px (~{cw * m_per_col:.0f} m wide), scan rows {r0 + gr}+, "
          f"cols {c0 + gc}+, {int(sel.sum())} shafts, north {north_deg:.1f} deg, x{s:.2f}")

    # ---- GIF: same crop and style, then the linked lines
    g = cfg["gif"]
    gw = g["out_width_px"]
    gh = int(round(gw * chh / cw))
    gs = gw / cw
    gbase = Image.fromarray(stretch(crop, pct)).resize((gw, gh), Image.Resampling.LANCZOS).convert("RGBA")
    gsh = gbase.copy()
    circles(gsh, rc, gs, max(5, round(hcf["circle_radius_px"] * gs / s)), st["shaft"])
    idx = np.flatnonzero(sel)
    pos = {int(i): j for j, i in enumerate(idx)}
    chains = [np.array([pos[int(i)] for i in ch if int(i) in pos]) for ch in det.chains]
    glines = gsh.copy()
    polylines(glines, [rc[ch] for ch in chains if len(ch) >= 2], gs, st["line"], 3)
    titles = ["1970 scan", "detected shafts", "linked lines"]

    def frame(a: Image.Image, b: Image.Image, x: int, title: str) -> Image.Image:
        im = b.copy()
        im.paste(a.crop((0, 0, x, gh)), (0, 0))
        if 0 < x < gw:
            ImageDraw.Draw(im).line([x, 0, x, gh], fill=WHITE, width=2)
        corner_label(im, title, 22)
        return im.convert("RGB")

    n = g["sweep_frames"]
    seq = [(frame(gbase, gbase, 0, titles[0]), 1400)]
    seq += [(frame(gsh, gbase, int(gw * (i + 1) / n), titles[1]), 90) for i in range(n)]
    seq += [(frame(gsh, gsh, gw, titles[1]), 1400)]
    seq += [(frame(glines, gsh, int(gw * (i + 1) / n), titles[2]), 90) for i in range(n)]
    seq += [(frame(glines, glines, gw, titles[2]), 2400)]
    frames = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f, _ in seq]
    frames[0].save(out / "detect.gif", save_all=True, append_images=frames[1:], duration=[d for _, d in seq], loop=0,
                   optimize=True)
    print(f"-> {out / 'detect.gif'}: {gw}x{gh}, {len(frames)} frames")

    # ---- change_2026: georeferenced CORONA 1970 | Sentinel-2 2026, detected 1970 lines on both
    cc = cfg["change_2026"]
    lines = [LineString(to_map(pk[ch, :2])) for ch in det.chains]
    corners = np.array([[0, 0], [0, c1 - c0], [r1 - r0, c1 - c0], [r1 - r0, 0]], float)
    foot = Polygon(to_map(corners))
    Wm, Hm = cc["panel_m"]
    fx0, fy0, fx1, fy1 = foot.bounds
    best = None
    for x in np.arange(fx0, fx1 - Wm, cc["step_m"]):
        for y in np.arange(fy0, fy1 - Hm, cc["step_m"]):
            bb = box(x, y, x + Wm, y + Hm)
            if foot.contains(bb):
                L = sum(ln.intersection(bb).length for ln in lines)
                if best is None or L > best[0]:
                    best = (L, (x, y, x + Wm, y + Hm))
    L, b = best
    cpw = cc["panel_px"]
    cph = int(round(cpw * Hm / Wm))
    sm = cpw / Wm
    panels = []
    # Sentinel-2 upsampled with nearest neighbour: its 10 m pixels stay visible (Lanczos rings into false dots)
    for path, bands, name, rs in ((fr["out"], [1], "CORONA 1970", Resampling.lanczos),
                                  (cfg["sentinel2"], [1, 2, 3], "Sentinel-2 2026, 10 m", Resampling.nearest)):
        im = read_map(path, b, cpw, cph, bands, pct, rs)
        d = ImageDraw.Draw(im)
        for ln in lines:
            d.line([((x - b[0]) * sm, (b[3] - y) * sm) for x, y in ln.coords], fill=tuple(st["line"]), width=3,
                   joint="curve")
        corner_label(im, name)
        panels.append(im)
    scale_and_north(panels[0], sm, cc["scalebar_m"], 0.0)
    fig = Image.new("RGBA", (2 * cpw + 3 * m, cph + 2 * m), bg + (255,))
    fig.paste(panels[0], (m, m))
    fig.paste(panels[1], (2 * m + cpw, m))
    fig.convert("RGB").save(out / "change_2026.png", optimize=True)
    print(f"-> {out / 'change_2026.png'}: bounds {[round(v) for v in b]}, detected line length {L / 1000:.1f} km")

    # ---- quick-demo sample tile
    sp = cfg["sample"]
    sr, sc = densest(sp["size_px"], sp["size_px"], 32)
    Path(sp["out"]).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(raw[sr:sr + sp["size_px"], sc:sc + sp["size_px"]]).save(sp["out"], optimize=True)
    print(f"-> {sp['out']}: strip {k} scan rows {r0 + sr}-{r0 + sr + sp['size_px']}, cols {c0 + sc}-{c0 + sc + sp['size_px']}")


if __name__ == "__main__":
    main()
