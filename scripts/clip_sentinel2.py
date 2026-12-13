"""Clip the true-colour (TCI, 10 m) image of Sentinel-2 L2A products to a box, and report cloud cover there.

  python scripts/clip_sentinel2.py --config configs/sentinel2.yaml

Reads straight from the .SAFE.zip (never modified). Writes <out_dir>/<name>_TCI_clip.tif (EPSG:32630,
tiled, deflate). Attribution: "Contains modified Copernicus Sentinel data [year]".
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import numpy as np
import rasterio
import yaml
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds


def member(zpath: str, suffix: str) -> str:
    names = [n for n in zipfile.ZipFile(zpath).namelist() if n.endswith(suffix)]
    if len(names) != 1:
        raise SystemExit(f"{zpath}: expected one *{suffix}, found {len(names)}")
    return f"/vsizip/{zpath}/{names[0]}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text(encoding="utf-8"))
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in cfg["products"]:
        with rasterio.open(member(p["zip"], "TCI_10m.jp2")) as src:
            if str(src.crs) != cfg["dst_crs"]:
                raise SystemExit(f"{p['name']}: tile CRS {src.crs} != {cfg['dst_crs']} (reprojection not implemented)")
            want = transform_bounds("EPSG:4326", src.crs, *cfg["clip_aoi"]["bounds"])
            have = src.bounds
            b = (max(want[0], have.left), max(want[1], have.bottom), min(want[2], have.right), min(want[3], have.top))
            frac = ((b[2] - b[0]) * (b[3] - b[1])) / ((want[2] - want[0]) * (want[3] - want[1]))
            win = from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
            data = src.read(window=win)
            prof = src.profile | {"driver": "GTiff", "width": win.width, "height": win.height,
                                  "transform": src.window_transform(win), "tiled": True, "compress": "deflate",
                                  "blockxsize": 512, "blockysize": 512}
            out = out_dir / f"{p['name']}_TCI_clip.tif"
            with rasterio.open(out, "w", **prof) as dst:
                dst.write(data)
        with rasterio.open(member(p["zip"], "MSK_CLDPRB_20m.jp2")) as cl:
            cw = from_bounds(*b, transform=cl.transform).round_offsets().round_lengths()
            prob = cl.read(1, window=cw)
        print(f"{p['name']}: {win.width} x {win.height} px -> {out}; box covered {frac:.0%}; "
              f"cloud prob >50%: {(prob > 50).mean():.1%} of clip")


if __name__ == "__main__":
    main()
