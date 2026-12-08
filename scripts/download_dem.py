"""Download Copernicus DEM GLO-30 tiles covering AOIs and write a UTM mosaic.

  python scripts/download_dem.py --config configs/dem.yaml

Tiles are 1x1 degree COGs (~20-60 MB each), kept untouched in raw_dir; the mosaic is reprojected to
dst_crs (bilinear) in data/interim/. Attribution: "© DLR e.V. 2010-2014 and © Airbus Defence and
Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved"
(modified-data wording for derivatives, TODO(verify) exact text, see docs/data_licences.md).
"""

from __future__ import annotations

import argparse
import math
import urllib.request
from pathlib import Path

import rasterio
import yaml
from rasterio.merge import merge
from rasterio.warp import Resampling, calculate_default_transform, reproject

from khettara.data.aoi import load_aoi


def tile_url(tpl: str, lat: int, lon: int) -> str:
    return tpl.format(ns="N" if lat >= 0 else "S", lat=abs(lat), ew="E" if lon >= 0 else "W", lon=abs(lon))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text(encoding="utf-8"))
    raw = Path(cfg["raw_dir"])
    raw.mkdir(parents=True, exist_ok=True)
    m = cfg["margin_deg"]
    tiles = set()
    for name in cfg["aoi_names"]:
        x0, y0, x1, y1 = load_aoi(cfg["aoi_file"], name, crs="EPSG:4326").bounds
        for lat in range(math.floor(y0 - m), math.floor(y1 + m) + 1):
            for lon in range(math.floor(x0 - m), math.floor(x1 + m) + 1):
                tiles.add((lat, lon))
    paths = []
    for lat, lon in sorted(tiles):
        url = tile_url(cfg["url_template"], lat, lon)
        out = raw / Path(url).name
        if not out.exists():
            print(f"download {url}")
            urllib.request.urlretrieve(url, out)
        paths.append(out)
        print(f"{out.name}: {out.stat().st_size / 1e6:.1f} MB")
    srcs = [rasterio.open(p) for p in paths]
    mos, tr = merge(srcs)
    src_crs = srcs[0].crs
    for s in srcs:
        s.close()
    h, w = mos.shape[1:]
    left, top = tr.c, tr.f
    bounds = (left, top + tr.e * h, left + tr.a * w, top)
    dtr, dw, dh = calculate_default_transform(src_crs, cfg["dst_crs"], w, h, *bounds, resolution=cfg["resolution"])
    out = Path(cfg["mosaic_utm"])
    out.parent.mkdir(parents=True, exist_ok=True)
    prof = {"driver": "GTiff", "dtype": "float32", "count": 1, "width": dw, "height": dh, "crs": cfg["dst_crs"],
            "transform": dtr, "nodata": -9999.0, "tiled": True, "compress": "deflate"}
    with rasterio.open(out, "w", **prof) as dst:
        reproject(mos, rasterio.band(dst, 1), src_transform=tr, src_crs=src_crs, dst_transform=dtr,
                  dst_crs=cfg["dst_crs"], resampling=Resampling.bilinear, dst_nodata=-9999.0)
    print(f"-> {out} ({dw} x {dh})")


if __name__ == "__main__":
    main()
