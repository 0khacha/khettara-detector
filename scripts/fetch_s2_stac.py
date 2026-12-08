"""Download windows of Sentinel-2 L2A COG assets via a public STAC (no account needed).

  python scripts/fetch_s2_stac.py --config configs/sentinel2_stac.yaml

For each item: saves the STAC item JSON (provenance) and each asset clipped to bounds_lonlat
(native CRS and resolution, deflate) to <raw_dir>/<id>/<asset>.tif. Prints cloud/shadow share over the
window from SCL. Attribution: "Contains modified Copernicus Sentinel data [year]".
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
import yaml
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text(encoding="utf-8"))
    for item in cfg["items"]:
        it = json.load(urllib.request.urlopen(cfg["stac_item_url"].format(id=item["id"])))
        out = Path(cfg["raw_dir"]) / item["id"]
        out.mkdir(parents=True, exist_ok=True)
        (out / "stac_item.json").write_text(json.dumps(it, indent=1), encoding="utf-8")
        for name in cfg["assets"]:
            href = it["assets"][name]["href"]
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES"):
                with rasterio.open(href) as src:
                    b = transform_bounds("EPSG:4326", src.crs, *item["bounds_lonlat"])
                    w = from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
                    w = w.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
                    data = src.read(window=w)
                    prof = src.profile | {"driver": "GTiff", "width": w.width, "height": w.height,
                                          "transform": src.window_transform(w), "tiled": True,
                                          "blockxsize": 512, "blockysize": 512, "compress": "deflate"}
            dst = out / f"{name}.tif"
            with rasterio.open(dst, "w", **prof) as d:
                d.write(data)
            msg = f"{item['id']} {name}: {w.width} x {w.height} -> {dst}"
            if name == "scl":
                msg += f"; cloud/shadow {np.isin(data[0], [3, 8, 9, 10]).mean():.1%}"
            print(msg, flush=True)


if __name__ == "__main__":
    main()
