"""Copy the annotation GeoPackages for public release (CC BY 4.0), without the `places` layer (OSM/GeoNames).

  python scripts/export_release.py --out <release_dir>/data/annotations

Every layer except `places` is copied unchanged; QGIS projects and backups are not copied. Refuses to write into an
existing non-empty directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import pyogrio

EXCLUDED_LAYERS = {"places"}


def export(src: Path, dst: Path) -> list[str]:
    kept = []
    for name, _ in pyogrio.list_layers(src):
        if name in EXCLUDED_LAYERS:
            continue
        g = gpd.read_file(src, layer=name)
        g.to_file(dst, layer=name, driver="GPKG")
        kept.append(name)
    return kept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/annotations")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(a.src).glob("*.gpkg")):
        print(f.name, export(f, out / f.name))


if __name__ == "__main__":
    main()
