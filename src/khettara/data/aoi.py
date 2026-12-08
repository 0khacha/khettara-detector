"""Load AOIs from configs/aoi.yaml in any CRS."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import yaml
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry


def load_aoi(aoi_file: str | Path, name: str, crs: str = "EPSG:32630") -> BaseGeometry:
    """AOIs are stored in WGS84; return the named one reprojected to `crs`."""
    cfg = yaml.safe_load(Path(aoi_file).read_text(encoding="utf-8"))
    geom = shape(cfg["aois"][name]["geometry"])
    return gpd.GeoSeries([geom], crs="EPSG:4326").to_crs(crs).iloc[0]
