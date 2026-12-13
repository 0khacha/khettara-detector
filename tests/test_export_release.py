import sys
from pathlib import Path

import geopandas as gpd
import pyogrio
from shapely.geometry import Point

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_release import export  # noqa: E402


def test_places_layer_dropped(tmp_path):
    src = tmp_path / "a.gpkg"
    gpd.GeoDataFrame({"id": [1]}, geometry=[Point(0, 0)], crs=32630).to_file(src, layer="shafts")
    gpd.GeoDataFrame({"name": ["x"]}, geometry=[Point(1, 1)], crs=32630).to_file(src, layer="places")
    dst = tmp_path / "b.gpkg"
    assert export(src, dst) == ["shafts"]
    assert [n for n, _ in pyogrio.list_layers(dst)] == ["shafts"]
