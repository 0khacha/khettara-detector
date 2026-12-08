import geopandas as gpd
from shapely.geometry import LineString, Point, box

from khettara.data import annotations, splits

CRS = splits.frame_pixel_crs("TEST")


def _gpkg(tmp_path, shafts, status="todo", lines=None):
    p = tmp_path / "a.gpkg"
    gpd.GeoDataFrame({"window_id": ["w0", "w1"], "mode": ["from_scratch", "preannotated"], "status": [status, status]},
                     geometry=[box(0, -100, 100, 0), box(200, -100, 300, 0)], crs=CRS).to_file(p, layer="windows")
    gpd.GeoDataFrame(shafts, geometry="geometry", crs=CRS).to_file(p, layer="shafts")
    lines = lines if lines is not None else {"id": [1], "geometry": [LineString([(5, -50), (15, -50)])]}
    gpd.GeoDataFrame(lines, geometry="geometry", crs=CRS).to_file(p, layer="khettaras")
    return p


def _pt(i, x, w, ann="MK", conf=3):
    return {"id": i, "window_id": w, "annotator": ann, "confidence": conf, "geometry": Point(x, -50)}


def test_clean_file_ok(tmp_path):
    p = _gpkg(tmp_path, [_pt(1, 10, "w0"), _pt(2, 250, "w1", ann=annotations.PREFILL_UNCHECKED)])
    assert annotations.check(p) == []
    assert annotations.summary(p)["shafts_unchecked"] == 1


def test_detects_leak_outside_and_bad_conf(tmp_path):
    p = _gpkg(tmp_path, [_pt(1, 10, "w0", ann=annotations.PREFILL_UNCHECKED), _pt(2, 150, "w0"), _pt(3, 20, "w0", conf=5)])
    errs = " | ".join(annotations.check(p))
    assert "evaluation leak" in errs and "outside every window" in errs and "confidence" in errs


def test_detects_duplicate_points(tmp_path):
    p = _gpkg(tmp_path, [_pt(1, 10, "w0"), _pt(2, 10.2, "w0"), _pt(3, 40, "w0")])
    errs = annotations.check(p)
    assert any("duplicate pairs" in e and "(1, 2)" in e for e in errs)


def test_done_window_with_unchecked(tmp_path):
    p = _gpkg(tmp_path, [_pt(1, 250, "w1", ann=annotations.PREFILL_UNCHECKED)], status="done")
    assert any("marked done" in e for e in annotations.check(p))


def test_done_window_with_unchecked_just_outside(tmp_path):
    # pre-fill point tagged with a done window but lying just outside its polygon is still refused
    p = _gpkg(tmp_path, [_pt(1, 300.5, "w1", ann=annotations.PREFILL_UNCHECKED)], status="done")
    errs = annotations.check(p)
    assert any("marked done" in e and "w1" in e for e in errs)


def test_done_window_all_checked_ok(tmp_path):
    p = _gpkg(tmp_path, [_pt(1, 10, "w0"), _pt(2, 250, "w1")], status="done")
    assert annotations.check(p) == []


def test_line_checks(tmp_path):
    lines = {"id": [1, 1, 2], "geometry": [LineString([(5, -50), (15, -50)]), LineString([(50, -50), (150, -50)]),
                                           LineString([(20, -90), (60, -90)])]}
    errs = " | ".join(annotations.check(_gpkg(tmp_path, [_pt(1, 10, "w0")], lines=lines)))
    assert "duplicate ids" in errs                       # id 1 twice
    assert "outside every window" in errs                # second line runs from w0 into the gap between windows
    assert "without any shaft" in errs                   # line 2 is 40 units from the only shaft


def test_invalid_geometry_and_crs(tmp_path):
    from shapely.geometry import Polygon

    p = tmp_path / "b.gpkg"
    bow = Polygon([(0, 0), (100, -100), (100, 0), (0, -100)])        # self-intersecting
    gpd.GeoDataFrame({"window_id": ["w0"], "mode": ["from_scratch"], "status": ["done"]}, geometry=[bow],
                     crs="EPSG:4326").to_file(p, layer="windows")
    gpd.GeoDataFrame([_pt(1, 10, "w0")], geometry="geometry", crs="EPSG:4326").to_file(p, layer="shafts")
    gpd.GeoDataFrame({"id": [1]}, geometry=[LineString([(5, -50), (15, -50)])], crs="EPSG:4326").to_file(p, layer="khettaras")
    errs = " | ".join(annotations.check(p))
    assert "invalid" in errs and "neither projected" in errs
