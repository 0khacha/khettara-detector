from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from khettara.data import georef
from khettara.data.tiling import TileSpec, map_to_pixel, pixel_to_map, tile_offsets, tile_raster, tile_windows

# Synthetic scene in UTM 30N near Tinghir: 2 m pixels.
X0, Y0, RES = 300_000.0, 3_490_000.0, 2.0


def _affine_gcps(n_side=5, w=400, h=300):
    cols, rows = np.meshgrid(np.linspace(10, w - 10, n_side), np.linspace(10, h - 10, n_side))
    return [georef.GCP(c, r, X0 + c * RES, Y0 - r * RES) for c, r in zip(cols.ravel(), rows.ravel())]


def _write_raster(path: Path, arr: np.ndarray, transform=None, crs=None, nodata=None):
    prof = dict(driver="GTiff", width=arr.shape[1], height=arr.shape[0], count=1, dtype=arr.dtype.name)
    if transform is not None:
        prof.update(transform=transform, crs=crs)
    if nodata is not None:
        prof["nodata"] = nodata
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr, 1)


# ---------------------------------------------------------------- GCP parsing / errors

def test_read_qgis_points(tmp_path):
    p = tmp_path / "f.points"
    p.write_text(
        "#CRS: EPSG:32630\n"
        "mapX,mapY,sourceX,sourceY,enable,dX,dY,residual\n"
        "300000,3490000,0,-0,1,0,0,0\n"
        "300200,3489800,100,-100,1,0,0,0\n"
        "300400,3489600,200,-200,0,0,0,0\n"
    )
    gcps, crs = georef.read_qgis_points(p)
    assert crs.to_epsg() == 32630
    assert len(gcps) == 2  # disabled point skipped
    assert gcps[1].row == 100 and gcps[1].col == 100


def test_errors_affine_exact():
    gcps = _affine_gcps()
    for m in ("poly1", "poly2", "tps"):
        e = georef.gcp_errors(gcps, m)
        assert e["loo_rmse"] < 1e-3, m


def test_tps_beats_poly1_on_nonlinear_distortion():
    # Panoramic-like distortion: x stretched non-linearly with column.
    rng = np.random.default_rng(0)
    cols, rows = rng.uniform(0, 1000, 60), rng.uniform(0, 400, 60)
    gcps = [georef.GCP(c, r, X0 + c * RES + 40 * np.sin(c / 1000 * np.pi), Y0 - r * RES) for c, r in zip(cols, rows)]
    assert georef.gcp_errors(gcps, "tps")["loo_rmse"] < georef.gcp_errors(gcps, "poly1")["loo_rmse"] / 3


def test_errors_needs_enough_points():
    with pytest.raises(ValueError):
        georef.gcp_errors(_affine_gcps(2), "poly3")


# ---------------------------------------------------------------- warp

@pytest.mark.parametrize("method", ["poly1", "tps"])
def test_georeference_places_marker(tmp_path, method):
    arr = np.full((300, 400), 50, np.uint8)
    arr[148:152, 248:252] = 255  # marker centred at col 250, row 150
    raw = tmp_path / "raw.tif"
    _write_raster(raw, arr)
    out = tmp_path / "geo.tif"
    rep = georef.georeference(raw, _affine_gcps(), out, resolution=RES, method=method, resampling="nearest")
    assert out.with_suffix(".json").exists() and rep["loo_rmse"] < 1e-3
    with rasterio.open(out) as ds:
        assert ds.crs.to_epsg() == 32630
        a = ds.read(1)
        r, c = np.argwhere(a == 255).mean(axis=0)
        x, y = ds.transform * (c + 0.5, r + 0.5)
    assert abs(x - (X0 + 250 * RES)) <= RES and abs(y - (Y0 - 150 * RES)) <= RES


# ---------------------------------------------------------------- tiling

def test_tile_offsets_cover_edges():
    assert tile_offsets(1000, 256, 64) == [0, 192, 384, 576, 744]
    assert tile_offsets(100, 256, 64) == [0]
    with pytest.raises(ValueError):
        tile_offsets(1000, 256, 256)


def test_tile_windows_cover_raster():
    wins = tile_windows(700, 500, 256, 64)
    cover = np.zeros((500, 700), bool)
    for w in wins:
        cover[int(w.row_off):int(w.row_off + w.height), int(w.col_off):int(w.col_off + w.width)] = True
    assert cover.all()


def test_pixel_map_roundtrip():
    t = from_origin(X0, Y0, RES, RES)
    x, y = pixel_to_map(t, 10.5, 20.5)
    c, r = map_to_pixel(t, x, y)
    assert np.allclose([c, r], [10.5, 20.5])


def test_tile_raster_geo_consistency(tmp_path):
    arr = np.arange(600 * 500, dtype=np.uint32).reshape(500, 600) % 251 + 1
    arr = arr.astype(np.uint8)
    arr[:, :100] = 0  # nodata strip
    t = from_origin(X0, Y0, RES, RES)
    src = tmp_path / "geo.tif"
    _write_raster(src, arr, t, "EPSG:32630", nodata=0)
    idx = tile_raster(src, tmp_path / "tiles", TileSpec(256, 64, 0.5))
    assert len(idx) > 0 and idx.crs.to_epsg() == 32630
    assert (idx["valid_frac"] >= 0.5).all()
    # every tile pixel matches the source pixel at the same map coordinate
    for _, row in idx.iterrows():
        with rasterio.open(tmp_path / "tiles" / row["path"]) as ds:
            assert ds.width == ds.height == 256 and ds.crs.to_epsg() == 32630
            tile = ds.read(1)
            for (r, c) in [(0, 0), (100, 200), (255, 255)]:
                x, y = ds.transform * (c + 0.5, r + 0.5)
                sc, sr = map_to_pixel(t, x, y)
                sr, sc = int(sr), int(sc)
                if 0 <= sr < 500 and 0 <= sc < 600:
                    assert tile[r, c] == arr[sr, sc]


def test_tile_raster_aoi_and_crs_checks(tmp_path):
    arr = np.ones((500, 600), np.uint8)
    src = tmp_path / "geo.tif"
    _write_raster(src, arr, from_origin(X0, Y0, RES, RES), "EPSG:32630", nodata=0)
    small_aoi = box(X0, Y0 - 100, X0 + 100, Y0)  # top-left corner only
    idx = tile_raster(src, tmp_path / "t", TileSpec(256, 64, 0.5), aoi=small_aoi)
    assert len(idx) == 1
    wrong = tmp_path / "wgs.tif"
    _write_raster(wrong, arr, from_origin(-5.5, 31.5, 1e-5, 1e-5), "EPSG:4326")
    with pytest.raises(ValueError):
        tile_raster(wrong, tmp_path / "t2", TileSpec())


def test_panoramic_residuals_flag_planted_outliers():
    from khettara.data.georef import GCP, panoramic_residuals, robust_outliers

    rng = np.random.default_rng(0)
    W = 35000.0
    col = rng.uniform(0, W, 200)
    row = rng.uniform(1000, 9000, 200)
    th = 0.6 * (col - 0.5 * W) / W                       # synthetic panoramic geometry
    x = 330000 + 2.1 * W * np.tan(th) / 0.6 + 0.05 * row
    y = 3480000 - 2.0 * row + 0.01 * col
    x, y = x + rng.normal(0, 5, 200), y + rng.normal(0, 5, 200)
    x[:5] += 200                                          # 5 bad GCPs
    g = [GCP(c, r, a, b) for c, r, a, b in zip(col, row, x, y)]
    err, _ = panoramic_residuals(g, W)
    out = robust_outliers(err)
    assert out[:5].all() and out[5:].mean() < 0.02


def test_block_cv_errors_exact_mapping_and_held_out_bands():
    from khettara.data.georef import GCP, block_cv_errors

    rng = np.random.default_rng(1)
    cr = rng.uniform(0, 10000, (80, 2))
    g = [GCP(c, r, 2.0 * c + 100, -2.0 * r + 5) for c, r in cr]           # affine: TPS reproduces it exactly
    e = block_cv_errors(g, "tps", 2000)
    assert e["n_gcps"] == 80 and e["n_bands"] == 5 and e["max"] < 1e-3
    g2 = g[:-1] + [GCP(g[-1].col, g[-1].row, g[-1].x + 50, g[-1].y)]      # one GCP off by 50 m
    assert block_cv_errors(g2, "tps", 2000)["max"] >= 49


def test_merge_gcps_keeps_local_and_far_global(tmp_path):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from merge_gcps import merge

    head = "#CRS: X\nmapX,mapY,sourceX,sourceY,enable,dX,dY,residual\n"
    (tmp_path / "l.points").write_text(head + "1,1,1000,-1000,1,0,0,1\n2,2,5000,-5000,0,0,0,1\n", encoding="utf-8")
    (tmp_path / "g.points").write_text(head + "3,3,1100,-1100,1,0,0,1\n4,4,3000,-3000,1,0,0,1\n5,5,9000,-9000,0,0,0,1\n",
                                       encoding="utf-8")
    out = merge(tmp_path / "l.points", tmp_path / "g.points", 300).splitlines()
    assert out[2:] == ["1,1,1000,-1000,1,0,0,1", "4,4,3000,-3000,1,0,0,1"]


def test_scalebar_length_matches_ground_distance():
    from PIL import Image

    from khettara.viz.images import scale_px, scalebar

    b = (0.0, 0.0, 800.0, 800.0)
    img = scalebar(Image.new("RGB", (560, 560), (128, 128, 128)), b, 100)
    a = np.asarray(img)
    y = img.height - 14
    black = np.where((a[y] == 0).all(axis=1))[0]
    assert abs((black.max() - black.min()) - scale_px(560, b, 100)) <= 2    # 100 m = 70 px
