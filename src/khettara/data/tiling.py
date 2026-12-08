"""Cut georeferenced rasters into fixed-size overlapping patches.

Each patch is written as its own GeoTIFF with its window transform, and an
index GeoPackage records tile footprints, so any prediction in patch pixel
space maps back to map coordinates exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from affine import Affine
from pyproj import CRS
from rasterio.windows import Window, bounds as window_bounds, transform as window_transform
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry


@dataclass(frozen=True)
class TileSpec:
    size: int = 256
    overlap: int = 64
    min_valid_frac: float = 0.5  # skip tiles with less valid (non-nodata) pixels


def tile_offsets(length: int, size: int, overlap: int) -> list[int]:
    """Start offsets along one axis; the last tile is snapped to the edge so nothing is lost."""
    if not 0 <= overlap < size:
        raise ValueError("need 0 <= overlap < size")
    if length <= size:
        return [0]
    stride = size - overlap
    offs = list(range(0, length - size + 1, stride))
    if offs[-1] != length - size:
        offs.append(length - size)
    return offs


def tile_windows(width: int, height: int, size: int, overlap: int) -> list[Window]:
    """All windows covering a width x height raster."""
    return [
        Window(c, r, min(size, width - c), min(size, height - r))
        for r in tile_offsets(height, size, overlap)
        for c in tile_offsets(width, size, overlap)
    ]


def pixel_to_map(transform: Affine, col: np.ndarray | float, row: np.ndarray | float):
    """Pixel (col,row) -> map (x,y). Pixel centres are at +0.5."""
    return transform * (np.asarray(col), np.asarray(row))


def map_to_pixel(transform: Affine, x: np.ndarray | float, y: np.ndarray | float):
    """Map (x,y) -> fractional pixel (col,row)."""
    return ~transform * (np.asarray(x), np.asarray(y))


def tile_raster(
    src_path: str | Path,
    out_dir: str | Path,
    spec: TileSpec,
    aoi: BaseGeometry | None = None,
    expected_crs: str = "EPSG:32630",
) -> gpd.GeoDataFrame:
    """Write tiles of `src_path` into `out_dir` and return the tile index.

    `aoi` must be in `expected_crs`. Tiles not intersecting it are skipped.
    Raises if the raster isn't in `expected_crs`: reprojection is an explicit
    pipeline step, never done silently here.
    """
    src_path, out_dir = Path(src_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with rasterio.open(src_path) as src:
        if src.crs is None or CRS(src.crs) != CRS(expected_crs):
            raise ValueError(f"{src_path} is in {src.crs}, expected {expected_crs}; georeference/reproject first")
        nodata = src.nodata
        for win in tile_windows(src.width, src.height, spec.size, spec.overlap):
            geom = box(*window_bounds(win, src.transform))
            if aoi is not None and not geom.intersects(aoi):
                continue
            data = src.read(window=win, boundless=True, fill_value=nodata or 0,
                            out_shape=(src.count, spec.size, spec.size)) if (win.width, win.height) != (spec.size, spec.size) \
                else src.read(window=win)
            valid = np.ones(data.shape[1:], bool) if nodata is None else np.any(data != nodata, axis=0)
            vfrac = float(valid.mean())
            if vfrac < spec.min_valid_frac:
                continue
            tid = f"{src_path.stem}_r{int(win.row_off):06d}_c{int(win.col_off):06d}"
            tpath = out_dir / f"{tid}.tif"
            profile = src.profile | {
                "width": spec.size, "height": spec.size, "transform": window_transform(win, src.transform),
                "tiled": False, "compress": "lzw",
            }
            profile.pop("blockxsize", None)
            profile.pop("blockysize", None)
            with rasterio.open(tpath, "w", **profile) as dst:
                dst.write(data)
            rows.append({
                "tile_id": tid, "source": src_path.name, "path": tpath.name,
                "row_off": int(win.row_off), "col_off": int(win.col_off), "size": spec.size,
                "valid_frac": round(vfrac, 3), "geometry": box(*rasterio.transform.array_bounds(spec.size, spec.size, profile["transform"])),
            })
    index = gpd.GeoDataFrame(rows, geometry="geometry", crs=expected_crs) if rows else \
        gpd.GeoDataFrame(columns=["tile_id", "geometry"], geometry="geometry", crs=expected_crs)
    return index
