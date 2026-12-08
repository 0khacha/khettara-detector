"""Build the QGIS annotation project for HEXAGON 1980 at Jorf (A021 c + A022 b) (run with QGIS's Python, not the venv).

  "C:/Program Files/QGIS 3.44.15/bin/python-qgis-ltr.bat" scripts/qgis/make_project_jorf1980.py

Layer order (top -> bottom): places, shafts, khettaras, windows, candidates (proposal), buffers, blocks,
HEXAGON f + e (1980, 1 m), Sentinel-2 2026 (hidden), DEM (hidden). Default values: id auto-increment,
annotator 'MK', confidence 3, window_id / source_image from the window under the point. Paths are saved
relative to the project file. Re-running overwrites the project (not the data).
"""

from __future__ import annotations

import sys
from pathlib import Path

from qgis.core import (QgsApplication, QgsCategorizedSymbolRenderer, QgsContrastEnhancement, QgsDefaultValue,
                       QgsFillSymbol, QgsLineSymbol, QgsMarkerSymbol, QgsPalLayerSettings, QgsProject,
                       QgsRasterLayer, QgsRendererCategory, QgsTextFormat, QgsVectorLayer,
                       QgsVectorLayerSimpleLabeling, QgsCoordinateReferenceSystem, QgsRasterMinMaxOrigin)
from qgis.PyQt.QtGui import QColor

ROOT = Path(__file__).resolve().parents[2]
FRAME = "D3C1216-100126A021_jorf1980"
GPKG = ROOT / "data" / "annotations" / f"{FRAME}.gpkg"
OUT = ROOT / "data" / "annotations" / FRAME / f"{FRAME}.qgz"
RASTERS = [("HEXAGON 1980 — A022 b (Jorf z2)", ROOT / "data/interim/hexagon_georef/D3C1216-100126A022_b.tif"),
           ("HEXAGON 1980 — A021 c (Jorf z1)", ROOT / "data/interim/hexagon_georef/D3C1216-100126A021_c.tif")]
S2 = ROOT / "data/interim/sentinel2/T30RUV_20261009_TCI_clip.tif"
DEM = ROOT / "data/interim/dem/copernicus_glo30_pilot_jorf_utm30.tif"


def vlayer(path: Path, layer: str, name: str) -> QgsVectorLayer:
    lyr = QgsVectorLayer(f"{path}|layername={layer}", name, "ogr")
    if not lyr.isValid():
        sys.exit(f"invalid layer {path}:{layer}")
    return lyr


def set_default(lyr: QgsVectorLayer, field: str, expr: str) -> None:
    lyr.setDefaultValueDefinition(lyr.fields().indexOf(field), QgsDefaultValue(expr, False))


def labels(lyr: QgsVectorLayer, field: str, color: str, size: float = 8) -> None:
    s = QgsPalLayerSettings()
    s.fieldName = field
    fmt = QgsTextFormat()
    fmt.setColor(QColor(color))
    fmt.setSize(size)
    s.setFormat(fmt)
    lyr.setLabeling(QgsVectorLayerSimpleLabeling(s))
    lyr.setLabelsEnabled(True)


def stretch(r: QgsRasterLayer) -> None:
    r.setContrastEnhancement(QgsContrastEnhancement.StretchToMinimumMaximum, QgsRasterMinMaxOrigin.CumulativeCut)
    r.resampleFilter().setZoomedInResampler(None)


def main() -> None:
    QgsApplication.setPrefixPath(str(Path(sys.executable).parents[1] / "apps" / "qgis-ltr"), True)
    app = QgsApplication([], False)
    app.initQgis()
    prj = QgsProject.instance()
    prj.setCrs(QgsCoordinateReferenceSystem("EPSG:32630"))
    prj.writeEntryBool("Paths", "/Absolute", False)

    rasters = []
    for name, p in RASTERS:
        r = QgsRasterLayer(str(p), name)
        stretch(r)
        rasters.append(r)
    s2 = QgsRasterLayer(str(S2), "Sentinel-2 2026-10-09 (contexte)")
    dem = QgsRasterLayer(str(DEM), "MNT Copernicus GLO-30")

    windows = vlayer(GPKG, "windows", f"{FRAME} — windows")
    wc = [QgsRendererCategory(v, QgsFillSymbol.createSimple(
              {"color": "0,0,0,0", "outline_color": c, "outline_width": "0.9"}), v)
          for v, c in (("todo", "255,140,0"), ("in_progress", "255,255,0"), ("done", "0,200,0"), ("unusable", "128,128,128"))]
    windows.setRenderer(QgsCategorizedSymbolRenderer("status", wc))
    labels(windows, "window_id", "#ff8c00", 9)

    khet = vlayer(GPKG, "khettaras", f"{FRAME} — khettaras")
    khet.setRenderer(khet.renderer().__class__(QgsLineSymbol.createSimple({"color": "30,120,255", "width": "0.6"})))
    shafts = vlayer(GPKG, "shafts", f"{FRAME} — shafts")
    shafts.setRenderer(shafts.renderer().__class__(QgsMarkerSymbol.createSimple(
        {"name": "circle", "color": "0,0,0,0", "outline_color": "255,0,0", "outline_width": "0.5", "size": "2.6"})))
    places = vlayer(GPKG, "places", f"{FRAME} — lieux (remarques)")
    places.setRenderer(places.renderer().__class__(QgsMarkerSymbol.createSimple(
        {"name": "star", "color": "255,0,255", "outline_color": "0,0,0", "size": "4"})))
    labels(places, "name", "#ff00ff", 9)

    win_expr = "array_first(overlay_within('{w}', \"window_id\"))".format(w=windows.id())
    src_expr = "array_first(overlay_within('{w}', \"source_image\"))".format(w=windows.id())
    for lyr in (shafts, khet, places):
        set_default(lyr, "id", 'coalesce(maximum("id"), 0) + 1')
        set_default(lyr, "annotator", "'MK'")
    for lyr in (shafts, khet):
        set_default(lyr, "window_id", win_expr)
        set_default(lyr, "source_image", src_expr)
    set_default(shafts, "confidence", "3")

    root = prj.layerTreeRoot()
    for lyr in (shafts, khet, windows, places):
        prj.addMapLayer(lyr, False)
        root.addLayer(lyr)
    for r in rasters[::-1]:
        prj.addMapLayer(r, False)
        root.addLayer(r)
    for r in (s2, dem):
        if r.isValid():
            prj.addMapLayer(r, False)
            root.addLayer(r).setItemVisibilityChecked(False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ok = prj.write(str(OUT))
    print(f"{'wrote' if ok else 'FAILED'} {OUT}; layers: {[l.name() for l in root.findLayers()]}")
    app.exitQgis()


if __name__ == "__main__":
    main()
