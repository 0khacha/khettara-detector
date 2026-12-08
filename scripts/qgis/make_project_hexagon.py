"""Build the QGIS annotation project for HEXAGON D3C1216-100126A022 (run with QGIS's Python, not the venv).

  "C:/Program Files/QGIS 3.44.15/bin/python-qgis-ltr.bat" scripts/qgis/make_project_hexagon.py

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
FRAME = "D3C1216-100126A022"
GPKG = ROOT / "data" / "annotations" / f"{FRAME}.gpkg"
PROPOSAL = ROOT / "data" / "processed" / "splits" / f"{FRAME}_proposal.gpkg"
PROPOSAL_V2 = ROOT / "data" / "processed" / "splits" / f"{FRAME}_proposal_v2.gpkg"
ZONES = ROOT / "configs" / "splits" / f"{FRAME}_zones.geojson"
OUT = ROOT / "data" / "annotations" / FRAME / f"{FRAME}.qgz"
RASTERS = [("HEXAGON 1980 — f (Tinghir)", ROOT / "data/interim/hexagon_georef" / f"{FRAME}_f.tif"),
           ("HEXAGON 1980 — e (bas Todgha)", ROOT / "data/interim/hexagon_georef" / f"{FRAME}_e.tif")]
S2 = ROOT / "data/raw/sentinel2/S2B_30RTV_20260924_0_L2A/visual.tif"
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
    s2 = QgsRasterLayer(str(S2), "Sentinel-2 2026-09-24 (contexte)")
    dem = QgsRasterLayer(str(DEM), "MNT Copernicus GLO-30")

    blocks = vlayer(PROPOSAL, "blocks", "Blocs (proposition)")
    blocks.setRenderer(blocks.renderer().__class__(QgsFillSymbol.createSimple(
        {"color": "0,0,0,0", "outline_color": "255,215,0", "outline_width": "0.8"})))
    labels(blocks, "block_id", "#ffd700", 14)
    buffers = vlayer(PROPOSAL, "buffers", "Tampons (hors plis)")
    buffers.setRenderer(buffers.renderer().__class__(QgsFillSymbol.createSimple(
        {"color": "255,215,0,70", "outline_style": "no"})))
    cands = vlayer(PROPOSAL, "candidates", "Fenêtres candidates (proposition)")
    cats = [QgsRendererCategory(True, QgsFillSymbol.createSimple(
                {"color": "0,0,0,0", "outline_color": "255,40,40", "outline_width": "0.6"}), "lignes vues"),
            QgsRendererCategory(False, QgsFillSymbol.createSimple(
                {"color": "0,0,0,0", "outline_color": "0,200,255", "outline_width": "0.25"}), "candidate")]
    cands.setRenderer(QgsCategorizedSymbolRenderer("lines_seen", cats))
    labels(cands, "cand_id", "#00c8ff", 7)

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
    places = vlayer(GPKG, "places", f"{FRAME} — lieux connus (remarques)")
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

    zones = QgsVectorLayer(str(ZONES), "Zones à khettaras (éditable)", "ogr")
    zones.setRenderer(zones.renderer().__class__(QgsFillSymbol.createSimple(
        {"color": "0,200,255,40", "outline_color": "0,200,255", "outline_width": "0.8"})))
    labels(zones, "zone_id", "#00c8ff", 11)
    v2_blocks = vlayer(PROPOSAL_V2, "blocks", "v2 — sections = plis")
    v2_blocks.setRenderer(v2_blocks.renderer().__class__(QgsFillSymbol.createSimple(
        {"color": "0,0,0,0", "outline_color": "255,215,0", "outline_width": "0.8"})))
    labels(v2_blocks, "block_id", "#ffd700", 11)
    v2_buf = vlayer(PROPOSAL_V2, "buffers", "v2 — tampons")
    v2_buf.setRenderer(v2_buf.renderer().__class__(QgsFillSymbol.createSimple({"color": "255,215,0,90", "outline_style": "no"})))
    v2_win = vlayer(PROPOSAL_V2, "zone_windows", "v2 — fenêtres de zone")
    v2_win.setRenderer(v2_win.renderer().__class__(QgsFillSymbol.createSimple(
        {"color": "0,0,0,0", "outline_color": "255,40,40", "outline_width": "0.5"})))
    labels(v2_win, "window_id", "#ff2828", 9)

    root = prj.layerTreeRoot()
    for lyr in (places, shafts, khet, windows, zones, v2_win, v2_buf, v2_blocks):
        prj.addMapLayer(lyr, False)
        root.addLayer(lyr)
    v1 = root.addGroup("Proposition v1 (5 bandes, abandonnée)")
    for lyr in (cands, buffers, blocks):
        prj.addMapLayer(lyr, False)
        v1.addLayer(lyr)
    v1.setItemVisibilityChecked(False)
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
