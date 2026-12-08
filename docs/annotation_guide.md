# Annotation guide

The rules followed for every annotation file in `data/annotations/`. CORONA 1970 is annotated on the **raw scan** in "frame pixel space" (1 unit = 1 scan pixel) and later mapped to EPSG:32630 through the frame's GCPs; HEXAGON 1980 is annotated on the georeferenced segments (EPSG:32630, 1 m). Images: `python scripts/make_guide_images.py`.

## 1. Setup in QGIS (CORONA frame `DS1110-2221DF004`)

1. Windows and the annotation file are created once by `python scripts/make_splits.py --config configs/splits.yaml` and `python scripts/setup_annotation.py --config configs/splits.yaml`.
2. In QGIS, add the four rasters `data/annotations/DS1110-2221DF004/strip_*.vrt`. They sit side by side (strip k starts at x = k × 40000).
3. Add the layers `windows`, `shafts`, `khettaras` from `data/annotations/DS1110-2221DF004.gpkg`.
4. Set the project CRS to the layers' CRS ("DS1110-2221DF004 scan pixels"). Ignore QGIS warnings about an unknown / engineering CRS; do not let QGIS reproject anything.
5. Raster style: single-band grey, min/max = cumulative 1–99 %, and contrast enhancement on the current canvas ("Update min/max on zoom").
6. Work at 1:1 to 1:2 screen zoom (1 scan pixel ≥ 1 screen pixel).
7. Snapping off. Set the `annotator` default value to your initials (Layer properties → Attributes form → Default value).

## 2. Windows

Every point and line lies inside a polygon of the `windows` layer. Attributes:

- `mode`: `from_scratch` (start empty, annotate everything yourself; these windows are used for evaluation) or `preannotated` (start from detector output, check every point; used for training only).
- `selection`: `zone` (cut from areas where khettara lines are visible on overviews, `configs/splits/DS1110-2221DF004_zones.csv`; each window lies in one spatial block, so its fold is fixed) or `random` (random ground away from the zones, to measure false positives; a window with no shaft is a valid result).
- `status`: `todo`, `in_progress`, `done` (exhaustively annotated) or `unusable` (scan defect; write the reason in `notes`).

## 3. What to annotate

**One point per shaft**, at the centre of the spoil mound (bright dot on CORONA). If a dark central hole is visible, click the hole. Annotate every shaft whose centre is inside the window, including shafts of lines that continue outside it.

| `confidence` | Meaning |
|---|---|
| 3 | Clear mound, part of a visible line |
| 2 | Faint or partly erased mound, but in line with clear neighbours |
| 1 | Probably a shaft (right size, roughly in line), but could be something else |

If a dot does not reach confidence 1, do not click it; write a note on a neighbouring point instead.

**Lines (`khettaras` layer):** for each khettara in the window, draw one LineString through its shafts, from the upstream end (mother well side, away from the oasis) toward the outlet if the direction is clear. If not, draw it in any direction and write `direction?` in `notes`. Split a line where it clearly forks.

### Positives

![khettara lines](img/annotation/pos_lines.png)
*Parallel khettaras (strip c, column 21000, row 2300, 560 × 360 scan px, enlarged ×2).*

![close-up](img/annotation/pos_closeup.png)
*Close-up (strip c, column 21000, row 2430, ×5): bright mounds in a gently curving line. Each bright dot = one point, confidence 3.*

### Hard cases

![faint lines](img/annotation/hard_faint.png)
*(strip c, column 21330, row 2380, ×4) Faint, degraded alignments at the top and bottom among grainy texture. Dots that continue a line: confidence 2; scattered bright specks that do not line up: no point.*

### Negatives (do not annotate)

![oasis interior](img/annotation/neg_oasis.png)
*(strip c, column 21780, row 2300, ×3) Oasis interior: dark dots in rows along field edges (trees). Not shafts. Annotate shafts inside an oasis only where the line is clearly continuous from outside.*

![trees along a wadi](img/annotation/neg_wadi_trees.png)
*(strip a, column 25900, row 1400, ×2) Dark dots along a wadi bed: vegetation following the drainage. Dark (not bright), irregular spacing, following a meandering channel. Not shafts.*

Other look-alikes, without an example in this frame: modern wells (single, often with a track to them), boulders and rock outcrops (irregular, on slopes), tombs and ruins (larger, often rectangular), erosion pits, film grain and dust specks (1–2 px, very sharp, no mound halo).

## 4. Rules that protect the evaluation

- `from_scratch` windows: no detector output is ever loaded into them.
- Do not look at model predictions before finishing a window.
- Clear any layer filter on `shafts` before adding points: a filter hides existing points (they get clicked twice) and makes the `id` default restart from the filtered maximum (duplicate ids).
- Do not move or resize windows. If a window is unusable, set `status = unusable` with a note.
- A window may be set to `done` only when no point with `annotator = baseline_prefill_unchecked` is left in it; `python scripts/check_annotations.py` refuses the file otherwise.
- Back up `data/annotations/` after each session (it is not in git); write anything ambiguous in `notes`.

## 5. HEXAGON (KH-9, 1980)

Lower Todgha: project `data/annotations/D3C1216-100126A022/D3C1216-100126A022.qgz`, built by `scripts/qgis/make_project_hexagon.py` (re-running it overwrites the project, never the data). Annotate on the georeferenced segments (EPSG:32630, north up, 1 m/px). Defaults are preset: id, annotator, confidence 3, `window_id` and `source_image` from the window under the point.

**Shafts and trees both appear as dark dots on HEXAGON** (on CORONA at Jorf, shafts are bright mounds). The criteria below are used to tell them apart; panels A–D show dark dots in four arrangements. Which panels show shafts and which show trees has not been confirmed by the annotator.

![HEXAGON dark dots](img/annotation/hexagon_dark_dots.png)

- **Shaft** if most of: dots of the same size; regular spacing; a straight or gently curving line of at least 4; on bare ground outside fields and gardens; a faint dark trace (gallery) or light ring (spoil) along the dots; the line runs downslope towards a ksar or fields. Heads are often upslope in Ahl Todgha / El Hart land (de Haas & El Ghanjou 2000, p. 7).
- **Light ring with a dark centre**: the clearest shaft signature on HEXAGON at 1 m (seen in zt2 near x 271.4 km and zt3 near x 273.7 km). A solid dark blob without a ring is more likely a tree.
- **Tree** if: sizes vary; clustered; inside or along fields, gardens, walls, tracks, open canals or wadi beds; planted grids inside a walled plot (regular, but a grid, not a line).
- **Roads and tracks:** a track lined with trees or marker stones can look like a line of dots. A khettara has no roadway: if the dots run along a pale carriageway or wheel ruts, it is a track.
- **Regularity alone is not enough.** In doubt: confidence 1 and a note `tree?`, `track?` or `shaft?`.
