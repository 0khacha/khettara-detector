# Khettara Detector

![Raw CORONA 1970 scan of Jorf khettara rows, and the same scan with the shafts detected by the model](docs/assets/hero.png)

**Khettara Detector finds the shafts of old underground water channels (khettaras) on declassified 1970 spy-satellite imagery (F1 0.89 at 5 m on a held-out test band), links them into lines (23 of 24 held-out khettaras recovered) and measures what changed by 1980 and 2026.**

*Jorf, CORONA 1970, held-out test band. Left: the raw scan; each white dot is the spoil mound around a shaft. Right: the shafts the model detected (orange circles). Automatic output, not checked by the annotator. Imagery: CORONA, USGS EROS.*

This personal research project maps khettaras (qanats) from declassified satellite imagery and measures how they changed between 1970, 1980 and 2026. It covers two areas:

- **Jorf / Fezna**, the method pilot, on CORONA KH-4B imagery from 1970 (frame DS1110-2221DF004, strip c).
- **The lower Todgha**, on HEXAGON KH-9 imagery from 1980 (frames D3C1216-100126A021 and A022) and CORONA strip d.

Every number below is computed by `scripts/build_results.py` and stored in `results/results.json`; this README is filled from that file. Runs and decisions are logged in `docs/experiments.md`.

## Key results

![Table of key results](docs/img/key_numbers.png)

*Key numbers, from `results/results.json`. They come from annotations and image analysis, without field validation.*

The main limits are listed under Limitations below.

## Quick demo

![Raw CORONA scan, detected shafts, linked lines](docs/assets/detect.gif)

```bash
pip install -e ".[dev,dl]"
python scripts/demo.py            # -> outputs/demo.png
```

This runs the shipped U-Net (`models/unet_corona_jorf_1970.pt`, the model behind the test-band result) on `sample/corona_jorf_1970_sample.png`, a crop of the held-out Jorf test band that the model never saw in training, and writes the scan with the detected shafts (cyan) and linked lines (orange). It runs on a CPU in seconds. The sample is CORONA imagery (USGS EROS, public domain). `python scripts/demo.py --image <your crop>` runs it on another panchromatic CORONA scan crop at native resolution.

## Shaft annotation and detection on CORONA 1970

![CORONA 1970 with annotated shafts and lines](docs/img/corona_annotations.png)

*Jorf (region B), CORONA 1970, 600 m square: annotated shafts (cyan) and khettara lines (orange).*

At Jorf the annotations cover 5,054 shafts and 125 lines on the raw scan. Strip c was georeferenced with 341 automatic GCPs against Sentinel-2 (panoramic outlier screen, TPS warp). Error by block cross-validation (bands of 2000 scan columns held out): median 8.3 m, RMSE 16.2 m, 95th percentile 34.5 m. It is measured against the 10 m Sentinel-2 image, whose own geolocation error is not included.

Shafts are detected with a small U-Net heatmap model. Tolerances are converted to scan pixels with the nominal 1.8 m pixel: "5 m" is 2.78 scan pixels, i.e. 5.7–5.9 m on the ground at the scale measured in the test band (2.07 × 2.12 m per pixel).

| Model | F1 at 5 m, held-out test band (1,073 shafts) | 95% CI (block bootstrap) |
|---|---|---|
| U-Net heatmap | **0.890** | 0.858–0.915 |
| LoG + chain baseline | 0.618 | 0.538–0.683 |

Linking the detected shafts recovers 23 of the 24 test khettaras (length F1 0.897 at 10 m, 0.847 at 5 m; clean held-out scoring).

*After linking fix; not a clean held-out estimate:* 24 of 24, length F1 0.923 at 10 m and 0.879 at 5 m. The fix makes links follow the local direction of the shaft rows, so short fragments in neighbouring parallel rows are not joined across. It was added after diagonal links were seen on a test-band image (its setting was chosen on the dev units), so these figures are not used as the result.

![Out-of-fold model detections](docs/img/model_detections.png)

*Same square, detections at threshold 0.4 from the model trained without region B: 102 true positives, 6 false positives, 6 missed shafts at 5 m. Whole region B unit: F1 0.877 (765 shafts).*

## Khettara lines and flow direction

![1970 khettaras oriented by the DEM](docs/img/flow_directions.png)

*1970 khettaras oriented head to mouth from the Copernicus DEM: 51 of 125 lines drop at least 3.0 m and are drawn from head to mouth (median slope 2.7 per mille; length-weighted mean flow azimuth 92°); the other 74 (median length 419 m) drop less and are left undecided.*

## Preliminary transfer to HEXAGON 1980 (lower Todgha)

![HEXAGON 1980 ring-shaped shaft mounds](docs/img/hexagon_todgha_rings.png)

*Lower Todgha (zt2), HEXAGON 1980 at 1 m, 440 m square: shafts appear as rings with dark centres, unlike the bright CORONA mounds; right: the 39 annotated shafts.*

**Preliminary transfer.** Adapted with hand labels plus pseudo labels and scored on hand labels only, the Jorf model reaches a mean **F1 at 5 m of 0.52** on HEXAGON over four spatially blocked folds (block-bootstrap 95% CI 0.38–0.60; t-based 95% CI across folds 0.27–0.77). This is preliminary: 13 hand-labelled windows in one valley, CIs wider than ±0.15, and no untouched test data left.

### More windows with pseudo labels

18 more HEXAGON windows of 1 km² were added across the lower Todgha, at least 400 m from every hand-labelled window and from each other, so no window overlaps another: 6 where the adapted model makes no confident detection, 6 with a few and 6 with many. They were labelled automatically: detections of the adapted model above a high-confidence threshold became pseudo labels, kept in a separate layer (`source = pseudo`) and never mixed with the hand labels (`source = manual`); weaker detections were masked as low-confidence areas. In each fold the labelling model and both thresholds were chosen from the other folds only. This gave only 100 pseudo labels: away from the three known zones the model finds few confident shafts, so the new windows mostly add terrain without khettaras.

F1 at 5 m, spatially blocked 4-fold cross-validation (each window is its own block; every fold is scored). Per fold and mean: 95% block-bootstrap CI.

| Model trained on | Labels scored against | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Mean (bootstrap CI) | Mean, t-based CI across folds |
|---|---|---|---|---|---|---|---|
| hand labels | hand labels | 0.65 (0.46–0.80) | 0.59 (0.12–0.76) | 0.29 (0.06–0.49) | 0.19 (0.04–0.28) | 0.43 (0.30–0.51) | 0.08–0.79 |
| hand + pseudo labels | hand labels | 0.65 (0.45–0.79) | 0.63 (0.12–0.78) | 0.47 (0.14–0.66) | 0.32 (0.24–0.45) | **0.52** (0.38–0.60) | 0.27–0.77 |
| hand labels | hand + pseudo labels (agreement, not accuracy) | 0.70 (0.53–0.82) | 0.67 (0.45–0.81) | 0.39 (0.21–0.56) | 0.40 (0.26–0.64) | 0.54 (0.44–0.63) | 0.28–0.81 |
| hand + pseudo labels | hand + pseudo labels (agreement, not accuracy) | 0.67 (0.52–0.79) | 0.68 (0.46–0.79) | 0.55 (0.32–0.69) | 0.45 (0.33–0.63) | 0.59 (0.49–0.66) | 0.41–0.76 |

- **Only the rows scored against hand labels measure accuracy.** The rows scored against hand + pseudo labels compare a model with labels made by the same kind of model on the same image: they measure agreement, not accuracy, and are higher for that reason.
- Training with the pseudo labels raises the mean F1 on hand labels from 0.43 to 0.52, mostly in fold 2 and fold 3.
- **The uncertainty is still wider than ±0.15.** Per-fold CIs reach ±0.33, and the t-based CI across folds is ±0.25. The bootstrap CI of the mean (±0.11) is narrower only because it keeps the four folds fixed and resamples tiles within them; the folds differ much more than that.
- The hand-labelled sample is unchanged (13 windows, 457 shafts). Pseudo labels do not replace more hand labels.

### Hand labels only (earlier result)

The Jorf model finds almost nothing on HEXAGON (held-out fold F1 0.00). After adaptation on the other folds:

- held-out fold (68 shafts): F1 at 5 m 0.29 (95% CI 0.06–0.49);
- 4-fold rotation: mean F1 0.43 (t-based 95% CI 0.08–0.79).

They depend on the starting Jorf model: the same procedure started from the earlier Jorf model (trained before duplicate shafts were deleted from the annotations) gives held-out F1 0.38 (95% CI 0.09–0.58) and a rotation mean of 0.51. These numbers are preliminary: one valley, 13 windows, and no untouched test data left.

## Change 1970 → 1980 and state in 2026

![CORONA 1970 and HEXAGON 1980 over the same Jorf khettaras](docs/img/change_1970_1980.png)

*Jorf, the same 800 m square in 1970 (CORONA, left) and 1980 (HEXAGON, right). Left: 1970 lines in green have a 1980 line drawn within 25 m; a stretch without one would be red (0 in this square). Lines stop at the wadi, where no shaft is visible. Right: the lines drawn on the 1980 image.*

This comparison uses annotations only; no model is involved (see the image above).

- **Jorf, lines.** 99.6% of the 66.2 km of 1970 lines have a 1980 line within 25 m. Stretches of three 1970 lines first had no 1980 line drawn; the annotator then checked the 1980 image and added 3 lines and 26 shafts (`annotator = MK`, note starting "added after a check by the annotator"). 257.7 m of 1970 lines, in 13 stretches of at least 1 m (257.3 m) and shorter slivers (the 5 longest are 21–68 m), still have no 1980 line; they were not checked.
- **Why no shaft counts.** Change is reported as line-length persistence only: 1,994 of the Jorf 1980 shafts are model pre-fill not yet checked by the annotator, so a count of surviving shafts would depend on whether that pre-fill is counted.
- **Lower Todgha.** 259 m (6.2%) of the 4.2 km of 1970 lines have no 1980 line drawn within 25 m, all on one line.
- **Sentinel-2 2026 (10 m).** At Jorf, 32.4% of the 1970 line length still shows a trace (95% CI 26.9%–37.7%, lines resampled; shifted controls 9.8%); this is a lower bound, not a survival rate. In the Todgha, lines are no more visible than controls (5.8% vs 9.7%). Land cover: the Jorf compared area is 97% bare or sparse; the Todgha zones are 8.7% vegetated.

![Detected 1970 lines on CORONA 1970 and on Sentinel-2 2026](docs/assets/change_2026.png)

*Jorf, held-out test band: lines linked from the shafts detected on CORONA 1970 (blue), drawn on CORONA 1970 (left) and Sentinel-2 2026 (right, its 10 m pixels shown as they are). Sentinel-2 at 10 m cannot resolve individual shafts: at most a row of brighter pixels remains along some lines. Contains modified Copernicus Sentinel data 2026.*

More figures are in `docs/img/figures/`: a comparison overview, the Todgha zt1 shafts, and Sentinel-2 2026 at Jorf.

## Limitations

- **No field validation:** nothing was checked on the ground.
- **No recent sub-metre imagery** was used: the 2026 state rests on 10 m Sentinel-2.
- **Sentinel-2 resolution:** at 10 m Sentinel-2 cannot resolve individual shafts, which explains the missing Todgha signal in 2026.
- **Small HEXAGON sample:** the HEXAGON transfer rests on 13 hand-labelled windows and 457 shafts; the 18 added windows carry only pseudo labels. The result is preliminary and its CIs are wide.
- **Unchecked points:** at Jorf, 1,994 model pre-fill points in the 1980 annotation were not checked by the annotator, so 11 of the 12 windows of that file stay `in_progress`. Shaft counts are therefore not used to measure change; only line lengths are.
- **Single annotator:** all annotations come from one person; there is no inter-annotator agreement.

## Future work

- Check a sample of lines and shafts in the field, starting with the 1970 stretches that have no 1980 line.
- Map the present state from recent sub-metre imagery instead of 10 m Sentinel-2.
- Label more HEXAGON windows by hand and keep an untouched test area, so the transfer result can be confirmed.
- Extend the inventory to the Tinghir frame (lower Todgha around Todgha Soufla).
- Add a second annotator on a subset of windows to measure agreement.

## Setup

```bash
py -3.12 -m venv .venv          # Python 3.11 or 3.12
.venv/Scripts/activate          # Windows; source .venv/bin/activate elsewhere
pip install -e ".[dev]"         # geo stack + pytest
pip install -e ".[dl]"          # PyTorch (U-Net)
pytest                          # all tests must pass
```

## Data

The imagery and intermediate files stay local; only the annotations in `data/annotations/` are distributed (see Licences). Sources and the rules for using them are in `docs/data_licences.md`.

| Data | How to get it | Where it goes |
|---|---|---|
| CORONA DS1110-2221DF004 | USGS EarthExplorer, "Declass 1" (free account; manual download) | `data/raw/corona/DS1110-2221DF004/` |
| HEXAGON D3C1216-100126A021 / A022 | USGS EarthExplorer, "Declass 3" (manual download) | `data/raw/hexagon/<frame>/` |
| Sentinel-2 L2A | `scripts/fetch_s2_stac.py --config configs/sentinel2_stac.yaml` (public STAC) or a Copernicus SAFE zip + `scripts/clip_sentinel2.py` | `data/raw/sentinel2/` |
| Copernicus DEM GLO-30 | `scripts/download_dem.py --config configs/dem.yaml` (and `dem_todgha.yaml`) | `data/raw/dem/`, `data/interim/dem/` |
| Annotations (shafts, lines, windows) | QGIS, following `docs/annotation_guide.md`; checked with `scripts/check_annotations.py` | `data/annotations/*.gpkg` |

The window lists and fold regions are versioned in `configs/splits/`.

## Reproduce

All commands are run from the repository root with `PYTHONPATH=src` (or after `pip install -e .`). Steps 1–7 need the imagery; step 8 recomputes every reported number from their outputs.

```bash
# 1. Georeferencing (automatic GCPs vs Sentinel-2 or HEXAGON, panoramic outlier screen, TPS warp)
python scripts/auto_gcps.py --config configs/auto_gcps.yaml                     # CORONA strip c
python scripts/auto_gcps.py --config configs/auto_gcps_corona_d.yaml            # strip d, global
python scripts/auto_gcps.py --config configs/auto_gcps_corona_d_local.yaml      # strip d, local vs HEXAGON
python scripts/auto_gcps.py --config configs/auto_gcps_hexagon_e.yaml           # also _f, _b, _c, _a021_c, _a021_c_local
python scripts/merge_gcps.py --local data/raw/hexagon/gcps/D3C1216-100126A021_c_local.points \
    --global data/raw/hexagon/gcps/D3C1216-100126A021_c.points --out data/raw/hexagon/gcps/D3C1216-100126A021_c_merged.points
python scripts/georef_corona.py --config configs/georef_corona.yaml
python scripts/georef_corona.py --config configs/georef_hexagon.yaml
python scripts/project_annotations.py --config configs/georef_corona.yaml \
    --gpkg data/annotations/DS1110-2221DF004.gpkg --out data/processed/annotations/DS1110-2221DF004_utm.gpkg

# 2. Annotation checks
python scripts/check_annotations.py data/annotations/DS1110-2221DF004.gpkg      # exit 1 on any problem (same for the other files)
python scripts/cut_unsupported_lines.py --config configs/cut_lines.yaml   # line parts without visible shafts (2026-12-08; no change on a second run)

# 3. Detector (Jorf, CORONA) and baseline
python scripts/tune_blob_baseline.py --config configs/splits.yaml
python scripts/train_heatmap.py --config configs/heatmap.yaml --cv
python scripts/train_heatmap.py --config configs/heatmap.yaml --final
python scripts/evaluate_test.py --config configs/heatmap.yaml --model data/interim/heatmap/model_final.pt --confirm-test

# 4. Lines and flow direction
python scripts/tune_lines.py --config configs/lines_round1.yaml
python scripts/evaluate_test_lines.py --heatmap configs/heatmap.yaml --lines configs/lines_round1.yaml \
    --model data/interim/heatmap/model_final.pt --out-dir data/interim/test_lines_round1 --confirm-test
python scripts/orient_lines.py --dem data/interim/dem/copernicus_glo30_pilot_jorf_utm30.tif \
    --in data/processed/annotations/DS1110-2221DF004_utm.gpkg --layer khettaras \
    --out data/processed/lines/DS1110-2221DF004_khettaras_oriented.gpkg
python scripts/orient_lines.py --dem data/interim/dem/copernicus_glo30_todgha_utm30.tif \
    --in data/annotations/D3C1216-100126A022.gpkg --layer khettaras \
    --out data/processed/lines/D3C1216-100126A022_khettaras_oriented.gpkg

# 5. Preliminary transfer to HEXAGON (lower Todgha)
python scripts/run_hexagon_transfer.py --config configs/heatmap_hexagon.yaml --confirm-test
python scripts/run_hexagon_pseudo.py --config configs/hexagon_pseudo.yaml --select          # 18 more windows
python scripts/run_hexagon_pseudo.py --config configs/hexagon_pseudo.yaml --confirm-test    # pseudo labels + scores

# 6. Change 1970 -> 1980 (annotations only, no model)
python scripts/compare_dates.py --config configs/compare_todgha_1970_1980.yaml
python scripts/compare_dates_windows.py --config configs/compare_jorf_1970_1980.yaml       # 1980 shafts kept by the annotator
python scripts/compare_dates_windows.py --config configs/compare_jorf_1970_1980_all.yaml   # + unchecked pre-fill

# 7. State in 2026 (Sentinel-2)
python scripts/change_s2.py --config configs/change_s2.yaml
python scripts/change_s2.py --config configs/change_s2_todgha.yaml
python scripts/landcover_s2.py --config configs/landcover_s2.yaml

# 8. Numbers, README and images
python scripts/build_results.py --render
python scripts/make_readme_images.py --out docs/img
python scripts/make_figures.py --out docs/img/figures
python scripts/make_guide_images.py --out docs/img/annotation
python scripts/make_launch_assets.py --config configs/launch_assets.yaml   # docs/assets/ and the demo sample tile

# 9. Annotation release (drops the places layer)
python scripts/export_release.py --out <release>/data/annotations
```

The annotation windows, folds and pre-fills were created once, before annotation; these commands are kept as the record of how (re-running them overwrites the annotation files):

```bash
python scripts/make_splits.py --config configs/splits.yaml                    # CORONA windows and folds
python scripts/setup_annotation.py --config configs/splits.yaml               # empty CORONA annotation file
python scripts/preannotate_window.py --config configs/splits.yaml --window <id>   # pre-annotated training windows
python scripts/prefill_windows.py --config configs/prefill_todgha_1970.yaml   # Todgha 1970 pre-fill (blob detector)
python scripts/propose_splits_map.py --config configs/splits_hexagon.yaml     # HEXAGON candidate windows
python scripts/propose_zone_blocks.py --config configs/splits_hexagon.yaml    # HEXAGON zone sections (folds)
python scripts/draw_hexagon_windows.py --config configs/splits_hexagon.yaml   # HEXAGON test fold and random windows
python scripts/prefill_hexagon_jorf1980.py --config configs/prefill_jorf_1980.yaml   # Jorf 1980 pre-fill (HEXAGON U-Net)
# QGIS projects (run with QGIS's own Python): scripts/qgis/make_project_hexagon.py, scripts/qgis/make_project_jorf1980.py
```

Test sets are scored with `--confirm-test` only; every scoring is logged as **[TEST]** in `docs/experiments.md`.

## Repository layout

- `src/khettara/`: library code.
  - `data/`: annotations, georeferencing, splits, tiling.
  - `models/`: blob baseline, U-Net heatmap.
  - `lines/`: linking and flow direction.
  - `eval/`: metrics and bootstrap.
  - `change/`: date comparison and Sentinel-2 indicators.
  - `viz/`: drawing helpers for the images.
- `scripts/`: the command-line steps above; `scripts/qgis/` builds the QGIS annotation projects.
- `models/`: the CORONA U-Net weights used by the quick demo.
- `sample/`: the quick-demo CORONA tile.
- `configs/`: every parameter behind a reported number.
- `results/results.json`: every reported number.
- `tests/`: unit tests (`pytest`), including a check that this README matches `results/results.json`.
- `docs/`:
  - `experiments.md`: results log;
  - `annotation_guide.md`: annotation guide;
  - `data_licences.md`: data licences;
  - `related_work.md`: related work;
  - `templates/`: the template this README is filled from;
  - `img/`: README images and figures.
  - `assets/`: the hero image and the detection GIF.

## Licences

- **Code:** MIT (`LICENSE`).
- **Annotations** (`data/annotations/*.gpkg`: shafts, lines, windows), exported with `scripts/export_release.py`: **CC BY 4.0** (`LICENSE-annotations.md`).
  - Points with `annotator = baseline_prefill_unchecked` are unchecked model pre-fill, not validated annotations.
  - Points and lines with a note starting "added after a check by the annotator" were added after a check of the 1980 image by the annotator (Jorf 1980, `annotator = MK`, see `docs/experiments.md`).
- **Place names** (`places` layer, OpenStreetMap ODbL / GeoNames CC BY 4.0) are not distributed.
- **Model weights** (`models/`): MIT, with the code.
- **Imagery** is not redistributed, except the CORONA quick-demo tile (`sample/`, public domain) and the images in `docs/`. Credits:
  - CORONA and HEXAGON: "USGS EROS, declassified imagery";
  - Sentinel-2: "Contains modified Copernicus Sentinel data 2026";
  - Copernicus DEM (hillshade and flow directions): "produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved".
- Google Earth / Google Maps imagery is not used. Rules per source: `docs/data_licences.md`.
