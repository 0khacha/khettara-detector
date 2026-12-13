# Experiments log

One entry per run. Test block touches are logged with **[TEST]**. Entries keep the numbers of their date; the current
numbers are in `results/results.json`, and the corrections made by the audit of 2026-12-08 are listed at the end.

| Date | Git hash | Config | Data version | Metrics | Conclusion |
|---|---|---|---|---|---|
| 2026-11-06 | aba2305 | configs/baseline_blob.yaml (window 21000,2300,1100,700 of DS1110-2221DF004_c) | raw scan, no annotations | none (qualitative only): 1025 blobs, 899 kept | Blob LoG at z-threshold 1.5 catches nearly all visible mounds; chain filter removes most isolated desert blobs; false chains inside the oasis (field/tree texture). Needs annotations for P/R. |
| 2026-11-07 | e6f90ae | scripts/tune_blob_baseline.py, 180 settings (threshold × chain params); best: threshold 1.5, max_spacing 22, max_turn 25, min_chain 3, max_gap_ratio 2.5 | annotations: 11 dev windows (done, from_scratch, folds 0–3), 147 reference shafts (w0_003 124, w0_004 23), 9 windows with none | best pooled F1@5m 0.004 (P 0.002, R 0.048); ~106 false positives per Mpx on empty windows; threshold 1.0 reaches R@5m 0.39 at ~2400 FP/Mpx | LoG + chain filter does not separate shafts from rock/plain/oasis texture on this frame; it stays as the classical baseline, the deep model has to do the work. Dev set is small and mostly faint lines (TODO: more train-fold positives). |
| 2026-11-08 | eefb3d5 | configs/heatmap.yaml (U-Net base 16 depth 3, sigma 1.5 px, 3000 steps, CPU); leave-one-fold-out over dev folds 0–3; threshold 0.5 chosen on pooled out-of-fold F1@5m | annotations: all 22 windows done (5060 shafts); scored = same 11 from-scratch dev windows as baseline (147 shafts, all fold 0); pre-annotated windows train only | pooled P/R/F1@5m 0.38/0.054/0.095 (3m same; 10m 0.43/0.061/0.107); FP on empty windows 0.6/Mpx (baseline: F1 0.004, ~106/Mpx) | Far fewer false positives than the baseline, but recall is ~5%. The only scored fold (0) was predicted by a model trained on 106 shafts (w3_012) that overfit (train loss 0.02 vs ~0.4–0.5 for other folds). The dev CV cannot measure the model trained on all dev data; needs train-fold positives outside fold 0 (second frame). |
| 2026-11-08 | bb93950 (+ --folds/--out-dir CLI) | configs/heatmap.yaml with --steps 1000 (variant fixed before running), fold 0 only | as previous row; fold 0 scored (147 shafts), model trained on 106 shafts | fold 0 @5m, best threshold 0.2: P/R/F1 0.51/0.16/0.24 (3000 steps, best threshold 0.1: 0.35/0.13/0.19); recall at every threshold higher than 3000 steps (max 0.21 at 0.1) | Fewer steps reduce overfitting when training positives are few (train loss 0.12 vs 0.02). Recall stays ≤21%: data-limited. Single fold, 147 shafts, chosen on the same fold, so weak evidence; config default kept at 3000 (full-dev models were not overfitting, loss ~0.4–0.5). |
| 2026-11-08 | f69798c | **folds v2.** scripts/tune_blob_baseline.py, same 180-setting grid; best: threshold 1.5, max_spacing 22, max_turn 15, min_chain 3, max_gap_ratio 2.5 | fold regions v2; 17 dev units (from scratch, folds 0–3), 2344 reference shafts | pooled P/R/F1@5m 0.136/0.486/0.212; per fold F1@5m 0.439 / 0.181 / 0.006 (folds 0/1/2), mean 0.209, 95% CI [0, 0.75] (t, clipped); ~96 FP/Mpx on empty units | Baseline on v2 dev set: finds half the shafts but ~7 FP per TP; useless in z2 (fold 2). |
| 2026-11-08 | f69798c | **folds v2.** configs/heatmap.yaml (unchanged: U-Net base 16 depth 3, 3000 steps); leave-one-fold-out over dev folds 0–3; threshold 0.4 chosen on pooled out-of-fold F1@5m | fold regions v2; same 17 dev units scored (2344 shafts); pre-annotated units train only | pooled P/R/F1@5m 0.904/0.772/0.833 (3m 0.882/0.753/0.812; 10m 0.907/0.774/0.835); per fold F1@5m 0.897 / 0.813 / 0.415, mean 0.708, 95% CI [0.07, 1] (t, clipped, 3 folds); 2.0 FP/Mpx on empty units | U-Net beats the baseline in every fold (F1@5m 0.83 vs 0.21 pooled, ~50x fewer FP on empty ground). Folds 0/1 (z1) likely optimistic: the same khettaras run through neighbouring train folds across 300 px buffers. z2 (fold 2, faint lines, rough terrain, little from-scratch training data) is the weak spot at F1 0.42. CI is wide with 3 folds. |
| 2026-11-08 | a93e82f | **[TEST]** scripts/evaluate_test.py; U-Net final (configs/heatmap.yaml, all dev units, 3000 steps, threshold 0.4 from dev CV); baseline configs/baseline_blob.yaml (v2-tuned) | folds v2; test fold 4 = band A: w4_016_A, w4_017_A (1073 shafts) + empty random w4_014, w4_015 | U-Net P/R/F1 @3m 0.862/0.847/0.854, @5m 0.893/0.878/0.885, @10m 0.896/0.881/0.888; 4.9 FP/Mpx empty. Baseline @5m 0.731/0.536/0.618; 29.6 FP/Mpx empty | U-Net clearly beats the baseline on unseen ground (F1@5m 0.89 vs 0.62). One test fold, so no CI; band A is z1 with clear lines and its khettaras continue into training band B across a 300 px buffer, so expect lower numbers on z2-like terrain and on other frames. Test band A is now spent for this frame. |
| 2026-11-08 | (this commit) | scripts/tune_lines.py, configs/lines.yaml; greedy linking (≤2 links/shaft, turn limit, aligned gap bridging), grid 4×3×4×3; chosen max_spacing 30 px, max_turn 45°, gap_max 100 px, min_shafts 3 | folds v2 dev units (17, from scratch); shafts = U-Net out-of-fold at 0.4; reference = `khettaras` layer clipped to units, pieces ≥30 px (85 pieces, 28.9k px) | @10m: 69% of reference khettaras recovered (≥50% length), length recall 0.75, length precision 0.98, length-F1 0.85 (@5m: 67%, F1 0.82). Same linking on reference shafts (upper bound): 91% recovered, length-F1 0.94 | Lines from U-Net shafts are almost never false (precision 0.98); misses come from missed shafts and fragmentation (90 predicted vs 85 reference pieces). Grid max (gap 150, 2-shaft chains) scores +0.02 but games the length metric, which does not penalise merged lines; not used. No merge/split metric yet (TODO). Flow direction needs the DEM. |
| 2026-11-08 | 512c481 | **[TEST]** scripts/evaluate_test_lines.py; final U-Net (threshold 0.4) + configs/lines.yaml params fixed on dev | folds v2 test band A (w4_016_A, w4_017_A, empty w4_014, w4_015); 22 reference line pieces ≥30 px | lines from U-Net shafts @10m: 95% of khettaras recovered (21/22), length R/P/F1 0.847/0.944/0.893 (@5m 95%, 0.796/0.898/0.844); 51 predicted lines vs 22 reference pieces. Upper bound (reference shafts) @10m: 100%, F1 0.949 | Line building transfers to unseen ground; recovery is high but lines are fragmented (~2.3 pieces per khettara), which the metrics don't penalise; add a fragmentation/merge measure before the change analysis. Only 22 lines, one band: no CI. |
| 2026-11-08 | cb9052f | **[TEST]** HEXAGON transfer, `scripts/run_hexagon_transfer.py` + `configs/heatmap_hexagon.yaml`: Jorf U-Net fine-tuned 800 steps on the 3 non-scored folds (masked loss, 1.5 m/px), threshold by inner leave-one-fold-out on those folds; zero-shot Jorf model (th 0.4); LoG dark-blob baseline grid-searched on the 3 other folds | D3C1216-100126A022 v4 windows, 457 shafts (folds 0/1/2/3: 173/49/68/167), test fold 2 drawn with seed 20261109 | **Primary (fold 2) @5m: adapted P/R/F1 0.249/0.824/0.382, F1 95% CI 0.09–0.58** (block bootstrap, 250 m tiles); 169 FP of which ≈159 in the two random windows (35 FP/km², both on segment f) and ≈10 in the zone window. Zero-shot F1 0.000; baseline 0.006. **Rotation F1@5m adapted 0.705 / 0.627 / 0.382 / 0.304, mean 0.505 (t 95% CI 0.20–0.81)**; zero-shot 0 in every fold; baseline mean 0.054. FP/km² on random windows (adapted): 0.9 / 0.9 / 35.3 / 0.4 | The Jorf CORONA model does not transfer at all to HEXAGON (shafts look different: rings / dark dots vs bright mounds); a few hundred annotated HEXAGON shafts make it work (rotation F1 ~0.5). Weak spots: false positives on segment f random windows (fold 2) and low recall in fold 3 (zt2 east + zt3, R 0.19 at threshold 0.5). All 4 folds now scored: further HEXAGON tuning needs new annotated windows as a fresh test set. |

## Measured site statistics
(Shaft spacing, mound diameter, from our own annotations; filled once annotation starts.)

- 2026-11-08, dev folds v2 (B, C, D, E; 3076 shafts; test band A excluded), after georeferencing: nearest-neighbour shaft spacing **median 20.5 m (IQR 16.2–26.1)**, 9.9 scan px (IQR 7.8–12.6), i.e. ~2.1 m per scan px on the ground (nominal 1.8 m was low). Per region: B 18.5 m, C 19.6 m, D (z2) 23.8 m, E 24.5 m. Nearest-neighbour distance slightly underestimates along-line spacing where lines run close together. Distances carry the georeferencing error (block-CV median 8 m, local scale error much smaller).

- 2026-11-07, w4_018 only (test fold, 1401 shafts; descriptive, not used for tuning): along-line spacing median 9.5 px (IQR 7.7–12.4), mound FWHM ~4 px. Nominal 1.8 m/px gives ~17 m and ~7 m, TODO(verify) once georeferenced. Recompute on train folds.

## 2026-11-07 — window selection: zones instead of baseline density

- **Problem:** the 5 first-pass `top_density` windows (picked by baseline chain-blob count) contained no khettaras: they were oases, rock texture and wadi trees. Baseline density does not track khettara density on this frame.
- **Change:** visual survey of every block at 1/4 resolution (50 gridded overviews). Lines are visible in two zones only, both in strip c: `z1` (cols 17.4k–22.7k, rows 1.1k–3.5k) and `z2` (cols 23.0k–25.3k, rows 4.9k–6.6k). Dotted lines elsewhere (strips a, b) were checked at full resolution and are trees along wadis.
- **New windows:** 12 zone windows (tiling zone ∩ block, buffers dropped) + 10 random windows (2 per fold, not on zones). `top_density` and `preannotated` windows disabled. Blocks and folds unchanged.
- **Consequence (open):** positives fall in fold 0 (z2), fold 3 (west edge of z1) and fold 4 = test (most of z1). Folds 1–2 have none. This frame alone cannot support 5-fold spatial CV with positives in every fold; revisit when a second frame (Tinghir) is added.

## 2026-11-07 — w0_002 switched to pre-annotated

- Annotator's choice (time). `w0_002` (z2, fold 0) filled with 100 baseline points (`baseline_prefill_unchecked`, LoG + chain filter, `configs/baseline_blob.yaml` as of this date) via `scripts/preannotate_window.py`.
- Consequence: `w0_002` is used for model training only, never to evaluate or tune the baseline. Baseline tuning uses from-scratch train-fold windows (`w0_003`–`w0_005`, `w3_012`, `w3_013`).
- Test-fold windows stay from scratch (the script refuses them).
- Same day: `w0_005` (z2, fold 0) and `w3_012` (z1 west, fold 3) also pre-annotated (84 and 155 points). From-scratch train windows with shafts left: `w0_003`, `w0_004`, `w3_013`.

## 2026-11-08 — fold regions v2 (protocol change, owner-approved)

- **Why:** with column blocks of 4000 px, all scorable dev shafts sat in fold 0 (147, z2) while the test fold held 4181 of 5060 shafts (most of z1). Dev CV could not measure recall or give a CI across folds (see heatmap rows above).
- **Change:** zone windows are cut into scoring units by rectangles in `configs/splits/DS1110-2221DF004_fold_regions.csv` (strip c pixels). z1 east is cut into three column bands A (18700–20000), B (20300–21000), C (21300–22700) with 300 px buffers; z2 is one region (D); z1 west (17400–18400, pre-annotated only) is region E. Column cuts chosen over row cuts because lines run E–W and rows have no gaps (row cuts dropped 28% of z1 shafts vs 22%).
- **Test band:** drawn before any run among A/B/C with `numpy.random.default_rng(20261108).choice(['A','B','C'])` → **A** (fold 4, 1073 shafts, all from scratch). B → fold 0 (1100), C → fold 1 (1097), D → fold 2 (147 from scratch + 626 pre-annotated), E → fold 3 (106 pre-annotated). Random empty windows keep their window-level folds.
- **Cost:** 911 shafts in the two z1 buffers belong to no fold and are unused. Single khettaras cross folds (parts ≥300 px ≈ 540 m apart); state this when reporting the method.
- **Integrity:** no model or baseline had been scored on the old or new test fold before this change. Old-split results above are not comparable with v2 results.

## 2026-11-08 — study area: frame is over Jorf / Fezna (owner decision: method pilot)

- EarthExplorer corners of DS1110-2221DF004 (KH-4B, 1970-06-03, forward camera): NW 31.482, −5.482; NE 31.732, −2.850; SE 31.582, −2.800; SW 31.332, −5.482 (~251 × 17 km). The frame does not reach Tinghir (−5.53).
- Strip order west → east is d, c, b, a (overviews: horizon image + USGS logo at the start of d; desert and film label at the end of a).
- Panoramic model (ground ∝ tan of scan angle, ±35°): strip c ≈ lat 31.40–31.61, lon −4.76 to −4.14; z1 ≈ 31.51 N, −4.45 to −4.36; z2 ≈ −4.35 to −4.32, i.e. the Jorf / Fezna khettara field. TODO(verify) with GCP georeferencing.
- **Decision (owner):** keep this frame as the method pilot (`pilot_jorf` in `configs/aoi.yaml`). All results above are pilot / method results. The Tinghir/Todra inventory needs frames covering Phase 1; `configs/corona_search.yaml` still targets `phase1_todra`.
- Reporting: results from this frame are presented as the Jorf method pilot.

## 2026-11-08 — target for the Tinghir/Todgha frame (owner correction)

- The Todgha khettaras are in the lower Todgha, **downstream** of Tinghir (communes of Todgha Soufla and Taghzout n'Aït Atta), not upstream where water flows at the surface (de Haas & El Ghanjou 2000, pp. iii, 7; reference checked, see docs/related_work.md). The Ghallil plain further east was pump-irrigated in 2000 (p. iv), not described as khettara land. Corrects the earlier note asking for a frame covering Tinghir "and upstream".
- Next CORONA frame must cover approx. lon −5.55 to −5.30, lat 31.40–31.55: `todgha_soufla` in `configs/aoi.yaml`; `configs/corona_search.yaml` now searches that AOI with ≥80% coverage.
- DS1110-2221DF004 strip d starts near −5.48 (estimate), so it can reach at most the eastern edge of this area, at the distorted scan end.
- **Survey scan (not an evaluation),** git 5fa91e9, `scripts/scan_window.py`, final U-Net (threshold 0.4) + configs/lines.yaml on strip d cols 7500–17000, full height (≈ −5.48 to −5.21, incl. the strip end excluded from blocks): 308 shafts in ~100 Mpx (~3/Mpx, the false-positive rate on empty windows), 32 lines, none longer than 6 shafts / 110 px. The 4 longest candidates checked by eye: film margin specks, a ksar with trees, wadi-bank edges, and a row of small dark dots along a track (probably trees, col ~11.9k; owner to look). ~~No khettara lines in the west of strip d~~ **(CORRECTED 2026-11-09: wrong, see below)**. Caveat: the model was trained on Jorf only, and the scan end is the most distorted part of the frame. Side finding: false detections on the black film margin; mask margins before full-frame runs (TODO).

## 2026-11-08 — automatic GCPs and georeferencing of strip c

- `scripts/auto_gcps.py` + `configs/auto_gcps.yaml`: SIFT at ~40 m (172 RANSAC-affine inliers; scan in normal orientation, rotated −4.8°, ~2.2 m/scan px mean), then phase correlation of 128 px (1.28 km) patches on a 500 px × 9-row grid against the Sentinel-2 L2A TCI (T30RUV, 2026-10-09, 10 m, 0% cloud in clip), NCC ≥ 0.3, iterative removal of TPS leave-one-out residuals > 40 m.
- Result: **352 GCPs** (`data/raw/corona/gcps/DS1110-2221DF004_c.points`); spread per 5000 scan cols: 4, 79, 80, 77, 49, 39, 24 (west end thin). LOO RMSE: poly1 259 m, poly2 44 m, poly3 23 m, **TPS 10.6 m** (optimistic: same criterion as the filter). Block CV holding out 2000-col bands, TPS: **median 8.3 m, RMSE 22.3 m, 95th pct 41.7 m**. Accuracy is bounded by the 10 m reference; good enough for line-level mapping and change analysis, not for metre-level comparison of single shafts across dates.
- Locations (TPS): z1 centre 31.498 N, −4.466; z2 centre 31.439 N, −4.372; test band A 31.497 N, −4.481. GCP-covered ground: lon −4.74 to −4.135, lat 31.356–31.536 (`pilot_jorf` updated). Corner-based estimate was within a few km.
- TODO: owner spot-checks GCPs in the QGIS Georeferencer; field GPS / sub-metre reference would tighten accuracy.
- Warp: `scripts/georef_corona.py` (TPS, 2 m, bilinear) -> `data/interim/corona_georef/DS1110-2221DF004_c.tif` (EPSG:32630, 37516 × 14547 px). Checkerboard vs Sentinel-2 at z1: wadis and khettara lines continuous across 500 m cells; several 1970 lines still visible on the 2026 image.
- Annotations projected with the same GDAL TPS: `scripts/project_annotations.py` -> `data/processed/annotations/DS1110-2221DF004_utm.gpkg` (5060 shafts, 123 lines, 14 windows; GDAL vs scipy TPS median 0.16 m). Projected shafts sit on the mounds of the warped raster.
- Data issue found: 6 exact duplicate shaft pairs (ids 3684/3685, 3762/3763, 3773/3774, 3789/3790, 3808/3809, 3837/3838), probably double clicks; `check_annotations.py` now flags points < 1 px apart. Deleted 2026-11-08 at the owner's request (higher id of each pair; backup in data/annotations/_old/); 5054 shafts. Metrics above were computed with the duplicates (≤ 6 FN).
- Attribution for derived products: "Contains modified Copernicus Sentinel data 2026".

### GCP v2 (same day): panoramic-form outlier screening

- Owner check in the QGIS Georeferencer: with QGIS "Linear" (scale + shift only, no rotation) all residuals 750–920 px with a left/centre/right pattern = unmodelled panoramic distortion, not bad points; east points (oasis side) less regular. No point disabled.
- Added `georef.panoramic_residuals` (robust soft-L1 fit of map on [1, u, v, uv, u², u²v, v²], u = tan(k(col − c0)/W)/k; empirical panoramic form, not the rigorous KH-4B model) and `robust_outliers` (> max(median + 3.5 robust σ, 30 m)), run before the TPS leave-one-out check in `scripts/auto_gcps.py`. Rejected points are kept in the `.points` file with enable=0 and the panoramic residual in `residual`, for inspection. Previous set kept as `DS1110-2221DF004_c_v1_tpsloo.points`.
- Result: 379 candidates, panoramic fit residual median 14.9 m, 29 outliers; after TPS LOO **341 enabled, 38 disabled**; cols 30–35k: 15 of 39 kept (the oasis end, as the owner saw). LOO RMSE: poly3 16.6 m (was 22.9), TPS 10.4 m. Block CV (2 km bands held out), TPS: **RMSE 16.2 m (was 22.3), median 8.3 m, p95 34.5 m (was 41.7); east end (cols > 25k) RMSE 19.0 m (was 40.5)**.
- Re-ran downstream on the new warp: flow direction unchanged (51 downslope / 72 flat, 2.7 ‰, azimuth 92°); change indicators: khettaras 32.0% visible (controls 9.8%), median contrast 0.40 vs −0.04, lines > 50% visible 26% (was 24%).

## 2026-11-08 — flow direction from Copernicus DEM GLO-30

- DEM: `scripts/download_dem.py` + `configs/dem.yaml`; tile N31 W005 (39 MB, raw kept in data/raw/dem/), UTM mosaic 30 m `data/interim/dem/copernicus_glo30_pilot_jorf_utm30.tif`.
- Method: `src/khettara/lines/flow.py`; elevation sampled every 30 m along each line, linear fit of z on distance; oriented head → mouth; "flat" if fitted drop < 3 m. `scripts/orient_lines.py`.
- Reference lines (123, UTM): **51 downslope, 72 flat**. Downslope lines: slope median **2.7 ‰** (IQR 2.6–3.1), length median 1824 m; length-weighted mean flow azimuth **92°** (towards the Jorf oasis), resultant length 0.99 (almost all parallel). Flat lines are fragments (median 420 m, fitted drop 1.1 m); 90% of their fitted directions still point within 90° of the mean. Output: `data/processed/lines/DS1110-2221DF004_khettaras_oriented.gpkg`.
- Next: joining fragments should turn most "flat" pieces into decided lines; a regional-gradient fallback is possible if not.

## 2026-11-08 — line joining round 2 + fragmentation / merge measure

- New metric `line_topology` (src/khettara/eval/metrics.py): fragments = predicted lines covering each reference piece (≥30 px within 10 m); merges = predicted lines covering two reference pieces that run side by side (lateral offset > 15 px both ways), so collinear pieces of one hand-drawn khettara don't count.
- New joining options in `LineParams`: `end_k` (end direction over the last k links) and `gap_lateral_max` (other end must lie near the line's extension). Grid on dev units, U-Net out-of-fold shafts, round-1 params fixed (`scripts/tune_lines.py`, `configs/lines.yaml`).
- Round-1 params: length-F1@10m 0.850, 69% recovered, **1.29 fragments per reference piece**, 0 merging lines. Grid best F1 (gap 200, no lateral limit): 0.861, 1.27 fragments, 2 merges.
- **Chosen:** gap_max 150 px, gap_turn 30°, end_k 8, gap_lateral_max 30 px: length-F1@10m **0.860**, recovered 71%, precision 0.971, **1.18 fragments**, 1 merge. Reference shafts with the same linking: F1 0.95, 1.21 fragments.
- Not re-run on the test band (spent for line building on 2026-11-08); the test number above stays the reported one for round 1.

## 2026-11-08 — first-pass change indicators 1970 → 2026 on Sentinel-2 (descriptive, unvalidated)

- `scripts/change_s2.py` + `configs/change_s2.yaml`, `src/khettara/change/s2.py`. Input: the 123 annotated 1970 lines (UTM, oriented), cut into 200 m segments (659 segments, 129 km). Sentinel-2 L2A 2026-10-09 (T30RUV), B04 + B08 at 10 m.
- Per segment: contrast z = (corridor ±5 m − flanks 30–60 m) / flank SD on B04 (bright ridge of surviving mounds); corridor NDVI. Controls: every segment shifted 150 m to each side (1318 segments). "Visible" threshold = 90th percentile of control contrast (z ≥ 0.76).
- Result (share of length; re-run after the segment-cutting fix, git 732ebd4+): **khettaras 32.0% visible**, 0.3% under vegetation, 67.8% not visible; **controls 9.7% visible** (by construction ~10%), 1.3% vegetation, 89.0% not visible. Median contrast 0.36 vs −0.05. Per line: median 20% of length visible; 24% of lines more than half visible.
- Reading: the signal is real (3× the control rate), but at 10 m Sentinel-2 sees only part of the surviving lines, and ~10% of "visible" length is expected to be false. So ≈22–32% of the 1970 length still shows a surface trace in 2026; this is a lower bound on surviving traces, **not** a disappearance rate: "not visible" mixes erased, buried, and too faint at 10 m. Almost no line runs under fields today (lines lie in the piedmont, upstream of the cultivated area).
- Needed before any change claim: validation on sub-metre imagery (licence pending, see docs/data_licences.md) or field checks of a stratified sample of segments per class. Output for QGIS: `data/processed/change/DS1110-2221DF004_change_s2.gpkg` (layers `segments`, `controls`).
- Attribution: "Contains modified Copernicus Sentinel data 2026".

## 2026-11-08 — HEXAGON frame for the lower Todgha

- Owner found and downloaded **D3C1216-100126A022** (KH-9 HEXAGON, Declass 3, 1980-07-02, mission 1216-1, frame 22, camera A, 2–4 ft). Corners NW 31.756/−7.311, NE 31.361/−3.554, SE 31.140/−3.638, SW 31.521/−7.289 (~359 × 26 km). Covers `todgha_soufla` (~100%; NE corner short by ~500 m, within corner accuracy) and Tinghir; the target lies at 46–53% of the frame length, near the scan centre (least panoramic distortion). Licence row added to docs/data_licences.md (pending verify).
- Archive 6.4 GB; 10 segments `_a` … `_j`, each 37389 × 24867 px (~1 m/px), extracted to data/raw/hexagon/D3C1216-100126A022/ (9.3 GB).
- Orientation: segment a starts with the USGS logo; coarse SIFT against the Jorf Sentinel-2 clip matches segment c (84 inliers) and b (30) only with a 180° rotation → **a is the east end, j the west end, scans are north-down**. Visual check (north-up overviews): f shows the Todgha oasis coming out of the gorges past Tinghir; e shows the lower Todgha (scattered oasis patches) and the plain to the east. **Segments e and f cover the khettara area.**
- Note: 1980, not 1970: the Todgha change period is 1980 → 2026 unless a CORONA frame is found.
- Reference: Sentinel-2 tile **T30RTV**. Over todgha_soufla (SCL): 2026-10-09 36.5% cloud/shadow (unusable), 2026-10-11 4.9%, **2026-09-24 0.0%** → `S2B_30RTV_20260924_0_L2A`, window lon −5.90 to −5.00, lat 31.25–31.65 (TCI, B04, B08, SCL; 175 MB) fetched from the public Element 84 STAC / AWS COGs with `scripts/fetch_s2_stac.py` + `configs/sentinel2_stac.yaml` (STAC item JSON kept for provenance).
- Automatic GCPs (`configs/auto_gcps_hexagon_{e,f}.yaml`, same method as strip c incl. panoramic screening): **f** 206 candidates → 200 enabled; LOO TPS 5.3 m, poly3 9.1 m; block CV (2 km bands) TPS RMSE 6.3 m, median 3.7 m, p95 12.6 m. **e** 248 → 247 enabled; LOO TPS 2.5 m, poly3 5.9 m; block CV RMSE 3.1 m, median 1.7 m, p95 7.4 m. Much better than CORONA strip c (16 m): frame centre, 1 m scan, clear terrain. Warp at 1 m: `configs/georef_hexagon.yaml`.

## 2026-11-08 — HEXAGON blocks: v1 rejected, v2 pending the owner's khettara list

- v1 (`scripts/propose_splits_map.py`): 5 bands of 4.5 km across `todgha_soufla`, 400 m buffers, 156 candidate windows. Owner: visible khettaras are concentrated in B4 (B4-0I, B4-1I named; list incomplete), many candidates have none → the test block would have to be B4 and the other folds would have almost no khettaras. Rejected.
- Look at 1–3.5 m: 3–4 long parallel khettaras run WNW–ESE along a narrow plain of rectangular field strips (x ~277–280 km, y ~3480.2–3481.0); the plain continues to x ~283 km at y ~3479–3480 (lines less clear). Areas further east (x 282–290 km) show fields, trees and a wadi, no clear lines. A strict dark-dot chain scan (LoG + chain filter at 2 m) fired mostly on field strips and gullies, not on the khettaras: not usable for zoning.
- v2 (`scripts/propose_zone_blocks.py`): zone polygon `configs/splits/D3C1216-100126A022_zones.geojson` (zt1, drawn by eye, editable in QGIS) cut across into 5 sections of ~980 m with 400 m buffers (one fold each), 6 zone windows, 5.6 km². Problem: the clearly visible lines fall in sections s1–s2 only; with the khettaras known so far, a 5-fold split inside this field is not viable.
- Decision needed from the owner: complete list / extent of khettaras. If they stay this concentrated, fall back to fewer, larger blocks (e.g. 2–3) or use the frame as a transfer test (train on Jorf + a small HEXAGON adaptation area, one held-out test section), reported as such.
- Annotation guide §5: added the owner's track rule (a khettara has no roadway; dots along a carriageway are a track).

### v3 (same day): one khettara field → 2-section transfer test (pending owner approval, nothing drawn)

- Owner: only B4-0I / B4-1I contain khettaras. Places layer filled from verifiable sources (no guessing): 13 villages from OpenStreetMap (Overpass, OSM base 2026-07-15; Taghzoute N'Ait Atta, Toudgha Essoufla, Aït Aissa Oubrahim, Boutaghat, Ghallil n'Aït Isfoul, …) and GeoNames (El Hart n'Iamine, El Hart n'Igourramene, Irhem Akdim, Tloult, Ghellil Aït Aïssa Ou Brahim); source and precision per point (some GeoNames positions rounded to 0.01° ≈ 1 km). **Amzaourou not found in OSM, Nominatim or GeoNames: not placed.** Licence rows added (OSM ODbL, GeoNames CC BY 4.0; reference only).
- Extent measured at 2 m along the band (x 275–283 km): no regular lines at x 275–277; 2–4 parallel khettaras start near a small settlement at x ≈ 277.1 km and run ESE as shaft lines, then as continuous dark traces (no roadway), ending at a large walled plot near x ≈ 280.8 km; x 281–283 km: fields and field boundaries only. One field, ~3.7 km × ~0.8 km. Ghellil Aït Aïssa Ou Brahim (GeoNames, ±1 km) lies at its east end; consistent with the eastern Ghallil plain "divided into many rectangular strips" (de Haas & El Ghanjou 2000, p. 7).
- Consequence: no internal k-fold CV is possible on this frame. Proposal v3: zone zt1 = measured field + 100 m margin, cut into 2 sections of 1750 m with a 400 m buffer (4 zone windows, 3.3 km²); one section = HEXAGON adaptation set, the other = test, drawn with seed 20261109 after owner approval; plus 6 random windows from v1 candidates outside zones/buffers (false positives on trees). HEXAGON results will be reported as a transfer test (model trained on Jorf CORONA, adapted on one section), not as a CV estimate.

### v4 (same day): sweep of x 270–275 km finds a 2nd field (pending owner approval, nothing drawn)

- Owner pointed out that earlier zooms 2–4 lay at x ≈ 271–274 km, outside the x 275–283 sweep. Swept x 270–275 km over the whole valley (y 3474–3488 km) in 2.5 × 2 km panels at 2.5 m; checked 4 candidates at 1 m: **C3 (x 271.4, y 3480.6): a textbook khettara**, ~25 ring-shaped spoil mounds (light ring, dark centre), spacing ~15–20 m; traced at 1 m from x 271.2 km to a seguia at the oasis edge near x 273.2 km, plus a second ring line from the SW near x 273.0 → zone **zt2** (~2 km). **C1 (x 273.7, y 3484.5)**: short line of ~12 ring mounds, ~250 m, along a wadi bank → zone **zt3**. C2 (trees along a dark channel) and C4 (shrubs along rills) are not khettaras. Rows y 3474–3478 km: piedmont gullies lined with shrubs (branched, sinuous), no khettaras.
- Also the x 275–277 sweep had not covered y < 3479.9 km; that strip (x 272.5–277, y 3478–3480) shows long dotted lines that, at 1 m (C4), are vegetated rills.
- Proposal v4 (`configs/splits/D3C1216-100126A022_zones.geojson`, `scripts/propose_zone_blocks.py`): zt1 → 2 sections of 1750 m (folds 0, 1); zt2 → 2 sections of 925 m (folds 2, 3; the ring line at x 272.0–272.4 falls in the 400 m buffer); zt3 → fold 3 (≥ 3.5 km from zt2). 4 folds, all with khettaras; 7 zone windows, 4.6 km². Test fold: one of 0–3, uniform draw with seed 20261109 after approval; the other 3 folds = HEXAGON dev/adaptation set; 6 random windows for false positives.
- Guide §5: ring mounds (light ring, dark centre) added as the clearest shaft signature at 1 m.

### HEXAGON evaluation plan (fixed 2026-11-08, before the draws; owner-approved)

- **Primary result:** model trained on Jorf (CORONA 1970), adapted on the 3 non-test folds of v4, scored **once** on the test fold drawn at random (seed 20261109). Shaft P/R/F1 at 3/5/10 m (Hungarian matching) on all test-fold windows (zone + random); false positives per km² on random windows. **95% CI by spatial block bootstrap** over 250 m tiles of the test windows (2000 resamples, seed 20261109), because shafts of one line are not independent.
- **Secondary result:** 4-fold rotation (adapt on 3, score on 1), per-fold numbers and mean with t-based 95% CI. **No tuning on the scored fold**: threshold, training length and line parameters are chosen on the 3 adaptation folds only.
- The rotation also scores the test fold; every scoring run is logged as [TEST].
- Draw order (`configs/splits_hexagon.yaml` → `draws`): test fold, then 6 random windows from v1 candidates ≥ 400 m from any zone, then their folds (one per fold, the remaining two at random).

### HEXAGON draws (2026-11-08, git b81e07d, `scripts/draw_hexagon_windows.py`, seed 20261109; run once)

- **Test fold = 2** (zt2-s0, west section of zt2: the ring-mound line from x 271.2 km).
- Random windows (pool 138 v1 candidates ≥ 400 m from any zone): B4-2H → fold 0, B1-2J → 1, B1-0I → 2, B3-0D → 3, B1-2D → 2, B3-1C → 3.
- 13 windows, all from scratch: adaptation = folds 0, 1, 3 (6 zone windows, 4.10 km²; 4 random, 9.0 km²); test = fold 2 (1 zone window, 0.54 km²; 2 random, 4.5 km²). `windows` layer of data/annotations/D3C1216-100126A022.gpkg and configs/splits/D3C1216-100126A022_windows.csv (versioned).
- Note: the test fold holds the smallest zone section; its CI will be wide, the rotation (secondary result) covers all 4 folds.

- Measured on HEXAGON adaptation folds (389 shafts): nearest-neighbour spacing median 15.1 m (IQR 9.9–16.2); per fold 0/1/3: 15.9 / 12.4 / 11.2 m. Shorter than Jorf (20.5 m).

### HEXAGON fold-2 false positives (diagnosis, 2026-11-08; same cached model ft_0-1-3 and threshold 0.4 as the logged result; nothing tuned)

- 153 of the ≈159 random-window FPs are in h2_011 (B1-0I, segment f), 6 in h2_012. Clusters at 1 m: dark shrubs scattered on a plain and, mostly, **shrubs lining gullies / rills** (aligned, fairly regular dots: the C4 look-alike). Adaptation random windows had almost none of this terrain (0.9 FP/km²).
- Fix: hard-negative windows on shrub-lined piedmont in the adaptation set, plus a fresh test set (all 4 v4 folds are now scored).

### Todgha lines and first change look 1980 → 2026 (2026-11-08)

- DEM tile N31 W006 (40.6 MB) via `configs/dem_todgha.yaml`. Orientation of the 13 owner-drawn HEXAGON lines (`scripts/orient_lines.py`): 6 downslope, 7 "flat" (short pieces); all flow ESE, length-weighted mean azimuth **108°**, resultant 0.99; downslope slope median **5.5 ‰** (IQR 5.2–5.8), about twice Jorf (2.7 ‰). Output `data/processed/lines/D3C1216-100126A022_khettaras_oriented.gpkg`.
- Sentinel-2 visibility (`configs/change_s2_todgha.yaml`, 2026-09-24, B04/B08 from the STAC window; `scripts/change_s2.py` now also reads band GeoTIFFs and reports per zone): 38 segments / 7.5 km; visible threshold (control q0.90) z ≥ 0.56. **Khettaras 5.5% visible vs controls 9.3%** (median contrast −0.27 vs −0.06): **no signal at 10 m in the Todgha** (unlike Jorf, 3× controls). Per zone: zt1 0% visible / 10% under vegetation; zt2 14% visible (2.9 km); zt3 0%. Sentinel-2 cannot assess the 2026 state of these khettaras; "not visible" is uninformative here.
- Visual 1980 / 2026 comparison over zt1 (HEXAGON vs Sentinel-2 TCI): the 1980 strip-field plain (~1 km wide) has become part of a much larger rectangular-plot landscape that extends 2–3 km south over ground that was bare in 1980, with scattered buildings. Consistent with pump-based expansion of the Ghallil plain (de Haas & El Ghanjou 2000, p. iii–iv). Shaft survival unknown: needs sub-metre 2026 imagery (ESA TPM Pléiades, licence pending) or a field visit.

### Ways to verify the 2026 state (2026-11-08)

- Literature / inventories (web search): no per-khettara status inventory found for the Todgha / Ghallil / Taghzout; for Fezna–Jorf only area totals that disagree (69 inventoried / 24 in use; 59 operating; 60 total / 20 functional; JICA: 21 productive / 48 dry over a wider zone), without positions: context only, not validation.
- Planet (owner account, `scripts/planet_search.py` + `configs/planet_search.yaml`, search only): PlanetScope 3 m available over all zones up to 2026-11-07/08 with 0% cloud and full coverage of the Todgha zones; **SkySat: none over the Todgha since 2018**; over the annotated Jorf khettaras a single 2019 collect covering 6%. **Account has no subscription and no download permission** (E&R not active). At 3 m a shaft is ~2 px: visibility must be measured (same control method as Sentinel-2) before any change claim.
- 2026-11-08: owner sent the Planet Education & Research application (project description + geography: Todgha zones 31.430–31.475 N, 5.409–5.305 W, ~5 km²; Jorf shafts 31.422–31.519 N, 4.524–4.354 W, ~75 km²). Planet: answer expected in 2–3 weeks. Next on approval: re-run `scripts/planet_search.py` (download permission), order the khettara zones only, measure shaft visibility at 3 m against controls.
- Free open sub-metre sources checked against the zones (2026-11-09; Todgha zones UTM 271100–280900 E / 3479600–3484720 N, Jorf shafts 355250–371346 E / 3477240–3488064 N):
  - Maxar / Vantor Open Data (CC BY-NC 4.0): Morocco events = earthquake Sept 2023 (all footprints west of 6.86° W) and flooding Dec 2025 (near Safi, 9.3° W). No overlap.
  - Satellogic EarthView (1 m, Jul–Dec 2022, CC BY 4.0; S3 regions named by UTM easting_northing): 24,115 regions in zone 30N with easting 200–399 km, none between 30° and 33° N; nearest at 36.57° N, 4.72° W (~510 km). No overlap.
  - OpenAerialMap: only 278 m mosaics. No use.
  - Planet: PlanetScope 3 m only (no SkySat over the Todgha; one 2019 SkySat collect covering 6% of Jorf), download blocked until E&R approval.
  - Conclusion: no free, licence-compatible sub-metre image of these zones exists today; options are Planet E&R (pending, 3 m), ESA TPM Pléiades (proposal), or paid archive imagery.
  - Umbra open SAR (CC BY 4.0): 81 task sites, none in Morocco. Capella open SAR (CC BY 4.0, STAC by product type, 9,999 item records scanned): 0 items intersecting the Todgha zones, the Jorf khettaras, or a ~100 km box around them. Copernicus Contributing Missions: free VHR is Europe-only and limited to EU user categories; WorldView for researchers goes through an ESA proposal (not immediate).
  - USGS EarthExplorer (M2M, owner credentials kept outside the repo; positive control: `declassiii` over the Todgha zones returns 17 HEXAGON scenes incl. D3C1216-100126A022): **OrbView-3** (free, 1 m, 2003–2007) has 41 scenes in SE Morocco and 1184 in Morocco but **none over the Todgha zones or the Jorf khettaras**; `spot` and `non_commercial_orderable_ik` (IKONOS): 0 scenes in Morocco. Side finding: other HEXAGON frames over the Todgha (mission 1217: D3C1217-401544F007/F008, D3C1217-100011F019/F020) = possible extra free ~1 m dates (1980s).
  - CBERS-4A WPM (2 m pan, free from INPE; STAC https://data.inpe.br/bdc/stac/v1, 2026-11-09): 43 L2 scenes in Morocco (2020-06-13 → 2026-10-19), **0 over the Todgha zones, 0 over the Jorf khettaras**; CBERS-4 PAN5M: 22 in Morocco, 0 over the zones.
  - Wikimedia Commons (geosearch, 3 km around each zone): nothing relevant.
  - Mapillary street-level (CC BY-SA 4.0, owner token kept outside the repo; `data/interim/mapillary/images_near_zones.gpkg`): Todgha zt1 94 images (2025) all > 200 m from the lines; zt2, zt3 none; Jorf z2 52 images > 200 m; **Jorf z1: 23 images within 100 m, 8 within 50 m of an annotated 1970 shaft (all 2022-12-28)**. They are forward-facing road views; with georeferencing error (~16 m RMSE at Jorf) plus GPS error (5–10 m), a 12–47 m distance cannot place a shaft in or out of the frame, so **no shaft can be verified**. They only show that part of the z1 corridor now runs along a paved avenue with sidewalks, lighting and buildings (land use, not shaft status).

### Correction: strip d (1970) does show the Todgha khettaras (2026-11-09)

- USGS footprints (M2M scene-search, owner credentials outside the repo; `data/interim/usgs_declass_scenes.csv`) say DS1110-2221DF004 covers the Todgha zones (coverage 1.0). They fall in strip d, cols ~10.3k–14.5k.
- Automatic GCPs for strip d (`configs/auto_gcps_corona_d.yaml`): against Sentinel-2 2026 only cols 15k–25k matched (92 GCPs, TPS LOO 15 m; zones extrapolated). Against HEXAGON 1980 e+f resampled to 10 m (`data/interim/hexagon_georef/D3C1216-100126A022_ef_10m.tif`): 32 GCPs over cols 10k–20k, TPS LOO 15 m, panoramic residual median 38 m.
- **zt1 on the 1970 scan: several regular dark-dot khettara lines are clearly visible**, parallel to the 1980 lines. The 1980 lines projected with these GCPs are offset by ~100 m, so the strip d georeferencing is worse than its LOO error near the zones and must be improved before any line-by-line 1970→1980 comparison.
- zt2: projected 1980 lines come out distorted (rotated, crossing), i.e. the mapping is wrong there; no conclusion about zt2 in 1970.
- Consequences: (1) the strip d survey scan (Jorf model) and the 2026-11-07 visual survey **missed these khettaras**: on strip d they appear as dark dots, not as the bright mounds the Jorf model learned; "no lines in strip d west" was wrong. (2) A Todgha 1970 → 1980 comparison is possible with data already on disk, after better georeferencing of strip d (e.g. manual GCPs around the zones) and annotation on CORONA.
- Free historical series over the zones (USGS): Todgha 50 CORONA (1962–1972), 10 HEXAGON (1974–1982), 6 KH-9 mapping camera (1978–1980); Jorf 34 CORONA (1962–1970), 16 HEXAGON (1974–1984), 7 mapping camera. No free sub-metre image after 1984 over the zones (OrbView-3, SPOT, IKONOS on EarthExplorer: none).

### 1970 / 1980 co-registration (2026-11-09)

- **HEXAGON segment c** (`configs/auto_gcps_hexagon_c.yaml`, vs Sentinel-2 T30RUV): 163 GCPs, TPS LOO 8.0 m, block CV median 5.0 m / RMSE 11.7 m; warped (1 m). It ends just west of the Jorf khettaras (0 of 5054 shafts on valid pixels).
- **HEXAGON segment b**: 49 GCPs (cols 20k–40k), TPS LOO 9.3 m; warped. **730 of 5054 Jorf shafts** fall on it (z2); 370 inside the GCP hull (+500 m).
- **Jorf z1 is not covered by D3C1216-100126A022**: the frame's north edge is ~31.455° N at Jorf's longitude, z1 is at ~31.50° N. USGS lists **D3C1216-100126A021** (same pass, 1980-07-02) with coverage 1.0 of the Jorf khettaras → needed for Jorf 1970 → 1980.
- **CORONA strip d around the Todgha zones**: global SIFT matching vs HEXAGON fails (~10 coarse matches at 10 m or 5 m). New `init_points` option in `scripts/auto_gcps.py` (start from existing GCPs, TPS, instead of SIFT) + `fine.col_range/row_range`: local refinement vs HEXAGON e+f at 2 m (`configs/auto_gcps_corona_d_local.yaml`) → **60 GCPs in cols 9k–15.5k, LOO poly2 7.2 m / TPS 8.4 m**, panoramic residual median 7.1 m (`data/raw/corona/gcps/DS1110-2221DF004_d_local.points`). This registers 1970 to the 1980 image (relative), which is what the date comparison needs.
- Check: projected 1980 shafts fall on the 1970 dark-dot lines at zt1 (was ~100 m off before); zt2 plausible but faint at display scale (to be measured, not judged); **zt3 lies on the black film margin of strip d: no 1970 coverage in this frame.**
- 1970 annotation windows for the Todgha added to `data/annotations/DS1110-2221DF004.gpkg` (backup in _old/): `t70_zt1` (strip d cols 12507–14253, rows 1511–2550) and `t70_zt2` (cols 10449–11553, rows 1451–2092), mapped from the zones with the local GCPs + 150 px margin; `fold = -1`, `selection = todgha_1970`, excluded from the Jorf scoring units (checked). Owner annotates 1970 shafts there from scratch; 1970 → 1980 change is then measured by matching 1970 and 1980 shafts per line (no model in the loop).
- Pre-fill of t70_zt1 / t70_zt2 at the owner's request (`scripts/prefill_windows.py` + `configs/prefill_todgha_1970.yaml`): classical LoG on **dark** dots (sigma 0.8–2.5, threshold 0.6 chosen by eye on the 1970 image only; 0.4 too noisy, 1.0 misses lines) + chain filter (spacing 3–12 px, turn ≤ 25°, ≥ 4). **No 1980 information used**, so the 1970 → 1980 comparison is not biased towards "unchanged". t70_zt1: 639 points, t70_zt2: 173 points, annotator `baseline_prefill_unchecked`, windows set to `preannotated`; owner checks every point (delete / add / grade). Caveat for reporting: 1970 Todgha shafts come from checked pre-annotation, not from-scratch annotation.

### Todgha 1970 → 1980 from owner annotations (2026-11-09; `scripts/compare_dates.py` + `configs/compare_todgha_1970_1980.yaml`, no model)

- Inputs: 1970 CORONA strip d, t70_zt1 / t70_zt2 (owner-checked pre-fill: 221 + 33 shafts, 3 + 2 lines); 1980 HEXAGON zone windows (owner from scratch). Compared area = mapped 1970 window ∩ 1980 zone windows: zt1 3.33 km², zt2 1.16 km². In it: zt1 192 (1970) vs 222 (1980) shafts; zt2 22 vs 200.
- Raw matching at zt1 was tolerance-dependent (10 m: 8%, 15 m: 71%, 20 m: 84% of 1970 shafts matched) = a residual registration bias, not change. Translation from 165 one-to-one pairs within 25 m: **dx −3.4 m, dy −12.1 m (std 4.4 / 3.1 m)**, applied (zt2: 2.1 m, not applied). After it, zt1 is stable: **1970 shafts found in 1980: 72% @5 m, 83% @10 m, 85% @15 m, 86% @20 m**; zt2: 22/22 @10 m.
- The unmatched shafts were inspected on both dates at 1 m: (a) the largest 1970-only group (11) is a faint third line whose dots are still faintly visible on the 1980 image (likely not annotated in 1980; owner re-check pending); (b) the largest 1980-only group (19) is a khettara that appears in 1970 as a continuous dark band without separable shafts (same line, lower 1970 detail). Shaft-level differences are therefore dominated by visibility / annotation, **not demonstrated change**.
- **Line level (robust): every 1970 line in the compared area is present in 1980.** zt1: three lines, 100%, 100% and 74% of their length within 25 m of a 1980 line (the 74% one is the faint line above); zt2: two lines, 100% and 100%. No khettara line disappeared between 1970 and 1980 in the compared area. zt3 has no 1970 coverage in this frame.
- Outputs: `data/processed/change/todgha_1970_1980.gpkg` (shafts with classes, compared areas) and `.json`.
- Re-run 2026-11-09 after the owner set t70_zt1 / t70_zt2 to done (QGIS closed, both files pass the checker): identical numbers. The 1980 file was not changed (457 shafts), so the faint third line of zt1 stays 74% matched; whether its shafts exist in 1980 is still open (owner's check of the `early_only` points).
- **Check of that line (2026-11-09; reported as automated check, not validated by the annotator, see the 2026-12-07 note): no shafts visible on it in the 1980 HEXAGON image.** Final Todgha 1970 → 1980 (compared area zt1 3.33 km² + zt2 1.16 km²):
  - **4,592 m of 1970 khettara lines compared; 227 m (5.0%) not visible in 1980**, all on one line (zt1 line 0, the faint third line: 877 m compared, 227 m without a 1980 line within 25 m; 15 of its 31 1970 shafts not seen in 1980). The other four 1970 lines are 100% present in 1980.
  - 1970 shafts per line found in 1980 (10 m after the residual shift): zt1 16/31, 60/74, 86/90; zt2 16/16, 6/6. Unmatched shafts on fully present lines are attributed to visibility / annotation differences (inspected), not to change.
  - Wording for reporting: "not visible in 1980" (status unknown: filled, buried or eroded), not "destroyed".

### Jorf 1980 (HEXAGON D3C1216-100126A021) and 1980 annotation set-up (2026-11-09)

- Owner downloaded **D3C1216-100126A021** (6.2 GB; segments b, c, d extracted to data/raw/hexagon/D3C1216-100126A021/). SIFT vs the Jorf Sentinel-2 clip: c 49 inliers, d 28, b 16.
- **A021 c**: global automatic GCPs 113 (TPS LOO 14.0 m, block CV median 11.3 m) + local refinement at the east end (`configs/auto_gcps_hexagon_a021_c_local.yaml`, 51 GCPs, TPS LOO 6.4 m); merged and de-duplicated (local kept within 300 px) → 161 GCPs, TPS LOO 11.6 m; warped at 1 m. Coverage of the 1970 Jorf shafts inside the GCP hull: **A 1073/1073, B 1100/1100, E 106/106**, C 179/1091 (rest on A021 b: 17 GCPs, poly3 LOO 29 m → not used), D on A022 b (370/773 inside its hull).
- 1980 windows = the 1970 annotated units (zone windows × fold regions, mapped with the strip-c TPS) clipped to reliable 1980 coverage (valid pixels − 60 m, inside GCP hull): 12 windows, 35.4 km² (`data/interim/jorf1980/windows_proposal.gpkg`).
- Pre-fill (`scripts/prefill_hexagon_jorf1980.py` + `configs/prefill_jorf_1980.yaml`): U-Net fine-tuned on all 4 Todgha HEXAGON folds (`ft_0-1-2-3.pt`). At 1.5 m it found few of the larger Jorf rings; bright LoG and a ring filter fired on shrubs; **at 2.0 m/px (Jorf spacing ≈ 1.37 × Todgha) with threshold 0.3** detections stay on the lines (chosen by eye on two windows). **2,341 unchecked points**, independent of the 1970 annotations. Large rings on some lines are still under-detected (to be added by the owner).
- Annotation file `data/annotations/D3C1216-100126A021_jorf1980.gpkg`; QGIS project `data/annotations/D3C1216-100126A021_jorf1980/D3C1216-100126A021_jorf1980.qgz` (`scripts/qgis/make_project_jorf1980.py`). **The 1970 shafts are deliberately not in this project** (blind 1980 annotation).

## Notes for reporting

- (owner, 2026-11-08) zt1 lies on the eastern Ghallil plain, which de Haas & El Ghanjou (2000, p. iii–iv) describe as former collective pasture where farmers pumped groundwater with diesel engines in 2000. Khettaras visible there in 1980 (HEXAGON) vs. pumping in 2000: compare with the state in 2026 (Sentinel-2 / sub-metre) in the change analysis.
- HEXAGON Todgha results are a transfer test (Jorf CORONA 1970 → Todgha HEXAGON 1980), not a CV estimate over the same frame; state the small number of khettara fields (3 zones, ~6 km of lines).

## Test-fold touches

- **[TEST]** 2026-11-08, git a93e82f, `scripts/evaluate_test.py` (data/interim/heatmap/model_final.pt, threshold 0.4): U-Net P/R/F1@5m 0.893/0.878/0.885; baseline 0.731/0.536/0.618.

- **[TEST]** 2026-11-08, git 512c481, `scripts/evaluate_test_lines.py` (data/interim/heatmap/model_final.pt, configs/lines.yaml): lines from U-Net shafts @10m: 95% of khettaras recovered, length R/P/F1 0.847/0.944/0.893.

- **[TEST]** 2026-11-08, git cb9052f, `scripts/run_hexagon_transfer.py`: HEXAGON test fold 2 @5m adapted P/R/F1 0.249/0.824/0.382 (F1 95% CI 0.09-0.58); zero-shot P/R/F1 0.000/0.000/0.000 (F1 95% CI 0.00-0.00); baseline P/R/F1 0.003/0.088/0.006 (F1 95% CI 0.00-0.02). Rotation mean F1@5m adapted 0.505, zero-shot 0.000, baseline 0.054 (folds [0, 1, 2, 3]; all folds scored).

### Jorf 1970 → 1980 from annotations (2026-12-07; `scripts/compare_dates_windows.py`, no model)

> Superseded on 2026-12-08 by "Final pass after the annotation corrections" below (1980 file completed after the annotator's check); the numbers in this entry are the pre-correction ones.

- Configs: `configs/compare_jorf_1970_1980.yaml` (main: 1980 shafts validated by the annotator only) and `configs/compare_jorf_1970_1980_all.yaml` (secondary: also the pre-fill points left `baseline_prefill_unchecked`). Same parameters as the Todgha run (shift from pairs within 25 m, ≥ 20 pairs, applied above 5 m; main tolerance 10 m; lines within 25 m).
- Inputs: 1970 CORONA strip c (owner annotations, TPS with `DS1110-2221DF004_c.points`); 1980 HEXAGON A021 c / A022 b, 12 windows set to `done` by the owner: **1,966 annotator-validated shafts, 1,994 pre-fill points left `baseline_prefill_unchecked`, 132 owner-drawn lines (86.0 km)**. The checker now refuses this file (unchecked points in done windows); the file is left as delivered. Unchecked points are **not counted as validated**; automated check, not validated by the annotator (geometric): 1,980 of 1,994 lie within 10 m of an owner-drawn line (median 0.6 m). `j80_w3_013_E` has no shafts on either date.
- Residual shifts per window 0.5–6.9 m (main run), i.e. both georeferencings agree to a few metres on average.
- **Lines (headline, owner-drawn on both dates): 66.5 km of 1970 lines compared in 35.4 km², 65.2 km (98.2%) have a 1980 line within 25 m.** Stretches without a 1980 line: E line 53 (571 m) and A line 117 (323 m), plus six pieces of 21–62 m at window edges. **Automated check, not validated by the annotator (visual inspection; `docs/verification/automated_checks.csv`): both lines are visible on HEXAGON 1980 as small mounds and were not annotated in 1980** → no 1970 khettara line in the compared area is shown to have disappeared by 1980 (automated check, not validated by the annotator: 99.5% of length present).
- **Shafts, two numbers.** 1970 shafts found in 1980 @10 m: **34.3% with annotator-validated 1980 shafts only** (2,691 vs 1,964; @20 m 41%) and **89.6% including the unchecked pre-fill points** (2,693 vs 3,958; @5/15/20 m 53/95/96.7%). By region @10 m (incl. unchecked): A 93.9, B 95.5, C 73.3, D 67.1, E 63.2%. The validated-only figure is low because the owner placed points mainly where the pre-fill had missed shafts and left accepted pre-fill points untouched; it measures annotation coverage, not change. Neither figure is a validated shaft-survival rate.
- **1980 lines without a 1970 line: 16.8 km (67 pieces > 50 m); 11.0 km with no 1970 shaft within 25 m.** Most are faint lines of small rings that the 1 m HEXAGON resolves better than CORONA (visibility, not change). Automated check, not validated by the annotator of the two clearest cases: a 1.1 km dense chain in A (spacing 8.4 m vs 20.5 m typical; the same trace is a continuous dark line in 1970) and a 618 m line in D (nothing visible in 1970, grainy image): **undecided, not reported as new khettaras.**
- Outputs: `data/processed/change/jorf_1970_1980{,_all}.gpkg` (shafts with classes, early_lines, late_only_lines, areas) and `.json`.
- 2026-12-07, owner instruction: the zt1 "third line" result of the Todgha comparison is reported as an **automated check, not validated by the annotator** (visual inspection of HEXAGON 1980 at 1 m: no regular line of rings or dots at the 1970 positions), not as annotator-validated.

### Land cover 2026 from Sentinel-2 (2026-12-07; `scripts/landcover_s2.py` + `configs/landcover_s2.yaml`, descriptive)

- NDVI classes per 10 m pixel (bare/sparse < 0.15, low vegetation 0.15–0.25, vegetated ≥ 0.25 = `ndvi_veg` of the change indicators), one date per site, over the compared areas and a ±50 m corridor around the lines.
- **Jorf** (2026-10-09, 1970/1980 compared windows 35.4 km²): bare/sparse 97.0%, low vegetation 1.4%, vegetated 1.6% (median NDVI 0.07); line corridors (6.0 km²): vegetated 0.9%.
- **Lower Todgha** (2026-09-24, zones zt1–zt3, 5.2 km²): bare/sparse 79.7%, low vegetation 11.6%, vegetated 8.7% (median NDVI 0.11); 1980-line corridors (0.75 km²): vegetated 6.4%.
- Limits: a single autumn date (fallow fields count as bare); NDVI does not separate crops from trees and does not see buildings.
- Visual note on the Jorf true-colour figure (`docs/img/figures/fig_s2_jorf.png`): dotted traces are visible along several segments that the contrast indicator classes as "not visible", so the 32% visible share is conservative.

### Figures (2026-12-07)

- `scripts/make_readme_images.py` → `docs/img/` (README images: 1970/1980 comparison, CORONA annotations, out-of-fold detections in region B (zoom: 100 TP, 8 FP, 6 missed at 5 m), flow directions, HEXAGON ring shafts, key numbers) and `scripts/make_figures.py` → `docs/img/figures/` (comparison overview, Todgha zt1, Sentinel-2 2026). Analyses that need an account or a human (Planet, Pléiades, field survey, check of the 1980 Jorf pre-fill) are future work.

### Annotation corrections after the annotator's check (2026-12-08)

- **Jorf 1980, 1970 line 117 (region A, window `j80_w4_016_A`):** the annotator confirmed that the shafts of this stretch are visible on HEXAGON 1980 and had not been annotated. Added to `data/annotations/D3C1216-100126A021_jorf1980.gpkg`: **9 shafts and 1 line (249 m)**, `annotator = MK`, note "added after a check by the annotator (2026-12-08)". Positions = centres of the visible mounds (bright blobs on the 1 m image, the one nearest to each 1970 shaft, all within 8 m), checked on the image. Backup of the file before the change: `data/annotations/_old/D3C1216-100126A021_jorf1980_before_20261208.gpkg`.
- Comparison rerun on the corrected file: line length with a 1980 line within 25 m 98.6% (was 98.2%); shafts @10 m 34.6% validated only (was 34.3%), 90.0% incl. unchecked pre-fill (was 89.6%). Final numbers follow once the pending checks below are done.
- Pending annotator decisions: 7 other 1970 stretches without a 1980 line (captures in `data/interim/unmatched_1970_lines/`), and a blind re-annotation of the ground truth of scoring unit `w4_018_B` (region B, a cross-validation fold, not the test band A) prepared as an empty copy of the unit with its own QGIS project (765 shafts, no model output loaded). That re-annotation takes place **after the model results for region B were seen** (README detection image).

### State and annotator decisions (2026-12-08, written before the final pass)

- State: 1980 Jorf file has line 117 added (9 shafts, 1 line, with that note); comparison rerun once (lines 98.6%); figures, README, docs and the public copy (`bf89c99`) still carry the earlier numbers.
- Decisions:
  - 1970 lines 53 (571 m) and 95 (69 m): the annotator confirmed (2026-12-08) that their shafts are visible on HEXAGON 1980 → added like line 117 (same note).
  - The 6 other 1970 stretches without a 1980 line (lines 40, 90, end of 117, 16, 72, 31; 21–68 m each) are **not checked** and stay "not found in 1980".
  - **No re-annotation of region B**: original ground truth kept; unit `w4_018_B` out-of-fold score with it: F1 0.871 @5 m (TP 609, FP 24, missed 156), 0.874 @10 m; 2 FP / missed pairs within 10 m (5.5 and 6.0 m). Its files were deleted.
  - The 11 Jorf 1980 windows holding `baseline_prefill_unchecked` points are set back to `in_progress` (check not finished); the comparison is still run on them, and the validated-only / incl.-unchecked split is kept.
  - Owner points 3607 and 4217 (0.2 / 1.4 m outside their window) are moved just inside it.
- Then: recompute everything, update all numbers and images (README, docs, key-numbers table), tests + checker, commit, rebuild the public copy in one commit replacing `bf89c99`. Nothing pushed.

- **[TEST]** 2026-12-08, git 6e51fb9, `scripts/evaluate_test.py` (data/interim/heatmap/model_final.pt, threshold 0.4): U-Net P/R/F1@5m 0.893/0.878/0.885; baseline 0.731/0.536/0.618.

- **[TEST]** 2026-12-08, git 6e51fb9, `scripts/evaluate_test_lines.py` (data/interim/heatmap/model_final.pt, configs/lines.yaml): lines from U-Net shafts @10m: 100% of khettaras recovered, length R/P/F1 0.887/0.939/0.912.
  - Note on these two 2026-12-08 re-runs (part of "recompute everything after the annotation corrections"): the 1970 strip c annotations and the model are unchanged, and the shaft score is identical to the 2026-11-08 one. The line re-run used the **round-2 joining parameters** (`configs/lines.yaml` since git 2e6c35b), which the log above said would not be scored on the test band; it therefore counts as a second test touch for line building. Nothing was chosen or tuned from it. The **reported line result stays the round-1 one** (95% recovered, length F1 0.893 @10 m); the round-2 numbers (@10 m 100% recovered, R/P/F1 0.887/0.939/0.912; @5 m 95.5%, 0.835/0.882/0.858) are given only as a secondary, post-hoc figure.

### Final pass after the annotation corrections (2026-12-08)

- Data changed: Jorf 1980 file only (`D3C1216-100126A021_jorf1980.gpkg`): +26 shafts and +3 lines with that note (1970 line 117: 9 shafts / 249 m; line 53: 15 / 571 m; line 95: 2 / 65 m); points 3607 and 4217 moved 1.9 m and 0.7 m into their windows; 11 of 12 windows set back to `in_progress` (they hold the 1,994 unchecked pre-fill points); checker OK. 1970 and Todgha files unchanged.
- `scripts/compare_dates_windows.py` now accepts late windows `in_progress` (lists them in the JSON as `late_windows_in_progress`); `todo` / `unusable` windows are still refused.
- Jorf 1970 → 1980, rerun: 1970 line length with a 1980 line within 25 m **99.5%** of 66.4 km (was 98.2% of 66.5 km); 1980 line length with a 1970 line 80.0% of 86.9 km; 1970 shafts with a 1980 shaft within 10 m: **35.0%** validated 1980 shafts only (was 34.3%), **90.2%** including the unchecked pre-fill (was 89.6%). Remaining 1970 stretches without a 1980 line: 6 short pieces (21–68 m: lines 31, 40, end of 117, 16, 72, 90), not checked by the annotator, left "not found".
- Re-run with identical results: projection of the 1970 annotations, flow direction (51 downslope / 72 flat, median 2.7‰, azimuth 92°), Todgha 1970 → 1980, Sentinel-2 change indicators (Jorf and Todgha), land cover. Test shaft evaluation identical (F1 0.885); test line evaluation: see the note above.
- Region B (fold 0, out-of-fold): original ground truth kept, F1 0.871 @5 m (609 / 24 / 156), 0.874 @10 m.
- Region B re-annotation package removed (no re-annotation): its copy of the unit, its QGIS project and its two scripts deleted.
- Updated: README (results, limits, banner caption, licence note), `docs/img/change_1970_1980.png`, `docs/img/key_numbers.png`, `docs/img/figures/fig_jorf_overview.png`, `docs/verification/automated_checks.csv` (lines 53 and 117 later confirmed by the annotator), `LICENSE-annotations.md`. Tests 67 passed; checker OK on the three annotation files.

- **[TEST]** 2026-12-08, git 2f84fb1, `scripts/evaluate_test.py` (data/interim/heatmap/model_final.pt, threshold 0.4): U-Net P/R/F1@5m 0.883/0.897/0.890 (F1 95% CI 0.858-0.915); baseline 0.731/0.536/0.618 (F1 95% CI 0.538-0.683).

- **[TEST]** 2026-12-08, git 2f84fb1, `scripts/evaluate_test_lines.py` (data/interim/heatmap/model_final.pt, configs/lines_round1.yaml): lines from U-Net shafts @10m: 95% of khettaras recovered, length R/P/F1 0.862/0.947/0.902.

### Audit (2026-12-08)

Full check of the data, the numbers, the images and the text. Main changes:
- Every reported number is now computed by `scripts/build_results.py` into `results/results.json`; the README is
  rendered from `docs/templates/README.md` and a test fails if it differs.
- Detector retrained from the current annotations (the model of 2026-11-08 was trained before 6 duplicate shafts
  were deleted, fold 1: 1,097 → 1,091 shafts), unchanged config. Dev CV pooled F1@5m 0.831 (was 0.833), the same
  threshold 0.4 is chosen by the unchanged rule. Test band rescored once ([TEST] above): F1@5m 0.890 (was 0.885).
- Deviation: the line-building test above is the third use of the test band for lines (round 1 on 2026-11-08,
  the post-hoc round-2 scoring, and this rescoring with the round-1 parameters and the retrained detector). No
  parameter was chosen from it.
- HEXAGON transfer rerun from the retrained detector (all folds scored again; the earlier run had already scored
  them). The model behind the Jorf 1980 pre-fill (from the detector of 2026-11-08) is kept and reproduced bit for
  bit by `run_hexagon_transfer.py --init-model data/interim/heatmap_20261108/model_final.pt --finetune-only 0,1,2,3`.
- Earlier deviations, unchanged: the mound size used for `sigma_px` was read from window `w4_018` (fold-v1 test
  fold) before the fold-v2 change; fold regions v2 were adopted after dev results were seen; the Jorf 1980 lines
  were completed after the first comparison had been seen; region B results were seen before the (cancelled)
  ground-truth check; all HEXAGON folds have been scored; pre-fill thresholds were chosen by eye.
- Corrections of earlier entries: block cross-validation holds out bands of 2,000 scan columns (not "2 km");
  Jorf 1970 stretches without a 1980 line are 14 (306.4 m), not "six pieces"; the Sentinel-2 Jorf control share
  is 9.8 % (not 9.7 %); the "automated checks" record was removed (visual readings, left to the annotator).

- **[TEST]** 2026-12-08, git 2f84fb1, `scripts/run_hexagon_transfer.py`: HEXAGON test fold 2 @5m adapted P/R/F1 0.178/0.868/0.295 (F1 95% CI 0.06-0.49); zero-shot P/R/F1 0.000/0.000/0.000 (F1 95% CI 0.00-0.00); baseline P/R/F1 0.003/0.088/0.006 (F1 95% CI 0.00-0.02). Rotation mean F1@5m adapted 0.434, zero-shot 0.000, baseline 0.054 (folds [0, 1, 2, 3]; all folds scored).

- **[TEST]** 2026-12-08, git 62a7872, `scripts/run_hexagon_transfer.py`: HEXAGON test fold 2 @5m adapted P/R/F1 0.249/0.824/0.382 (F1 95% CI 0.09-0.58); zero-shot P/R/F1 0.000/0.000/0.000 (F1 95% CI 0.00-0.00); baseline P/R/F1 0.003/0.088/0.006 (F1 95% CI 0.00-0.02). Rotation mean F1@5m adapted 0.505, zero-shot 0.000, baseline 0.054 (folds [0, 1, 2, 3]; all folds scored).
  Run from the Jorf model of 2026-11-08 (`--init-model data/interim/heatmap_20261108/model_final.pt`, output in
  `data/interim/heatmap_hexagon_init20261108/`) to explain the change from the earlier reported 0.38: it reproduces 0.382
  (CI 0.09-0.58) and the rotation mean 0.505. The difference comes from the starting model only. Nothing was chosen
  from it; both results are reported.

### Annotator decisions applied (2026-12-08)

Applied by a one-off script of the working repository, not part of the release (SQL updates of attributes only,
geometries unchanged; backup of the Jorf 1980 file in `data/annotations/_old/`; re-running it changes nothing):
- Missing attributes filled mechanically. A line without `window_id` / `source_image` takes those of the window
  holding the largest part of its length; a shaft without `source_image` takes that of the window containing it
  (which must agree with its `window_id`). Jorf 1980: line 95 -> `j80_w4_020_C` (357.0 of 358.3 m), line 121 ->
  `j80_w0_003_D` (1925.8 of 1926.0 m), line 127 -> `j80_w0_003_D` (1611.0 of 1614.1 m); shafts 3607
  (`j80_w4_021_C`, `D3C1216-100126A021_c`) and 4217 (`j80_w0_003_D`, `D3C1216-100126A022_b`).
- Annotator values renamed, same meaning: model pre-fill points not checked by the annotator are now
  `baseline_prefill_unchecked` (1,994 points, still not checked; their 11 windows stay `in_progress`); the 26 shafts
  and 3 lines added after the annotator's check of the 1980 image are now `annotator = MK` and keep their note,
  which starts "added after a check by the annotator". Code, configs, tests and docs follow (`unchecked`).
- Not changed, by decision: HEXAGON guide panels A–D (left neutral); the 1,994 pre-fill points; the four 1970 shafts
  more than 20 scan px from every line; the 41 cases with captures (`data/interim/audit_captures/`), left as limits.

- **[TEST]** 2026-12-08, git 25ced5e, `scripts/evaluate_test_lines.py` (data/interim/heatmap/model_final.pt, configs/lines_round1.yaml): lines from U-Net shafts @10m: 96% of khettaras recovered, length R/P/F1 0.860/0.937/0.897.

- **[TEST]** 2026-12-08, git 25ced5e, `scripts/evaluate_test_lines.py` (data/interim/heatmap/model_final.pt, configs/lines_round1.yaml): lines from U-Net shafts @10m: 96% of khettaras recovered, length R/P/F1 0.860/0.937/0.897.

### Ground truth corrected after the fact: lines across the wadi in the banner square (2026-12-08)

- **Annotator correction.** In the README banner square (`configs/figures.yaml` `change_banner`), lines must not
  continue where no shaft is visible. Applied with `python scripts/cut_unsupported_lines.py --config
  configs/cut_lines_banner.yaml`, now the `jorf_*` entries of `configs/cut_lines.yaml` (backups `data/annotations/_old/*_before_cut_20261208.gpkg`; a second run changes
  nothing). No shaft added, moved or deleted. Cut pieces keep the line id; the other piece gets a new id and the note
  "split on 2026-12-08 ...".
- **Rule.** Candidate stretches: line parts farther than 30 m from every shaft of the same date (gap of more than 60 m,
  about 3 x the median spacing), cut at the shafts bounding them.
  - 1970 (CORONA): a candidate is removed only if the image shows no more bright-mound peaks along it than along two
    parallel controls 40 m away (smoothed brightness minus 60 m median background; peak threshold = 10th percentile
    at the annotated shafts).
  - 1980 (HEXAGON): that test does not separate line from controls (threshold below zero; same peak counts), so only
    gaps of more than 100 m between annotated shafts are removed (`max_gap_m: 50`; about 5 x the 1980 median spacing
    of 20.3 m, 99th percentile 57.9 m).
- **Stretches, 1970.**
  - Line 117, 182 m across the wadi: 2 peaks vs 2 on the controls, none within 6 m of a 1980 shaft -> removed; the
    east part is new line 129 (726 m, 28 shafts). The 49 m red piece of the banner was on this stretch.
  - Line 112, 81 m: 0 peaks vs 0 -> removed; the east part is new line 128 (359 m, 18 shafts).
  - Line 114, 211 m along the south bank of the wadi: 8 peaks vs 3, all 8 within 6.6 m of a 1980 shaft (random points
    on the same stretch: 40% within 6 m) -> kept. A first version of the rule, without the image test, removed it;
    the annotator rejected that on the before/after capture.
- **Stretches, 1980.**
  - Line 29, 161 m diagonal across the dark zone -> removed; the line now stops at the shaft on the wadi edge
    (359635, 3486899); the east part is new line 136 (90 m, 6 shafts).
  - Line 29, 61 m, and line 34, 67 m: each holds a mound visible on HEXAGON but not annotated -> kept. The first
    version of the rule removed them; that left two 1970 pieces without a 1980 line (line 122, 42 m; line 112, 26 m)
    that the image does not support.
- **Line 16 diagonal (1980, lower right of the banner)**: 8 shafts (MK, ids 2709–2716), ring contrast percentiles
  6, 46, 6, 44, 33, 96, 80, 51 among the 1,891 MK shafts -> shafts clear, kept in the comparisons.
- **The square is in the test band** (unit `w4_016_A`, fold 4): the line test reference changed after the test, and
  `scripts/evaluate_test_lines.py --confirm-test` was run again (two [TEST] lines above, same result: the second run
  only followed the 1980 fix, which does not touch the 1970 reference). The model and the line parameters are
  unchanged; shaft detection scores do not change (no shaft touched).

  | Line test, test band | before | after |
  |---|---|---|
  | reference lines | 22 | 24 |
  | U-Net @10 m: recovered | 21 (95.5%) | 23 (95.8%) |
  | U-Net @10 m: length R / P / F1 | 0.862 / 0.947 / 0.902 | 0.860 / 0.937 / 0.897 |
  | U-Net @5 m: length R / P / F1 | 0.809 / 0.902 / 0.853 | 0.807 / 0.891 / 0.847 |
  | reference shafts @10 m: recovered; length F1 | 22 of 22; 0.949 | 24 of 24; 0.949 |

- **Other results** (`build_results.py --render`): Jorf 1970 lines 123 -> 125 (129.3 -> 129.0 km); 1980 135 -> 136.
  Comparison: 1970 length 66.4 -> 66.2 km; with a 1980 line within 25 m 99.54% -> 99.61%; without 306.8 m (14 pieces
  >= 1 m) -> 257.7 m (13 pieces, 257.3 m). Banner: no red piece left (was 49 m, line 117). Orientation: 72 -> 74
  undecided lines. Sentinel-2 visible share 32.0% -> 32.4%.

### Ground truth corrected after the fact: Todgha lines without visible shafts (2026-12-09)

- **Same rule as at Jorf**, one script and one config for the four files: `python scripts/cut_unsupported_lines.py
  --config configs/cut_lines.yaml` (a second run changes nothing; rerun on the original Jorf files it gives the Jorf
  correction above exactly). Changes to the script: the image polarity is measured (annotated shafts against random
  points of the annotated windows near the lines; dark or bright mounds); the image test is used only when that AUC is
  <= 0.1 or >= 0.9; a kept stretch must also have no interval longer than 60 m between consecutive mounds; a `keep`
  list holds annotator decisions.
- **Image test not usable in the Todgha**: AUC 0.18 on CORONA strip d, 0.13 on HEXAGON A022 (shafts darker than the
  background but not separable from trees, ditches and field edges). Jorf: CORONA strip c 0.99 (used), HEXAGON A021
  0.87 (not used). Fallback as for Jorf 1980: only gaps of more than 100 m between annotated shafts are cut.
- **Cut, 1970 (CORONA strip d, scan pixels; mapped with the local GCPs as `scripts/compare_dates.py`)**:
  line 124, 108 m (new line 130); line 125, 233 m across the grove (new line 131); line 127, 144 m (new line 132).
- **Cut, 1980 (HEXAGON A022)**: line 2, 183 m and 111 m through the grove and fields (no shaft visible on the capture);
  its middle piece held one shaft and was dropped (311 m removed in all); the east part is new line 14.
- **Kept by annotator decision**: 1970 line 127 (now line 132), 137 m stretch with no annotated 1970 shaft: 8 shafts
  are annotated in 1980 along it (after the zt1 residual shift of 12 m) and strip d shows the Todgha shafts poorly.
  Presence in 1970 not visible on the image; the stretch is kept on the 1980 evidence.
- **Not cut (gaps of 100 m or less), by decision, single rule kept**: 1970 line 124 (59 m), 127 (76 m, 56 m); 1980
  line 1 (83 m, 55 m, same grove as line 2), 5 (61 m), 6 (64 m). They run along tree-lined channels or groves where
  a shaft and a tree look the same.
- No shaft touched. No line test in the Todgha; the HEXAGON transfer scores shafts only, so no test score changes.
  Captures: `data/interim/audit_captures/todgha_*_before_after.png`.
- **Results** (`build_results.py --render`): Todgha 1970 lines 5 -> 8; 1980 lines 13 -> 14 (7.5 -> 7.2 km).
  Comparison 1970 -> 1980: compared 1970 length 4.6 -> 4.2 km; without a 1980 line 227 -> 259 m (5.0% -> 6.2%, as reported before: shares 0.0495 -> 0.0621),
  lines partly without 1 -> 2. The 227 m stretch of line 125 is now on line 131 (385 m, 158 m with a 1980 line); the
  other 32 m are the west piece of line 125 near the grove, where the 1980 line 2 now stops at its last shaft.
  Orientation of the 1980 lines: 6 -> 5 drop at least 3 m, 7 -> 9 undecided. Sentinel-2 2026, Todgha: visible
  share 5.5% -> 5.8% (controls 9.3% -> 9.7%); line corridor 0.749 -> 0.731 km2. Jorf numbers unchanged.


### HEXAGON: 18 more windows with pseudo labels (2026-12-13)

- **Goal**: the HEXAGON transfer rested on 13 windows / 457 hand-labelled shafts (rotation mean F1@5m 0.43, t-based
  95% CI 0.08-0.79). Script `scripts/run_hexagon_pseudo.py`, config `configs/hexagon_pseudo.yaml`; refactor of
  `run_hexagon_transfer.load` into `make_win` (no change: the manual-only rotation is reproduced exactly).
- **Windows** (`--select`): 124 candidate squares of 1 km in the `todgha_soufla` AOI, coverage >= 0.95, >= 400 m
  from every manual window and from each other (each window is its own spatial block; no overlap with the manual
  windows). Density = detections >= 0.7 per km2 from the model adapted on all 4 manual folds. Classes: none
  (< 0.5 per km2, 81 candidates), low (36), high (>= 10, 7); 6 drawn per class with seed 20261213, folds assigned
  in turn within each class (5/5/4/4). Density tertiles were tried first; 2 of 3 held only zero-density windows, so
  fixed classes were used instead, before any pseudo label or score was seen.
- **Pseudo labels**, per outer fold k, with nothing from fold k: labelling model = the manual-only model of the other
  3 folds; threshold t_hi = lowest of 0.5-0.9 with pooled inner out-of-fold precision >= 0.8 at 5 m (manual windows
  of the other folds), else the most precise. t_hi per fold 0.9/0.8/0.7/0.6 (inner precision 0.74/0.84/0.85/0.87;
  fold 0 never reaches 0.8). Peaks in [0.3, t_hi) masked as 6 m discs (ignored in training and scoring).
  Layers in `data/processed/annotations/D3C1216-100126A022_pseudo.gpkg`: `candidates`, `windows_pseudo`,
  `shafts_pseudo` (one set per labelling fold, `label_model_outer_fold`; `source = pseudo`), `low_confidence`.
  The manual file is only read. Only 100 pseudo labels fall in the scored folds (21/13/33/33): outside the three
  known zones the model makes few confident detections.
- **Models**: M1 = manual only (the existing rotation); M2 = manual + pseudo windows of the training folds. Each
  model's detection threshold chosen on inner out-of-fold F1 on manual windows of the training folds (M1 0.5/0.5/0.3/0.5,
  M2 0.4/0.5/0.4/0.4). 16 new fine-tunes (CPU, ~4.5 min each).
- **Results**, F1@5m per fold 0/1/2/3 (block-bootstrap 95% CI); mean (bootstrap CI of the fold mean; t-based CI):
  - (a) scored on manual labels, M1: 0.65 (0.46-0.80), 0.59 (0.12-0.76), 0.29 (0.06-0.49), 0.19 (0.04-0.28);
    mean 0.43 (0.30-0.51; t 0.08-0.79).
  - (a) scored on manual labels, M2: 0.65 (0.45-0.79), 0.63 (0.12-0.78), 0.47 (0.14-0.66), 0.32 (0.24-0.45);
    mean 0.52 (0.38-0.60; t 0.27-0.77).
  - (b) scored on manual + pseudo labels, M1: 0.70, 0.67, 0.39, 0.40; mean 0.54 (0.44-0.63; t 0.28-0.81).
  - (b) scored on manual + pseudo labels, M2: 0.67, 0.68, 0.55, 0.45; mean 0.59 (0.49-0.66; t 0.41-0.76).
- **Reading**: only (a) measures accuracy. (b) scores a model against labels made by the same kind of model on the same
  image (M1 is the labelling model itself), so it measures agreement and is inflated. Pseudo labels in training
  help on the hand labels (+0.09 mean F1, folds 2 and 3). The CI is still wider than +/-0.15: per-fold CIs up to
  +/-0.33 and the t-based CI across folds +/-0.25; the bootstrap CI of the mean (+/-0.11) keeps the folds fixed and
  understates the spread between folds. The hand-labelled sample is unchanged; a convincing number needs more hand
  labels, ideally in a block not used before.
- Every fold is scored (test fold 2 included): logged as [TEST] below. The run used the code of this commit before it
  was committed (log line shows the parent hash, 8d040d7).

- **[TEST]** 2026-12-13, git 8d040d7, `scripts/run_hexagon_pseudo.py --config configs/hexagon_pseudo.yaml`: 18 new windows with pseudo labels; mean F1@5m over folds [0, 1, 2, 3] (all scored): manual-trained on manual labels 0.434 (bootstrap 95% CI 0.30-0.51; per fold [0.654, 0.594, 0.295, 0.191]); manual+pseudo-trained on manual labels 0.519 (bootstrap 95% CI 0.38-0.60; per fold [0.654, 0.633, 0.473, 0.316]); on manual+pseudo labels: manual-trained 0.541 (bootstrap 95% CI 0.44-0.63; per fold [0.698, 0.672, 0.394, 0.402]), manual+pseudo-trained 0.586 (bootstrap 95% CI 0.49-0.66; per fold [0.674, 0.677, 0.549, 0.446]).

### Shaft change dropped from the README (2026-12-13)

- Jorf 1980 file: 1,994 of 3,986 shafts still `baseline_prefill_unchecked` (11 of 12 windows `in_progress`); the
  other files hold no pre-fill. Too many to queue for review (> ~300), so the README and the key-numbers image no
  longer give a 1970 -> 1980 shaft figure (it ranged 35.0% kept-by-annotator to 90.2% incl. pre-fill at 10 m; neither
  is a survival rate). Change is reported as line-length persistence only (Jorf: 99.6% of 1970 length within 25 m
  of a 1980 line; Todgha: 6.2% without one). The shaft numbers stay in `results/results.json` and the report.
- README Limitations: Sentinel-2 at 10 m cannot resolve individual shafts (missing Todgha signal in 2026).

### Report aligned with the README; hero image, GIF and quick demo (2026-12-13)

- `report/main.template.tex`: shaft-change paragraph and the Todgha shaft-matching sentences removed; change is
  given as line-length persistence only; HEXAGON given as preliminary transfer, led by the mean F1@5m on hand labels
  of the model trained on hand + pseudo labels. Compiles with pdflatex (no error, no undefined reference).
- `scripts/make_launch_assets.py` + `configs/launch_assets.yaml`: the shipped model (`models/unet_corona_jorf_1970.pt`,
  weights and config of `model_final.pt`, sha256 f532ef8126e2) on the strip c test-fold units (w4_016_A, w4_017_A;
  1,060 shafts, 48 linked lines at threshold 0.4, lines_round1 params); hero panel placed where the detected line
  length is largest (11.2 km in 1.3 x 1.0 km). Sample tile: 1024 px crop of the same test band
  (strip c rows 1388-2412, cols 18956-19980). `python scripts/demo.py` on it: 865 shafts, 45 lines (no reference
  scoring; the test-band scores stay those of `evaluate_test.py`).

- **[TEST]** 2026-12-13, git 296129e, `scripts/evaluate_test_lines.py` (data/interim/heatmap/model_final.pt, configs/lines_round1.yaml): lines from U-Net shafts @10m: 100% of khettaras recovered, length R/P/F1 0.876/0.950/0.911.

- **[TEST]** 2026-12-13, git 296129e, `scripts/evaluate_test_lines.py` (data/interim/heatmap/model_final.pt, configs/lines_round1.yaml): lines from U-Net shafts @10m: 100% of khettaras recovered, length R/P/F1 0.894/0.955/0.923.

### Linking: diagonal links across parallel rows (2026-12-13)

- **Seen on the test-band image** (the earlier hero, held-out units w4_016_A / w4_017_A): straight links cutting across
  parallel shaft rows. **Cause: the linking step.** 68 of 919 links deviated > 30 deg from the local row direction;
  the long ones (42-89 px vs a median link of 10 px) joined 2-shaft fragments of neighbouring rows, mostly as gap
  bridges (end direction from a single ~9 px link with end_k = 1) and a few as greedy links. Not a detection problem.
- **Rule** (`LineParams.row_dev_max_deg`, `row_radius`; `khettara.lines.build.row_directions`): every greedy link and
  gap bridge must lie within 30 deg of the local row direction, the doubled-angle mean of the links between all shafts
  within max_spacing, around the link's midpoint (60 px), excluding the two shafts. A first version used only each
  shaft's nearest neighbour; it failed where CORONA shows mounds in pairs ~8 px apart across the row (the pair set
  the "row" direction) and let a 42 px cross-row link through; replaced by all neighbours within max_spacing.
- **Chosen on the dev units** (`tune_lines.py`, U-Net out-of-fold shafts), row_dev_max_deg inf / 20 / 30 / 40:
  length F1@10m 0.851 / 0.855 / 0.859 / 0.861, recovered 0.647 / 0.671 / 0.671 / 0.671. 30 kept (30-40 within noise;
  30 was the value asked for). Test band rescored twice (the two [TEST] lines above: first version, then the final
  rule); the rule was prompted by test-band output, so the new test numbers are not a clean held-out estimate.
- **Test band, old -> new** (@10m): recovered 23 -> 24 of 24; length R 0.860 -> 0.894, P 0.937 -> 0.955,
  F1 0.897 -> 0.923; predicted lines 53 -> 45. @5m F1 0.847 -> 0.879.
- **1970 -> 1980 line-length persistence: unchanged** (99.6% Jorf, 6.2% Todgha without a 1980 line): it compares
  annotated lines only; the change scripts do not call the linking code.
- Assets redone (`scripts/make_launch_assets.py`): hero = raw scan only (2000x900, 700 m crop where detected shafts are
  densest, 2-98% stretch, Lanczos x2.9, hollow circles, north from the strip GCPs: 2.2 deg off scan-up);
  `change_2026.png` = georeferenced CORONA vs Sentinel-2 (nearest neighbour, so the 10 m pixels are not smoothed into
  false dots by Lanczos ringing); GIF on the hero crop with the new linking.

### Headline line figures (2026-12-13)

- Owner decision: the headline line result is the clean held-out scoring (round-1 linking, scored before the
  row-direction rule existed): 23 of 24 khettaras, length F1 0.897 at 10 m, 0.847 at 5 m. The post-fix figures
  (24 of 24, 0.923, 0.879) appear only as a secondary note "after linking fix; not a clean held-out estimate".
  `results.json`: `lines.test_heldout` and `lines.test_after_fix`. Shaft headline unchanged: F1@5m 0.890 (retrained
  model of 2026-12-08; 0.885 was the model of 2026-11-08, see the audit entry).
