# Reproducing the article tables

All commands start in the release root. The synthetic example in the README exercises the renderer with generated inputs. Reproducing the manuscript tables requires authorised access to the original photographs, geometry, annotations and timing records. Keep these in an external archive or the ignored work directory.

## Four-method quality and runtime

For the full COLMAP comparator use the original automatic workflow, extreme quality, individual photographs, a single OPENCV camera and fused point output. After the sparse workflow in the README, switch the output and report roots in PowerShell. Use fresh outputs for timing.

```powershell
$env:WORKSPACES_PARENT = Join-Path (Get-Location) work/mvs
$env:REPORT_DIR = Join-Path (Get-Location) work/mvs-reports
.\baselines\colmap_mvs.bat 1 159 resume
```

In the upstream MapAnything environment, set `MAP_REPO` to its checkout. Run the official COLMAP-conditioned demo on the dense COLMAP workspace (binary poses, stride 1) through the recovered wrapper. The archived scene logs show that binary-input command. Preserve the original per-scene logs and timestamps.

```sh
python baselines/mapanything.py --idx_start 1 --idx_end 159 --workspace_root work/mvs --output_root work/mapanything --mapanything_repo "$MAP_REPO"
```

Set `COLMAP_BIN` to an accessible executable for converting binary models to text. Use the **original** evaluation photographs, the common undistorted SfM text poses and the completed RGB, TSDF and external-baseline geometry. The preparation script fits alignment from matching camera poses and records transforms, selected views and any fallback alignment. Review `alignment_report.json` and the discovery CSV for missing methods. Five sorted registered views are sampled by the original selector. All 159 archived scene configs use the full image. The paper image list is recoverable from private configs. The machine-readable shared renderer options are in config/quality-settings.json.

```sh
ARCHIVE=work/article
QUALITY="$ARCHIVE/new_results/quality_eval_proposed_rgb_tsdf_colmap_mapanything"
TIMING="$ARCHIVE/new_results/timing_eval_proposed_rgb_tsdf_colmap_mapanything"
SFM_TIMING="$ARCHIVE/results/all_159_proposed_sfm_timing"
python evaluation/prepare_quality_evaluation_proposed_rgb_tsdf_colmap_mapanything.py \
  --idx_start 1 --idx_end 159 --common_root work/sfm --image_root work/images \
  --colmap_auto_root work/mvs --mapanything_root work/mapanything --proposed_root work/mesh \
  --colmap_exe "$COLMAP_BIN" --output_root "$QUALITY" --run
python evaluation/aggregate_all_159_proposed_sfm_timings_v2_with_vggt_windows.py \
  --sfm_root work/sfm --local_vggt_root work/vggt --local_vggt_alt_root work/vggt \
  --proposed_root work/mesh --output_dir "$SFM_TIMING"
python evaluation/aggregate_reconstruction_timings_proposed_rgb_tsdf_colmap_mapanything.py \
  --idx_start 1 --idx_end 159 --common_root work/sfm --colmap_root work/mvs \
  --mapanything_root work/mapanything --proposed_root work/mesh --output_dir "$TIMING"
```

The article summary reads the quality `metrics/summary_metrics.csv`, the four-output `timing_per_scene_four_outputs.csv` and `timing_components_long.csv`, the authoritative `all_159_pipeline_timing_per_scene.csv` and the 159 MapAnything log spans. The intermediate timing collectors search the original layouts and report missing keys. Check their source and coverage columns before running the final summary. For a portable replay, prepare `span_sec` as the original last-write time minus original creation time in seconds. Export one CSV row per scene with fields `scene,span_sec,completed` (1 for a log with the original completion marker). For new runs, preserve these timestamps on the filesystem where the logs were created. On Windows the archived script can read original timestamp-preserved files under `ARCHIVE/new_results/_logs/scene_*.log` directly; omit the log-spans argument only in that case. Copy times and Unix inode change times cannot substitute for creation times.

```sh
python evaluation/article_summary.py "$ARCHIVE" --log-spans work/map-log-spans.csv > work/article-summary.json
```

The shared sparse-SfM time enters each proposed end-to-end time once. Add VGGT wall time and the pipeline elapsed time for TSDF. Subtract the integration, denoising and recolouring tail for RGB, retaining pipeline overhead. Full COLMAP uses automatic reconstruction time. The MapAnything estimate adds shared SfM to the completed log span. A new machine produces new wall times. The paper’s 122.78 s incremental TSDF mean includes denoising and recolouring; integration alone averaged 69.46 s.

For each of the six quality metrics, average valid view values within each method/scene. Descriptive statistics use the available scene values for that metric; paired tests use common nonmissing scenes. The analysis applies two-sided exact binomial sign tests after excluding ties. Apply Holm to the 12 TSDF-versus-two-external-baseline comparisons and, separately, the six TSDF-versus-RGB comparisons. Inspect the JSON’s missing-scene lists, particularly for image consistency.

## Fracture availability and independent manual dip

Export the original adjudicated count sheet as CSV with columns `scene,eligible,rgb,colmap`, one row per tray, including zero-eligible scenes. In the study workbook these are the four columns scene no., count, proposed measurable and COLMAP measurable. Encode the no-eligible dash rows as zero counts. Retain all 159 rows.

```sh
python evaluation/availability.py work/counts.csv
python evaluation/dip.py "$PRIVATE_ROOT" "$PRIVATE_ROOT/testcase/txt_manual_dip_comparison_v1/results.json" work/dip
```

The availability script returns pooled and per-scene results in RGB, COLMAP order, sample SD and the exact sign test for paired scene rates. The dip entry point replays the final fits from the adjudicated JSON array, private PLY crops and fixed core-box frames. Supply rows with the original `set`, `case_internal`, `row`, `colmap_ids`, `rgb_id`, `colmap_fit_ply`, manual reference `manual_dip_0_90_deg` and the historical RGB/COLMAP dip and absolute-error columns used in the comparison report. A missing RGB match stays empty. Relocate `colmap_fit_ply` entries to root-relative paths as needed. Keep RGB clouds under `testcase/case{2,3}/fractures` and frames under each case’s `corebox_reference/corebox_reference_frame.json`. Physical correspondence decisions and manual reference angles are inputs.

Start from full-cloud PCA, trim the farthest 5% by orthogonal residual each iteration (keep at least 30 points), and fit weighted PCA with weights 1/sqrt(residual² + (0.001 × bbox diagonal)²). Stop on stable membership, normal change <0.0001° and centroid movement <1e−6 × diagonal, or after 200 iterations. A final reselection and fit precede dip evaluation. Of 56 manual–COLMAP groups, 45 have a common RGB match. Compare `summary.json` and `comparison.csv` with Table 6. The adjudicated groups, original measurements and segmented clouds are private.

## Accumulated-support ablation

Use all 15 scene IDs in `config/ablation_scenes.txt` and the four original representations. The archived multiple-testing family includes the historical RGB comparison; the manuscript reports its TSDF subset. The TSDF variant changes only `tsdf.min_weight` to 0.20. It reuses the original bounds and inputs and reruns TSDF, denoising and recolouring. The original manifests must still resolve their scene configs.

```sh
python ablation/run_section_3_2_ablation.py --scene-file config/ablation_scenes.txt \
  --variant all --original-root work/mesh --ablation-root work/ablation --stop-on-error
python ablation/evaluate_section_3_2.py --scene-file config/ablation_scenes.txt \
  --original-root work/mesh --ablation-root work/ablation --sfm-root work/sfm \
  --annotation-root work/annotations --output-dir work/gap-metrics
python ablation/replay.py work/gap-metrics/scene_metrics.csv work/gap-statistics
```

Supply LabelMe JSON files per registered image under `work/annotations/<scene>/`. Match the exact image basename, polygon coordinates and category labels. The article counts 39 gap/broken-gap and 124 intact polygons. The release classifier excludes fracture-only annotations from the gap analysis. Render at maximum side 1400 and point radius 1. Average within scene before reporting across scenes. The gap denominator is 14 scenes, crossing-connectivity 13 paired scenes and intact support 15 scenes. Run the replay command directly on the archived `scene_metrics.csv` to regenerate the descriptive, exact sign, Wilcoxon and Holm tables. Only finite test p-values enter the corresponding Holm family. The two complementary connectivity metrics remain in that family. See the verification report for the distinction between the recovered raw evaluator and the verified statistical replay.


## Paired dip uncertainty and fixed-crop RGB recovery

Use the unchanged row order of the official comparison.csv produced by evaluation/dip.py above. The bootstrap reads the validation set, tray row, COLMAP group ID, both trimmed-L1 dips and absolute errors, and the shared manual dip. Only rows with both fitted dips enter the analysis. Use a new output file and a new ablation output directory.

```sh
python evaluation/dip_bootstrap.py work/dip/comparison.csv work/dip-intervals.csv
python evaluation/fixed_crop_recovery.py "$PRIVATE_ROOT" work/dip/comparison.csv work/fixed-crop
```

The first command draws 20,000 fracture-paired replicates within validation set (21 and 24 pairs). A further 20,000 replicates draw four whole tray rows with replacement within each set, retaining all fracture pairs in each selected row. Both stages share one NumPy default_rng(20261209) stream in that order. The CSV reports the point estimates and empirical 2.5th and 97.5th percentiles for each statistic. Differences are RGB minus COLMAP.

The second command uses the comparison's case and RGB IDs. Supply the following original files under each external testcase/case{case_internal}/ directory:

- fractures/{rgb_id}.ply and corebox_reference/corebox_reference_frame.json
- global_crack_surface_rgb/global_crack_surface_rgb_vertices.ply
- work/02_inspection_thin_surface/thin_surface_mesh.ply and work/03_inspection_anomalies/dense_crack_wall_consensus_rgb.ply

The script verifies the assembled vertex order and RGB against the two components, matches each crop vertex exactly and checks that all global neighbours within 0.000001 scene units belong to one branch. It removes only recovery vertices from the fixed crop and calls the official trimmed-L1 estimator on both arrays. Fewer than 30 finite points gives too_few_points. A finite fit at the 200-iteration limit is accepted and its convergence flag is retained. fractures.csv records counts, recovery proportions, fit status, convergence, dips and errors. summary.csv compares errors on common accepted pairs, including the recovery-positive and converged subsets. Full minus heightfield is the signed difference in absolute error; ties use a tolerance of 1e-10 degrees. Fixed-crop fit acceptance and independently adjudicated fracture measurability are distinct outcomes.

The archive replay yielded a paired RGB-minus-COLMAP MAE difference of −1.10117° (95% fracture-paired interval −3.57157° to +1.15953°; tray-row interval −3.44558° to +0.86508°). The fixed-crop replay accepted 45 full and 39 heightfield fits. Their mean absolute errors on the same 39 fractures were 9.03775° and 9.21149°, respectively. See VERIFICATION.md for convergence and recovery-positive results.
