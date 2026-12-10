# Verification and provenance

## Parameter evidence

The experiment entry points were recovered by matching the manuscript to the named batch drivers, renderer configuration, reconstruction manifests, evaluation tables and completed logs. The 768-pixel SfM v5 exporter and its range driver consume the undistorted sparse workspace. Older full-resolution, balanced-loader, centre-crop and post-colour-grading experiments also existed. They are distinct experiments and are excluded from the article profile.

The manuscript Table 2, the 768/0.015/light batch configuration and the resolved light-run manifest agree. Resolving the release compact profile through the production launcher and runner gives equality for **all 121 settings in the six stage sections** of the saved light-run dictionary. Table 2’s three iterations, step 0.45, normal sigma 0.18 and 38° feature angle identify the light denoiser. The study reports one numerical configuration for all 159 scenes. The available evidence did not include all 159 resolved scene manifests for independent comparison. A separate balanced 768 export in the archive records different sampling settings and is not evidence for the v5 cohort’s loader configuration.

Both manual validation-case manifests contain the same resolved dictionary. Their TSDF postprocessing uses the strong denoiser (10 iterations and different displacement limits); the reconstruction settings upstream of this TSDF tail agree with the light snapshot. The independent dip comparison uses the RGB branch. Both parameter dictionaries are provided so that these cases can be replayed without substituting one configuration for the other.

The 18 reconstruction, launcher and self-test programs listed in `core-sha256.txt` are byte-identical to the source package named `portable_vggt_mesh_pipeline_with_section_3_2_ablation`. For a byte-level check, run `sha256sum -c docs/core-sha256.txt` at repository root. The inference, evaluation and baseline wrappers received portable defaults, path inputs or revised help text. The final dip solver and its geometry functions were taken from the adopted trimmed-L1 experiment. Model weights and upstream repositories are supplied by the operator.

## Executed checks

On 8 December 2026 the README example was generated from scratch in a fresh Windows CPython 3.11.9 virtual environment with isolated site-packages. Installation from a local wheel cache succeeded and pip check found no dependency conflicts. Exact installed versions are listed in requirements-cpu-tested.txt. Input validation, all eight stages, both geometry checks and four-view CPU evaluation passed there, as did self_test.py, batch_self_test.py and the quality evaluator’s CPU self-test. This lock describes the public example environment. The article GPU software evidence is recorded separately in the user guide.

| Test | Observed result |
|---|---|
| Synthetic post-inference reconstruction | Both anchor maps registered. All eight stages completed on CPU. The example produced 1497 RGB vertices and a TSDF mesh with 24750 triangles. Six independently registered depth records reduced to four original-image contributions. Both outputs rendered from all four test views. |
| RGB consensus | The smooth fixture yields zero consensus anomaly vertices. A separate constructed two-voxel test retained the voxel with two source identities and rejected the voxel with two samples from one source. |
| Numerical and batch self-tests | Bilinear lifting, connected components, read-only NumPy handling, CPU TSDF accumulation (300 votes), batch preflight, timing ingestion, completion detection, dry run, skip and retry naming passed. The CPU renderer self-test rendered 584 pixels with zero RGB MAE. |
| Synthetic ablation | Generated both historical comparison variants. The raw ROI evaluator returned four gap and four intact measurements for two annotated polygons across the four representations. A third fracture-only polygon was excluded. |
| Dataset quality and timing | Reaggregated 3180 private view/method records to all 636 archived scene/method summaries. Replayed the article analysis from those summaries, the timing tables and 159 completed original Windows logs. Mean seconds were 415.91 (RGB), 538.69 (TSDF), 3443.97 (COLMAP) and 178.56 (MapAnything). TSDF minus RGB averaged 122.78 s. TSDF visible support was 59.77%; TSDF versus RGB largest-component share gave Holm p = 0.63433. One MapAnything scene lacks evaluable PSNR. |
| Availability | Replayed all 159 manually adjudicated count rows locally. Six had no eligible fracture. Recovered 2433 and 2126 measurable fractures from 2551 eligible, with RGB/COLMAP wins/ties 122/7/24 and exact p = 3.112832 × 10⁻²⁸. |
| Manual dip | Refit the private segmented PLYs with their original adjudicated groups and reference frames. Both 45-pair MAEs match the manuscript (RGB 8.79260°, COLMAP 9.89377°). RGB had lower error for 24 pairs and COLMAP for 21. |
| TSDF ablation statistics | From the private 15-scene table, regenerated all eight historical paired rows, including finite Holm-adjusted sign and Wilcoxon p-values, to absolute tolerance 1e−10. False bridging was 93.08255% vs 60.62619%, adjusted sign p = 0.000732421875. Intact support in the proposed branch was 97.14971%. |

## Reproducibility limits

- Raw photographs through COLMAP, GPU VGGT-Ω inference, both GPU baselines and a fresh 159-scene reconstruction were not executed here. The verification host lacked an accessible COLMAP executable, CUDA PyTorch and the gated checkpoint. Exact upstream commits, original COLMAP build, checkpoint SHA-256, full inference-environment lock and end-to-end hardware peaks remain unresolved. CUDA and CPU paths may differ in floating-point rounding.
- The sparse wrapper retains the historical COLMAP flags and relies on that build’s default camera model. Verify the original sparse model’s `cameras.txt` before accepting a run with a different COLMAP build. The undistorted workspace can legitimately have pinhole intrinsics.
- The recovered general-purpose ROI script included fracture traces as gaps. Archived ROI rows classified those traces separately, and the draft explicitly excludes them. The release evaluator applies that exclusion and discards rounded point indices outside the image (previously an indexing error). It preserves the recovered projection, polygon, corridor and statistics code. The archived evaluator revision for rendering the private 15-scene polygons was not established. The statistical replay is verified independently from its archived scene table.
- Archived photo timestamps, annotations, crop correspondences, measurements and original logs remain external. MapAnything’s exact checkpoint revision is unrecorded. Its published time is reconstructed from original creation/write metadata; copying files can alter that estimate.
- The release consists of allowlisted code, parameter values, scene selection, documentation and a procedural example. New reconstruction outputs and runtime reports belong under an ignored work directory. Check the licence review before making a public release.


## Manuscript-synchronisation checks

The documented bootstrap command reproduced all seven statistics and both sets of 95% intervals from the archived 45 matched fractures. For the paired mean absolute-error difference (RGB minus COLMAP), the estimate was −1.10117°, with fracture-paired interval [−3.57157°, +1.15953°] and tray-row interval [−3.44558°, +0.86508°].

The fixed-crop command reproduced the 45 fracture records and four summary rows to absolute tolerance 1e−8 against the verified outputs. Full RGB had 45 accepted fits; heightfield-only had 39. Six heightfield crops fell below 30 points. One accepted heightfield fit reached the iteration limit and 38 converged. On the 39 common successes, full/heightfield MAEs were 9.03775°/9.21149°. Among the 16 common successes with recovery vertices, MAEs were 6.85170°/7.27519°, with eight lower errors for each variant. The other 23 pairs were unchanged.

The numerical and batch self-tests, CPU renderer self-test and fresh eight-stage synthetic example passed again under Python 3.11 with OpenCV 4.12.0. The synthetic output contained 1,497 RGB vertices and 24,750 TSDF triangles, with both representations evaluated on four views. The CUDA self-test was skipped because PyTorch was unavailable in this environment.
