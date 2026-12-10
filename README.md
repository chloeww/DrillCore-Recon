# Discontinuity-aware 3D reconstruction of drill cores for structural characterisation using SfM-constrained VGGT

Reconstruct a colour point surface for fracture inspection and an open TSDF mesh from an ordered set of tray photographs. COLMAP provides the sparse reference frame. VGGT-Ω predicts local geometry in overlapping three-image windows. Pixel-linked registration aligns each prediction to the scaffold before fusion. This is the source companion to the Computers & Geosciences manuscript.

## Install and run the public example

Use Python 3.11 for the tested CPU workflow. From the repository root, create a virtual environment and activate it with `source .venv/bin/activate` on Linux/WSL or `.\.venv\Scripts\Activate.ps1` in PowerShell.

```sh
python -m venv .venv
# Activate the environment before continuing.
python -m pip install -r requirements-cpu-tested.txt
python examples/make_scene.py work/example
python run.py work/example/scene.json --validate-only
python run.py work/example/scene.json
python evaluation/gpu_quality_evaluation_proposed_rgb_tsdf_colmap_mapanything.py --config work/example/evaluation.json --device cpu
python examples/check_scene.py work/example
```

The example generates all its inputs mathematically, including a COLMAP text scaffold and predicted-map fixtures. It exercises the production registration, RGB, TSDF and evaluation code without a checkpoint. Choose a fresh example directory for each run. Read the two PLY files under `work/example/result/{global_crack_surface_rgb,tsdf_optimized_rgb}` and the CSV files under `work/example/evaluation`. The synthetic cameras share a pose to give exact correspondences. Use real multi-view photographs for the SfM stage.

## Reconstruct a photographed scene

1. Install a COLMAP executable supporting the archived SIFT and mapper flags, and place the ordered photos in `work/images/1/`. Keep input names unique within the scene. In Windows PowerShell, run the following from the checkout.

   ```powershell
   $env:COLMAP_EXE = (Get-Command colmap.exe).Source
   $env:IMAGES_PARENT = (Resolve-Path work/images).Path
   $env:WORKSPACES_PARENT = Join-Path (Get-Location) work/sfm
   .\sfm\run_sparse.bat 1 1
   ```

2. In WSL, use the same checkout and work directory. Install the official VGGT-Ω dependencies in a CUDA-capable environment following upstream's instructions. Place the approved 1B-512 checkpoint outside version control. Set `OMEGA_REPO` to the upstream checkout and `OMEGA_WEIGHTS` to the checkpoint file. The batch driver uses its active Python interpreter to run the exporter in that checkout. [VGGT-Ω installation and model access](https://github.com/facebookresearch/vggt-omega)

   ```sh
   python inference/batch_run_vggt_from_sfm_range_768_v2.py 1 1 \
     --workspace_root work/sfm --output_root work/vggt \
     --runner_cwd "$OMEGA_REPO" --checkpoint "$OMEGA_WEIGHTS" --stop_on_error
   ```

3. In an environment with the reconstruction requirements installed, run the article profile. Use CUDA-enabled PyTorch for GPU fusion. The CUDA setting requires a working GPU. For a CPU execution of the post-inference stages use `--device cpu`.

   ```sh
   python batch_run.py config/manuscript.json 1 1 --validate-only
   python batch_run.py config/manuscript.json 1 1 --device cuda --stop-on-error
   ```

   For the manuscript cohort, use `1 159` at each range entry point. Check batch status and per-scene manifests. A successful program exit can include skipped scenes. Published aggregates require the full expected cohort.

## Reproduction documents

- [User guide](docs/GUIDE.md) covers the input contract, configuration, environment, outputs and failure modes.
- [Implementation notes](docs/METHODS.md) give the registration gates, RGB consensus key, TSDF weighting, extraction and metric definitions.
- [Evaluation and statistics](docs/EVALUATION.md) gives commands for the baselines, rendering, timing, availability, trimmed-L1 dip fitting, paired and tray-row bootstrap intervals, fixed-crop RGB recovery and TSDF discontinuity ablation.
- [Verification and provenance](docs/VERIFICATION.md) records what was executed, parameter evidence and remaining limits.
- [Third-party licences](docs/LICENCES.md) describes the code and checkpoint terms and the proposed scope of a repository licence.

