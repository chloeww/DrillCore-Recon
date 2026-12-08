#!/usr/bin/env python3
"""Fast, dependency-light smoke test for the outer batch launcher."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from batch_run import (  # noqa: E402
    build_scene_paths,
    build_single_scene_config,
    collect_pipeline_metrics,
    next_retry_dir,
    output_is_complete,
    read_sfm_timing,
    read_vggt_metrics,
    scene_preflight,
)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, value) -> None:
    write_text(path, json.dumps(value, indent=2) + "\n")


def write_ply_header(path: Path, vertices: int, faces: int | None) -> None:
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {vertices}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if faces is not None:
        lines += [
            f"element face {faces}",
            "property list uchar int vertex_indices",
        ]
    lines.append("end_header")
    write_text(path, "\n".join(lines) + "\n")


def build_fixture(root: Path) -> tuple[Path, dict, dict]:
    scene_id = "51"
    workspace = root / "workspaces" / scene_id
    images = workspace / "mvs" / "images"
    model = workspace / "mvs" / "sparse_txt"
    vggt_scene = root / "vggt" / scene_id
    mesh_root = root / "mesh"
    images.mkdir(parents=True)
    model.mkdir(parents=True)
    (vggt_scene / "vggt_anchor" / "51_W0001").mkdir(parents=True)
    (vggt_scene / "vggt_dense" / "51_W0001").mkdir(parents=True)
    (vggt_scene / "vggt_sparse").mkdir(parents=True)
    write_text(images / "image_01.JPG", "fixture")
    write_text(model / "cameras.txt", "# fixture\n")
    write_text(
        model / "images.txt",
        "# fixture\n1 1 0 0 0 0 0 0 1 image_01.JPG\n\n",
    )
    write_text(model / "points3D.txt", "# fixture\n")
    write_text(
        vggt_scene / "local_windows_51_w3_s1.csv",
        "window_id,global_indices\n51_W0001,0 1 2\n",
    )
    write_json(
        vggt_scene / "vggt_window_export_report.json",
        {
            "timing_summary": {
                "model_load_sec": 12.0,
                "window_loop_sec": 20.0,
                "total_elapsed_sec": 32.0,
                "mean_window_sec": 20.0,
                "median_window_sec": 20.0,
                "ok_windows": 1,
                "skipped_windows": 0,
                "failed_windows": 0,
                "total_windows": 1,
            },
            "windows": [{"window_id": "51_W0001", "status": "ok"}],
        },
    )
    with (root / "vggt" / "batch_vggt_range_report.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["scene_id", "vggt_scene_wall_sec", "sfm_total_sec"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "scene_id": scene_id,
                "vggt_scene_wall_sec": 33.0,
                "sfm_total_sec": 44.0,
            }
        )
    with (workspace / "timing_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "sfm_feature_sec",
                "sfm_matching_sec",
                "sfm_mapper_sec",
                "sfm_undistort_sec",
                "sfm_total_sec",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "sfm_feature_sec": 10,
                "sfm_matching_sec": 11,
                "sfm_mapper_sec": 12,
                "sfm_undistort_sec": 13,
                "sfm_total_sec": 46,
            }
        )
    config = {
        "scene_range": {"start": 51, "end": 51},
        "paths": {
            "sfm_workspace_root": str(root / "workspaces"),
            "vggt_batch_root": str(root / "vggt"),
            "mesh_batch_root": str(mesh_root),
        },
        "quality": {
            "voxel_size": 0.015,
            "truncation": 0.03,
            "denoise": "light",
        },
        "compute": {"device": "auto"},
        "advanced_parameters": {},
        "batch": {"allow_shared_voxel_size": True},
    }
    config_path = root / "batch_config.json"
    write_json(config_path, config)
    return config_path, config, {"scene_id": scene_id, "mesh_root": mesh_root}


def build_completed_output(output: Path) -> None:
    write_json(
        output / "pipeline_timing.json",
        {
            "summary": {
                "status": "ok",
                "total_elapsed_sec": 80.0,
                "stage_sum_sec": 79.0,
            },
            "stages": [
                {
                    "step": "05_integrate_deduplicated_rmse_tsdf",
                    "seconds": 50.0,
                }
            ],
        },
    )
    write_ply_header(
        output
        / "global_crack_surface_rgb"
        / "global_crack_surface_rgb_vertices.ply",
        100,
        None,
    )
    write_ply_header(
        output / "tsdf_optimized_rgb" / "tsdf_optimized_rgb_mesh.ply",
        200,
        300,
    )
    write_json(
        output
        / "work"
        / "05_tsdf_dedup_rmse"
        / "tsdf_dedup_rmse_report.json",
        {
            "compute_backend": {
                "requested": "auto",
                "selected": "cuda",
                "reason": "cuda_available",
                "gpu_name": "fixture GPU",
            },
            "grid_dims": [10, 11, 12],
            "num_voxels": 1320,
            "known_fraction": 0.5,
            "num_unique_original_images": 1,
            "num_vertices": 200,
            "num_faces": 300,
        },
    )
    write_json(
        output
        / "work"
        / "07_tsdf_highres_rgb"
        / "tsdf_highres_recolor_report.json",
        {
            "num_recolored_vertices": 198,
            "recolored_fraction": 0.99,
        },
    )


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="vggt_mesh_batch_test_") as temp:
        root = Path(temp)
        config_path, config, fixture = build_fixture(root)
        paths = build_scene_paths(config, config_path.parent, fixture["scene_id"])
        errors, warnings, windows_csv = scene_preflight(paths)
        if errors or warnings or windows_csv is None:
            raise AssertionError((errors, warnings, windows_csv))

        upstream = {
            "scene_id": fixture["scene_id"],
            "vggt_scene_wall_sec": "33",
            "sfm_total_sec": "44",
        }
        vggt = read_vggt_metrics(paths["vggt_report"], upstream)
        sfm = read_sfm_timing(paths["sfm_timing_csv"], upstream)
        if vggt["vggt_total_windows"] != 1 or vggt["vggt_scene_wall_sec"] != 33:
            raise AssertionError(vggt)
        if sfm["sfm_total_sec"] != 46 or sfm["sfm_feature_sec"] != 10:
            raise AssertionError(sfm)

        single = build_single_scene_config(
            config,
            fixture["scene_id"],
            paths,
            windows_csv,
            fixture["mesh_root"] / fixture["scene_id"],
            None,
        )
        if single["compute"]["device"] != "auto":
            raise AssertionError(single)
        if single["inputs"]["vggt_dense_dir"] != single["inputs"][
            "vggt_tsdf_dense_dir"
        ]:
            raise AssertionError(single["inputs"])

        completed = fixture["mesh_root"] / "completed_fixture"
        build_completed_output(completed)
        if not output_is_complete(completed):
            raise AssertionError("completed output was not recognized")
        metrics = collect_pipeline_metrics(completed)
        expected = {
            "mesh_tsdf_sec": 50.0,
            "tsdf_backend_selected": "cuda",
            "inspection_vertices": 100,
            "inspection_faces": 0,
            "mesh_vertices": 200,
            "mesh_faces": 300,
            "recolored_vertices": 198,
        }
        for key, value in expected.items():
            if metrics.get(key) != value:
                raise AssertionError((key, metrics.get(key), value))

        result = subprocess.run(
            [sys.executable, str(ROOT / "batch_run.py"), str(config_path), "--dry-run"],
            text=True,
            capture_output=True,
            check=False,
        )
        if result.returncode != 0:
            raise AssertionError(result.stdout + "\n" + result.stderr)
        if fixture["mesh_root"].exists():
            # The completed-output parser created only completed_fixture; dry-run
            # itself must not create batch reports or generated configs.
            forbidden = [
                fixture["mesh_root"] / "batch_mesh_report.json",
                fixture["mesh_root"] / "_batch_configs",
            ]
            if any(path.exists() for path in forbidden):
                raise AssertionError("dry-run wrote batch state")

        primary = fixture["mesh_root"] / fixture["scene_id"]
        build_completed_output(primary)
        retry_path, retry_name = next_retry_dir(primary)
        if retry_path.name != "51__retry01" or retry_name != "retry01":
            raise AssertionError((retry_path, retry_name))
        skipped = subprocess.run(
            [sys.executable, str(ROOT / "batch_run.py"), str(config_path)],
            text=True,
            capture_output=True,
            check=False,
        )
        if skipped.returncode != 0:
            raise AssertionError(skipped.stdout + "\n" + skipped.stderr)
        report = json.loads(
            (fixture["mesh_root"] / "batch_mesh_report.json").read_text(
                encoding="utf-8"
            )
        )
        latest = report["scenes"][0]
        if latest["status"] != "skipped_complete":
            raise AssertionError(latest)
        if latest["tsdf_backend_selected"] != "cuda":
            raise AssertionError(latest)

        print(
            json.dumps(
                {
                    "passed": True,
                    "preflight": True,
                    "timing_ingest": True,
                    "single_scene_config": True,
                    "completion_and_metrics": True,
                    "dry_run": True,
                    "skip_complete": True,
                    "safe_retry_name": True,
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
