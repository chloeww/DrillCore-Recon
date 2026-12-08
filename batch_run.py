#!/usr/bin/env python3
"""Batch launcher for the portable VGGT + SfM mesh pipeline.

This file deliberately stays outside ``pipeline/``.  It discovers per-scene
inputs, writes an ordinary single-scene config, and invokes ``run.py``.  The
registration, inspection, TSDF, denoise, and recolour implementations are not
modified or imported by the batch layer.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parent
SINGLE_SCENE_RUNNER = PACKAGE_ROOT / "run.py"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

STAGE_COLUMNS = {
    "01_register_anchor_windows": "mesh_register_sec",
    "01b_estimate_scene_scale": "mesh_scene_scale_sec",
    "02_fuse_inspection_thin_surface": "mesh_inspection_surface_sec",
    "03_extract_multiview_anomalies": "mesh_inspection_anomalies_sec",
    "04_assemble_inspection_rgb_ply": "mesh_inspection_assemble_sec",
    "05_integrate_deduplicated_rmse_tsdf": "mesh_tsdf_sec",
    "06_denoise_tsdf_mesh": "mesh_denoise_sec",
    "07_recolor_geometry_rgb": "mesh_recolor_sec",
}

REPORT_FIELDS = [
    "scene_id",
    "batch_id",
    "attempt",
    "status",
    "return_code",
    "error",
    "warnings",
    "started_at",
    "finished_at",
    "scene_wall_sec",
    "pipeline_total_elapsed_sec",
    "pipeline_stage_sum_sec",
    *STAGE_COLUMNS.values(),
    "tsdf_backend_requested",
    "tsdf_backend_selected",
    "tsdf_backend_reason",
    "gpu_name",
    "gpu_free_gib",
    "gpu_total_gib",
    "image_count",
    "sfm_registered_images",
    "vggt_total_windows",
    "vggt_ok_windows",
    "vggt_skipped_windows",
    "vggt_failed_windows",
    "vggt_scene_wall_sec",
    "vggt_model_load_sec",
    "vggt_window_loop_sec",
    "vggt_total_elapsed_sec",
    "vggt_mean_window_sec",
    "vggt_median_window_sec",
    "sfm_feature_sec",
    "sfm_matching_sec",
    "sfm_mapper_sec",
    "sfm_undistort_sec",
    "sfm_total_sec",
    "inspection_vertices",
    "inspection_faces",
    "mesh_vertices",
    "mesh_faces",
    "recolored_vertices",
    "recolored_fraction",
    "tsdf_grid_dims",
    "tsdf_num_voxels",
    "tsdf_known_fraction",
    "tsdf_unique_images",
    "windows_csv",
    "image_dir",
    "sfm_model_dir",
    "vggt_scene_dir",
    "output_dir",
    "scene_config",
    "log_path",
]


def iso_now() -> str:
    return datetime.now().astimezone().isoformat()


def batch_id_now() -> str:
    return datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    value = max(0.0, float(seconds))
    minutes, seconds = divmod(value, 60.0)
    hours, minutes = divmod(int(minutes), 60)
    if hours:
        return f"{hours:d}h {minutes:02d}m {seconds:04.1f}s"
    if minutes:
        return f"{minutes:d}m {seconds:04.1f}s"
    return f"{seconds:.1f}s"


def resolve_path(base: Path, value: str | Path | None) -> Path | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return value


def atomic_write_csv(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REPORT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow(
                {field: csv_value(record.get(field)) for field in REPORT_FIELDS}
            )
    temporary.replace(path)


def load_json(path: Path) -> dict | list | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def deep_merge(target: dict, updates: dict) -> None:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            deep_merge(target[key], value)
        else:
            target[key] = value


def as_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def as_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def scene_sort_key(record: dict) -> tuple:
    value = str(record.get("scene_id", ""))
    return (0, int(value)) if value.isdigit() else (1, value)


def infer_windows_csv(vggt_scene_dir: Path) -> Path:
    ignored = ("report", "progress", "manifest", "overlap")
    preferred = sorted(
        path
        for path in vggt_scene_dir.glob("*windows*.csv")
        if not any(marker in path.name.lower() for marker in ignored)
    )
    if len(preferred) == 1:
        return preferred[0].resolve()
    candidates = sorted(
        path
        for path in vggt_scene_dir.glob("*window*.csv")
        if not any(marker in path.name.lower() for marker in ignored)
    )
    if len(candidates) == 1:
        return candidates[0].resolve()
    if not candidates:
        raise ValueError(f"No window-definition CSV found in {vggt_scene_dir}")
    names = ", ".join(path.name for path in candidates)
    raise ValueError(
        f"More than one window-definition CSV found in {vggt_scene_dir}: {names}"
    )


def count_images(image_dir: Path) -> int:
    if not image_dir.is_dir():
        return 0
    return sum(
        1
        for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def count_colmap_registered_images(images_txt: Path) -> int | None:
    if not images_txt.is_file():
        return None
    count = 0
    try:
        with images_txt.open("r", encoding="utf-8", errors="replace") as stream:
            for raw in stream:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 10 and Path(parts[-1]).suffix.lower() in IMAGE_EXTENSIONS:
                    count += 1
    except OSError:
        return None
    return count


def read_wide_csv_row(path: Path, scene_id: str | None = None) -> dict:
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    except (OSError, csv.Error):
        return {}
    if scene_id is None:
        return rows[0] if rows else {}
    for row in rows:
        value = row.get("scene_id", row.get("idx", row.get("id", "")))
        if str(value).strip() == str(scene_id):
            return row
    return {}


def first_float(mapping: dict, names: tuple[str, ...]) -> float | None:
    lowered = {str(key).strip().lower(): value for key, value in mapping.items()}
    for name in names:
        value = as_float(lowered.get(name.lower()))
        if value is not None:
            return value
    return None


def read_sfm_timing(path: Path, upstream_row: dict) -> dict:
    result = {
        "sfm_feature_sec": first_float(
            upstream_row, ("sfm_feature_sec", "feature_sec", "feature_extraction_sec")
        ),
        "sfm_matching_sec": first_float(
            upstream_row, ("sfm_matching_sec", "matching_sec", "match_sec")
        ),
        "sfm_mapper_sec": first_float(
            upstream_row, ("sfm_mapper_sec", "mapper_sec", "mapping_sec")
        ),
        "sfm_undistort_sec": first_float(
            upstream_row, ("sfm_undistort_sec", "undistort_sec")
        ),
        "sfm_total_sec": first_float(
            upstream_row, ("sfm_total_sec", "total_sfm_sec")
        ),
    }
    if not path.is_file():
        return result
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    except (OSError, csv.Error):
        return result
    if not rows:
        return result

    wide = rows[0]
    aliases = {
        "sfm_feature_sec": ("sfm_feature_sec", "feature_sec", "feature_extraction_sec"),
        "sfm_matching_sec": ("sfm_matching_sec", "matching_sec", "match_sec"),
        "sfm_mapper_sec": ("sfm_mapper_sec", "mapper_sec", "mapping_sec"),
        "sfm_undistort_sec": ("sfm_undistort_sec", "undistort_sec"),
        "sfm_total_sec": ("sfm_total_sec", "total_sec", "elapsed_sec"),
    }
    for field, names in aliases.items():
        value = first_float(wide, names)
        if value is not None:
            result[field] = value

    # Also accept a long stage/seconds table.
    for row in rows:
        normalized = {str(k).strip().lower(): v for k, v in row.items()}
        stage = str(
            normalized.get(
                "stage",
                normalized.get("step", normalized.get("name", normalized.get("task", ""))),
            )
        ).lower()
        seconds = first_float(
            normalized,
            ("seconds", "elapsed_sec", "runtime_sec", "duration_sec", "time_sec"),
        )
        if seconds is None:
            continue
        if "feature" in stage:
            result["sfm_feature_sec"] = seconds
        elif "match" in stage:
            result["sfm_matching_sec"] = seconds
        elif "mapper" in stage or "mapping" in stage:
            result["sfm_mapper_sec"] = seconds
        elif "undistort" in stage:
            result["sfm_undistort_sec"] = seconds
        elif "total" in stage:
            result["sfm_total_sec"] = seconds

    if result["sfm_total_sec"] is None:
        parts = [
            result["sfm_feature_sec"],
            result["sfm_matching_sec"],
            result["sfm_mapper_sec"],
            result["sfm_undistort_sec"],
        ]
        if all(value is not None for value in parts):
            result["sfm_total_sec"] = float(sum(parts))
    return result


def read_vggt_metrics(report_path: Path, upstream_row: dict) -> dict:
    result = {
        "vggt_scene_wall_sec": first_float(
            upstream_row, ("vggt_scene_wall_sec", "vggt_wall_sec")
        ),
        "vggt_model_load_sec": None,
        "vggt_window_loop_sec": None,
        "vggt_total_elapsed_sec": None,
        "vggt_mean_window_sec": None,
        "vggt_median_window_sec": None,
        "vggt_total_windows": None,
        "vggt_ok_windows": None,
        "vggt_skipped_windows": None,
        "vggt_failed_windows": None,
    }
    payload = load_json(report_path)
    if not isinstance(payload, dict):
        return result
    summary = payload.get("timing_summary")
    if not isinstance(summary, dict):
        summary = {}
    mapping = {
        "vggt_model_load_sec": "model_load_sec",
        "vggt_window_loop_sec": "window_loop_sec",
        "vggt_total_elapsed_sec": "total_elapsed_sec",
        "vggt_mean_window_sec": "mean_window_sec",
        "vggt_median_window_sec": "median_window_sec",
    }
    for out_field, source_field in mapping.items():
        result[out_field] = as_float(summary.get(source_field))
    count_mapping = {
        "vggt_total_windows": "total_windows",
        "vggt_ok_windows": "ok_windows",
        "vggt_skipped_windows": "skipped_windows",
        "vggt_failed_windows": "failed_windows",
    }
    for out_field, source_field in count_mapping.items():
        result[out_field] = as_int(summary.get(source_field))

    windows = payload.get("windows")
    if isinstance(windows, list) and windows:
        if result["vggt_total_windows"] is None:
            result["vggt_total_windows"] = len(windows)
        statuses = Counter(str(item.get("status", "")).lower() for item in windows)
        if result["vggt_ok_windows"] is None:
            result["vggt_ok_windows"] = statuses.get("ok", 0)
        if result["vggt_failed_windows"] is None:
            result["vggt_failed_windows"] = statuses.get("failed", 0)
        durations = [
            as_float(item.get("window_total_sec", item.get("runtime_sec")))
            for item in windows
        ]
        durations = [value for value in durations if value is not None and value >= 0]
        if durations:
            if result["vggt_mean_window_sec"] is None:
                result["vggt_mean_window_sec"] = float(statistics.fmean(durations))
            if result["vggt_median_window_sec"] is None:
                result["vggt_median_window_sec"] = float(statistics.median(durations))
    return result


def read_ply_counts(path: Path) -> tuple[int | None, int | None]:
    vertices = None
    faces = 0
    if not path.is_file():
        return vertices, None
    try:
        with path.open("rb") as stream:
            for raw in stream:
                line = raw.decode("ascii", errors="replace").strip()
                if line.startswith("element vertex "):
                    vertices = as_int(line.rsplit(" ", 1)[-1])
                elif line.startswith("element face "):
                    faces = as_int(line.rsplit(" ", 1)[-1])
                elif line == "end_header":
                    break
    except OSError:
        return None, None
    return vertices, faces


def collect_pipeline_metrics(output_dir: Path) -> dict:
    result = {column: None for column in STAGE_COLUMNS.values()}
    result.update(
        {
            "pipeline_total_elapsed_sec": None,
            "pipeline_stage_sum_sec": None,
            "tsdf_backend_requested": None,
            "tsdf_backend_selected": None,
            "tsdf_backend_reason": None,
            "gpu_name": None,
            "gpu_free_gib": None,
            "gpu_total_gib": None,
            "inspection_vertices": None,
            "inspection_faces": None,
            "mesh_vertices": None,
            "mesh_faces": None,
            "recolored_vertices": None,
            "recolored_fraction": None,
            "tsdf_grid_dims": None,
            "tsdf_num_voxels": None,
            "tsdf_known_fraction": None,
            "tsdf_unique_images": None,
        }
    )

    timing = load_json(output_dir / "pipeline_timing.json")
    if isinstance(timing, dict):
        summary = timing.get("summary", {})
        result["pipeline_total_elapsed_sec"] = as_float(
            summary.get("total_elapsed_sec")
        )
        result["pipeline_stage_sum_sec"] = as_float(summary.get("stage_sum_sec"))
        for stage in timing.get("stages", []):
            column = STAGE_COLUMNS.get(str(stage.get("step")))
            if column:
                result[column] = as_float(stage.get("seconds"))

    inspection = (
        output_dir
        / "global_crack_surface_rgb"
        / "global_crack_surface_rgb_vertices.ply"
    )
    result["inspection_vertices"], result["inspection_faces"] = read_ply_counts(
        inspection
    )

    final_mesh = output_dir / "tsdf_optimized_rgb" / "tsdf_optimized_rgb_mesh.ply"
    result["mesh_vertices"], result["mesh_faces"] = read_ply_counts(final_mesh)

    tsdf_report = load_json(
        output_dir / "work" / "05_tsdf_dedup_rmse" / "tsdf_dedup_rmse_report.json"
    )
    if isinstance(tsdf_report, dict):
        backend = tsdf_report.get("compute_backend", {})
        if isinstance(backend, dict):
            result["tsdf_backend_requested"] = backend.get("requested")
            result["tsdf_backend_selected"] = backend.get("selected")
            result["tsdf_backend_reason"] = backend.get("reason")
            result["gpu_name"] = backend.get("gpu_name")
            result["gpu_free_gib"] = as_float(backend.get("gpu_free_gib"))
            result["gpu_total_gib"] = as_float(backend.get("gpu_total_gib"))
        result["tsdf_grid_dims"] = tsdf_report.get("grid_dims")
        result["tsdf_num_voxels"] = as_int(tsdf_report.get("num_voxels"))
        result["tsdf_known_fraction"] = as_float(
            tsdf_report.get("known_fraction")
        )
        result["tsdf_unique_images"] = as_int(
            tsdf_report.get("num_unique_original_images")
        )
        result["mesh_vertices"] = as_int(tsdf_report.get("num_vertices")) or result[
            "mesh_vertices"
        ]
        result["mesh_faces"] = as_int(tsdf_report.get("num_faces")) or result[
            "mesh_faces"
        ]

    recolor_report = load_json(
        output_dir
        / "work"
        / "07_tsdf_highres_rgb"
        / "tsdf_highres_recolor_report.json"
    )
    if isinstance(recolor_report, dict):
        result["recolored_vertices"] = as_int(
            recolor_report.get("num_recolored_vertices")
        )
        result["recolored_fraction"] = as_float(
            recolor_report.get("recolored_fraction")
        )
    return result


def output_is_complete(output_dir: Path) -> bool:
    timing = load_json(output_dir / "pipeline_timing.json")
    status_ok = bool(
        isinstance(timing, dict)
        and isinstance(timing.get("summary"), dict)
        and timing["summary"].get("status") == "ok"
    )
    return (
        status_ok
        and (
            output_dir
            / "global_crack_surface_rgb"
            / "global_crack_surface_rgb_vertices.ply"
        ).is_file()
        and (
            output_dir / "tsdf_optimized_rgb" / "tsdf_optimized_rgb_mesh.ply"
        ).is_file()
    )


def directory_is_nonempty(path: Path) -> bool:
    try:
        return path.is_dir() and next(path.iterdir(), None) is not None
    except OSError:
        return True


def next_retry_dir(primary: Path) -> tuple[Path, str]:
    for index in range(1, 1000):
        candidate = primary.with_name(f"{primary.name}__retry{index:02d}")
        if not candidate.exists() or not directory_is_nonempty(candidate):
            return candidate, f"retry{index:02d}"
    raise RuntimeError(f"No free retry directory found beside {primary}")


def pipeline_progress_snapshot(output_dir: Path) -> dict | None:
    payload = load_json(output_dir / "pipeline_timing_progress.json")
    return payload if isinstance(payload, dict) else None


def run_subprocess_streamed(
    command: list[str],
    log_path: Path,
    scene_id: str,
    progress_callback,
) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    with log_path.open("w", encoding="utf-8", buffering=1) as log:
        log.write(f"[batch-command] {shlex.join(command)}\n")
        process = subprocess.Popen(
            command,
            cwd=PACKAGE_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        next_progress = time.monotonic()
        try:
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                print(f"[scene:{scene_id}] {line}", end="", flush=True)
                now = time.monotonic()
                if now >= next_progress:
                    progress_callback()
                    next_progress = now + 10.0
            return process.wait()
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise


def load_existing_latest(report_path: Path) -> dict[str, dict]:
    payload = load_json(report_path)
    if not isinstance(payload, dict):
        return {}
    scenes = payload.get("scenes")
    if not isinstance(scenes, list):
        return {}
    return {
        str(record.get("scene_id")): record
        for record in scenes
        if isinstance(record, dict) and record.get("scene_id") is not None
    }


def report_payload(
    config_path: Path,
    batch_id: str,
    latest: dict[str, dict],
    batch_started_at: str,
    batch_finished_at: str | None,
    batch_wall_sec: float,
) -> dict:
    scenes = sorted(latest.values(), key=scene_sort_key)
    statuses = Counter(str(record.get("status", "unknown")) for record in scenes)
    return {
        "schema_version": 1,
        "updated_at": iso_now(),
        "config": str(config_path),
        "latest_batch_id": batch_id,
        "batch_started_at": batch_started_at,
        "batch_finished_at": batch_finished_at,
        "batch_wall_sec": float(batch_wall_sec),
        "summary": {
            "scene_records": len(scenes),
            "status_counts": dict(sorted(statuses.items())),
        },
        "scenes": scenes,
    }


def write_reports(
    mesh_batch_root: Path,
    config_path: Path,
    batch_id: str,
    latest: dict[str, dict],
    current_run: list[dict],
    batch_started_at: str,
    batch_finished_at: str | None,
    batch_wall_sec: float,
) -> None:
    payload = report_payload(
        config_path,
        batch_id,
        latest,
        batch_started_at,
        batch_finished_at,
        batch_wall_sec,
    )
    atomic_write_json(mesh_batch_root / "batch_mesh_report.json", payload)
    atomic_write_csv(
        mesh_batch_root / "batch_mesh_report.csv",
        sorted(latest.values(), key=scene_sort_key),
    )
    run_payload = {
        **payload,
        "scenes": current_run,
        "summary": {
            "scene_records": len(current_run),
            "status_counts": dict(
                sorted(
                    Counter(
                        str(record.get("status", "unknown"))
                        for record in current_run
                    ).items()
                )
            ),
        },
    }
    run_root = mesh_batch_root / "_batch_runs"
    atomic_write_json(run_root / f"{batch_id}.json", run_payload)
    atomic_write_csv(run_root / f"{batch_id}.csv", current_run)


def build_scene_paths(config: dict, config_base: Path, scene_id: str) -> dict:
    paths = config.get("paths", {})
    layout = config.get("layout", {})
    sfm_root = resolve_path(config_base, paths.get("sfm_workspace_root"))
    vggt_root = resolve_path(config_base, paths.get("vggt_batch_root"))
    mesh_root = resolve_path(config_base, paths.get("mesh_batch_root"))
    if sfm_root is None or vggt_root is None or mesh_root is None:
        raise ValueError(
            "paths.sfm_workspace_root, paths.vggt_batch_root and "
            "paths.mesh_batch_root are required"
        )
    workspace = sfm_root / scene_id
    vggt_scene = vggt_root / scene_id
    return {
        "workspace": workspace,
        "image_dir": workspace / layout.get("images_relative", "mvs/images"),
        "sfm_model_dir": workspace
        / layout.get("sfm_model_relative", "mvs/sparse_txt"),
        "sfm_timing_csv": workspace
        / layout.get("sfm_timing_relative", "timing_summary.csv"),
        "vggt_scene_dir": vggt_scene,
        "vggt_anchor_dir": vggt_scene
        / layout.get("vggt_anchor_relative", "vggt_anchor"),
        "vggt_dense_dir": vggt_scene
        / layout.get("vggt_dense_relative", "vggt_dense"),
        "vggt_sparse_dir": vggt_scene
        / layout.get("vggt_sparse_relative", "vggt_sparse"),
        "vggt_report": vggt_scene
        / layout.get(
            "vggt_report_relative", "vggt_window_export_report.json"
        ),
        "vggt_batch_report": vggt_root
        / layout.get(
            "vggt_batch_report_relative", "batch_vggt_range_report.csv"
        ),
        "mesh_batch_root": mesh_root,
        "primary_output_dir": mesh_root / scene_id,
    }


def scene_preflight(paths: dict) -> tuple[list[str], list[str], Path | None]:
    errors: list[str] = []
    warnings: list[str] = []
    model = paths["sfm_model_dir"]
    for name in ("cameras.txt", "images.txt", "points3D.txt"):
        if not (model / name).is_file():
            errors.append(f"missing SfM file: {model / name}")
    if not paths["image_dir"].is_dir():
        errors.append(f"missing image directory: {paths['image_dir']}")
    if not paths["vggt_anchor_dir"].is_dir():
        errors.append(f"missing VGGT anchor directory: {paths['vggt_anchor_dir']}")
    if not paths["vggt_dense_dir"].is_dir():
        errors.append(f"missing VGGT dense directory: {paths['vggt_dense_dir']}")
    if not paths["vggt_report"].is_file():
        errors.append(f"missing VGGT report: {paths['vggt_report']}")
    windows_csv = None
    if paths["vggt_scene_dir"].is_dir():
        try:
            windows_csv = infer_windows_csv(paths["vggt_scene_dir"])
        except ValueError as exc:
            errors.append(str(exc))
    else:
        errors.append(f"missing VGGT scene directory: {paths['vggt_scene_dir']}")

    image_count = count_images(paths["image_dir"])
    registered = count_colmap_registered_images(model / "images.txt")
    if image_count and registered is not None and image_count != registered:
        warnings.append(
            f"image count ({image_count}) differs from SfM registered count "
            f"({registered})"
        )
    report = load_json(paths["vggt_report"])
    if isinstance(report, dict):
        timing = report.get("timing_summary", {})
        if isinstance(timing, dict):
            failed = as_int(timing.get("failed_windows"))
            total = as_int(timing.get("total_windows"))
            ok = as_int(timing.get("ok_windows"))
            skipped = as_int(timing.get("skipped_windows")) or 0
            if failed not in (None, 0):
                errors.append(f"VGGT report contains {failed} failed windows")
            if (
                total is not None
                and ok is not None
                and ok + skipped < total
            ):
                errors.append(
                    f"VGGT report is incomplete: ok={ok}, skipped={skipped}, "
                    f"total={total}"
                )
    return errors, warnings, windows_csv


def base_scene_config(config: dict, scene_id: str) -> dict:
    result = {
        "quality": json.loads(json.dumps(config.get("quality", {}))),
        "compute": json.loads(json.dumps(config.get("compute", {}))),
        "advanced_parameters": json.loads(
            json.dumps(config.get("advanced_parameters", {}))
        ),
    }
    if "scene_scale" in config:
        result["scene_scale"] = json.loads(json.dumps(config["scene_scale"]))
    overrides = config.get("scene_overrides", {})
    override = overrides.get(scene_id, overrides.get(str(scene_id), {}))
    if isinstance(override, dict):
        deep_merge(result, json.loads(json.dumps(override)))
    return result


def build_single_scene_config(
    config: dict,
    scene_id: str,
    paths: dict,
    windows_csv: Path,
    output_dir: Path,
    device_override: str | None,
) -> dict:
    result = base_scene_config(config, scene_id)
    result["inputs"] = {
        "windows_csv": str(windows_csv),
        "vggt_anchor_dir": str(paths["vggt_anchor_dir"]),
        "vggt_dense_dir": str(paths["vggt_dense_dir"]),
        "vggt_tsdf_dense_dir": str(paths["vggt_dense_dir"]),
        "vggt_sparse_dir": (
            str(paths["vggt_sparse_dir"])
            if paths["vggt_sparse_dir"].is_dir()
            else None
        ),
        "colmap_model_dir": str(paths["sfm_model_dir"]),
        "image_dir": str(paths["image_dir"]),
    }
    result["output_dir"] = str(output_dir)
    result.setdefault("compute", {})
    if device_override is not None:
        result["compute"]["device"] = device_override
    else:
        result["compute"].setdefault("device", "auto")
    return result


def scene_ids_from_config(
    config: dict, cli_start: int | None, cli_end: int | None
) -> list[str]:
    if (cli_start is None) != (cli_end is None):
        raise ValueError("Provide both start and end, or neither")
    if cli_start is not None and cli_end is not None:
        if cli_end < cli_start:
            raise ValueError("end must be greater than or equal to start")
        return [str(value) for value in range(cli_start, cli_end + 1)]
    if isinstance(config.get("scene_ids"), list):
        values = [str(value) for value in config["scene_ids"]]
    else:
        scene_range = config.get("scene_range")
        if (
            not isinstance(scene_range, dict)
            or scene_range.get("start") is None
            or scene_range.get("end") is None
        ):
            raise ValueError(
                "Set scene_ids, scene_range.start/end, or provide CLI start/end"
            )
        start = int(scene_range["start"])
        end = int(scene_range["end"])
        if end < start:
            raise ValueError("scene_range.end must be >= scene_range.start")
        values = [str(value) for value in range(start, end + 1)]
    if len(values) != len(set(values)):
        raise ValueError("scene list contains duplicates")
    return values


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Batch VGGT + SfM inspection/TSDF mesh runner"
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("start", nargs="?", type=int)
    parser.add_argument("end", nargs="?", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--rerun-completed", action="store_true")
    parser.add_argument("--retry-incomplete", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config_base = config_path.parent.resolve()
    scene_ids = scene_ids_from_config(config, args.start, args.end)
    batch_options = config.get("batch", {})
    allow_shared = bool(batch_options.get("allow_shared_voxel_size", False))
    shared_voxel = config.get("quality", {}).get("voxel_size")
    if len(scene_ids) > 1 and shared_voxel is not None and not allow_shared:
        raise ValueError(
            "A shared quality.voxel_size is configured for multiple SfM scenes. "
            "Set batch.allow_shared_voxel_size=true only if their coordinate "
            "scales are comparable, or set quality.voxel_size per scene in "
            "scene_overrides."
        )
    if len(scene_ids) > 1 and shared_voxel is not None:
        print(
            "[batch-warning] one explicit voxel_size will be used for every "
            f"scene: {shared_voxel}. This is safe only when SfM scales are "
            "comparable or the value has been calibrated for this dataset."
        )

    print(
        f"[batch] scenes={len(scene_ids)} first={scene_ids[0]} "
        f"last={scene_ids[-1]} dry_run={args.dry_run} "
        f"validate_only={args.validate_only}"
    )

    dry_run_failed = False
    if args.dry_run:
        for index, scene_id in enumerate(scene_ids, 1):
            paths = build_scene_paths(config, config_base, scene_id)
            errors, warnings, windows_csv = scene_preflight(paths)
            print(
                f"\n[batch-progress] scene {index}/{len(scene_ids)} "
                f"id={scene_id}"
            )
            print(f"[scene] images={paths['image_dir']}")
            print(f"[scene] sfm={paths['sfm_model_dir']}")
            print(f"[scene] vggt={paths['vggt_scene_dir']}")
            print(f"[scene] output={paths['primary_output_dir']}")
            if windows_csv:
                preview = build_single_scene_config(
                    config,
                    scene_id,
                    paths,
                    windows_csv,
                    paths["primary_output_dir"],
                    args.device,
                )
                print("[scene-config]")
                print(json.dumps(preview, indent=2, ensure_ascii=False))
            for warning in warnings:
                print(f"[scene:{scene_id}][warning] {warning}")
            for error in errors:
                print(f"[scene:{scene_id}][error] {error}")
            dry_run_failed |= bool(errors)
        return 2 if dry_run_failed else 0

    first_paths = build_scene_paths(config, config_base, scene_ids[0])
    mesh_batch_root = first_paths["mesh_batch_root"]
    mesh_batch_root.mkdir(parents=True, exist_ok=True)
    config_root = mesh_batch_root / "_batch_configs"
    log_root = mesh_batch_root / "_batch_logs"
    report_path = mesh_batch_root / "batch_mesh_report.json"
    latest = load_existing_latest(report_path)

    batch_id = batch_id_now()
    batch_started_at = iso_now()
    batch_started_perf = time.perf_counter()
    current_run: list[dict] = []
    completed_durations: list[float] = []
    final_exit_code = 0

    def persist(finished_at: str | None = None) -> None:
        write_reports(
            mesh_batch_root,
            config_path,
            batch_id,
            latest,
            current_run,
            batch_started_at,
            finished_at,
            time.perf_counter() - batch_started_perf,
        )

    try:
        for index, scene_id in enumerate(scene_ids, 1):
            scene_started_perf = time.perf_counter()
            scene_started_at = iso_now()
            paths = build_scene_paths(config, config_base, scene_id)
            errors, warnings, windows_csv = scene_preflight(paths)
            upstream_row = read_wide_csv_row(
                paths["vggt_batch_report"], scene_id=scene_id
            )
            record = {
                field: None for field in REPORT_FIELDS
            }
            record.update(
                {
                    "scene_id": scene_id,
                    "batch_id": batch_id,
                    "attempt": "primary",
                    "status": "preflight",
                    "error": "",
                    "warnings": warnings,
                    "started_at": scene_started_at,
                    "windows_csv": str(windows_csv) if windows_csv else None,
                    "image_dir": str(paths["image_dir"]),
                    "sfm_model_dir": str(paths["sfm_model_dir"]),
                    "vggt_scene_dir": str(paths["vggt_scene_dir"]),
                    "image_count": count_images(paths["image_dir"]),
                    "sfm_registered_images": count_colmap_registered_images(
                        paths["sfm_model_dir"] / "images.txt"
                    ),
                }
            )
            record.update(read_sfm_timing(paths["sfm_timing_csv"], upstream_row))
            record.update(read_vggt_metrics(paths["vggt_report"], upstream_row))

            primary = paths["primary_output_dir"]
            output_dir = primary
            incomplete_output_blocked = False
            if output_is_complete(primary):
                if args.rerun_completed:
                    output_dir, attempt = next_retry_dir(primary)
                    record["attempt"] = attempt
                else:
                    record["status"] = "skipped_complete"
                    record["output_dir"] = str(primary)
                    record.update(collect_pipeline_metrics(primary))
            elif directory_is_nonempty(primary):
                if args.retry_incomplete:
                    output_dir, attempt = next_retry_dir(primary)
                    record["attempt"] = attempt
                else:
                    incomplete_output_blocked = True
                    errors.append(
                        "existing output is incomplete; use --retry-incomplete "
                        "to create a separate retry directory"
                    )

            scene_config_path = (
                config_root / f"{scene_id}__{record['attempt']}.json"
            )
            log_path = log_root / f"{scene_id}__{record['attempt']}.log"
            record["output_dir"] = str(output_dir)
            record["scene_config"] = str(scene_config_path)
            record["log_path"] = str(log_path)

            median = (
                statistics.median(completed_durations[-10:])
                if completed_durations
                else None
            )
            remaining = len(scene_ids) - index + 1
            eta = median * remaining if median is not None else None
            print(
                f"\n[batch-progress] scene {index}/{len(scene_ids)} "
                f"({100.0 * index / len(scene_ids):.1f}%) id={scene_id} | "
                f"elapsed={format_duration(time.perf_counter() - batch_started_perf)} "
                f"| ETA={format_duration(eta)}"
            )
            print(f"[scene] images={paths['image_dir']}")
            print(f"[scene] sfm={paths['sfm_model_dir']}")
            print(f"[scene] vggt={paths['vggt_scene_dir']}")
            print(f"[scene] output={output_dir}")
            for warning in warnings:
                print(f"[scene:{scene_id}][warning] {warning}")

            if record["status"] == "skipped_complete":
                record["finished_at"] = iso_now()
                record["scene_wall_sec"] = time.perf_counter() - scene_started_perf
                latest[scene_id] = record
                current_run.append(record)
                persist()
                print(f"[scene:{scene_id}] status=skipped_complete")
                continue

            if errors or windows_csv is None:
                record["status"] = (
                    "blocked_incomplete_output"
                    if incomplete_output_blocked
                    else "input_error"
                )
                record["error"] = " | ".join(errors)
                record["finished_at"] = iso_now()
                record["scene_wall_sec"] = time.perf_counter() - scene_started_perf
                latest[scene_id] = record
                current_run.append(record)
                persist()
                print(f"[scene:{scene_id}] status=input_error")
                for error in errors:
                    print(f"[scene:{scene_id}][error] {error}")
                final_exit_code = 2
                if args.stop_on_error:
                    break
                continue

            scene_config = build_single_scene_config(
                config,
                scene_id,
                paths,
                windows_csv,
                output_dir,
                args.device,
            )
            atomic_write_json(scene_config_path, scene_config)
            command = [sys.executable, str(SINGLE_SCENE_RUNNER), str(scene_config_path)]
            if args.validate_only:
                command.append("--validate-only")
            record["status"] = "validating" if args.validate_only else "running"
            latest[scene_id] = record

            def update_progress() -> None:
                scene_elapsed = time.perf_counter() - scene_started_perf
                median_done = (
                    statistics.median(completed_durations[-10:])
                    if completed_durations
                    else None
                )
                remaining_after = len(scene_ids) - index
                progress = {
                    "schema_version": 1,
                    "status": "running",
                    "batch_id": batch_id,
                    "updated_at": iso_now(),
                    "batch_started_at": batch_started_at,
                    "batch_elapsed_sec": time.perf_counter()
                    - batch_started_perf,
                    "completed_this_run": len(current_run),
                    "total_this_run": len(scene_ids),
                    "current_scene": {
                        "scene_id": scene_id,
                        "index": index,
                        "total": len(scene_ids),
                        "attempt": record["attempt"],
                        "elapsed_sec": scene_elapsed,
                        "output_dir": str(output_dir),
                        "log_path": str(log_path),
                        "pipeline": pipeline_progress_snapshot(output_dir),
                    },
                    "eta_sec": (
                        median_done * remaining_after
                        if median_done is not None
                        else None
                    ),
                }
                atomic_write_json(
                    mesh_batch_root / "batch_mesh_progress.json", progress
                )

            update_progress()
            try:
                return_code = run_subprocess_streamed(
                    command, log_path, scene_id, update_progress
                )
            except KeyboardInterrupt:
                record["status"] = "interrupted"
                record["return_code"] = 130
                record["error"] = "KeyboardInterrupt"
                record["finished_at"] = iso_now()
                record["scene_wall_sec"] = time.perf_counter() - scene_started_perf
                record.update(collect_pipeline_metrics(output_dir))
                latest[scene_id] = record
                current_run.append(record)
                persist(record["finished_at"])
                atomic_write_json(
                    mesh_batch_root / "batch_mesh_progress.json",
                    {
                        "schema_version": 1,
                        "status": "interrupted",
                        "batch_id": batch_id,
                        "updated_at": iso_now(),
                        "current_scene": scene_id,
                    },
                )
                return 130

            record["return_code"] = int(return_code)
            record["finished_at"] = iso_now()
            record["scene_wall_sec"] = time.perf_counter() - scene_started_perf
            record.update(collect_pipeline_metrics(output_dir))
            if return_code == 0 and args.validate_only:
                record["status"] = "validated"
            elif return_code == 0 and output_is_complete(output_dir):
                record["status"] = "completed"
                completed_durations.append(float(record["scene_wall_sec"]))
            elif return_code == 0:
                record["status"] = "failed"
                record["error"] = "runner returned zero but final outputs are incomplete"
                final_exit_code = 1
            else:
                record["status"] = "failed"
                record["error"] = f"single-scene runner returned {return_code}"
                final_exit_code = 1
            latest[scene_id] = record
            current_run.append(record)
            persist()
            print(
                f"[scene:{scene_id}] status={record['status']} | "
                f"scene wall={format_duration(record['scene_wall_sec'])} | "
                f"pipeline total={format_duration(record['pipeline_total_elapsed_sec'])} "
                f"| TSDF backend={record['tsdf_backend_selected'] or 'n/a'}"
            )
            if record["status"] == "failed" and args.stop_on_error:
                break
    finally:
        finished_at = iso_now()
        persist(finished_at)
        atomic_write_json(
            mesh_batch_root / "batch_mesh_progress.json",
            {
                "schema_version": 1,
                "status": "finished" if final_exit_code == 0 else "finished_with_errors",
                "batch_id": batch_id,
                "updated_at": finished_at,
                "batch_started_at": batch_started_at,
                "batch_finished_at": finished_at,
                "batch_elapsed_sec": time.perf_counter() - batch_started_perf,
                "completed_this_run": len(current_run),
                "total_this_run": len(scene_ids),
                "current_scene": None,
            },
        )

    print(
        f"\n[batch-summary] scenes={len(current_run)} "
        f"elapsed={format_duration(time.perf_counter() - batch_started_perf)} "
        f"report={mesh_batch_root / 'batch_mesh_report.csv'}"
    )
    return final_exit_code


if __name__ == "__main__":
    raise SystemExit(main())
