#!/usr/bin/env python3
"""Portable VGGT + SfM reconstruction runner.

The runner contains no scene identifier, fixed image count, or dataset path.
All input locations are supplied through JSON, while the default algorithm
profile records the currently accepted reconstruction settings.
"""

from __future__ import annotations

import argparse
import csv
import copy
import json
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from validate_inputs import load_config, validate


TOTAL_STAGES = 8
ACTIVE_TIMING_REPORTER = None


def iso_now() -> str:
    return datetime.now().astimezone().isoformat()


def format_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    minutes, seconds = divmod(seconds, 60.0)
    hours, minutes = divmod(int(minutes), 60)
    if hours:
        return f"{hours:d}h {minutes:02d}m {seconds:04.1f}s"
    if minutes:
        return f"{minutes:d}m {seconds:04.1f}s"
    return f"{seconds:.1f}s"


def atomic_write_text(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


class PipelineTiming:
    """Persist stage and wall-clock timing throughout a pipeline run."""

    def __init__(
        self,
        out_root: Path,
        total_stages: int,
        started_at: str,
        started_perf: float,
    ) -> None:
        self.out_root = out_root
        self.total_stages = total_stages
        self.started_at = started_at
        self.started_perf = started_perf
        self.finished_at: str | None = None
        self.final_status: str | None = None
        self.error: str | None = None
        self.steps: list[dict] = []
        self.finished = False
        self.write("running")

    def serializable_steps(self) -> list[dict]:
        return [
            {key: value for key, value in step.items() if not key.startswith("_")}
            for step in self.steps
        ]

    def summary(self, status: str | None = None) -> dict:
        elapsed = time.perf_counter() - self.started_perf
        stage_seconds = sum(
            float(step.get("seconds") or 0.0)
            for step in self.steps
            if step.get("status") in {"ok", "failed"}
        )
        effective_status = status or self.final_status or "running"
        return {
            "status": effective_status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "total_elapsed_sec": elapsed,
            "stage_sum_sec": stage_seconds,
            "runner_overhead_sec": max(0.0, elapsed - stage_seconds),
            "total_stages": self.total_stages,
            "started_stages": len(self.steps),
            "completed_stages": sum(step.get("status") == "ok" for step in self.steps),
            "failed_stages": sum(step.get("status") == "failed" for step in self.steps),
            "error": self.error,
        }

    def write(self, status: str | None = None) -> None:
        summary = self.summary(status)
        payload = {
            "summary": summary,
            "stages": self.serializable_steps(),
        }
        atomic_write_text(
            self.out_root / "pipeline_timing.json",
            json.dumps(payload, indent=2) + "\n",
        )
        progress = {
            "status": summary["status"],
            "started_at": summary["started_at"],
            "updated_at": iso_now(),
            "finished_at": summary["finished_at"],
            "total_elapsed_sec": summary["total_elapsed_sec"],
            "completed_stages": summary["completed_stages"],
            "failed_stages": summary["failed_stages"],
            "total_stages": summary["total_stages"],
            "current_stage": next(
                (
                    {
                        "stage_index": step["stage_index"],
                        "step": step["step"],
                        "start_time": step["start_time"],
                    }
                    for step in reversed(self.steps)
                    if step.get("status") == "running"
                ),
                None,
            ),
            "last_stage": (
                self.serializable_steps()[-1]
                if self.steps
                else None
            ),
            "error": self.error,
        }
        atomic_write_text(
            self.out_root / "pipeline_timing_progress.json",
            json.dumps(progress, indent=2) + "\n",
        )

        csv_path = self.out_root / "pipeline_timing.csv"
        temporary = csv_path.with_name(csv_path.name + ".tmp")
        fieldnames = [
            "stage_index",
            "total_stages",
            "step",
            "status",
            "start_time",
            "end_time",
            "seconds",
            "return_code",
            "command",
            "error",
        ]
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for step in self.serializable_steps():
                row = {key: step.get(key) for key in fieldnames}
                row["command"] = display_command(step["command"])
                writer.writerow(row)
        temporary.replace(csv_path)

    def start_step(
        self,
        stage_index: int,
        name: str,
        command: list[str],
    ) -> dict:
        record = {
            "stage_index": stage_index,
            "total_stages": self.total_stages,
            "step": name,
            "status": "running",
            "start_time": iso_now(),
            "end_time": None,
            "seconds": None,
            "return_code": None,
            "command": command,
            "error": None,
            "_started_perf": time.perf_counter(),
        }
        self.steps.append(record)
        percent = 100.0 * stage_index / self.total_stages
        print(
            f"\n[progress] stage {stage_index}/{self.total_stages} "
            f"({percent:.1f}%) {name}"
        )
        print(f"[command] {display_command(command)}")
        self.write("running")
        return record

    def finish_step(
        self,
        record: dict,
        status: str,
        return_code: int,
        error: str | None = None,
    ) -> None:
        seconds = time.perf_counter() - float(record["_started_perf"])
        record["status"] = status
        record["end_time"] = iso_now()
        record["seconds"] = seconds
        record["return_code"] = return_code
        record["error"] = error
        self.write("running")
        elapsed = time.perf_counter() - self.started_perf
        print(f"[timing-stage] {record['step']}={seconds:.2f}s")
        print(
            f"[timing] stage={record['stage_index']}/{self.total_stages} | "
            f"elapsed={format_duration(elapsed)}"
        )

    def finish(self, status: str, error: str | None = None) -> dict:
        if self.finished:
            return self.summary()
        self.finished = True
        self.final_status = status
        self.error = error
        self.finished_at = iso_now()
        self.write(status)
        summary = self.summary(status)
        print(
            "[timing-summary] "
            f"total={format_duration(summary['total_elapsed_sec'])}, "
            f"stage_sum={format_duration(summary['stage_sum_sec'])}, "
            f"overhead={format_duration(summary['runner_overhead_sec'])}, "
            f"ok={summary['completed_stages']}, "
            f"failed={summary['failed_stages']}, "
            f"status={status}"
        )
        return summary


# Scene scale is still reported for audit and cross-scene comparison.
DEFAULT_SCENE_SCALE = {
    "mode": "auto",
    "estimator": "registered_pca_percentile_span_v1",
    "lower_quantile": 0.01,
    "upper_quantile": 0.99,
    "min_points": 1000,
}

# The voxel size must be supplied in the dataset's SfM coordinate scale. Other
# distance thresholds are deterministic multiples of that explicit value.
LENGTH_TO_VOXEL = {
    ("inspection_anomalies", "consensus_voxel_size"): 0.40,
    ("tsdf", "truncation"): 2.00,
    ("tsdf", "bounds_pad"): 7.20,
    ("recolor", "depth_tolerance"): 2.60,
}

DENOISE_TO_VOXEL = {
    "light": {
        "max_step": 0.12,
        "height_sigma": 0.48,
        "max_total_displacement": 0.32,
    },
    "medium": {
        "max_step": 0.16,
        "height_sigma": 0.64,
        "max_total_displacement": 0.60,
    },
    "strong": {
        "max_step": 0.20,
        "height_sigma": 0.88,
        "max_total_displacement": 1.00,
    },
}


DEFAULT_PARAMETERS = {
    "registration": {
        "cloud_source": "dense_anchor",
        "dense_stride": 3,
        "dense_sample_mode": "jittered_grid",
        "dense_conf_quantile": 0.35,
        "dense_border": 6,
        "dense_max_points_per_window": 25000,
        "conf_quantile": 0.25,
        "min_corr": 30,
        "min_inliers": 20,
        "max_corr": 30000,
        "robust_rounds": 5,
        "max_rmse_frac": 0.08,
        "affine_residual_correction": True,
        "affine_correction_strength": 1.0,
        "max_affine_correction_frac": 0.035,
        "regularize_window_normals": True,
        "normal_regularization_strength": 0.85,
        "max_normal_rotation_deg": 12,
        "export_uniform_grid": True,
        "uniform_grid_size": 760,
        "minimal_outputs": True,
        "seed": 1234,
    },
    "inspection_surface": {
        "grid_size": 760,
        "fill_holes_iterations": 2,
        "smooth_iterations": 12,
        "smooth_radius": 4,
        "smooth_strength": 0.68,
        "sigma_height_frac": 0.08,
        "mesh_max_height_jump_frac": 0.22,
        "quality_weighting": True,
        "quality_ref_rmse_frac": 0.012,
        "min_quality_weight": 0.15,
        "max_source_rmse_frac": 0.02,
        "crack_aware": True,
        "crack_dark_percentile": 16,
        "crack_dark_threshold": 105,
        "crack_disagreement_frac": 0.12,
        "crack_strong_disagreement_frac": 0.24,
        "crack_gradient_frac": 0.24,
        "crack_strong_gradient_frac": 0.40,
        "crack_dilate_radius": 1,
        "crack_min_component_cells": 40,
        "crack_min_component_span": 18,
        "mesh_min_component_cells": 350,
        "thin_surface_mesh": True,
        "surface_trend_iterations": 14,
        "surface_trend_radius": 6,
        "surface_trend_sigma_frac": 0.25,
        "surface_trend_strength": 0.9,
        "surface_residual_keep_frac": 0.15,
        "surface_max_residual_frac": 0.06,
        "minimal_outputs": True,
        "seed": 1234,
    },
    "inspection_anomalies": {
        "max_source_rmse_frac": 0.02,
        "max_view_rmse_frac": 0.045,
        "registration_conf_quantile": 0.10,
        "min_corr": 30,
        "min_inliers": 20,
        "max_corr": 30000,
        "robust_rounds": 5,
        "anchor_conf_quantile": 0.00,
        "anchor_dark_percentile": 45,
        "anchor_dark_threshold": 150,
        "anchor_gradient_percentile": 25,
        "anchor_strong_gradient_percentile": 75,
        "anchor_min_component_cells": 6,
        "anchor_min_component_span": 5,
        "anchor_candidate_dilate": 2,
        "max_candidates_per_window": 30000,
        "crack_mask_dilate": 6,
        "crack_core_erosion_radius": 0,
        "rim_keep_fraction": 0.20,
        "rim_min_abs_height_delta_frac": 0.04,
        "surface_fill_radius": 24,
        "wall_min_abs_height_delta_frac": 0.012,
        "wall_max_abs_height_delta_frac": 0.75,
        "consensus_voxel_size": None,
        "consensus_min_points": 2,
        "consensus_min_sources": 2,
        "minimal_outputs": True,
        "seed": 1234,
    },
    "tsdf": {
        "voxel_size": None,
        "truncation": None,
        "bounds_pad": None,
        "integration_conf_quantile": 0.30,
        "projective_chunk_size": 200000,
        "device": "auto",
        "gpu_chunk_size": 1000000,
        "registration_conf_quantile": 0.10,
        "min_corr": 30,
        "min_inliers": 20,
        "max_corr": 30000,
        "robust_rounds": 5,
        "max_view_rmse_frac": 0.045,
        "rmse_reference_quantile": 0.25,
        "min_view_weight": 0.20,
        "min_weight": 1.20,
        "min_valid_corners": 6,
        "min_component_faces": 1700,
        "edge_preserve": False,
        "edge_depth_gradient_quantile": 0.85,
        "edge_truncation_scale": 0.50,
        "minimal_outputs": True,
        "seed": 1234,
    },
    "mesh_denoise": {
        "preset": "strong",
        "boundary_rings": 0,
        "max_step": None,
        "height_sigma": None,
        "max_total_displacement": None,
    },
    "recolor": {
        "depth_tolerance": None,
        "conf_quantile": 0.45,
        "sample_mode": "nearest",
        "chunk_size": 120000,
        "registration_conf_quantile": 0.10,
        "min_corr": 30,
        "min_inliers": 20,
        "max_corr": 30000,
        "robust_rounds": 5,
        "max_view_rmse_frac": 0.045,
        "minimal_outputs": True,
        "seed": 1234,
    },
}


def merged_parameters(config: dict) -> dict:
    overrides = config.get("parameters", {})
    unknown_sections = sorted(set(overrides) - set(DEFAULT_PARAMETERS))
    if unknown_sections:
        raise ValueError(f"Unknown parameter sections: {', '.join(unknown_sections)}")
    result = {}
    for section, defaults in DEFAULT_PARAMETERS.items():
        supplied = overrides.get(section, {})
        unknown_keys = sorted(set(supplied) - set(defaults))
        if unknown_keys:
            raise ValueError(f"Unknown keys in parameters.{section}: {', '.join(unknown_keys)}")
        result[section] = {**defaults, **supplied}
    return result


def merged_scene_scale(config: dict) -> dict:
    supplied = config.get("scene_scale", {})
    if not isinstance(supplied, dict):
        raise ValueError("scene_scale must be a JSON object")
    unknown = sorted(set(supplied) - set(DEFAULT_SCENE_SCALE))
    if unknown:
        raise ValueError(f"Unknown scene_scale keys: {', '.join(unknown)}")
    result = {**DEFAULT_SCENE_SCALE, **supplied}
    if result["mode"] != "auto":
        raise ValueError("scene_scale.mode must be 'auto'")
    if result["estimator"] != DEFAULT_SCENE_SCALE["estimator"]:
        raise ValueError(
            f"scene_scale.estimator must be '{DEFAULT_SCENE_SCALE['estimator']}'"
        )
    lower = float(result["lower_quantile"])
    upper = float(result["upper_quantile"])
    if not 0.0 <= lower < upper <= 1.0:
        raise ValueError(
            "scene_scale quantiles must satisfy "
            "0 <= lower_quantile < upper_quantile <= 1"
        )
    if int(result["min_points"]) < 3:
        raise ValueError("scene_scale.min_points must be at least 3")
    result["lower_quantile"] = lower
    result["upper_quantile"] = upper
    result["min_points"] = int(result["min_points"])
    return result


def resolve_length_parameters(
    parameters: dict,
    config: dict,
    scene_scale_report: dict,
) -> tuple[dict, dict]:
    resolved = copy.deepcopy(parameters)
    explicit_parameters = config.get("parameters", {})
    scene_scale = float(scene_scale_report["scene_scale"])
    if not scene_scale > 0:
        raise ValueError(f"Invalid scene scale: {scene_scale}")

    records = {}

    def is_explicit(section: str, key: str) -> bool:
        return key in explicit_parameters.get(section, {})

    if not is_explicit("tsdf", "voxel_size"):
        raise ValueError(
            "parameters.tsdf.voxel_size must be explicitly configured in "
            "the COLMAP coordinate scale"
        )
    voxel_size = float(resolved["tsdf"]["voxel_size"])
    if not voxel_size > 0:
        raise ValueError(f"Resolved TSDF voxel size must be positive: {voxel_size}")
    records["tsdf.voxel_size"] = {
        "value": voxel_size,
        "source": "explicit_config",
    }

    for (section, key), multiplier in LENGTH_TO_VOXEL.items():
        path = f"{section}.{key}"
        if is_explicit(section, key):
            value = float(resolved[section][key])
            source = "explicit_config"
        else:
            value = float(multiplier * voxel_size)
            resolved[section][key] = value
            source = "tsdf_voxel_multiple"
        if not value > 0:
            raise ValueError(f"Resolved distance must be positive: {path}={value}")
        records[path] = {
            "value": value,
            "source": source,
            "voxel_multiplier": None if source == "explicit_config" else multiplier,
        }

    preset = str(resolved["mesh_denoise"]["preset"])
    if preset not in DENOISE_TO_VOXEL:
        raise ValueError(f"No scale-normalized denoise profile for preset: {preset}")
    for key, multiplier in DENOISE_TO_VOXEL[preset].items():
        path = f"mesh_denoise.{key}"
        if is_explicit("mesh_denoise", key):
            value = float(resolved["mesh_denoise"][key])
            source = "explicit_config"
        else:
            value = float(multiplier * voxel_size)
            resolved["mesh_denoise"][key] = value
            source = "tsdf_voxel_multiple"
        if not value > 0:
            raise ValueError(f"Resolved distance must be positive: {path}={value}")
        records[path] = {
            "value": value,
            "source": source,
            "voxel_multiplier": None if source == "explicit_config" else multiplier,
        }

    resolution = {
        "scene_scale": scene_scale,
        "resolved_tsdf_voxels_across_scene_scale": scene_scale / voxel_size,
        "parameters": records,
    }
    return resolved, resolution


def append_options(command: list[str], values: dict) -> list[str]:
    for key, value in values.items():
        if value is None:
            continue
        option = "--" + key
        if isinstance(value, bool):
            if value:
                command.append(option)
        else:
            command.extend([option, str(value)])
    return command


def display_command(command: list[str]) -> str:
    return " ".join(shlex.quote(str(value)) for value in command)


def run_command(
    name: str,
    command: list[str],
    scripts_dir: Path,
    timing: PipelineTiming,
    stage_index: int,
) -> None:
    record = timing.start_step(stage_index, name, command)
    try:
        completed = subprocess.run(command, cwd=scripts_dir, check=True)
    except subprocess.CalledProcessError as exc:
        timing.finish_step(
            record,
            "failed",
            int(exc.returncode),
            f"Command exited with code {exc.returncode}",
        )
        raise
    except Exception as exc:
        timing.finish_step(record, "failed", -1, f"{type(exc).__name__}: {exc}")
        raise
    timing.finish_step(record, "ok", int(completed.returncode))


def main() -> None:
    pipeline_started_perf = time.perf_counter()
    pipeline_started_at = iso_now()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Validate inputs and print the registration/scale commands without "
            "writing outputs; downstream distances are resolved after registration"
        ),
    )
    args = parser.parse_args()

    config_path = args.config.resolve()
    validation = validate(config_path)
    config, paths = load_config(config_path)
    base_params = merged_parameters(config)
    if base_params["tsdf"]["voxel_size"] is None:
        raise ValueError(
            "parameters.tsdf.voxel_size is required; set quality.voxel_size "
            "through the portable launcher"
        )
    scene_scale_profile = merged_scene_scale(config)
    package_dir = Path(__file__).resolve().parent
    scripts_dir = package_dir / "scripts"

    python_value = config.get("runtime", {}).get("python")
    if python_value:
        python_path = Path(python_value).expanduser()
        if not python_path.is_absolute():
            python_path = (config_path.parent / python_path).resolve()
        python_executable = str(python_path)
    else:
        python_executable = sys.executable

    out_root = paths["output_dir"]
    work_root = out_root / "work"
    registered_dir = work_root / "01_registered_anchor_windows"
    scene_scale_report_path = registered_dir / "scene_scale.json"
    thin_dir = work_root / "02_inspection_thin_surface"
    anomaly_dir = work_root / "03_inspection_anomalies"
    inspection_dir = out_root / "global_crack_surface_rgb"
    inspection_ply = inspection_dir / "global_crack_surface_rgb_vertices.ply"
    inspection_report = inspection_dir / "global_crack_surface_report.json"
    tsdf_dir = work_root / "05_tsdf_dedup_rmse"
    denoise_dir = work_root / "06_tsdf_mesh_denoised"
    recolor_dir = work_root / "07_tsdf_highres_rgb"
    geometry_dir = out_root / "tsdf_optimized_rgb"
    geometry_ply = geometry_dir / "tsdf_optimized_rgb_mesh.ply"

    base = [python_executable]

    register = base + [
        str(scripts_dir / "register_vggt_windows_to_colmap_support.py"),
        "--windows_csv",
        str(paths["windows_csv"]),
        "--vggt_dir",
        str(paths["vggt_anchor_dir"]),
        "--colmap_model",
        str(paths["colmap_model_dir"]),
        "--image_dir",
        str(paths["image_dir"]),
        "--out_dir",
        str(registered_dir),
    ]
    if paths["vggt_sparse_dir"] is not None:
        register.extend(["--sparse_dir", str(paths["vggt_sparse_dir"])])
    register = append_options(register, base_params["registration"])

    estimate_scale = base + [
        str(scripts_dir / "estimate_scene_scale.py"),
        "--registered_ply",
        str(registered_dir / "all_windows_colmap_registered.ply"),
        "--report",
        str(scene_scale_report_path),
        "--lower_quantile",
        str(scene_scale_profile["lower_quantile"]),
        "--upper_quantile",
        str(scene_scale_profile["upper_quantile"]),
        "--min_points",
        str(scene_scale_profile["min_points"]),
    ]

    print(json.dumps(validation, indent=2))
    print("\nAutomatic scene-scale profile:")
    print(json.dumps(scene_scale_profile, indent=2))
    print("\nPre-resolution commands:")
    print(f"[01_register_anchor_windows] {display_command(register)}")
    print(f"[01b_estimate_scene_scale] {display_command(estimate_scale)}")
    if args.dry_run:
        voxel_note = (
            f"explicit tsdf.voxel_size="
            f"{float(base_params['tsdf']['voxel_size']):.15g}"
        )
        print(
            "\n[dry-run] Stages 02-07 are assembled after Stage 01b, using "
            f"{voxel_note}."
        )
        return

    if out_root.exists() and any(out_root.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty; choose a new output_dir: {out_root}"
        )
    out_root.mkdir(parents=True, exist_ok=True)
    timing = PipelineTiming(
        out_root,
        TOTAL_STAGES,
        pipeline_started_at,
        pipeline_started_perf,
    )
    global ACTIVE_TIMING_REPORTER
    ACTIVE_TIMING_REPORTER = timing
    command_records = timing.steps
    run_command(
        "01_register_anchor_windows",
        register,
        scripts_dir,
        timing,
        1,
    )
    run_command(
        "01b_estimate_scene_scale",
        estimate_scale,
        scripts_dir,
        timing,
        2,
    )

    scene_scale_report = json.loads(scene_scale_report_path.read_text(encoding="utf-8"))
    params, length_resolution = resolve_length_parameters(
        base_params,
        config,
        scene_scale_report,
    )
    print("\nResolved scale-dependent parameters:")
    print(json.dumps(length_resolution, indent=2))

    commands: list[tuple[str, list[str]]] = []
    fuse = base + [
        str(scripts_dir / "fuse_registered_windows_heightfield.py"),
        "--registered_dir",
        str(registered_dir),
        "--out_dir",
        str(thin_dir),
    ]
    commands.append(("02_fuse_inspection_thin_surface", append_options(fuse, params["inspection_surface"])))

    anomalies = base + [
        str(scripts_dir / "extract_dense_crack_wall_from_views.py"),
        "--dense_dir",
        str(paths["vggt_dense_dir"]),
        "--registered_dir",
        str(registered_dir),
        "--thin_dir",
        str(thin_dir),
        "--colmap_model",
        str(paths["colmap_model_dir"]),
        "--image_dir",
        str(paths["image_dir"]),
        "--out_dir",
        str(anomaly_dir),
    ]
    commands.append(("03_extract_multiview_anomalies", append_options(anomalies, params["inspection_anomalies"])))

    assemble = base + [
        str(scripts_dir / "assemble_inspection_rgb_ply.py"),
        "--thin_mesh",
        str(thin_dir / "thin_surface_mesh.ply"),
        "--anomaly_ply",
        str(anomaly_dir / "dense_crack_wall_consensus_rgb.ply"),
        "--out_ply",
        str(inspection_ply),
        "--report",
        str(inspection_report),
    ]
    commands.append(("04_assemble_inspection_rgb_ply", assemble))

    tsdf = base + [
        str(scripts_dir / "integrate_tsdf_dedup_rmse_highres.py"),
        "--dense_dir",
        str(paths["vggt_tsdf_dense_dir"]),
        "--colmap_model",
        str(paths["colmap_model_dir"]),
        "--image_dir",
        str(paths["image_dir"]),
        "--out_dir",
        str(tsdf_dir),
        "--bounds_ply",
        str(inspection_ply),
    ]
    commands.append(("05_integrate_deduplicated_rmse_tsdf", append_options(tsdf, params["tsdf"])))

    denoise = base + [
        str(scripts_dir / "denoise_mesh_normal_bilateral.py"),
        "--mesh",
        str(tsdf_dir / "tsdf_dedup_rmse_mesh.ply"),
        "--out_dir",
        str(denoise_dir),
    ]
    commands.append(("06_denoise_tsdf_mesh", append_options(denoise, params["mesh_denoise"])))

    denoise_preset = str(params["mesh_denoise"]["preset"])
    recolor = base + [
        str(scripts_dir / "recolor_mesh_from_highres_views.py"),
        "--mesh",
        str(denoise_dir / f"tsdf_dedup_rmse_mesh_denoised_{denoise_preset}.ply"),
        "--dense_dir",
        str(paths["vggt_tsdf_dense_dir"]),
        "--colmap_model",
        str(paths["colmap_model_dir"]),
        "--image_dir",
        str(paths["image_dir"]),
        "--out_dir",
        str(recolor_dir),
    ]
    commands.append(("07_recolor_geometry_rgb", append_options(recolor, params["recolor"])))

    print("\nResolved downstream commands:")
    for name, command in commands:
        print(f"[{name}] {display_command(command)}")
    for stage_index, (name, command) in enumerate(commands, start=3):
        run_command(name, command, scripts_dir, timing, stage_index)

    source_geometry_ply = recolor_dir / "tsdf_open_surface_mesh_highres_rgb.ply"
    geometry_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_geometry_ply, geometry_ply)
    for report_path in (
        tsdf_dir / "tsdf_dedup_rmse_report.json",
        denoise_dir / f"denoise_report_{denoise_preset}.json",
        recolor_dir / "tsdf_highres_recolor_report.json",
    ):
        if report_path.exists():
            shutil.copy2(report_path, geometry_dir / report_path.name)

    manifest = {
        "config": str(config_path),
        "input_validation": validation,
        "scene_scale_profile": scene_scale_profile,
        "scene_scale": scene_scale_report,
        "base_parameters": base_params,
        "parameters": params,
        "length_parameter_resolution": length_resolution,
        "outputs": {
            "global_crack_surface_rgb_ply": str(inspection_ply),
            "tsdf_optimized_rgb_mesh": str(geometry_ply),
            "pipeline_timing_json": str(out_root / "pipeline_timing.json"),
            "pipeline_timing_csv": str(out_root / "pipeline_timing.csv"),
            "pipeline_timing_progress_json": str(
                out_root / "pipeline_timing_progress.json"
            ),
        },
        "steps": command_records,
        "notes": [
            "Inspection output is a point-only RGB cloud combining thin-surface samples and consensus anomaly points.",
            "One deterministic registered-cloud scale resolves all distance parameters from a fixed dimensionless profile.",
            "Reconstruction coordinates and cameras remain in the original SfM frame.",
            "TSDF uses one best registered prediction per original image with RMSE-derived view weighting.",
            "No preview PNG or paper-figure generation is part of this runner.",
        ],
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    timing.finish("ok")
    print(f"\n[complete] global crack-surface RGB point cloud: {inspection_ply}")
    print(f"[complete] optimized TSDF RGB mesh: {geometry_ply}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if ACTIVE_TIMING_REPORTER is not None and not ACTIVE_TIMING_REPORTER.finished:
            ACTIVE_TIMING_REPORTER.finish(
                "failed",
                f"{type(exc).__name__}: {exc}",
            )
        raise
