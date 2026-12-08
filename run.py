#!/usr/bin/env python3
"""Small user-facing launcher for the portable VGGT + SfM mesh pipeline."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
PIPELINE_ROOT = PACKAGE_ROOT / "pipeline"
SCRIPTS_ROOT = PIPELINE_ROOT / "scripts"


def resolve_path(base: Path, value: str | None) -> Path | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def deep_merge(target: dict, updates: dict) -> None:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            deep_merge(target[key], value)
        else:
            target[key] = value


def infer_windows_csv(vggt_root: Path) -> Path:
    ignored_markers = ("report", "progress", "manifest", "overlap")
    preferred = sorted(
        path
        for path in vggt_root.glob("*windows*.csv")
        if not any(marker in path.name.lower() for marker in ignored_markers)
    )
    if len(preferred) == 1:
        return preferred[0].resolve()
    candidates = sorted(
        path
        for path in vggt_root.glob("*window*.csv")
        if not any(marker in path.name.lower() for marker in ignored_markers)
    )
    if len(candidates) == 1:
        return candidates[0].resolve()
    if not candidates:
        raise ValueError(
            "No window CSV was found under inputs.vggt_export_dir. "
            "Set inputs.windows_csv explicitly."
        )
    names = ", ".join(path.name for path in candidates)
    raise ValueError(
        f"More than one window CSV was found ({names}). "
        "Set inputs.windows_csv explicitly."
    )


def build_internal_config(config_path: Path, device_override: str | None) -> dict:
    user = json.loads(config_path.read_text(encoding="utf-8"))
    base = config_path.parent.resolve()
    inputs = user.get("inputs", {})
    vggt_root = resolve_path(base, inputs.get("vggt_export_dir"))

    def input_path(name: str, default_relative: str | None = None):
        explicit = inputs.get(name)
        if explicit is not None:
            return resolve_path(base, explicit)
        if vggt_root is not None and default_relative is not None:
            return (vggt_root / default_relative).resolve()
        return None

    windows_csv = input_path("windows_csv")
    if windows_csv is None and vggt_root is not None:
        windows_csv = infer_windows_csv(vggt_root)
    anchor_dir = input_path("vggt_anchor_dir", "vggt_anchor")
    dense_dir = input_path("vggt_dense_dir", "vggt_dense")
    tsdf_dense_dir = input_path("vggt_tsdf_dense_dir")
    if tsdf_dense_dir is None:
        tsdf_dense_dir = dense_dir
    sparse_dir = input_path("vggt_sparse_dir", "vggt_sparse")
    if sparse_dir is not None and not sparse_dir.exists():
        sparse_dir = None

    required = {
        "windows_csv": windows_csv,
        "vggt_anchor_dir": anchor_dir,
        "vggt_dense_dir": dense_dir,
        "vggt_tsdf_dense_dir": tsdf_dense_dir,
        "colmap_model_dir": input_path("colmap_model_dir"),
        "image_dir": input_path("image_dir"),
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise ValueError(f"Missing input paths: {', '.join(missing)}")

    output_dir = resolve_path(base, user.get("output_dir"))
    if output_dir is None:
        raise ValueError("Missing output_dir")

    quality = user.get("quality", {})
    compute = user.get("compute", {})
    gpu_chunk_size = int(compute.get("gpu_chunk_size", 1_000_000))
    cpu_chunk_size = int(compute.get("cpu_chunk_size", 200_000))
    if gpu_chunk_size <= 0 or cpu_chunk_size <= 0:
        raise ValueError("compute GPU and CPU chunk sizes must be positive")
    parameters = {
        "tsdf": {
            "device": device_override or compute.get("device", "auto"),
            "gpu_chunk_size": gpu_chunk_size,
            "projective_chunk_size": cpu_chunk_size,
        },
        "mesh_denoise": {
            "preset": quality.get("denoise", "light"),
        },
    }
    voxel_size = quality.get("voxel_size")
    truncation = quality.get("truncation")
    bounds_pad = quality.get("bounds_pad")
    legacy_voxel = (
        user.get("parameters", {}).get("tsdf", {}).get("voxel_size")
    )
    advanced_voxel = (
        user.get("advanced_parameters", {}).get("tsdf", {}).get("voxel_size")
    )
    if voxel_size is None and legacy_voxel is None and advanced_voxel is None:
        raise ValueError(
            "quality.voxel_size is required. It is expressed in the COLMAP "
            "coordinate scale; this launcher does not silently reuse a "
            "scene-specific voxel ratio for a new dataset."
        )
    if voxel_size is not None:
        parameters["tsdf"]["voxel_size"] = float(voxel_size)
        if truncation is None:
            truncation = 2.0 * float(voxel_size)
    if truncation is not None:
        parameters["tsdf"]["truncation"] = float(truncation)
    if bounds_pad is not None:
        parameters["tsdf"]["bounds_pad"] = float(bounds_pad)

    # Accept the original full config schema as a migration path. Full/advanced
    # parameters intentionally take precedence over the compact defaults.
    deep_merge(parameters, user.get("parameters", {}))
    deep_merge(parameters, user.get("advanced_parameters", {}))
    if device_override is not None:
        parameters.setdefault("tsdf", {})["device"] = device_override

    internal = {
        "inputs": {
            **{name: str(path) for name, path in required.items()},
            "vggt_sparse_dir": str(sparse_dir) if sparse_dir else None,
        },
        "output_dir": str(output_dir),
        "runtime": {"python": sys.executable},
        "parameters": parameters,
    }
    if "scene_scale" in user:
        internal["scene_scale"] = user["scene_scale"]
    return internal


def gpu_report() -> dict:
    sys.path.insert(0, str(SCRIPTS_ROOT))
    from torch_tsdf_backend import cuda_diagnostics

    return cuda_diagnostics()


def check_gpu() -> int:
    report = gpu_report()
    print(json.dumps(report, indent=2))
    return 0 if report.get("cuda_available") else 2


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Portable VGGT + SfM registration, TSDF mesh, and recoloring"
    )
    parser.add_argument("config", nargs="?", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--check-gpu", action="store_true")
    parser.add_argument("--print-resolved-config", action="store_true")
    args = parser.parse_args()

    if args.check_gpu:
        return check_gpu()
    if args.config is None:
        parser.error("config is required unless --check-gpu is used")

    config_path = args.config.resolve()
    internal = build_internal_config(config_path, args.device)
    resolved_path = config_path.with_name(
        f"{config_path.stem}.resolved.json"
    )
    resolved_path.write_text(json.dumps(internal, indent=2) + "\n", encoding="utf-8")
    print(f"[config] resolved configuration: {resolved_path}", flush=True)
    if args.print_resolved_config:
        print(json.dumps(internal, indent=2))

    selected_device = internal["parameters"]["tsdf"]["device"]
    if selected_device not in {"auto", "cpu", "cuda"}:
        raise ValueError(
            "compute.device must be one of: auto, cpu, cuda"
        )
    if selected_device in {"auto", "cuda"}:
        diagnostics = gpu_report()
        print(f"[gpu-preflight] {json.dumps(diagnostics)}", flush=True)
        if selected_device == "cuda" and not diagnostics.get("cuda_available"):
            raise RuntimeError(
                "compute.device=cuda was requested, but CUDA preflight failed: "
                f"{diagnostics.get('reason', 'torch.cuda.is_available() is false')}"
            )

    if args.validate_only:
        sys.path.insert(0, str(PIPELINE_ROOT))
        from validate_inputs import validate

        print(json.dumps(validate(resolved_path), indent=2))
        return 0

    command = [
        sys.executable,
        str(PIPELINE_ROOT / "runner.py"),
        "--config",
        str(resolved_path),
    ]
    if args.dry_run:
        command.append("--dry-run")
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
