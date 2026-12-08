#!/usr/bin/env python3
"""Validate the portable pipeline input contract without running reconstruction."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


REQUIRED_WINDOW_COLUMNS = {"window_id", "anchor_image"}
REQUIRED_COLMAP_FILES = {"cameras.txt", "images.txt", "points3D.txt"}
REQUIRED_ANCHOR_FILES = {"anchor_points.npy", "anchor_conf.npy", "anchor_rgb.png"}
REQUIRED_DENSE_FILES = {"dense_views_manifest.csv", "dense_meta.json"}


def _resolve(config_dir: Path, value: str | None) -> Path | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (config_dir / path).resolve()


def load_config(config_path: Path) -> tuple[dict, dict[str, Path]]:
    config_path = config_path.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    inputs = config.get("inputs", {})
    required = (
        "windows_csv",
        "vggt_anchor_dir",
        "vggt_dense_dir",
        "colmap_model_dir",
        "image_dir",
    )
    missing = [name for name in required if not inputs.get(name)]
    if missing:
        raise ValueError(f"Missing config input fields: {', '.join(missing)}")
    paths = {name: _resolve(config_path.parent, inputs[name]) for name in required}
    paths["vggt_sparse_dir"] = _resolve(config_path.parent, inputs.get("vggt_sparse_dir"))
    tsdf_dense = inputs.get("vggt_tsdf_dense_dir")
    paths["vggt_tsdf_dense_dir"] = (
        _resolve(config_path.parent, tsdf_dense) if tsdf_dense else paths["vggt_dense_dir"]
    )
    output_value = config.get("output_dir")
    if not output_value:
        raise ValueError("Missing config field: output_dir")
    paths["output_dir"] = _resolve(config_path.parent, output_value)
    return config, paths


def _find_colmap_text_model(path: Path) -> Path | None:
    if path.is_dir() and REQUIRED_COLMAP_FILES.issubset({item.name for item in path.iterdir()}):
        return path
    if path.is_dir():
        for child in path.iterdir():
            if child.is_dir() and REQUIRED_COLMAP_FILES.issubset({item.name for item in child.iterdir()}):
                return child
    return None


def _sample_subdirs(path: Path, count: int = 3) -> list[Path]:
    return sorted((item for item in path.iterdir() if item.is_dir()), key=lambda item: item.name)[:count]


def validate(config_path: Path) -> dict:
    config, paths = load_config(config_path)
    errors: list[str] = []
    warnings: list[str] = []

    for name, path in paths.items():
        if name == "output_dir":
            continue
        if name == "vggt_sparse_dir" and path is None:
            continue
        if path is None or not path.exists():
            errors.append(f"{name} does not exist: {path}")

    if errors:
        raise ValueError("\n".join(errors))

    with paths["windows_csv"].open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or [])
        rows = list(reader)
    missing_columns = sorted(REQUIRED_WINDOW_COLUMNS - columns)
    if missing_columns:
        errors.append(f"windows_csv is missing columns: {', '.join(missing_columns)}")
    if not rows:
        errors.append("windows_csv contains no windows")

    anchor_root = paths["vggt_anchor_dir"]
    sparse_root = paths["vggt_sparse_dir"]
    registration_mode = (
        config.get("parameters", {}).get("registration", {}).get("cloud_source", "dense_anchor")
    )
    if registration_mode == "sparse" and sparse_root is None:
        errors.append("vggt_sparse_dir is required when parameters.registration.cloud_source is sparse")
    if rows:
        for row in rows[: min(3, len(rows))]:
            window_id = row.get("window_id", "")
            anchor_dir = anchor_root / window_id
            missing_anchor = sorted(REQUIRED_ANCHOR_FILES - {item.name for item in anchor_dir.iterdir()}) if anchor_dir.is_dir() else sorted(REQUIRED_ANCHOR_FILES)
            if missing_anchor:
                errors.append(f"anchor export {window_id} is missing: {', '.join(missing_anchor)}")
            if registration_mode == "sparse" and sparse_root is not None:
                sparse_dir = sparse_root / window_id
                if not sparse_dir.is_dir():
                    errors.append(f"sparse export directory is missing for window {window_id}: {sparse_dir}")

    dense_summaries = {}
    for key in ("vggt_dense_dir", "vggt_tsdf_dense_dir"):
        root = paths[key]
        subdirs = _sample_subdirs(root)
        dense_summaries[key] = len([item for item in root.iterdir() if item.is_dir()])
        if not subdirs:
            errors.append(f"{key} has no window directories: {root}")
        for subdir in subdirs:
            missing_dense = sorted(REQUIRED_DENSE_FILES - {item.name for item in subdir.iterdir()})
            if missing_dense:
                errors.append(f"dense export {subdir.name} is missing: {', '.join(missing_dense)}")

    colmap_text = _find_colmap_text_model(paths["colmap_model_dir"])
    if colmap_text is None:
        errors.append(
            "COLMAP text model must contain cameras.txt, images.txt, and points3D.txt "
            f"in the configured directory or one direct child: {paths['colmap_model_dir']}"
        )

    image_files = [
        item
        for item in paths["image_dir"].rglob("*")
        if item.is_file() and item.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    ]
    if not image_files:
        errors.append(f"image_dir contains no supported images: {paths['image_dir']}")
    if rows and len(rows) < 2:
        warnings.append("Only one local window was found; overlap-based consistency cues will be unavailable")

    if errors:
        raise ValueError("\n".join(errors))

    return {
        "config": str(config_path.resolve()),
        "num_windows": len(rows),
        "num_images_found": len(image_files),
        "colmap_text_model": str(colmap_text),
        "dense_window_counts": dense_summaries,
        "output_dir": str(paths["output_dir"]),
        "warnings": warnings,
        "parameters_overridden": sorted(config.get("parameters", {}).keys()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    summary = validate(args.config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
