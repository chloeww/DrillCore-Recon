#!/usr/bin/env python3
"""
Discover, align and evaluate reconstruction outputs from four final representations belonging to three reconstruction methods:

  1. Proposed global_crack_surface_rgb branch
  2. Proposed tsdf_optimized_rgb branch
  3. COLMAP MVS fused point cloud
  4. COLMAP-conditioned MapAnything output

The detailed measurement itself is delegated to
``gpu_quality_evaluation_proposed_rgb_tsdf_colmap_mapanything.py``. This wrapper only:

  - discovers files from the project folder layout;
  - chooses the same registered evaluation views for every method;
  - estimates source-to-common COLMAP Sim(3) transforms where required;
  - writes a JSON configuration and an alignment/discovery report;
  - optionally launches the evaluator.

The coverage/continuity definitions are not changed. Coordinate alignment is necessary because the independent full COLMAP run and
the common SfM frame can use different world coordinate systems; MapAnything
is aligned through its exported COLMAP model or the COLMAP-auto fallback transform.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

DEFAULT_SCENES = list(range(1, 160))
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class Pose:
    name: str
    rotation: np.ndarray
    translation: np.ndarray

    @property
    def center(self) -> np.ndarray:
        return -self.rotation.T @ self.translation


def defaults() -> dict[str, Path]:
    if os.name == "nt":
        return {
            "common_root": Path("work/common_root"),
            "colmap_auto_root": Path("work/colmap_auto_root"),
            "mapanything_root": Path("work/mapanything_root"),
            "proposed_root": Path("work/proposed_root"),
            "image_root": Path("work/image_root"),
            "output_root": Path("work/output_root"),
            "colmap_exe": Path("colmap.exe"),
        }
    return {
        "common_root": Path("work/common_root"),
        "colmap_auto_root": Path("work/colmap_auto_root"),
        "mapanything_root": Path("work/mapanything_root"),
        "proposed_root": Path("work/proposed_root"),
        "image_root": Path("work/image_root"),
        "output_root": Path("work/output_root"),
        "colmap_exe": Path("colmap.exe"),
    }


def qvec_to_rotation(q: Sequence[float]) -> np.ndarray:
    qw, qx, qy, qz = [float(x) for x in q]
    return np.asarray([
        [1 - 2*qy*qy - 2*qz*qz, 2*qx*qy - 2*qz*qw, 2*qx*qz + 2*qy*qw],
        [2*qx*qy + 2*qz*qw, 1 - 2*qx*qx - 2*qz*qz, 2*qy*qz - 2*qx*qw],
        [2*qx*qz - 2*qy*qw, 2*qy*qz + 2*qx*qw, 1 - 2*qx*qx - 2*qy*qy],
    ], dtype=np.float64)


def read_colmap_poses(model_dir: Path) -> dict[str, Pose]:
    path = model_dir / "images.txt"
    if not path.is_file():
        raise FileNotFoundError(path)
    poses: dict[str, Pose] = {}
    with path.open("r", encoding="utf-8", errors="replace") as f:
        while True:
            line = f.readline()
            if not line:
                break
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            values = line.split()
            if len(values) < 10:
                continue
            _ = f.readline()
            name = values[9]
            poses[name] = Pose(
                name=name,
                rotation=qvec_to_rotation(values[1:5]),
                translation=np.asarray([float(v) for v in values[5:8]], dtype=np.float64),
            )
    if not poses:
        raise ValueError(f"No registered poses in {path}")
    return poses


def is_text_model(path: Path) -> bool:
    return all((path / name).is_file() for name in ("cameras.txt", "images.txt", "points3D.txt"))


def is_binary_model(path: Path) -> bool:
    return all((path / name).is_file() for name in ("cameras.bin", "images.bin", "points3D.bin"))


def windows_path(path: Path) -> str:
    text = str(path.resolve())
    if os.name != "nt" and re.match(r"^/mnt/[a-zA-Z]/", text):
        return text[5].upper() + ":\\" + text[7:].replace("/", "\\")
    return text


def ensure_text_model(binary_dir: Path, colmap_exe: Path) -> Path:
    if is_text_model(binary_dir):
        return binary_dir
    out = binary_dir.parent / f"{binary_dir.name}_eval_txt"
    if is_text_model(out):
        return out
    out.mkdir(parents=True, exist_ok=True)
    exe = str(colmap_exe)
    input_arg = windows_path(binary_dir) if exe.lower().endswith(".exe") else str(binary_dir)
    output_arg = windows_path(out) if exe.lower().endswith(".exe") else str(out)
    cmd = [exe, "model_converter", "--input_path", input_arg, "--output_path", output_arg, "--output_type", "TXT"]
    print("[convert]", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not is_text_model(out):
        raise RuntimeError(
            f"COLMAP model_converter failed for {binary_dir}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return out


def find_best_text_model(root: Path, colmap_exe: Path) -> Optional[Path]:
    if not root.exists():
        return None
    candidates: list[Path] = []
    if is_text_model(root):
        candidates.append(root)
    candidates.extend({p.parent for p in root.rglob("images.txt") if is_text_model(p.parent)})
    binary = {p.parent for p in root.rglob("images.bin") if is_binary_model(p.parent)}
    for folder in sorted(binary):
        try:
            candidates.append(ensure_text_model(folder, colmap_exe))
        except Exception as exc:
            print(f"[warn] cannot convert {folder}: {exc}")
    unique = sorted(set(candidates))
    if not unique:
        return None
    ranked = []
    for folder in unique:
        try:
            ranked.append((len(read_colmap_poses(folder)), folder))
        except Exception:
            pass
    return max(ranked, default=(0, None), key=lambda item: item[0])[1]


def match_pose_centers(source: dict[str, Pose], target: dict[str, Pose]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    source_by_base = {Path(k).name: v for k, v in source.items()}
    target_by_base = {Path(k).name: v for k, v in target.items()}
    names = sorted(set(source_by_base) & set(target_by_base))
    src = np.asarray([source_by_base[n].center for n in names], dtype=np.float64)
    dst = np.asarray([target_by_base[n].center for n in names], dtype=np.float64)
    return src, dst, names


def umeyama(src: np.ndarray, dst: np.ndarray, allow_scale: bool = True) -> np.ndarray:
    if len(src) < 3:
        raise ValueError(f"Need at least 3 camera correspondences, got {len(src)}")
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    x = src - src_mean
    y = dst - dst_mean
    cov = x.T @ y / len(src)
    u, singular, vt = np.linalg.svd(cov)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    if allow_scale:
        variance = np.mean(np.sum(x*x, axis=1))
        scale = float(singular.sum() / max(variance, 1e-15))
    else:
        scale = 1.0
    translation = dst_mean - scale * (rotation @ src_mean)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = scale * rotation
    matrix[:3, 3] = translation
    return matrix


def robust_similarity(src: np.ndarray, dst: np.ndarray, iterations: int = 5, keep_quantile: float = 0.8) -> tuple[np.ndarray, dict]:
    if len(src) < 3:
        raise ValueError(f"Too few matched cameras: {len(src)}")
    keep = np.ones(len(src), dtype=bool)
    matrix = np.eye(4)
    for _ in range(iterations):
        if keep.sum() < 3:
            break
        matrix = umeyama(src[keep], dst[keep], allow_scale=True)
        transformed = src @ matrix[:3, :3].T + matrix[:3, 3]
        residual = np.linalg.norm(transformed - dst, axis=1)
        threshold = np.quantile(residual, keep_quantile)
        new_keep = residual <= max(float(threshold), 1e-12)
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    transformed = src @ matrix[:3, :3].T + matrix[:3, 3]
    residual = np.linalg.norm(transformed - dst, axis=1)
    target_extent = float(np.linalg.norm(np.percentile(dst, 95, axis=0) - np.percentile(dst, 5, axis=0)))
    rmse = float(np.sqrt(np.mean(residual[keep] ** 2))) if keep.any() else None
    return matrix, {
        "matches": int(len(src)),
        "inliers": int(keep.sum()),
        "rmse": rmse,
        "median": float(np.median(residual[keep])) if keep.any() else None,
        "p90": float(np.percentile(residual[keep], 90)) if keep.any() else None,
        "target_camera_extent": target_extent,
        "rmse_over_target_extent": None if rmse is None else float(rmse / max(target_extent, 1e-12)),
        "scale": float(np.cbrt(abs(np.linalg.det(matrix[:3, :3])))),
    }


def estimate_model_alignment(source_model: Path, common_model: Path) -> tuple[np.ndarray, dict]:
    source = read_colmap_poses(source_model)
    target = read_colmap_poses(common_model)
    src, dst, names = match_pose_centers(source, target)
    matrix, report = robust_similarity(src, dst)
    report["source_model"] = str(source_model)
    report["target_model"] = str(common_model)
    report["matched_images"] = names
    return matrix, report



def find_file_by_names(root: Path, exact_names: Sequence[str], include: Sequence[str] = (), exclude: Sequence[str] = ()) -> Optional[Path]:
    if not root.exists():
        return None
    for name in exact_names:
        matches = list(root.rglob(name))
        if matches:
            return max(matches, key=lambda p: p.stat().st_size)
    candidates = []
    for p in root.rglob("*.ply"):
        low = str(p).lower()
        if include and not all(token.lower() in low for token in include):
            continue
        if any(token.lower() in low for token in exclude):
            continue
        candidates.append(p)
    return max(candidates, key=lambda p: p.stat().st_size) if candidates else None


def find_mapanything_geometry(root: Path) -> tuple[Optional[Path], str]:
    ply = find_file_by_names(
        root,
        ["mapanything_cloud.ply", "dense_cloud.ply", "reconstruction.ply", "points.ply", "point_cloud.ply"],
        exclude=["camera", "frustum", "sparse_preview"],
    )
    if ply:
        return ply, "auto"
    points = list(root.rglob("points3D.txt")) if root.exists() else []
    if points:
        return max(points, key=lambda p: p.stat().st_size), "colmap_points3D_txt"
    return None, "auto"


def find_branch_geometry(scene_root: Path, branch: str) -> Optional[Path]:
    folder = scene_root / branch
    if not folder.is_dir():
        return None
    preferred = {
        "global_crack_surface_rgb": [
            "global_crack_surface_rgb_vertices.ply",
            "global_crack_surface_rgb.ply",
            "global_surface_rgb.ply",
        ],
        "tsdf_optimized_rgb": [
            "tsdf_optimized_rgb.ply",
            "tsdf_optimized_rgb_mesh.ply",
            "tsdf_open_surface_mesh_optimized_rgb.ply",
            "tsdf_open_surface_mesh_highres_rgb.ply",
        ],
    }[branch]
    found = find_file_by_names(folder, preferred)
    if found:
        return found
    candidates = list(folder.rglob("*.ply"))
    return max(candidates, key=lambda p: p.stat().st_size) if candidates else None


def evenly_spaced(items: Sequence[str], count: int) -> list[str]:
    if len(items) <= count:
        return list(items)
    indexes = np.linspace(0, len(items)-1, count, dtype=int)
    return [items[int(i)] for i in sorted(set(indexes.tolist()))]


def read_scene_ids(args: argparse.Namespace) -> list[int]:
    if args.scene_ids:
        return sorted(set(args.scene_ids))
    if args.scene_ids_file:
        content = args.scene_ids_file.read_text(encoding="utf-8")
        return sorted({int(v) for v in re.findall(r"\d+", content)})
    if args.idx_start is not None or args.idx_end is not None:
        if args.idx_start is None or args.idx_end is None:
            raise ValueError("--idx_start and --idx_end must be supplied together")
        if args.idx_start > args.idx_end:
            raise ValueError("--idx_start must be <= --idx_end")
        return list(range(args.idx_start, args.idx_end + 1))
    return DEFAULT_SCENES.copy()


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    d = defaults()
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--scene_ids", type=int, nargs="*")
    parser.add_argument("--scene_ids_file", type=Path)
    parser.add_argument("--idx_start", type=int)
    parser.add_argument("--idx_end", type=int)
    parser.add_argument("--common_root", type=Path, default=d["common_root"])
    parser.add_argument("--image_root", type=Path, default=d["image_root"])
    parser.add_argument("--colmap_auto_root", type=Path, default=d["colmap_auto_root"])
    parser.add_argument("--mapanything_root", type=Path, default=d["mapanything_root"])
    parser.add_argument("--proposed_root", type=Path, default=d["proposed_root"])
    parser.add_argument("--output_root", type=Path, default=d["output_root"])
    parser.add_argument("--colmap_exe", type=Path, default=d["colmap_exe"])
    parser.add_argument("--evaluator", type=Path, default=Path(__file__).with_name("gpu_quality_evaluation_proposed_rgb_tsdf_colmap_mapanything.py"))
    parser.add_argument("--images_per_scene", type=int, default=5)
    parser.add_argument("--roi_template", default="", help="Optional YOLO label dir template containing {scene}")
    parser.add_argument("--roi_class_id", type=int, default=0)
    parser.add_argument("--grid_px", type=int, default=24)
    parser.add_argument("--max_image_side", type=int, default=1024)
    parser.add_argument("--point_radius", type=int, default=1)
    parser.add_argument("--allow_incomplete", action="store_true")
    parser.add_argument("--mapanything_fallback_frame", choices=("auto", "common", "identity"), default="auto")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--coverage_only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    transform_dir = args.output_root / "alignment_transforms"
    transform_dir.mkdir(parents=True, exist_ok=True)
    scene_ids = read_scene_ids(args)
    config_scenes = []
    discovery_rows: list[dict] = []
    alignment_report: dict[str, dict] = {}

    for scene in scene_ids:
        row: dict = {"scene": scene, "status": "pending"}
        print(f"\n[scene {scene}]")
        try:
            common_scene = args.common_root / str(scene)
            common_model = common_scene / "mvs" / "sparse_txt"
            image_dir = args.image_root / str(scene)
            if not is_text_model(common_model):
                raise FileNotFoundError(f"Common SfM TXT model missing: {common_model}")
            common_poses = read_colmap_poses(common_model)
            available = [name for name in common_poses if (image_dir / name).is_file()]
            available.sort()
            if args.roi_template:
                roi_dir = Path(args.roi_template.format(scene=scene))
                labelled = [name for name in available if (roi_dir / f"{Path(name).stem}.txt").is_file()]
                if labelled:
                    available = labelled
                else:
                    raise FileNotFoundError(f"No ROI labels matched registered images in {roi_dir}")
            selected_images = evenly_spaced(available, args.images_per_scene)
            if not selected_images:
                raise RuntimeError("No common registered evaluation images")

            colmap_scene = args.colmap_auto_root / str(scene)
            colmap_geometry = find_file_by_names(colmap_scene, ["fused.ply"], include=())
            if colmap_geometry is None:
                raise FileNotFoundError(f"COLMAP fused.ply missing under {colmap_scene}")
            colmap_model = find_best_text_model(colmap_scene, args.colmap_exe)
            if colmap_model is None:
                raise FileNotFoundError(f"COLMAP auto sparse model missing under {colmap_scene}")
            colmap_transform, colmap_align = estimate_model_alignment(colmap_model, common_model)
            colmap_transform_path = transform_dir / f"scene_{scene}_colmap_auto_to_common.npy"
            np.save(colmap_transform_path, colmap_transform)

            map_scene = args.mapanything_root / str(scene)
            map_geometry, map_source_type = find_mapanything_geometry(map_scene)
            if map_geometry is None:
                raise FileNotFoundError(f"MapAnything geometry missing under {map_scene}")
            map_model = find_best_text_model(map_scene, args.colmap_exe)
            if map_model is not None:
                map_transform, map_align = estimate_model_alignment(map_model, common_model)
                map_frame_source = "own_exported_colmap_model"
            elif args.mapanything_fallback_frame == "auto":
                map_transform = colmap_transform.copy()
                map_align = dict(colmap_align)
                map_align["warning"] = "No MapAnything camera model found; reused independent COLMAP-auto-to-common transform."
                map_frame_source = "colmap_auto_fallback"
            else:
                map_transform = np.eye(4)
                map_align = {"warning": "No MapAnything camera model found; identity transform used."}
                map_frame_source = args.mapanything_fallback_frame
            map_transform_path = transform_dir / f"scene_{scene}_mapanything_to_common.npy"
            np.save(map_transform_path, map_transform)

            proposed_scene = args.proposed_root / str(scene)
            proposed_global = find_branch_geometry(proposed_scene, "global_crack_surface_rgb")
            proposed_tsdf = find_branch_geometry(proposed_scene, "tsdf_optimized_rgb")
            if proposed_global is None:
                raise FileNotFoundError(f"Proposed global branch PLY missing under {proposed_scene / 'global_crack_surface_rgb'}")
            if proposed_tsdf is None:
                raise FileNotFoundError(f"Proposed TSDF branch PLY missing under {proposed_scene / 'tsdf_optimized_rgb'}")
            models = [
                {
                    "name": "Proposed_RGB_Surface",
                    "method_group": "Proposed",
                    "branch": "global_crack_surface_rgb",
                    "path": str(proposed_global),
                    "representation": "auto",
                },
                {
                    "name": "Proposed_TSDF_Mesh",
                    "method_group": "Proposed",
                    "branch": "tsdf_optimized_rgb",
                    "path": str(proposed_tsdf),
                    "representation": "auto",
                },
                {
                    "name": "COLMAP_MVS",
                    "method_group": "COLMAP MVS",
                    "path": str(colmap_geometry),
                    "representation": "points",
                    "transform_path": str(colmap_transform_path),
                },
                {
                    "name": "MapAnything_COLMAP",
                    "method_group": "MapAnything",
                    "path": str(map_geometry),
                    "source_type": map_source_type,
                    "representation": "auto",
                    "transform_path": str(map_transform_path),
                },
            ]
            scene_cfg = {
                "name": str(scene),
                "colmap_model": str(common_model),
                "image_dir": str(image_dir),
                "images": selected_images,
                "images_are_held_out": False,
                "roi": {"type": "full"},
                "models": models,
            }
            if args.roi_template:
                scene_cfg["roi"] = {
                    "type": "yolo_dir",
                    "path": str(Path(args.roi_template.format(scene=scene))),
                    "class_id": args.roi_class_id,
                }
            config_scenes.append(scene_cfg)
            alignment_report[str(scene)] = {
                "Proposed_RGB_Surface": {"transform": "identity_common_SfM_frame"},
                "Proposed_TSDF_Mesh": {"transform": "identity_common_SfM_frame"},
                "COLMAP_MVS": colmap_align,
                "MapAnything_COLMAP": {**map_align, "frame_source": map_frame_source},
            }
            row.update({
                "status": "included",
                "evaluation_images": len(selected_images),
                "colmap_geometry": str(colmap_geometry),
                "mapanything_geometry": str(map_geometry),
                "proposed_rgb_geometry": str(proposed_global),
                "proposed_tsdf_geometry": str(proposed_tsdf),
                "colmap_alignment_rmse": colmap_align.get("rmse"),
                "mapanything_alignment_rmse": map_align.get("rmse"),
            })
            print(f"[include] {scene}: {len(selected_images)} views")
        except Exception as exc:
            row.update({"status": "excluded", "error": repr(exc)})
            print(f"[exclude] {scene}: {exc}")
            if not args.allow_incomplete:
                # Keep scanning to create a complete discovery report; omitted scenes
                # will not enter the paired comparison.
                pass
        discovery_rows.append(row)

    config = {
        "output_dir": str(args.output_root / "metrics"),
        "device": "auto",
        "grid_px": args.grid_px,
        "max_image_side": args.max_image_side,
        "point_radius": args.point_radius,
        "point_chunk": 500000,
        "raster_pair_budget": 4000000,
        "boundary_erode_px": 2,
        "min_evaluated_pixels": 1000,
        "save_visuals": True,
        "coverage_only": bool(args.coverage_only),
        "scenes": config_scenes,
    }
    config_path = args.output_root / "quality_evaluation_proposed_rgb_tsdf_colmap_mapanything.json"
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(args.output_root / "scene_discovery_report.csv", discovery_rows)
    (args.output_root / "alignment_report.json").write_text(
        json.dumps(alignment_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[done] paired scenes included: {len(config_scenes)}/{len(scene_ids)}")
    print(f"[done] config: {config_path}")
    print(f"[done] discovery: {args.output_root / 'scene_discovery_report.csv'}")
    print(f"[done] alignment: {args.output_root / 'alignment_report.json'}")

    if not config_scenes:
        return 2
    if args.run:
        cmd = [sys.executable, str(args.evaluator), "--config", str(config_path)]
        if args.coverage_only:
            cmd.append("--coverage-only")
        print("[run]", " ".join(cmd))
        return subprocess.call(cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
