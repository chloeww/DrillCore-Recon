#!/usr/bin/env python3
"""
Batch reconstruction-quality evaluation for Proposed RGB surface, Proposed TSDF mesh, COLMAP MVS, and COLMAP-conditioned MapAnything.

This file intentionally separates two claims:

1. ``coverage`` and ``continuity`` reproduce the paper2 scene-121 evaluation:
   geometry is projected with a COLMAP camera into a region of interest (ROI);
   a point cloud occupies a grid cell when at least one projected point falls in
   it, while a mesh occupies cells intersected by projected triangular faces.
2. ``image_consistency`` compares a colour rendering with the source image.
   It reports visible-pixel coverage, RGB MAE/RMSE/PSNR, masked SSIM and
   gradient correlation.  These are image-consistency surrogates, NOT absolute
   geometric accuracy.  If the reconstruction colours came from the evaluated
   images, the result is in-sample and must not be described as accuracy.

The only required packages are NumPy and Pillow.  Installing PyTorch with CUDA
enables the GPU z-buffer rasterizer:

    python gpu_quality_evaluation_proposed_rgb_tsdf_colmap_mapanything.py --config evaluation.json

Useful setup/diagnostic commands:

    python gpu_quality_evaluation_proposed_rgb_tsdf_colmap_mapanything.py --write-example-config evaluation.json
    python gpu_quality_evaluation_proposed_rgb_tsdf_colmap_mapanything.py --self-test --device cpu
    python gpu_quality_evaluation_proposed_rgb_tsdf_colmap_mapanything.py --config evaluation.json --coverage-only

Configuration paths are resolved relative to the JSON file.  A minimal batch:

{
  "output_dir": "evaluation_output",
  "device": "auto",
  "grid_px": 24,
  "max_image_side": 1024,
  "point_radius": 1,
  "save_visuals": true,
  "scenes": [{
    "name": "121",
    "colmap_model": "scene/model",
    "image_dir": "scene/images",
    "images": ["view0.png"],
    "roi": {
      "type": "yolo_dir",
      "path": "scene/labels",
      "class_id": 0
    },
    "models": [
      {
        "name": "method1",
        "path": "minimal_main_pipeline_result/global_crack_surface_rgb/global_crack_surface_rgb_vertices.ply",
        "representation": "points"
      },
      {
        "name": "method2",
        "path": "minimal_main_pipeline_result/tsdf_highres_rgb/tsdf_open_surface_mesh_highres_rgb.ply",
        "representation": "mesh"
      }
    ]
  }]
}
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw

try:
    import torch
except Exception:
    torch = None


PLY_TYPES: dict[str, tuple[str, str]] = {
    "char": ("i1", "b"),
    "int8": ("i1", "b"),
    "uchar": ("u1", "B"),
    "uint8": ("u1", "B"),
    "short": ("i2", "h"),
    "int16": ("i2", "h"),
    "ushort": ("u2", "H"),
    "uint16": ("u2", "H"),
    "int": ("i4", "i"),
    "int32": ("i4", "i"),
    "uint": ("u4", "I"),
    "uint32": ("u4", "I"),
    "float": ("f4", "f"),
    "float32": ("f4", "f"),
    "double": ("f8", "d"),
    "float64": ("f8", "d"),
}

CAMERA_MODELS: dict[str, int] = {
    "SIMPLE_PINHOLE": 3,
    "PINHOLE": 4,
    "SIMPLE_RADIAL": 4,
    "RADIAL": 5,
    "OPENCV": 8,
    "FULL_OPENCV": 12,
}


@dataclass
class Camera:
    camera_id: int
    model: str
    width: int
    height: int
    params: np.ndarray


@dataclass
class ImagePose:
    image_id: int
    name: str
    camera: Camera
    rotation: np.ndarray
    translation: np.ndarray


@dataclass
class ModelData:
    vertices: np.ndarray
    colors: np.ndarray | None
    faces: np.ndarray | None
    vertex_count: int
    face_count: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=(
            "Batch reconstruction coverage/continuity and image-consistency "
            "evaluation. No absolute-accuracy claim is produced."
        ),
    )
    parser.add_argument("--config", type=Path, help="Batch JSON configuration.")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        help="Override the device in the configuration.",
    )
    parser.add_argument(
        "--coverage-only",
        action="store_true",
        help="Skip coloured rendering and image-consistency metrics.",
    )
    parser.add_argument("--limit-images", type=int, help="Limit each scene for a smoke test.")
    parser.add_argument(
        "--write-example-config",
        type=Path,
        help="Write an example configuration and exit.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run a small synthetic rasterizer/metric test and exit.",
    )
    return parser.parse_args()


def qvec_to_rotation(qvec: Iterable[float]) -> np.ndarray:
    qw, qx, qy, qz = [float(v) for v in qvec]
    return np.asarray(
        [
            [
                1.0 - 2.0 * qy * qy - 2.0 * qz * qz,
                2.0 * qx * qy - 2.0 * qz * qw,
                2.0 * qx * qz + 2.0 * qy * qw,
            ],
            [
                2.0 * qx * qy + 2.0 * qz * qw,
                1.0 - 2.0 * qx * qx - 2.0 * qz * qz,
                2.0 * qy * qz - 2.0 * qx * qw,
            ],
            [
                2.0 * qx * qz - 2.0 * qy * qw,
                2.0 * qy * qz + 2.0 * qx * qw,
                1.0 - 2.0 * qx * qx - 2.0 * qy * qy,
            ],
        ],
        dtype=np.float64,
    )


def read_colmap_text_model(model_dir: Path) -> dict[str, ImagePose]:
    camera_path = model_dir / "cameras.txt"
    image_path = model_dir / "images.txt"
    if not camera_path.is_file() or not image_path.is_file():
        raise FileNotFoundError(
            f"Expected COLMAP text model at {model_dir}; cameras.txt/images.txt are required. "
            "Convert binary models with: colmap model_converter --output_type TXT"
        )

    cameras: dict[int, Camera] = {}
    with camera_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            values = line.split()
            camera_id = int(values[0])
            model = values[1]
            params = np.asarray([float(v) for v in values[4:]], dtype=np.float64)
            if model not in CAMERA_MODELS:
                raise ValueError(f"Unsupported COLMAP camera model: {model}")
            expected = CAMERA_MODELS[model]
            if len(params) != expected:
                raise ValueError(f"{model} expects {expected} parameters, got {len(params)}")
            cameras[camera_id] = Camera(
                camera_id=camera_id,
                model=model,
                width=int(values[2]),
                height=int(values[3]),
                params=params,
            )

    poses: dict[str, ImagePose] = {}
    with image_path.open("r", encoding="utf-8") as handle:
        while True:
            pose_line = handle.readline()
            if not pose_line:
                break
            pose_line = pose_line.strip()
            if not pose_line or pose_line.startswith("#"):
                continue
            values = pose_line.split()
            _ = handle.readline()  # POINTS2D line
            camera_id = int(values[8])
            name = values[9]
            poses[name] = ImagePose(
                image_id=int(values[0]),
                name=name,
                camera=cameras[camera_id],
                rotation=qvec_to_rotation(float(v) for v in values[1:5]),
                translation=np.asarray([float(v) for v in values[5:8]], dtype=np.float64),
            )
    if not poses:
        raise ValueError(f"No registered images found in {image_path}")
    return poses


def project_vertices(
    vertices: np.ndarray, pose: ImagePose, near: float = 1e-8
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    camera_points = vertices @ pose.rotation.T + pose.translation
    z = camera_points[:, 2]
    valid = np.isfinite(camera_points).all(axis=1) & (z > near)
    uv = np.full((len(vertices), 2), np.nan, dtype=np.float64)
    if not np.any(valid):
        return uv, z, valid

    xy = camera_points[valid, :2] / z[valid, None]
    x = xy[:, 0]
    y = xy[:, 1]
    r2 = x * x + y * y
    p = pose.camera.params
    model = pose.camera.model

    if model == "SIMPLE_PINHOLE":
        f, cx, cy = p
        xd, yd, fx, fy = x, y, f, f
    elif model == "PINHOLE":
        fx, fy, cx, cy = p
        xd, yd = x, y
    elif model == "SIMPLE_RADIAL":
        f, cx, cy, k1 = p
        radial = 1.0 + k1 * r2
        xd, yd, fx, fy = x * radial, y * radial, f, f
    elif model == "RADIAL":
        f, cx, cy, k1, k2 = p
        radial = 1.0 + k1 * r2 + k2 * r2 * r2
        xd, yd, fx, fy = x * radial, y * radial, f, f
    elif model in {"OPENCV", "FULL_OPENCV"}:
        fx, fy, cx, cy, k1, k2, p1, p2 = p[:8]
        radial = 1.0 + k1 * r2 + k2 * r2 * r2
        if model == "FULL_OPENCV":
            k3, k4, k5, k6 = p[8:12]
            radial = (
                1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            ) / (
                1.0 + k4 * r2 + k5 * r2 * r2 + k6 * r2 * r2 * r2
            )
        xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    else:
        raise ValueError(f"Unsupported camera model: {model}")

    uv[valid, 0] = fx * xd + cx
    uv[valid, 1] = fy * yd + cy
    return uv, z, valid


def _read_ply_header(path: Path) -> tuple[str, list[dict[str, Any]], int]:
    elements: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    with path.open("rb") as handle:
        first = handle.readline()
        if first.strip() != b"ply":
            raise ValueError(f"Not a PLY file: {path}")
        fmt = ""
        while True:
            line = handle.readline()
            if not line:
                raise ValueError(f"Truncated PLY header: {path}")
            text = line.decode("ascii").strip()
            if text.startswith("format "):
                fmt = text.split()[1]
            elif text.startswith("element "):
                _, name, count = text.split()
                current = {"name": name, "count": int(count), "properties": []}
                elements.append(current)
            elif text.startswith("property "):
                if current is None:
                    raise ValueError(f"PLY property before element: {path}")
                parts = text.split()
                if parts[1] == "list":
                    current["properties"].append(("list", parts[2], parts[3], parts[4]))
                else:
                    current["properties"].append(("scalar", parts[1], parts[2]))
            elif text == "end_header":
                return fmt, elements, handle.tell()


def _triangulate(polygons: list[list[int]]) -> np.ndarray | None:
    triangles: list[tuple[int, int, int]] = []
    for polygon in polygons:
        if len(polygon) < 3:
            continue
        a = polygon[0]
        triangles.extend((a, polygon[i], polygon[i + 1]) for i in range(1, len(polygon) - 1))
    if not triangles:
        return None
    return np.asarray(triangles, dtype=np.int32)


def read_ply(path: Path) -> ModelData:
    fmt, elements, data_offset = _read_ply_header(path)
    vertex_element = next((e for e in elements if e["name"] == "vertex"), None)
    if vertex_element is None:
        raise ValueError(f"PLY has no vertex element: {path}")
    props = vertex_element["properties"]
    if any(p[0] != "scalar" for p in props):
        raise ValueError("List-valued vertex properties are unsupported")
    names = [p[2] for p in props]
    for required in ("x", "y", "z"):
        if required not in names:
            raise ValueError(f"PLY vertex property {required!r} is missing: {path}")

    vertices: np.ndarray
    colors: np.ndarray | None
    polygons: list[list[int]] = []

    if fmt == "ascii":
        with path.open("r", encoding="ascii", errors="strict") as handle:
            while handle.readline().strip() != "end_header":
                pass
            values = np.loadtxt(
                handle,
                dtype=np.float64,
                max_rows=int(vertex_element["count"]),
                ndmin=2,
            )
            vertices = values[:, [names.index("x"), names.index("y"), names.index("z")]]
            if all(name in names for name in ("red", "green", "blue")):
                colors = values[
                    :, [names.index("red"), names.index("green"), names.index("blue")]
                ]
                colors = np.clip(colors / 255.0, 0.0, 1.0).astype(np.float32)
            else:
                colors = None
            face_element = next((e for e in elements if e["name"] == "face"), None)
            if face_element is not None:
                for _ in range(int(face_element["count"])):
                    line = handle.readline()
                    if not line:
                        raise ValueError(f"Truncated ASCII face data: {path}")
                    row = [int(v) for v in line.split()]
                    if row:
                        polygons.append(row[1 : 1 + row[0]])

    elif fmt in {"binary_little_endian", "binary_big_endian"}:
        endian = "<" if fmt == "binary_little_endian" else ">"
        dtype = np.dtype(
            [(p[2], endian + PLY_TYPES[p[1]][0]) for p in props],
            align=False,
        )
        with path.open("rb") as handle:
            handle.seek(data_offset)
            data = np.fromfile(handle, dtype=dtype, count=int(vertex_element["count"]))
            vertices = np.column_stack([data["x"], data["y"], data["z"]]).astype(
                np.float64, copy=False
            )
            if all(name in names for name in ("red", "green", "blue")):
                colors = np.column_stack([data["red"], data["green"], data["blue"]])
                colors = np.clip(colors.astype(np.float32) / 255.0, 0.0, 1.0)
            else:
                colors = None
            face_element = next((e for e in elements if e["name"] == "face"), None)
            if face_element is not None:
                face_props = face_element["properties"]
                index_prop = next((p for p in face_props if p[0] == "list"), None)
                if index_prop is None:
                    raise ValueError("Face element has no list-valued indices")
                count_fmt = endian + PLY_TYPES[index_prop[1]][1]
                index_fmt = endian + PLY_TYPES[index_prop[2]][1]
                count_size = struct.calcsize(count_fmt)
                index_size = struct.calcsize(index_fmt)
                if len(face_props) != 1:
                    raise ValueError(
                        "Binary PLY faces with extra properties are unsupported; "
                        "export a standard vertex_indices face list."
                    )
                for _ in range(int(face_element["count"])):
                    raw = handle.read(count_size)
                    if len(raw) != count_size:
                        raise ValueError(f"Truncated binary face data: {path}")
                    count = int(struct.unpack(count_fmt, raw)[0])
                    raw = handle.read(count * index_size)
                    if len(raw) != count * index_size:
                        raise ValueError(f"Truncated binary face indices: {path}")
                    polygons.append(list(struct.unpack(endian + PLY_TYPES[index_prop[2]][1] * count, raw)))
    else:
        raise ValueError(f"Unsupported PLY format {fmt!r}: {path}")

    faces = _triangulate(polygons)
    return ModelData(
        vertices=np.ascontiguousarray(vertices, dtype=np.float64),
        colors=colors,
        faces=faces,
        vertex_count=len(vertices),
        face_count=0 if faces is None else len(faces),
    )


def read_colmap_points3d_text(path: Path) -> ModelData:
    vertices: list[tuple[float, float, float]] = []
    colors: list[tuple[float, float, float]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            values = line.split()
            if len(values) < 7:
                continue
            vertices.append((float(values[1]), float(values[2]), float(values[3])))
            colors.append((float(values[4]), float(values[5]), float(values[6])))
    if not vertices:
        raise ValueError(f"No COLMAP points found in {path}")
    vertex_array = np.asarray(vertices, dtype=np.float64)
    color_array = np.clip(np.asarray(colors, dtype=np.float32) / 255.0, 0.0, 1.0)
    return ModelData(
        vertices=vertex_array,
        colors=color_array,
        faces=None,
        vertex_count=len(vertex_array),
        face_count=0,
    )


def read_model_file(path: Path, source_type: str = "auto") -> ModelData:
    if source_type == "auto":
        source_type = "colmap_points3D_txt" if path.suffix.lower() == ".txt" else "ply"
    if source_type == "ply":
        return read_ply(path)
    if source_type == "colmap_points3D_txt":
        return read_colmap_points3d_text(path)
    raise ValueError(f"Unsupported source_type: {source_type}")


def load_model_transform(model_spec: dict[str, Any], base_dir: Path) -> tuple[np.ndarray, str]:
    """Load an optional 4x4 source-to-evaluation-frame transform.

    This is only a coordinate-frame normalization. The coverage, continuity and
    image-consistency measurements below are unchanged.
    """
    if model_spec.get("transform") is not None:
        matrix = np.asarray(model_spec["transform"], dtype=np.float64)
        source = "inline"
    elif model_spec.get("transform_path"):
        path = resolve_path(base_dir, model_spec["transform_path"])
        if not path.is_file():
            raise FileNotFoundError(f"Transform file not found: {path}")
        if path.suffix.lower() == ".npy":
            matrix = np.load(path).astype(np.float64)
        else:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                payload = payload.get("transform", payload.get("matrix", payload))
            matrix = np.asarray(payload, dtype=np.float64)
        source = str(path)
    else:
        return np.eye(4, dtype=np.float64), "identity"
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"Expected finite 4x4 transform for {model_spec.get('name')}, got {matrix.shape}")
    return matrix, source


def apply_model_transform(data: ModelData, matrix: np.ndarray) -> ModelData:
    if np.allclose(matrix, np.eye(4), rtol=0.0, atol=1e-12):
        return data
    linear = matrix[:3, :3]
    translation = matrix[:3, 3]
    vertices = data.vertices @ linear.T + translation[None, :]
    return ModelData(
        vertices=np.ascontiguousarray(vertices, dtype=np.float64),
        colors=data.colors,
        faces=data.faces,
        vertex_count=data.vertex_count,
        face_count=data.face_count,
    )


def grid_shape(bbox: tuple[float, float, float, float], grid_px: int) -> tuple[int, int]:
    x0, y0, x1, y1 = bbox
    return int(math.ceil((y1 - y0) / grid_px)), int(math.ceil((x1 - x0) / grid_px))


def rasterize_points_coverage(
    uv: np.ndarray,
    valid: np.ndarray,
    bbox: tuple[float, float, float, float],
    grid_px: int,
) -> np.ndarray:
    x0, y0, x1, y1 = bbox
    height, width = grid_shape(bbox, grid_px)
    in_roi = (
        valid
        & (uv[:, 0] >= x0)
        & (uv[:, 0] < x1)
        & (uv[:, 1] >= y0)
        & (uv[:, 1] < y1)
    )
    cells_x = np.floor((uv[in_roi, 0] - x0) / grid_px).astype(np.int32)
    cells_y = np.floor((uv[in_roi, 1] - y0) / grid_px).astype(np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[cells_y, cells_x] = 1
    return mask


def rasterize_faces_coverage(
    uv: np.ndarray,
    valid: np.ndarray,
    faces: np.ndarray,
    bbox: tuple[float, float, float, float],
    grid_px: int,
) -> np.ndarray:
    x0, y0, _, _ = bbox
    height, width = grid_shape(bbox, grid_px)
    image = Image.new("1", (width, height), 0)
    draw = ImageDraw.Draw(image)
    face_valid = valid[faces].all(axis=1)
    projected = uv[faces[face_valid]]
    grid_xy = np.rint((projected - np.asarray([x0, y0])) / grid_px).astype(np.int32)
    outside = (
        (grid_xy[:, :, 0].max(axis=1) < 0)
        | (grid_xy[:, :, 0].min(axis=1) >= width)
        | (grid_xy[:, :, 1].max(axis=1) < 0)
        | (grid_xy[:, :, 1].min(axis=1) >= height)
    )
    for triangle in grid_xy[~outside]:
        draw.polygon([tuple(point) for point in triangle], fill=1)
    return np.asarray(image, dtype=np.uint8)


def mask_statistics(mask: np.ndarray) -> tuple[float, int, float]:
    occupied = int(mask.sum())
    coverage_pct = 100.0 * occupied / max(int(mask.size), 1)
    if occupied == 0:
        return coverage_pct, 0, 0.0
    foreground = mask.astype(bool, copy=True)
    height, width = foreground.shape
    num_components = 0
    largest = 0
    for start_y, start_x in np.argwhere(foreground):
        if not foreground[start_y, start_x]:
            continue
        num_components += 1
        component_size = 0
        stack = [(int(start_y), int(start_x))]
        foreground[start_y, start_x] = False
        while stack:
            y, x = stack.pop()
            component_size += 1
            for yy in range(max(0, y - 1), min(height, y + 2)):
                for xx in range(max(0, x - 1), min(width, x + 2)):
                    if foreground[yy, xx]:
                        foreground[yy, xx] = False
                        stack.append((yy, xx))
        largest = max(largest, component_size)
    return coverage_pct, num_components, 100.0 * largest / occupied


def mesh_component_statistics(
    faces: np.ndarray | None, vertex_count: int
) -> tuple[int | None, float | None]:
    if faces is None or len(faces) == 0:
        return None, None
    parent = np.arange(vertex_count, dtype=np.int32)
    rank = np.zeros(vertex_count, dtype=np.uint8)

    def find(value: int) -> int:
        root = value
        while int(parent[root]) != root:
            root = int(parent[root])
        while int(parent[value]) != value:
            next_value = int(parent[value])
            parent[value] = root
            value = next_value
        return root

    def union(left: int, right: int) -> None:
        root_left = find(left)
        root_right = find(right)
        if root_left == root_right:
            return
        if rank[root_left] < rank[root_right]:
            root_left, root_right = root_right, root_left
        parent[root_right] = root_left
        if rank[root_left] == rank[root_right]:
            rank[root_left] += 1

    for a, b, c in faces:
        union(int(a), int(b))
        union(int(a), int(c))
    roots = np.fromiter((find(int(face[0])) for face in faces), dtype=np.int32, count=len(faces))
    _, face_counts = np.unique(roots, return_counts=True)
    return len(face_counts), 100.0 * int(face_counts.max()) / len(faces)


def read_yolo_bbox(
    label_path: Path,
    width: int,
    height: int,
    class_id: int | None = None,
) -> tuple[float, float, float, float, float | None]:
    candidates: list[tuple[float, float, float, float, float | None]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        values = [float(value) for value in line.split()]
        if len(values) < 5:
            continue
        found_class, center_x, center_y, box_width, box_height, *tail = values
        if class_id is not None and int(found_class) != int(class_id):
            continue
        x0 = max(0.0, (center_x - box_width / 2.0) * width)
        x1 = min(float(width), (center_x + box_width / 2.0) * width)
        y0 = max(0.0, (center_y - box_height / 2.0) * height)
        y1 = min(float(height), (center_y + box_height / 2.0) * height)
        confidence = tail[0] if tail else None
        candidates.append((x0, y0, x1, y1, confidence))
    if not candidates:
        raise ValueError(f"No matching YOLO ROI in {label_path}")
    return max(candidates, key=lambda value: (value[2] - value[0]) * (value[3] - value[1]))


def resolve_roi(
    scene: dict[str, Any],
    image_name: str,
    camera: Camera,
    base_dir: Path,
) -> tuple[tuple[float, float, float, float], float | None]:
    spec = scene.get("roi")
    if spec is None or spec.get("type", "full") == "full":
        return (0.0, 0.0, float(camera.width), float(camera.height)), None
    kind = spec.get("type")
    if kind == "bbox":
        values = tuple(float(value) for value in spec["xyxy"])
        if len(values) != 4:
            raise ValueError("roi.xyxy must contain x0,y0,x1,y1")
        return values, None
    if kind == "yolo_dir":
        directory = resolve_path(base_dir, spec["path"])
        label_path = directory / f"{Path(image_name).stem}.txt"
        x0, y0, x1, y1, confidence = read_yolo_bbox(
            label_path,
            camera.width,
            camera.height,
            spec.get("class_id"),
        )
        return (x0, y0, x1, y1), confidence
    raise ValueError(f"Unsupported ROI type: {kind}")


def _chunk_slices(counts: np.ndarray, pair_budget: int) -> Iterable[slice]:
    if len(counts) == 0:
        return
    start = 0
    total = 0
    for index, count_value in enumerate(counts):
        count = int(count_value)
        if index > start and total + count > pair_budget:
            yield slice(start, index)
            start = index
            total = 0
        total += count
    if start < len(counts):
        yield slice(start, len(counts))


def _prepare_mesh_faces(
    uv: np.ndarray,
    z: np.ndarray,
    valid: np.ndarray,
    faces: np.ndarray,
    width: int,
    height: int,
    roi: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x0_roi, y0_roi, x1_roi, y1_roi = roi
    keep = valid[faces].all(axis=1)
    tri_uv = uv[faces[keep]]
    kept_faces = faces[keep]
    mins = np.floor(np.nanmin(tri_uv, axis=1)).astype(np.int64)
    maxs = np.ceil(np.nanmax(tri_uv, axis=1)).astype(np.int64)
    mins[:, 0] = np.maximum(mins[:, 0], x0_roi)
    mins[:, 1] = np.maximum(mins[:, 1], y0_roi)
    maxs[:, 0] = np.minimum(maxs[:, 0], x1_roi - 1)
    maxs[:, 1] = np.minimum(maxs[:, 1], y1_roi - 1)
    nonempty = (maxs[:, 0] >= mins[:, 0]) & (maxs[:, 1] >= mins[:, 1])
    tri_uv = tri_uv[nonempty]
    kept_faces = kept_faces[nonempty]
    mins = mins[nonempty]
    maxs = maxs[nonempty]
    counts = (maxs[:, 0] - mins[:, 0] + 1) * (maxs[:, 1] - mins[:, 1] + 1)
    return tri_uv, z[kept_faces], kept_faces, mins, maxs


def rasterize_mesh_numpy(
    uv: np.ndarray,
    z: np.ndarray,
    valid: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    width: int,
    height: int,
    roi: tuple[int, int, int, int],
    pair_budget: int,
) -> tuple[np.ndarray, np.ndarray]:
    tri_uv, tri_z, kept_faces, mins, maxs = _prepare_mesh_faces(
        uv, z, valid, faces, width, height, roi
    )
    tri_color = colors[kept_faces]
    counts = (maxs[:, 0] - mins[:, 0] + 1) * (maxs[:, 1] - mins[:, 1] + 1)
    zbuffer = np.full(width * height, np.inf, dtype=np.float32)
    rgb = np.zeros((width * height, 3), dtype=np.float32)

    for face_slice in _chunk_slices(counts, pair_budget):
        c = counts[face_slice].astype(np.int64)
        total = int(c.sum())
        if total == 0:
            continue
        starts = np.cumsum(c) - c
        repeated = np.repeat(np.arange(len(c), dtype=np.int64), c)
        offsets = np.arange(total, dtype=np.int64) - np.repeat(starts, c)
        local_mins = mins[face_slice]
        nx = maxs[face_slice, 0] - local_mins[:, 0] + 1
        px = local_mins[repeated, 0] + offsets % nx[repeated]
        py = local_mins[repeated, 1] + offsets // nx[repeated]

        tri = tri_uv[face_slice][repeated]
        sample_x = px.astype(np.float64) + 0.5
        sample_y = py.astype(np.float64) + 0.5
        denom = (
            (tri[:, 1, 1] - tri[:, 2, 1]) * (tri[:, 0, 0] - tri[:, 2, 0])
            + (tri[:, 2, 0] - tri[:, 1, 0]) * (tri[:, 0, 1] - tri[:, 2, 1])
        )
        stable = np.abs(denom) > 1e-12
        w0 = np.zeros_like(denom)
        w1 = np.zeros_like(denom)
        w0[stable] = (
            (tri[stable, 1, 1] - tri[stable, 2, 1])
            * (sample_x[stable] - tri[stable, 2, 0])
            + (tri[stable, 2, 0] - tri[stable, 1, 0])
            * (sample_y[stable] - tri[stable, 2, 1])
        ) / denom[stable]
        w1[stable] = (
            (tri[stable, 2, 1] - tri[stable, 0, 1])
            * (sample_x[stable] - tri[stable, 2, 0])
            + (tri[stable, 0, 0] - tri[stable, 2, 0])
            * (sample_y[stable] - tri[stable, 2, 1])
        ) / denom[stable]
        w2 = 1.0 - w0 - w1
        inside = stable & (w0 >= -1e-7) & (w1 >= -1e-7) & (w2 >= -1e-7)
        if not np.any(inside):
            continue
        repeated = repeated[inside]
        px = px[inside]
        py = py[inside]
        weights = np.column_stack([w0[inside], w1[inside], w2[inside]])
        local_z = tri_z[face_slice][repeated]
        inv_depth = (weights / local_z).sum(axis=1)
        depth = (1.0 / inv_depth).astype(np.float32)
        local_color = tri_color[face_slice][repeated]
        pixel_color = (
            (weights[:, :, None] * local_color / local_z[:, :, None]).sum(axis=1)
            / inv_depth[:, None]
        ).astype(np.float32)
        pixels = py * width + px
        order = np.lexsort((depth, pixels))
        ordered_pixels = pixels[order]
        first = np.empty(len(order), dtype=bool)
        first[0] = True
        first[1:] = ordered_pixels[1:] != ordered_pixels[:-1]
        chosen = order[first]
        pixels = pixels[chosen]
        depth = depth[chosen]
        pixel_color = pixel_color[chosen]
        update = depth < zbuffer[pixels]
        zbuffer[pixels[update]] = depth[update]
        rgb[pixels[update]] = pixel_color[update]

    return rgb.reshape(height, width, 3), np.isfinite(zbuffer.reshape(height, width))


def _torch_nearest_update(
    zbuffer: Any,
    rgb: Any,
    pixels: Any,
    depth: Any,
    pixel_color: Any,
) -> None:
    if pixels.numel() == 0:
        return
    local_min = torch.full_like(zbuffer, float("inf"))
    local_min.scatter_reduce_(0, pixels, depth, reduce="amin", include_self=True)
    candidate = depth <= local_min[pixels] + 1e-6
    pair_index = torch.arange(len(pixels), device=pixels.device, dtype=torch.int64)
    sentinel = torch.iinfo(torch.int64).max
    selector = torch.full(
        (len(zbuffer),), sentinel, device=pixels.device, dtype=torch.int64
    )
    selector.scatter_reduce_(
        0,
        pixels,
        torch.where(candidate, pair_index, sentinel),
        reduce="amin",
        include_self=True,
    )
    touched = torch.nonzero(torch.isfinite(local_min), as_tuple=False).flatten()
    chosen = selector[touched]
    update = local_min[touched] < zbuffer[touched]
    touched = touched[update]
    chosen = chosen[update]
    zbuffer[touched] = local_min[touched]
    rgb[touched] = pixel_color[chosen]


def rasterize_mesh_torch(
    uv: np.ndarray,
    z: np.ndarray,
    valid: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    width: int,
    height: int,
    roi: tuple[int, int, int, int],
    pair_budget: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    tri_uv_np, tri_z_np, kept_faces, mins, maxs = _prepare_mesh_faces(
        uv, z, valid, faces, width, height, roi
    )
    tri_color_np = colors[kept_faces]
    counts = (maxs[:, 0] - mins[:, 0] + 1) * (maxs[:, 1] - mins[:, 1] + 1)
    zbuffer = torch.full((width * height,), float("inf"), device=device)
    rgb = torch.zeros((width * height, 3), dtype=torch.float32, device=device)

    with torch.inference_mode():
        for face_slice in _chunk_slices(counts, pair_budget):
            c_np = counts[face_slice].astype(np.int64)
            total = int(c_np.sum())
            if total == 0:
                continue
            tri = torch.as_tensor(tri_uv_np[face_slice], dtype=torch.float32, device=device)
            tri_z = torch.as_tensor(tri_z_np[face_slice], dtype=torch.float32, device=device)
            tri_color = torch.as_tensor(
                tri_color_np[face_slice], dtype=torch.float32, device=device
            )
            mins_t = torch.as_tensor(mins[face_slice], dtype=torch.int64, device=device)
            maxs_t = torch.as_tensor(maxs[face_slice], dtype=torch.int64, device=device)
            counts_t = torch.as_tensor(c_np, dtype=torch.int64, device=device)
            starts = torch.cumsum(counts_t, dim=0) - counts_t
            repeated = torch.repeat_interleave(
                torch.arange(len(c_np), device=device, dtype=torch.int64), counts_t
            )
            offsets = torch.arange(total, device=device, dtype=torch.int64)
            offsets = offsets - torch.repeat_interleave(starts, counts_t)
            nx = maxs_t[:, 0] - mins_t[:, 0] + 1
            px = mins_t[repeated, 0] + offsets.remainder(nx[repeated])
            py = mins_t[repeated, 1] + torch.div(
                offsets, nx[repeated], rounding_mode="floor"
            )
            triangles = tri[repeated]
            sample_x = px.float() + 0.5
            sample_y = py.float() + 0.5
            denom = (
                (triangles[:, 1, 1] - triangles[:, 2, 1])
                * (triangles[:, 0, 0] - triangles[:, 2, 0])
                + (triangles[:, 2, 0] - triangles[:, 1, 0])
                * (triangles[:, 0, 1] - triangles[:, 2, 1])
            )
            stable = denom.abs() > 1e-12
            safe_denom = torch.where(stable, denom, torch.ones_like(denom))
            w0 = (
                (triangles[:, 1, 1] - triangles[:, 2, 1])
                * (sample_x - triangles[:, 2, 0])
                + (triangles[:, 2, 0] - triangles[:, 1, 0])
                * (sample_y - triangles[:, 2, 1])
            ) / safe_denom
            w1 = (
                (triangles[:, 2, 1] - triangles[:, 0, 1])
                * (sample_x - triangles[:, 2, 0])
                + (triangles[:, 0, 0] - triangles[:, 2, 0])
                * (sample_y - triangles[:, 2, 1])
            ) / safe_denom
            w2 = 1.0 - w0 - w1
            inside = stable & (w0 >= -1e-7) & (w1 >= -1e-7) & (w2 >= -1e-7)
            if not bool(inside.any()):
                continue
            repeated = repeated[inside]
            px = px[inside]
            py = py[inside]
            weights = torch.stack([w0[inside], w1[inside], w2[inside]], dim=1)
            local_z = tri_z[repeated]
            inv_depth = (weights / local_z).sum(dim=1)
            depth = 1.0 / inv_depth
            local_color = tri_color[repeated]
            pixel_color = (
                (weights[:, :, None] * local_color / local_z[:, :, None]).sum(dim=1)
                / inv_depth[:, None]
            )
            pixels = py * width + px
            _torch_nearest_update(zbuffer, rgb, pixels, depth, pixel_color)

    return (
        rgb.reshape(height, width, 3).cpu().numpy(),
        torch.isfinite(zbuffer.reshape(height, width)).cpu().numpy(),
    )


def _point_offsets(radius: int) -> np.ndarray:
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    keep = xx * xx + yy * yy <= radius * radius
    return np.column_stack([xx[keep], yy[keep]]).astype(np.int64)


def rasterize_points_numpy(
    uv: np.ndarray,
    z: np.ndarray,
    valid: np.ndarray,
    colors: np.ndarray,
    width: int,
    height: int,
    roi: tuple[int, int, int, int],
    radius: int,
    point_chunk: int,
) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = roi
    keep = (
        valid
        & (uv[:, 0] >= x0 - radius)
        & (uv[:, 0] < x1 + radius)
        & (uv[:, 1] >= y0 - radius)
        & (uv[:, 1] < y1 + radius)
    )
    indices = np.flatnonzero(keep)
    offsets = _point_offsets(radius)
    zbuffer = np.full(width * height, np.inf, dtype=np.float32)
    rgb = np.zeros((width * height, 3), dtype=np.float32)
    for start in range(0, len(indices), point_chunk):
        selected = indices[start : start + point_chunk]
        center = np.rint(uv[selected]).astype(np.int64)
        xy = center[:, None, :] + offsets[None, :, :]
        px = xy[:, :, 0].ravel()
        py = xy[:, :, 1].ravel()
        depth = np.repeat(z[selected].astype(np.float32), len(offsets))
        pixel_color = np.repeat(colors[selected], len(offsets), axis=0)
        inside = (px >= x0) & (px < x1) & (py >= y0) & (py < y1)
        px, py, depth, pixel_color = (
            px[inside],
            py[inside],
            depth[inside],
            pixel_color[inside],
        )
        pixels = py * width + px
        if not len(pixels):
            continue
        order = np.lexsort((depth, pixels))
        ordered_pixels = pixels[order]
        first = np.empty(len(order), dtype=bool)
        first[0] = True
        first[1:] = ordered_pixels[1:] != ordered_pixels[:-1]
        chosen = order[first]
        pixels = pixels[chosen]
        depth = depth[chosen]
        pixel_color = pixel_color[chosen]
        update = depth < zbuffer[pixels]
        zbuffer[pixels[update]] = depth[update]
        rgb[pixels[update]] = pixel_color[update]
    return rgb.reshape(height, width, 3), np.isfinite(zbuffer.reshape(height, width))


def rasterize_points_torch(
    uv: np.ndarray,
    z: np.ndarray,
    valid: np.ndarray,
    colors: np.ndarray,
    width: int,
    height: int,
    roi: tuple[int, int, int, int],
    radius: int,
    point_chunk: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = roi
    keep = (
        valid
        & (uv[:, 0] >= x0 - radius)
        & (uv[:, 0] < x1 + radius)
        & (uv[:, 1] >= y0 - radius)
        & (uv[:, 1] < y1 + radius)
    )
    indices = np.flatnonzero(keep)
    offsets = torch.as_tensor(_point_offsets(radius), dtype=torch.int64, device=device)
    zbuffer = torch.full((width * height,), float("inf"), device=device)
    rgb = torch.zeros((width * height, 3), dtype=torch.float32, device=device)
    with torch.inference_mode():
        for start in range(0, len(indices), point_chunk):
            selected = indices[start : start + point_chunk]
            uv_t = torch.as_tensor(uv[selected], dtype=torch.float32, device=device)
            z_t = torch.as_tensor(z[selected], dtype=torch.float32, device=device)
            color_t = torch.as_tensor(colors[selected], dtype=torch.float32, device=device)
            center = torch.round(uv_t).to(torch.int64)
            xy = center[:, None, :] + offsets[None, :, :]
            px = xy[:, :, 0].reshape(-1)
            py = xy[:, :, 1].reshape(-1)
            depth = z_t.repeat_interleave(len(offsets))
            pixel_color = color_t.repeat_interleave(len(offsets), dim=0)
            inside = (px >= x0) & (px < x1) & (py >= y0) & (py < y1)
            px, py = px[inside], py[inside]
            depth, pixel_color = depth[inside], pixel_color[inside]
            pixels = py * width + px
            _torch_nearest_update(zbuffer, rgb, pixels, depth, pixel_color)
    return (
        rgb.reshape(height, width, 3).cpu().numpy(),
        torch.isfinite(zbuffer.reshape(height, width)).cpu().numpy(),
    )


def erode_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    out = mask.astype(bool, copy=True)
    for _ in range(max(radius, 0)):
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        neighbors = [
            padded[dy : dy + out.shape[0], dx : dx + out.shape[1]]
            for dy in range(3)
            for dx in range(3)
        ]
        out = np.logical_and.reduce(neighbors)
    return out


def box_filter(image: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return image.astype(np.float64, copy=True)
    padded = np.pad(image.astype(np.float64), radius, mode="reflect")
    integral = np.pad(padded, ((1, 0), (1, 0)), mode="constant")
    integral = integral.cumsum(axis=0).cumsum(axis=1)
    size = 2 * radius + 1
    total = (
        integral[size:, size:]
        - integral[:-size, size:]
        - integral[size:, :-size]
        + integral[:-size, :-size]
    )
    return total / float(size * size)


def masked_ssim(
    observed_rgb: np.ndarray, rendered_rgb: np.ndarray, mask: np.ndarray, radius: int = 3
) -> float | None:
    weights = np.asarray([0.299, 0.587, 0.114], dtype=np.float64)
    x = np.clip(observed_rgb @ weights, 0.0, 1.0)
    y = np.clip(rendered_rgb @ weights, 0.0, 1.0)
    evaluation = erode_mask(mask, radius)
    if not np.any(evaluation):
        return None
    ux = box_filter(x, radius)
    uy = box_filter(y, radius)
    vx = np.maximum(box_filter(x * x, radius) - ux * ux, 0.0)
    vy = np.maximum(box_filter(y * y, radius) - uy * uy, 0.0)
    covariance = box_filter(x * y, radius) - ux * uy
    c1 = 0.01**2
    c2 = 0.03**2
    score = ((2.0 * ux * uy + c1) * (2.0 * covariance + c2)) / (
        (ux * ux + uy * uy + c1) * (vx + vy + c2)
    )
    return float(np.mean(score[evaluation]))


def gradient_correlation(
    observed_rgb: np.ndarray, rendered_rgb: np.ndarray, mask: np.ndarray
) -> float | None:
    weights = np.asarray([0.299, 0.587, 0.114], dtype=np.float64)
    x = observed_rgb @ weights
    y = rendered_rgb @ weights
    gx_x = np.zeros_like(x)
    gy_x = np.zeros_like(x)
    gx_y = np.zeros_like(y)
    gy_y = np.zeros_like(y)
    gx_x[:, 1:-1] = 0.5 * (x[:, 2:] - x[:, :-2])
    gy_x[1:-1, :] = 0.5 * (x[2:, :] - x[:-2, :])
    gx_y[:, 1:-1] = 0.5 * (y[:, 2:] - y[:, :-2])
    gy_y[1:-1, :] = 0.5 * (y[2:, :] - y[:-2, :])
    mag_x = np.sqrt(gx_x * gx_x + gy_x * gy_x)
    mag_y = np.sqrt(gx_y * gx_y + gy_y * gy_y)
    evaluation = erode_mask(mask, 1)
    if int(evaluation.sum()) < 2:
        return None
    a = mag_x[evaluation]
    b = mag_y[evaluation]
    a = a - a.mean()
    b = b - b.mean()
    denominator = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
    if denominator <= 1e-12:
        return None
    return float(np.dot(a, b) / denominator)


def image_consistency_metrics(
    observed: np.ndarray,
    rendered: np.ndarray,
    render_mask: np.ndarray,
    roi_mask: np.ndarray,
    boundary_erode_px: int,
    min_evaluated_pixels: int,
) -> dict[str, Any]:
    valid = render_mask & roi_mask
    evaluation = erode_mask(valid, boundary_erode_px)
    roi_pixels = int(roi_mask.sum())
    visible_pixels = int(valid.sum())
    evaluated_pixels = int(evaluation.sum())
    result: dict[str, Any] = {
        "metric_scope": "image_consistency_not_absolute_accuracy",
        "roi_pixels": roi_pixels,
        "visible_pixels": visible_pixels,
        "evaluated_pixels": evaluated_pixels,
        "visible_pixel_pct": 100.0 * visible_pixels / max(roi_pixels, 1),
        "min_evaluated_pixels": min_evaluated_pixels,
    }
    if evaluated_pixels < min_evaluated_pixels:
        result.update(
            {
                "image_consistency_status": "insufficient_rendered_support",
                "mae_rgb_0_255": None,
                "rmse_rgb_0_255": None,
                "psnr_db": None,
                "ssim": None,
                "gradient_correlation": None,
            }
        )
        return result
    difference = observed[evaluation] - rendered[evaluation]
    mae = float(np.mean(np.abs(difference)) * 255.0)
    rmse_unit = float(np.sqrt(np.mean(difference * difference)))
    result.update(
        {
            "image_consistency_status": "ok",
            "mae_rgb_0_255": mae,
            "rmse_rgb_0_255": rmse_unit * 255.0,
            "psnr_db": None if rmse_unit <= 0 else float(20.0 * math.log10(1.0 / rmse_unit)),
            "ssim": masked_ssim(observed, rendered, valid),
            "gradient_correlation": gradient_correlation(observed, rendered, valid),
        }
    )
    return result


def save_visuals(
    output_dir: Path,
    scene_name: str,
    model_name: str,
    image_name: str,
    observed: np.ndarray,
    rendered: np.ndarray,
    mask: np.ndarray,
) -> None:
    stem = Path(image_name).stem
    prefix = output_dir / "visuals" / scene_name / model_name
    prefix.mkdir(parents=True, exist_ok=True)
    rendered_u8 = np.clip(rendered * 255.0 + 0.5, 0, 255).astype(np.uint8)
    observed_u8 = np.clip(observed * 255.0 + 0.5, 0, 255).astype(np.uint8)
    error = np.mean(np.abs(observed - rendered), axis=2)
    error_u8 = np.clip(error * 4.0 * 255.0, 0, 255).astype(np.uint8)
    heat = np.zeros((*error.shape, 3), dtype=np.uint8)
    heat[:, :, 0] = error_u8
    heat[:, :, 1] = np.clip(255 - np.abs(error_u8.astype(np.int16) - 128) * 2, 0, 255)
    heat[:, :, 2] = 255 - error_u8
    rendered_u8[~mask] = 0
    heat[~mask] = 0
    Image.fromarray(rendered_u8, "RGB").save(prefix / f"{stem}_render.png")
    Image.fromarray(heat, "RGB").save(prefix / f"{stem}_error_x4.png")
    overlay = (0.55 * observed_u8 + 0.45 * rendered_u8).astype(np.uint8)
    overlay[~mask] = observed_u8[~mask]
    Image.fromarray(overlay, "RGB").save(prefix / f"{stem}_overlay.png")


def resolve_path(base_dir: Path, value: str | os.PathLike[str]) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def choose_device(requested: str) -> str:
    if requested == "cuda":
        if torch is None:
            raise RuntimeError(
                "--device cuda requires PyTorch. Install a CUDA build from pytorch.org."
            )
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested but torch.cuda.is_available() is false")
        return "cuda"
    if requested == "cpu":
        return "cpu"
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def scaled_render_geometry(
    pose: ImagePose,
    uv_original: np.ndarray,
    bbox_original: tuple[float, float, float, float],
    max_side: int,
) -> tuple[np.ndarray, int, int, tuple[int, int, int, int], float]:
    scale = min(1.0, float(max_side) / max(pose.camera.width, pose.camera.height))
    width = max(1, int(round(pose.camera.width * scale)))
    height = max(1, int(round(pose.camera.height * scale)))
    uv = uv_original * scale
    x0, y0, x1, y1 = bbox_original
    roi = (
        max(0, int(math.floor(x0 * scale))),
        max(0, int(math.floor(y0 * scale))),
        min(width, int(math.ceil(x1 * scale))),
        min(height, int(math.ceil(y1 * scale))),
    )
    return uv, width, height, roi, scale


def render_model(
    data: ModelData,
    representation: str,
    uv: np.ndarray,
    z: np.ndarray,
    valid: np.ndarray,
    width: int,
    height: int,
    roi: tuple[int, int, int, int],
    device: str,
    point_radius: int,
    point_chunk: int,
    pair_budget: int,
) -> tuple[np.ndarray, np.ndarray]:
    if data.colors is None:
        raise ValueError("Image consistency requires red/green/blue vertex properties")
    if representation == "mesh":
        if data.faces is None:
            raise ValueError("representation=mesh but the PLY has no faces")
        if device == "cuda":
            return rasterize_mesh_torch(
                uv,
                z,
                valid,
                data.faces,
                data.colors,
                width,
                height,
                roi,
                pair_budget,
                device,
            )
        return rasterize_mesh_numpy(
            uv,
            z,
            valid,
            data.faces,
            data.colors,
            width,
            height,
            roi,
            pair_budget,
        )
    if device == "cuda":
        return rasterize_points_torch(
            uv,
            z,
            valid,
            data.colors,
            width,
            height,
            roi,
            point_radius,
            point_chunk,
            device,
        )
    return rasterize_points_numpy(
        uv,
        z,
        valid,
        data.colors,
        width,
        height,
        roi,
        point_radius,
        point_chunk,
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def numeric_mean(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [
        float(row[field])
        for row in rows
        if row.get(field) is not None and math.isfinite(float(row[field]))
    ]
    return None if not values else float(np.mean(values))


def summarise_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((str(row["scene"]), str(row["model"])), []).append(row)
    summary: list[dict[str, Any]] = []
    averaged = [
        "coverage_pct",
        "largest_component_2d_pct",
        "visible_pixel_pct",
        "mae_rgb_0_255",
        "rmse_rgb_0_255",
        "psnr_db",
        "ssim",
        "gradient_correlation",
        "runtime_seconds",
    ]
    for (scene, model), group in sorted(groups.items()):
        item: dict[str, Any] = {
            "scene": scene,
            "model": model,
            "images": len(group),
            "representation": group[0].get("representation"),
            "metric_scope": "coverage_continuity_and_image_consistency_not_absolute_accuracy",
        }
        for field in averaged:
            item[f"mean_{field}"] = numeric_mean(group, field)
        item["total_evaluated_pixels"] = sum(int(row.get("evaluated_pixels") or 0) for row in group)
        summary.append(item)
    return summary


def summarise_methods(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row["model"]), []).append(row)
    fields = [
        "coverage_pct",
        "components_2d",
        "largest_component_2d_pct",
        "mesh_components",
        "largest_mesh_component_pct",
        "visible_pixel_pct",
        "mae_rgb_0_255",
        "rmse_rgb_0_255",
        "psnr_db",
        "ssim",
        "gradient_correlation",
        "runtime_seconds",
    ]
    output: list[dict[str, Any]] = []
    for model, group in sorted(groups.items()):
        item: dict[str, Any] = {
            "model": model,
            "scenes": len({str(row["scene"]) for row in group}),
            "views": len(group),
            "representation": group[0].get("representation"),
            "method_group": group[0].get("method_group", model),
            "metric_scope": "projected_coverage_continuity_and_image_consistency_not_absolute_accuracy",
        }
        for field in fields:
            values = np.asarray([
                float(row[field]) for row in group
                if row.get(field) is not None and math.isfinite(float(row[field]))
            ], dtype=np.float64)
            if values.size:
                item[f"mean_{field}"] = float(values.mean())
                item[f"median_{field}"] = float(np.median(values))
                item[f"std_{field}"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
                item[f"q25_{field}"] = float(np.percentile(values, 25))
                item[f"q75_{field}"] = float(np.percentile(values, 75))
            else:
                item[f"mean_{field}"] = None
                item[f"median_{field}"] = None
                item[f"std_{field}"] = None
                item[f"q25_{field}"] = None
                item[f"q75_{field}"] = None
        output.append(item)
    return output


def run_batch(config_path: Path, args: argparse.Namespace) -> Path:
    config_path = config_path.resolve()
    base_dir = config_path.parent
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output_dir = resolve_path(base_dir, config.get("output_dir", "evaluation_output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    requested_device = args.device or str(config.get("device", "auto"))
    device = choose_device(requested_device)
    grid_px = int(config.get("grid_px", 24))
    max_side = int(config.get("max_image_side", 1024))
    point_radius = int(config.get("point_radius", 1))
    point_chunk = int(config.get("point_chunk", 500_000))
    pair_budget = int(config.get("raster_pair_budget", 4_000_000))
    boundary_erode_px = int(config.get("boundary_erode_px", 2))
    min_evaluated_pixels = int(config.get("min_evaluated_pixels", 1000))
    save_images = bool(config.get("save_visuals", True))
    coverage_only = bool(config.get("coverage_only", False) or args.coverage_only)

    print(f"[setup] device={device} coverage_only={coverage_only} output={output_dir}")
    all_rows: list[dict[str, Any]] = []
    run_metadata: dict[str, Any] = {
        "metric_scope": "coverage_continuity_and_image_consistency_not_absolute_accuracy",
        "absolute_accuracy_available": False,
        "ground_truth_geometry_used": False,
        "image_consistency_warning": (
            "Image metrics are not geometric accuracy. If evaluated images contributed "
            "to vertex colours, metrics are in-sample."
        ),
        "device": device,
        "torch_version": None if torch is None else torch.__version__,
        "grid_px": grid_px,
        "max_image_side": max_side,
        "config": str(config_path),
    }

    for scene in config["scenes"]:
        scene_name = str(scene["name"])
        model_dir = resolve_path(base_dir, scene["colmap_model"])
        image_dir = resolve_path(base_dir, scene["image_dir"])
        poses = read_colmap_text_model(model_dir)
        image_names = list(scene.get("images") or sorted(poses))
        if args.limit_images is not None:
            image_names = image_names[: args.limit_images]
        print(f"[scene {scene_name}] images={len(image_names)} models={len(scene['models'])}")

        models: list[tuple[dict[str, Any], ModelData, int | None, float | None]] = []
        for model_spec in scene["models"]:
            model_path = resolve_path(base_dir, model_spec["path"])
            print(f"[load] {scene_name}/{model_spec['name']}: {model_path}")
            started = time.perf_counter()
            data = read_model_file(model_path, str(model_spec.get("source_type", "auto")))
            transform_matrix, transform_source = load_model_transform(model_spec, base_dir)
            data = apply_model_transform(data, transform_matrix)
            model_spec = dict(model_spec)
            model_spec["transform_source"] = transform_source
            model_spec["transform_scale"] = float(np.cbrt(abs(np.linalg.det(transform_matrix[:3, :3]))))
            representation = str(model_spec.get("representation", "auto"))
            if representation == "auto":
                representation = "mesh" if data.faces is not None else "points"
                model_spec = dict(model_spec)
                model_spec["representation"] = representation
            if representation not in {"points", "mesh"}:
                raise ValueError("representation must be auto, points, or mesh")
            mesh_components, largest_mesh_component_pct = mesh_component_statistics(
                data.faces if representation == "mesh" else None,
                data.vertex_count,
            )
            print(
                f"[load] vertices={data.vertex_count:,} faces={data.face_count:,} "
                f"time={time.perf_counter() - started:.2f}s"
            )
            models.append(
                (model_spec, data, mesh_components, largest_mesh_component_pct)
            )

        for image_name in image_names:
            if image_name not in poses:
                raise ValueError(f"Image {image_name!r} is not registered in {model_dir}")
            pose = poses[image_name]
            bbox, roi_confidence = resolve_roi(
                scene, image_name, pose.camera, base_dir
            )
            image_path = image_dir / image_name
            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            for model_spec, data, mesh_components, largest_mesh_pct in models:
                model_name = str(model_spec["name"])
                representation = str(model_spec["representation"])
                print(f"[evaluate] {scene_name}/{image_name}/{model_name}")
                started = time.perf_counter()
                uv_original, z, valid = project_vertices(data.vertices, pose)
                if representation == "mesh":
                    if data.faces is None:
                        raise ValueError(f"{model_name}: mesh representation has no faces")
                    coverage_mask = rasterize_faces_coverage(
                        uv_original, valid, data.faces, bbox, grid_px
                    )
                else:
                    coverage_mask = rasterize_points_coverage(
                        uv_original, valid, bbox, grid_px
                    )
                coverage_pct, components_2d, largest_2d_pct = mask_statistics(
                    coverage_mask
                )
                row: dict[str, Any] = {
                    "scene": scene_name,
                    "image": image_name,
                    "model": model_name,
                    "method_group": model_spec.get("method_group", model_name),
                    "branch": model_spec.get("branch"),
                    "representation": representation,
                    "transform_source": model_spec.get("transform_source", "identity"),
                    "transform_scale": model_spec.get("transform_scale", 1.0),
                    "vertex_count": data.vertex_count,
                    "face_count": data.face_count if data.face_count else None,
                    "grid_px": grid_px,
                    "coverage_pct": coverage_pct,
                    "components_2d": components_2d,
                    "largest_component_2d_pct": largest_2d_pct,
                    "mesh_components": mesh_components,
                    "largest_mesh_component_pct": largest_mesh_pct,
                    "roi_x0": bbox[0],
                    "roi_y0": bbox[1],
                    "roi_x1": bbox[2],
                    "roi_y1": bbox[3],
                    "roi_confidence": roi_confidence,
                    "metric_scope": "coverage_continuity_only",
                    "absolute_accuracy": None,
                    "model_path": str(resolve_path(base_dir, model_spec["path"])),
                }

                if not coverage_only:
                    if data.colors is None:
                        row["image_consistency_status"] = "unavailable_no_vertex_rgb"
                    else:
                        uv, width, height, roi, scale = scaled_render_geometry(
                            pose, uv_original, bbox, max_side
                        )
                        render, render_mask = render_model(
                            data,
                            representation,
                            uv,
                            z,
                            valid,
                            width,
                            height,
                            roi,
                            device,
                            int(model_spec.get("point_radius", point_radius)),
                            point_chunk,
                            pair_budget,
                        )
                        resampling = getattr(Image, "Resampling", Image).BILINEAR
                        observed_image = Image.open(image_path).convert("RGB")
                        observed_image = observed_image.resize((width, height), resampling)
                        observed = np.asarray(observed_image, dtype=np.float32) / 255.0
                        roi_mask = np.zeros((height, width), dtype=bool)
                        roi_mask[roi[1] : roi[3], roi[0] : roi[2]] = True
                        metrics = image_consistency_metrics(
                            observed,
                            render,
                            render_mask,
                            roi_mask,
                            0 if representation == "points" else boundary_erode_px,
                            min_evaluated_pixels,
                        )
                        if representation == "points":
                            metrics["ssim"] = None
                            metrics["gradient_correlation"] = None
                            metrics["structural_metric_status"] = (
                                "not_reported_for_disconnected_point_splats"
                            )
                        row.update(metrics)
                        row["boundary_erode_px"] = (
                            0 if representation == "points" else boundary_erode_px
                        )
                        row["image_consistency_is_held_out"] = bool(
                            scene.get("images_are_held_out", False)
                        )
                        row["render_scale"] = scale
                        row["render_width"] = width
                        row["render_height"] = height
                        if save_images:
                            save_visuals(
                                output_dir,
                                scene_name,
                                model_name,
                                image_name,
                                observed,
                                render,
                                render_mask & roi_mask,
                            )
                row["runtime_seconds"] = time.perf_counter() - started
                all_rows.append(row)
                print(
                    f"[result] coverage={coverage_pct:.3f}% "
                    f"image_scope={row.get('image_consistency_status', 'skipped')} "
                    f"time={row['runtime_seconds']:.2f}s"
                )

    summary = summarise_rows(all_rows)
    method_summary = summarise_methods(all_rows)
    write_csv(output_dir / "per_view_metrics.csv", all_rows)
    write_csv(output_dir / "summary_metrics.csv", summary)
    write_csv(output_dir / "method_summary_metrics.csv", method_summary)
    report = {
        "metadata": run_metadata,
        "summary": summary,
        "method_summary": method_summary,
        "per_view": all_rows,
    }
    (output_dir / "evaluation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[done] wrote {output_dir}")
    return output_dir


def example_config() -> dict[str, Any]:
    return {
        "output_dir": "evaluation_output",
        "device": "auto",
        "grid_px": 24,
        "max_image_side": 1024,
        "point_radius": 1,
        "point_chunk": 500000,
        "raster_pair_budget": 4000000,
        "boundary_erode_px": 2,
        "min_evaluated_pixels": 1000,
        "save_visuals": True,
        "scenes": [
            {
                "name": "scene_name",
                "colmap_model": "path/to/colmap_text_model",
                "image_dir": "path/to/images",
                "images": ["registered_image.jpg"],
                "images_are_held_out": False,
                "roi": {
                    "type": "yolo_dir",
                    "path": "path/to/yolo_labels",
                    "class_id": 0,
                },
                "models": [
                    {
                        "name": "point_method",
                        "path": "path/to/coloured_points.ply",
                        "representation": "points",
                        "point_radius": 1,
                    },
                    {
                        "name": "mesh_method",
                        "path": "path/to/coloured_mesh.ply",
                        "representation": "mesh",
                    },
                ],
            }
        ],
    }


def self_test(device_request: str) -> None:
    device = choose_device(device_request)
    width, height = 64, 48
    vertices = np.asarray(
        [[-0.8, -0.6, 2.0], [0.8, -0.6, 2.0], [0.0, 0.8, 2.0]],
        dtype=np.float64,
    )
    colors = np.asarray([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    faces = np.asarray([[0, 1, 2]], dtype=np.int32)
    camera = Camera(1, "PINHOLE", width, height, np.asarray([45, 45, 32, 24]))
    pose = ImagePose(1, "synthetic.png", camera, np.eye(3), np.zeros(3))
    uv, z, valid = project_vertices(vertices, pose)
    data = ModelData(vertices, colors, faces, 3, 1)
    render, mask = render_model(
        data,
        "mesh",
        uv,
        z,
        valid,
        width,
        height,
        (0, 0, width, height),
        device,
        1,
        1000,
        100000,
    )
    metrics = image_consistency_metrics(
        render,
        render,
        mask,
        np.ones_like(mask),
        boundary_erode_px=0,
        min_evaluated_pixels=1,
    )
    if int(mask.sum()) <= 0 or (metrics["rmse_rgb_0_255"] or 0.0) > 1e-6:
        raise RuntimeError(f"Self-test failed: {metrics}")
    print(
        json.dumps(
            {
                "self_test": "passed",
                "device": device,
                "rendered_pixels": int(mask.sum()),
                "metrics": metrics,
            },
            indent=2,
        )
    )


def main() -> None:
    args = parse_args()
    if args.write_example_config:
        path = args.write_example_config.resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(example_config(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Wrote {path}")
        return
    if args.self_test:
        self_test(args.device or "auto")
        return
    if args.config is None:
        raise SystemExit("--config is required unless --write-example-config or --self-test is used")
    run_batch(args.config, args)


if __name__ == "__main__":
    main()
