#!/usr/bin/env python3
"""Shared data iteration, bounds, and surface-net utilities for the TSDF step."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fuse_registered_windows_heightfield import read_ply_vertices


def iter_dense_views(dense_dir: Path):
    """Yield every dense-view record declared by the per-window manifests."""
    for window_dir in sorted(path for path in dense_dir.iterdir() if path.is_dir()):
        meta_path = window_dir / "dense_meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for view in meta.get("views", []):
            local_index = int(view["local_view_index"])
            prefix = f"view_{local_index:02d}"
            yield {
                "window_id": window_dir.name,
                "local_view_index": local_index,
                "image_name": str(view["image_name"]),
                "depth": window_dir / f"{prefix}_depth.npy",
                "conf": window_dir / f"{prefix}_conf.npy",
                "rgb": window_dir / f"{prefix}_rgb.png",
                "intrinsics": window_dir / f"{prefix}_intrinsics.npy",
            }


def depth_gradient_map(depth: np.ndarray) -> np.ndarray:
    """Central-difference depth-gradient magnitude used by an optional edge mode."""
    depth = depth.astype(np.float32)
    dx = np.zeros_like(depth, dtype=np.float32)
    dy = np.zeros_like(depth, dtype=np.float32)
    dx[:, 1:-1] = 0.5 * np.abs(depth[:, 2:] - depth[:, :-2])
    dx[:, 0] = np.abs(depth[:, 1] - depth[:, 0])
    dx[:, -1] = np.abs(depth[:, -1] - depth[:, -2])
    dy[1:-1, :] = 0.5 * np.abs(depth[2:, :] - depth[:-2, :])
    dy[0, :] = np.abs(depth[1, :] - depth[0, :])
    dy[-1, :] = np.abs(depth[-1, :] - depth[-2, :])
    gradient = np.sqrt(dx * dx + dy * dy)
    gradient[~np.isfinite(gradient)] = np.inf
    return gradient.astype(np.float32)


def build_bounds(bounds_ply: Path, pad: float, voxel_size: float):
    """Build a robust axis-aligned TSDF volume from an RGB point-cloud PLY."""
    points, _ = read_ply_vertices(bounds_ply)
    lo = np.percentile(points.astype(np.float64), 0.2, axis=0) - pad
    hi = np.percentile(points.astype(np.float64), 99.8, axis=0) + pad
    dims = np.ceil((hi - lo) / voxel_size).astype(np.int64) + 1
    hi = lo + dims.astype(np.float64) * voxel_size
    return lo.astype(np.float64), hi.astype(np.float64), dims


CORNER_OFFSETS = np.asarray(
    [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [1, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ],
    dtype=np.int64,
)

EDGE_PAIRS = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 3),
    (4, 5),
    (4, 6),
    (5, 7),
    (6, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
]


def extract_surface_nets(
    tsdf: np.ndarray,
    weight: np.ndarray,
    color: np.ndarray,
    origin: np.ndarray,
    voxel_size: float,
    min_weight: float,
    min_valid_corners: int,
):
    """Extract one vertex per supported zero-crossing cell and connect cells."""
    valid = weight >= min_weight
    corner_tsdf = [
        tsdf[
            offset[0] : tsdf.shape[0] - 1 + offset[0],
            offset[1] : tsdf.shape[1] - 1 + offset[1],
            offset[2] : tsdf.shape[2] - 1 + offset[2],
        ]
        for offset in CORNER_OFFSETS
    ]
    corner_valid = [
        valid[
            offset[0] : valid.shape[0] - 1 + offset[0],
            offset[1] : valid.shape[1] - 1 + offset[1],
            offset[2] : valid.shape[2] - 1 + offset[2],
        ]
        for offset in CORNER_OFFSETS
    ]
    valid_count = np.zeros_like(corner_tsdf[0], dtype=np.int16)
    min_value = np.full_like(corner_tsdf[0], np.inf, dtype=np.float32)
    max_value = np.full_like(corner_tsdf[0], -np.inf, dtype=np.float32)
    for value, is_valid in zip(corner_tsdf, corner_valid):
        valid_count += is_valid.astype(np.int16)
        min_value = np.where(is_valid, np.minimum(min_value, value), min_value)
        max_value = np.where(is_valid, np.maximum(max_value, value), max_value)
    active = (
        (valid_count >= min_valid_corners)
        & (min_value <= 0.0)
        & (max_value >= 0.0)
    )
    active_indices = np.argwhere(active)
    if len(active_indices) == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.uint8),
            np.empty((0, 3), dtype=np.int64),
        )

    vertex_id = np.full(active.shape, -1, dtype=np.int64)
    points = []
    colors = []
    for output_index, cell in enumerate(active_indices):
        vertex_id[tuple(cell)] = output_index
        values = []
        valid_flags = []
        corner_colors = []
        positions = []
        for offset in CORNER_OFFSETS:
            ijk = cell + offset
            values.append(float(tsdf[tuple(ijk)]))
            valid_flags.append(bool(valid[tuple(ijk)]))
            corner_colors.append(color[tuple(ijk)])
            positions.append(origin + (ijk.astype(np.float64) + 0.5) * voxel_size)
        values = np.asarray(values, dtype=np.float64)
        valid_flags = np.asarray(valid_flags, dtype=bool)
        positions = np.asarray(positions, dtype=np.float64)
        corner_colors = np.asarray(corner_colors, dtype=np.float32)

        crossings = []
        for first, second in EDGE_PAIRS:
            if not (valid_flags[first] and valid_flags[second]):
                continue
            first_value = values[first]
            second_value = values[second]
            if (
                (first_value < 0.0 and second_value > 0.0)
                or (first_value > 0.0 and second_value < 0.0)
            ):
                fraction = first_value / (first_value - second_value)
                crossings.append(
                    positions[first] * (1.0 - fraction)
                    + positions[second] * fraction
                )
        if crossings:
            point = np.mean(np.asarray(crossings), axis=0)
        else:
            point = origin + (cell.astype(np.float64) + 1.0) * voxel_size
        rgb = (
            np.mean(corner_colors[valid_flags], axis=0)
            if np.any(valid_flags)
            else np.array([210, 210, 210], dtype=np.float32)
        )
        points.append(point)
        colors.append(np.clip(rgb, 0, 255))

    faces = []
    negative = tsdf < 0.0
    nx, ny, nz = tsdf.shape

    def add_face(ids):
        if min(ids) >= 0 and len(set(int(value) for value in ids)) == 4:
            faces.append([int(ids[0]), int(ids[1]), int(ids[2])])
            faces.append([int(ids[0]), int(ids[2]), int(ids[3])])

    edge = (
        valid[:-1, :, :]
        & valid[1:, :, :]
        & (negative[:-1, :, :] != negative[1:, :, :])
    )
    for i, j, k in np.argwhere(edge[:, 1 : ny - 1, 1 : nz - 1]):
        j += 1
        k += 1
        add_face(
            [
                vertex_id[i, j - 1, k - 1],
                vertex_id[i, j, k - 1],
                vertex_id[i, j, k],
                vertex_id[i, j - 1, k],
            ]
        )

    edge = (
        valid[:, :-1, :]
        & valid[:, 1:, :]
        & (negative[:, :-1, :] != negative[:, 1:, :])
    )
    for i, j, k in np.argwhere(edge[1 : nx - 1, :, 1 : nz - 1]):
        i += 1
        k += 1
        add_face(
            [
                vertex_id[i - 1, j, k - 1],
                vertex_id[i, j, k - 1],
                vertex_id[i, j, k],
                vertex_id[i - 1, j, k],
            ]
        )

    edge = (
        valid[:, :, :-1]
        & valid[:, :, 1:]
        & (negative[:, :, :-1] != negative[:, :, 1:])
    )
    for i, j, k in np.argwhere(edge[1 : nx - 1, 1 : ny - 1, :]):
        i += 1
        j += 1
        add_face(
            [
                vertex_id[i - 1, j - 1, k],
                vertex_id[i, j - 1, k],
                vertex_id[i, j, k],
                vertex_id[i - 1, j, k],
            ]
        )

    return (
        np.asarray(points, dtype=np.float32),
        np.asarray(colors, dtype=np.uint8),
        np.asarray(faces, dtype=np.int64),
    )


def filter_small_components(
    points: np.ndarray,
    colors: np.ndarray,
    faces: np.ndarray,
    min_faces: int,
):
    """Remove face-connected mesh components below the requested face count."""
    if len(faces) == 0 or min_faces <= 0:
        return points, colors, faces
    parent = np.arange(len(points), dtype=np.int64)

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first, second):
        first_root = find(int(first))
        second_root = find(int(second))
        if first_root != second_root:
            parent[second_root] = first_root

    for triangle in faces:
        union(triangle[0], triangle[1])
        union(triangle[1], triangle[2])
    face_roots = np.asarray(
        [find(int(triangle[0])) for triangle in faces], dtype=np.int64
    )
    unique_roots, counts = np.unique(face_roots, return_counts=True)
    kept_roots = {
        int(root)
        for root, count in zip(unique_roots, counts)
        if int(count) >= min_faces
    }
    keep_face = np.asarray(
        [int(root) in kept_roots for root in face_roots], dtype=bool
    )
    kept_faces = faces[keep_face]
    if len(kept_faces) == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.uint8),
            np.empty((0, 3), dtype=np.int64),
        )
    used_vertices = np.unique(kept_faces.reshape(-1))
    remap = np.full(len(points), -1, dtype=np.int64)
    remap[used_vertices] = np.arange(len(used_vertices), dtype=np.int64)
    return points[used_vertices], colors[used_vertices], remap[kept_faces]
