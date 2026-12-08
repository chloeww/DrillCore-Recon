#!/usr/bin/env python3
"""
Register independent VGGT anchor-window clouds into one COLMAP frame.

This is the missing "turn evaluation into registration" step from the sparse
toolkit.  For each middle-anchor window, it reads the full-scene COLMAP sparse
model, extracts the anchor image's 2D observations with triangulated 3D points,
samples VGGT anchor_points at the same pixels, then robustly estimates:

    COLMAP_xyz ~= scale * R @ VGGT_anchor_xyz + t

Each local sparse/relaxed window cloud is exported in COLMAP coordinates.  This
avoids chaining window-to-window SIFT transforms, so XY drift does not accumulate.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from collections import namedtuple
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from PIL import Image


ImageRec = namedtuple("ImageRec", ["id", "qvec", "tvec", "camera_id", "name", "xys", "point3D_ids"])
Point3D = namedtuple("Point3D", ["id", "xyz", "rgb", "error"])


def read_next_bytes(fid, num_bytes: int, format_char_sequence: str, endian_character: str = "<"):
    data = fid.read(num_bytes)
    return struct.unpack(endian_character + format_char_sequence, data)


def read_images_binary(path: Path) -> dict[int, ImageRec]:
    images = {}
    with path.open("rb") as fid:
        num_reg_images = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_reg_images):
            props = read_next_bytes(fid, 64, "idddddddi")
            image_id = props[0]
            qvec = np.array(props[1:5], dtype=np.float64)
            tvec = np.array(props[5:8], dtype=np.float64)
            camera_id = props[8]
            name = ""
            current_char = read_next_bytes(fid, 1, "c")[0]
            while current_char != b"\x00":
                name += current_char.decode("utf-8")
                current_char = read_next_bytes(fid, 1, "c")[0]
            num_points2d = read_next_bytes(fid, 8, "Q")[0]
            vals = read_next_bytes(fid, 24 * num_points2d, "ddq" * num_points2d)
            xys = np.column_stack([vals[0::3], vals[1::3]]).astype(np.float64)
            point3d_ids = np.array(vals[2::3], dtype=np.int64)
            images[image_id] = ImageRec(image_id, qvec, tvec, camera_id, name, xys, point3d_ids)
    return images


def read_points3d_binary(path: Path) -> dict[int, Point3D]:
    points = {}
    with path.open("rb") as fid:
        num_points = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_points):
            props = read_next_bytes(fid, 43, "QdddBBBd")
            point_id = props[0]
            xyz = np.array(props[1:4], dtype=np.float64)
            rgb = np.array(props[4:7], dtype=np.uint8)
            error = float(props[7])
            track_len = read_next_bytes(fid, 8, "Q")[0]
            fid.read(8 * track_len)
            points[point_id] = Point3D(point_id, xyz, rgb, error)
    return points


def read_images_text(path: Path) -> dict[int, ImageRec]:
    images = {}
    with path.open("r", encoding="utf-8") as fid:
        lines = [line.strip() for line in fid if line.strip() and not line.startswith("#")]
    i = 0
    while i < len(lines):
        elems = lines[i].split()
        image_id = int(elems[0])
        qvec = np.array([float(x) for x in elems[1:5]], dtype=np.float64)
        tvec = np.array([float(x) for x in elems[5:8]], dtype=np.float64)
        camera_id = int(elems[8])
        name = elems[9]
        vals = np.array([float(x) for x in lines[i + 1].split()], dtype=np.float64)
        if vals.size:
            vals = vals.reshape(-1, 3)
            xys = vals[:, :2]
            point3d_ids = vals[:, 2].astype(np.int64)
        else:
            xys = np.empty((0, 2), dtype=np.float64)
            point3d_ids = np.empty((0,), dtype=np.int64)
        images[image_id] = ImageRec(image_id, qvec, tvec, camera_id, name, xys, point3d_ids)
        i += 2
    return images


def read_points3d_text(path: Path) -> dict[int, Point3D]:
    points = {}
    with path.open("r", encoding="utf-8") as fid:
        for line in fid:
            if not line.strip() or line.startswith("#"):
                continue
            elems = line.split()
            point_id = int(elems[0])
            xyz = np.array([float(elems[1]), float(elems[2]), float(elems[3])], dtype=np.float64)
            rgb = np.array([int(elems[4]), int(elems[5]), int(elems[6])], dtype=np.uint8)
            error = float(elems[7])
            points[point_id] = Point3D(point_id, xyz, rgb, error)
    return points


def find_model_dir(base: Path) -> Path:
    candidates = [base, base / "0", base / "sparse" / "0", base / "sparse"]
    for candidate in candidates:
        if (candidate / "images.bin").exists() or (candidate / "images.txt").exists():
            return candidate
    raise FileNotFoundError(f"No COLMAP images.bin/images.txt found under {base}")


def read_colmap_model(base: Path):
    model_dir = find_model_dir(base)
    if (model_dir / "images.bin").exists():
        images = read_images_binary(model_dir / "images.bin")
    else:
        images = read_images_text(model_dir / "images.txt")

    if (model_dir / "points3D.bin").exists():
        points = read_points3d_binary(model_dir / "points3D.bin")
    elif (model_dir / "points3D.txt").exists():
        points = read_points3d_text(model_dir / "points3D.txt")
    else:
        points = {}
    return model_dir, images, points


def basename_no_prefix(name: str) -> str:
    base = Path(name).name
    parts = base.split("_", 1)
    if len(parts) == 2 and parts[0].isdigit():
        return parts[1]
    return base


def find_anchor_record(images: dict[int, ImageRec], anchor_name: str) -> Optional[ImageRec]:
    anchor_base = Path(anchor_name).name
    for rec in images.values():
        rec_base = Path(rec.name).name
        if rec_base == anchor_base or basename_no_prefix(rec_base) == anchor_base:
            return rec
    return None


def find_anchor_path(anchor_name: str, image_dir: Optional[Path]) -> Optional[Path]:
    path = Path(anchor_name)
    if path.exists():
        return path
    if image_dir is None:
        return None
    candidate = image_dir / Path(anchor_name).name
    if candidate.exists():
        return candidate
    matches = list(image_dir.rglob(Path(anchor_name).name))
    return matches[0] if matches else None


def extract_colmap_support(rec: ImageRec, points3d: dict[int, Point3D]):
    valid = rec.point3D_ids != -1
    pixels = rec.xys[valid].astype(np.float64)
    ids = rec.point3D_ids[valid]
    keep_pixels = []
    keep_points = []
    keep_colors = []
    for pixel, point_id in zip(pixels, ids):
        point = points3d.get(int(point_id))
        if point is None:
            continue
        keep_pixels.append(pixel)
        keep_points.append(point.xyz)
        keep_colors.append(point.rgb)
    if not keep_pixels:
        return (
            np.empty((0, 2), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.uint8),
        )
    return (
        np.asarray(keep_pixels, dtype=np.float64),
        np.asarray(keep_points, dtype=np.float64),
        np.asarray(keep_colors, dtype=np.uint8),
    )


def load_scalar_map(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    return arr.astype(np.float32)


def sample_bilinear(arr: np.ndarray, xy: np.ndarray):
    h, w = arr.shape[:2]
    x = xy[:, 0].astype(np.float64)
    y = xy[:, 1].astype(np.float64)
    valid = (x >= 0) & (y >= 0) & (x <= w - 1) & (y <= h - 1)

    x0 = np.floor(np.clip(x, 0, w - 1)).astype(np.int64)
    y0 = np.floor(np.clip(y, 0, h - 1)).astype(np.int64)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    wx = (x - x0).reshape(-1, 1)
    wy = (y - y0).reshape(-1, 1)

    if arr.ndim == 2:
        a = arr[..., None]
    else:
        a = arr
    v00 = a[y0, x0]
    v10 = a[y0, x1]
    v01 = a[y1, x0]
    v11 = a[y1, x1]
    out = (1 - wx) * (1 - wy) * v00 + wx * (1 - wy) * v10 + (1 - wx) * wy * v01 + wx * wy * v11
    finite = np.isfinite(out).all(axis=1)
    if arr.ndim == 2:
        out = out[:, 0]
    return out.astype(np.float64), (valid & finite)


def umeyama_sim3(src: np.ndarray, dst: np.ndarray, w: Optional[np.ndarray], with_scale: bool):
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = src.shape[0]
    if n < 3:
        raise ValueError("Need at least 3 correspondences")
    if w is None:
        w = np.ones(n, dtype=np.float64)
    w = np.maximum(np.asarray(w, dtype=np.float64), 1e-12)
    w = w / np.sum(w)

    mu_src = np.sum(src * w[:, None], axis=0)
    mu_dst = np.sum(dst * w[:, None], axis=0)
    xs = src - mu_src
    xd = dst - mu_dst
    cov = (xd * w[:, None]).T @ xs
    u, d, vt = np.linalg.svd(cov)
    sign = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        sign[-1, -1] = -1
    rotation = u @ sign @ vt
    if with_scale:
        var_src = np.sum(w * np.sum(xs * xs, axis=1))
        scale = float(np.sum(d * np.diag(sign)) / max(var_src, 1e-12))
    else:
        scale = 1.0
    translation = mu_dst - scale * (rotation @ mu_src)
    return rotation, scale, translation


def apply_sim3(points: np.ndarray, rotation: np.ndarray, scale: float, translation: np.ndarray) -> np.ndarray:
    flat = points.reshape(-1, 3).astype(np.float64)
    out = scale * (flat @ rotation.T) + translation[None, :]
    return out.reshape(points.shape).astype(np.float32)


def robust_umeyama(src: np.ndarray, dst: np.ndarray, weights: np.ndarray, with_scale: bool, rounds: int = 5):
    keep = np.ones(src.shape[0], dtype=bool)
    rotation = np.eye(3)
    scale = 1.0
    translation = np.zeros(3)
    for _ in range(rounds):
        rotation, scale, translation = umeyama_sim3(src[keep], dst[keep], weights[keep], with_scale)
        pred = apply_sim3(src, rotation, scale, translation)
        resid = np.linalg.norm(pred - dst, axis=1)
        active = resid[keep]
        cutoff = max(float(np.percentile(active, 80)), float(np.percentile(active, 50)) * 2.5, 1e-8)
        new_keep = resid <= cutoff
        if new_keep.sum() < max(12, int(0.25 * src.shape[0])):
            break
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep

    pred = apply_sim3(src, rotation, scale, translation)
    resid = np.linalg.norm(pred - dst, axis=1)
    info = {
        "num_corr_total": int(src.shape[0]),
        "num_corr_inlier": int(keep.sum()),
        "rmse_all": float(np.sqrt(np.mean(resid * resid))),
        "rmse_inlier": float(np.sqrt(np.mean(resid[keep] * resid[keep]))) if keep.any() else float("nan"),
        "median": float(np.percentile(resid, 50)),
        "p90": float(np.percentile(resid, 90)),
        "p95": float(np.percentile(resid, 95)),
        "scale": float(scale),
    }
    return rotation, scale, translation, keep, info


def robust_extent(points: np.ndarray) -> float:
    if len(points) < 2:
        return 1.0
    lo = np.percentile(points, 5, axis=0)
    hi = np.percentile(points, 95, axis=0)
    return float(np.linalg.norm(hi - lo) + 1e-12)


def load_window_cloud(sparse_dir: Path, window_id: str, use_relaxed: bool):
    wdir = sparse_dir / window_id
    prefix = "relaxed" if use_relaxed and (wdir / "relaxed_points.npy").exists() else "support"
    points = np.load(wdir / f"{prefix}_points.npy").astype(np.float32)
    color_path = wdir / f"{prefix}_colors.npy"
    if color_path.exists():
        colors = np.load(color_path).astype(np.uint8)
    else:
        colors = np.full((len(points), 3), 220, dtype=np.uint8)
    pixel_path = wdir / f"{prefix}_pixels.npy"
    if pixel_path.exists():
        pixels = np.load(pixel_path).astype(np.float32)
    else:
        pixels = np.empty((0, 2), dtype=np.float32)
    return points, colors, pixels, prefix


def sample_dense_anchor_cloud(
    anchor_points: np.ndarray,
    anchor_conf: np.ndarray,
    anchor_rgb_path: Path,
    stride: int,
    conf_quantile: float,
    border: int,
    max_points: int,
    seed: int,
    sample_mode: str,
):
    h, w = anchor_points.shape[:2]
    rng = np.random.default_rng(seed)
    rgb = np.asarray(Image.open(anchor_rgb_path).convert("RGB"))
    if rgb.shape[:2] != (h, w):
        rgb = np.asarray(Image.fromarray(rgb).resize((w, h), Image.BILINEAR))

    stride = max(1, stride)
    y_starts = np.arange(max(0, border), max(0, h - border), stride, dtype=np.int64)
    x_starts = np.arange(max(0, border), max(0, w - border), stride, dtype=np.int64)
    xx, yy = np.meshgrid(x_starts, y_starts)
    y = yy.reshape(-1)
    x = xx.reshape(-1)
    if sample_mode == "jittered_grid":
        y_jit = rng.integers(0, stride, size=len(y))
        x_jit = rng.integers(0, stride, size=len(x))
        y = np.minimum(y + y_jit, max(0, h - border - 1))
        x = np.minimum(x + x_jit, max(0, w - border - 1))

    finite = (
        np.isfinite(anchor_points[y, x]).all(axis=1)
        & np.isfinite(anchor_conf[y, x])
    )
    if finite.sum() == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.uint8),
            np.empty((0, 2), dtype=np.float32),
            "dense_anchor",
        )

    conf_values = anchor_conf[y[finite], x[finite]]
    conf_thr = float(np.quantile(conf_values, np.clip(conf_quantile, 0.0, 1.0)))
    keep = finite & (anchor_conf[y, x] >= conf_thr)
    idx = np.flatnonzero(keep)

    if max_points > 0 and len(idx) > max_points:
        idx = rng.choice(idx, size=max_points, replace=False)
        idx = np.sort(idx)

    y = y[idx]
    x = x[idx]
    points = anchor_points[y, x].astype(np.float32)
    colors = rgb[y, x].astype(np.uint8)
    pixels = np.column_stack([x, y]).astype(np.float32)
    kind = f"dense_anchor_{sample_mode}_s{stride}"
    return points, colors, pixels, kind


def normalize_pixels_xy(xy: np.ndarray, width: int, height: int) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float64)
    out = np.empty_like(xy, dtype=np.float64)
    out[:, 0] = (xy[:, 0] - (width - 1) * 0.5) / max(width * 0.5, 1.0)
    out[:, 1] = (xy[:, 1] - (height - 1) * 0.5) / max(height * 0.5, 1.0)
    return out


def fit_affine_residual_field(
    pixels_xy: np.ndarray,
    residual_xyz: np.ndarray,
    weights: np.ndarray,
    width: int,
    height: int,
):
    uv = normalize_pixels_xy(pixels_xy, width, height)
    design = np.column_stack([np.ones(len(uv)), uv])
    ww = np.sqrt(np.maximum(weights, 1e-12))[:, None]
    lhs = design * ww
    rhs = residual_xyz * ww
    coeff, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
    pred = design @ coeff
    err = np.linalg.norm(pred - residual_xyz, axis=1)
    return coeff, {
        "affine_residual_fit_rmse": float(np.sqrt(np.mean(err * err))),
        "affine_residual_fit_median": float(np.percentile(err, 50)),
        "affine_residual_fit_p90": float(np.percentile(err, 90)),
    }


def apply_affine_residual_field(
    points_xyz: np.ndarray,
    pixels_xy: np.ndarray,
    coeff: np.ndarray,
    width: int,
    height: int,
    strength: float,
    max_norm: float,
):
    if len(pixels_xy) != len(points_xyz):
        raise ValueError(f"pixel/point count mismatch: {len(pixels_xy)} vs {len(points_xyz)}")
    uv = normalize_pixels_xy(pixels_xy, width, height)
    design = np.column_stack([np.ones(len(uv)), uv])
    correction = design @ coeff
    norms = np.linalg.norm(correction, axis=1)
    if max_norm > 0:
        scale = np.minimum(1.0, max_norm / np.maximum(norms, 1e-12))
        correction = correction * scale[:, None]
        norms = np.linalg.norm(correction, axis=1)
    correction = correction * float(strength)
    return (points_xyz.astype(np.float64) + correction).astype(np.float32), {
        "affine_correction_mean": float(np.mean(norms)) if len(norms) else 0.0,
        "affine_correction_p50": float(np.percentile(norms, 50)) if len(norms) else 0.0,
        "affine_correction_p95": float(np.percentile(norms, 95)) if len(norms) else 0.0,
        "affine_correction_max": float(np.max(norms)) if len(norms) else 0.0,
        "affine_correction_max_allowed": float(max_norm),
    }


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.uint8)
    with path.open("w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for point, color in zip(points, colors):
            f.write(
                f"{point[0]:.7f} {point[1]:.7f} {point[2]:.7f} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )


def pca_frame(points: np.ndarray):
    if len(points) < 3:
        return np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    pts = points.astype(np.float64)
    finite = np.isfinite(pts).all(axis=1)
    pts = pts[finite]
    center = np.median(pts, axis=0)
    centered = pts - center
    cov = (centered.T @ centered) / max(len(centered) - 1, 1)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    return center, vecs, np.sqrt(np.maximum(vals, 0))


def pca_align_points(points: np.ndarray):
    if len(points) < 3:
        return points.astype(np.float32), {
            "center": [0.0, 0.0, 0.0],
            "axes": np.eye(3).tolist(),
            "sigmas": [0.0, 0.0, 0.0],
        }
    center, vecs, sigmas = pca_frame(points)
    aligned = (points.astype(np.float64) - center) @ vecs
    return aligned.astype(np.float32), {
        "center": center.tolist(),
        "axes": vecs.tolist(),
        "sigmas": sigmas.tolist(),
    }


def rotation_matrix_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12 or abs(angle_rad) < 1e-12:
        return np.eye(3)
    axis = axis / norm
    x, y, z = axis
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=np.float64,
    )


def regularize_window_normal(
    points: np.ndarray,
    target_normal: np.ndarray,
    strength: float,
    max_angle_deg: float,
):
    if len(points) < 3:
        return points, {
            "normal_regularization_applied": False,
            "normal_regularization_reason": "too_few_points",
        }

    center, axes, _ = pca_frame(points)
    source_normal = axes[:, 2]
    target = np.asarray(target_normal, dtype=np.float64)
    target = target / max(float(np.linalg.norm(target)), 1e-12)
    if float(source_normal @ target) < 0:
        source_normal = -source_normal

    dot = float(np.clip(source_normal @ target, -1.0, 1.0))
    angle = math.acos(dot)
    if angle < 1e-10:
        return points, {
            "normal_regularization_applied": True,
            "normal_angle_before_deg": 0.0,
            "normal_angle_applied_deg": 0.0,
        }

    max_angle = math.radians(max(0.0, max_angle_deg))
    apply_angle = min(angle, max_angle) * float(np.clip(strength, 0.0, 1.0))
    axis = np.cross(source_normal, target)
    R = rotation_matrix_axis_angle(axis, apply_angle)
    out = ((points.astype(np.float64) - center) @ R.T) + center
    after_normal = R @ source_normal
    after_angle = math.degrees(math.acos(float(np.clip(after_normal @ target, -1.0, 1.0))))
    return out.astype(np.float32), {
        "normal_regularization_applied": True,
        "normal_angle_before_deg": float(math.degrees(angle)),
        "normal_angle_applied_deg": float(math.degrees(apply_angle)),
        "normal_angle_after_deg": float(after_angle),
    }


def uniform_plane_grid(points: np.ndarray, colors: np.ndarray, pca_info: dict, grid_size: int):
    if len(points) == 0 or grid_size <= 0:
        return points, colors, {"uniform_grid_enabled": False}

    center = np.asarray(pca_info["center"], dtype=np.float64)
    axes = np.asarray(pca_info["axes"], dtype=np.float64)
    local = (points.astype(np.float64) - center) @ axes
    xy = local[:, :2]
    finite = np.isfinite(local).all(axis=1)
    xy = xy[finite]
    local = local[finite]
    colors_f = colors[finite]
    if len(local) == 0:
        return points[:0], colors[:0], {"uniform_grid_enabled": True, "num_uniform_points": 0}

    lo = np.percentile(xy, 1, axis=0)
    hi = np.percentile(xy, 99, axis=0)
    span = np.maximum(hi - lo, 1e-12)
    cell = float(np.max(span) / max(grid_size, 1))
    ij = np.floor((xy - lo) / max(cell, 1e-12)).astype(np.int64)
    keep = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] <= grid_size) & (ij[:, 1] <= grid_size)
    ij = ij[keep]
    local = local[keep]
    colors_f = colors_f[keep]
    keys = ij[:, 0] * (grid_size + 2) + ij[:, 1]

    order = np.argsort(keys)
    keys = keys[order]
    local = local[order]
    colors_f = colors_f[order]

    split = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1, len(keys)]
    out_local = []
    out_colors = []
    for a, b in zip(split[:-1], split[1:]):
        chunk = local[a:b]
        cchunk = colors_f[a:b].astype(np.float64)
        out_local.append(np.median(chunk, axis=0))
        out_colors.append(np.clip(np.mean(cchunk, axis=0), 0, 255))

    out_local = np.asarray(out_local, dtype=np.float64)
    out_colors = np.asarray(out_colors, dtype=np.uint8)
    out_points = out_local @ axes.T + center
    info = {
        "uniform_grid_enabled": True,
        "uniform_grid_size": int(grid_size),
        "uniform_cell_size": float(cell),
        "num_uniform_points": int(len(out_points)),
        "num_input_points": int(len(points)),
    }
    return out_points.astype(np.float32), out_colors, info


def process_window(row, args, images, points3d):
    window_id = str(row["window_id"])
    anchor_name = str(row["anchor_image"])
    rec = find_anchor_record(images, anchor_name)
    if rec is None:
        raise RuntimeError(f"anchor image not registered in COLMAP: {anchor_name}")

    colmap_pixels_orig, colmap_points, _ = extract_colmap_support(rec, points3d)
    if len(colmap_pixels_orig) < args.min_corr:
        raise RuntimeError(f"too few COLMAP anchor support points: {len(colmap_pixels_orig)}")

    anchor_dir = args.vggt_dir / window_id
    anchor_points = np.load(anchor_dir / "anchor_points.npy").astype(np.float32)
    anchor_conf = load_scalar_map(anchor_dir / "anchor_conf.npy")
    anchor_rgb = anchor_dir / "anchor_rgb.png"
    h, w = anchor_points.shape[:2]

    image_path = find_anchor_path(anchor_name, args.image_dir)
    if image_path is not None:
        with Image.open(image_path) as im:
            orig_w, orig_h = im.size
    else:
        orig_w, orig_h = w, h

    xy_anchor = colmap_pixels_orig.copy()
    xy_anchor[:, 0] *= float(w) / max(float(orig_w), 1.0)
    xy_anchor[:, 1] *= float(h) / max(float(orig_h), 1.0)

    vggt_corr, valid_pts = sample_bilinear(anchor_points, xy_anchor)
    conf_corr, valid_conf = sample_bilinear(anchor_conf, xy_anchor)
    finite = valid_pts & valid_conf & np.isfinite(colmap_points).all(axis=1) & np.isfinite(conf_corr)
    if finite.sum() < args.min_corr:
        raise RuntimeError(f"too few finite pixel-lift correspondences: {int(finite.sum())}")

    conf_values = conf_corr[finite]
    conf_thr = float(np.quantile(conf_values, args.conf_quantile)) if len(conf_values) else math.inf
    finite &= conf_corr >= conf_thr
    src = vggt_corr[finite]
    dst = colmap_points[finite]
    xy_used = xy_anchor[finite]
    weights = np.maximum(conf_corr[finite], 0.0).astype(np.float64)
    weights = weights / max(float(np.nanmedian(weights)), 1e-12)
    weights = np.clip(weights, 0.05, 20.0)

    if len(src) > args.max_corr:
        rng = np.random.default_rng(args.seed + int(row.get("window_index", 0)))
        idx = rng.choice(len(src), size=args.max_corr, replace=False)
        src, dst, xy_used, weights = src[idx], dst[idx], xy_used[idx], weights[idx]

    if len(src) < args.min_corr:
        raise RuntimeError(f"too few correspondences after confidence filter: {len(src)}")

    rotation, scale, translation, inliers, fit = robust_umeyama(
        src,
        dst,
        weights,
        with_scale=(not args.no_scale),
        rounds=args.robust_rounds,
    )
    extent = robust_extent(dst)
    rmse_frac = fit["rmse_inlier"] / extent if np.isfinite(fit["rmse_inlier"]) else math.inf
    fit["rmse_frac_inlier"] = float(rmse_frac)
    fit["colmap_anchor_extent"] = float(extent)
    fit["conf_threshold"] = float(conf_thr)

    if fit["num_corr_inlier"] < args.min_inliers:
        raise RuntimeError(f"too few robust inliers: {fit['num_corr_inlier']} < {args.min_inliers}")
    if args.max_rmse_frac > 0 and rmse_frac > args.max_rmse_frac:
        raise RuntimeError(f"anchor RMSE fraction too high: {rmse_frac:.5f} > {args.max_rmse_frac}")
    if not args.no_scale and not (args.min_scale <= scale <= args.max_scale):
        raise RuntimeError(f"scale out of range: {scale:.6g} not in [{args.min_scale}, {args.max_scale}]")

    if args.cloud_source == "dense_anchor":
        local_points, local_colors, local_pixels, cloud_kind = sample_dense_anchor_cloud(
            anchor_points=anchor_points,
            anchor_conf=anchor_conf,
            anchor_rgb_path=anchor_rgb,
            stride=args.dense_stride,
            conf_quantile=args.dense_conf_quantile,
            border=args.dense_border,
            max_points=args.dense_max_points_per_window,
            seed=args.seed + int(row.get("window_index", 0)),
            sample_mode=args.dense_sample_mode,
        )
    else:
        local_points, local_colors, local_pixels, cloud_kind = load_window_cloud(args.sparse_dir, window_id, args.use_relaxed)
    global_points = apply_sim3(local_points, rotation, scale, translation)
    correction_info = {
        "affine_residual_correction": False,
    }
    if args.affine_residual_correction:
        if len(local_pixels) != len(local_points):
            correction_info["affine_residual_correction_reason"] = "missing_or_mismatched_pixels"
        elif inliers.sum() < args.min_inliers:
            correction_info["affine_residual_correction_reason"] = "too_few_inliers"
        else:
            pred_corr = apply_sim3(src, rotation, scale, translation)
            residual = dst - pred_corr
            coeff, fit_info = fit_affine_residual_field(
                xy_used[inliers],
                residual[inliers],
                weights[inliers],
                width=w,
                height=h,
            )
            max_corr = float(args.max_affine_correction_frac) * extent
            global_points, apply_info = apply_affine_residual_field(
                global_points,
                local_pixels,
                coeff,
                width=w,
                height=h,
                strength=args.affine_correction_strength,
                max_norm=max_corr,
            )
            correction_info = {
                "affine_residual_correction": True,
                "affine_correction_strength": float(args.affine_correction_strength),
                "affine_coefficients": coeff.tolist(),
                **fit_info,
                **apply_info,
            }

    out_w = args.out_dir / window_id
    out_w.mkdir(parents=True, exist_ok=True)
    write_ply(out_w / f"{window_id}_colmap_registered_{cloud_kind}.ply", global_points, local_colors)

    return {
        "window_id": window_id,
        "anchor_image": anchor_name,
        "colmap_record_name": rec.name,
        "accepted": True,
        "cloud_kind": cloud_kind,
        "num_colmap_support": int(len(colmap_pixels_orig)),
        "num_cloud_points": int(len(global_points)),
        "original_image_size": [int(orig_w), int(orig_h)],
        "anchor_prediction_size": [int(w), int(h)],
        "scale": float(scale),
        "rotation": rotation.tolist(),
        "translation": translation.tolist(),
        **correction_info,
        **fit,
    }, global_points, local_colors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows_csv", required=True, type=Path)
    parser.add_argument("--vggt_dir", required=True, type=Path)
    parser.add_argument(
        "--sparse_dir",
        type=Path,
        default=None,
        help="Required only when --cloud_source sparse; dense-anchor registration does not use it",
    )
    parser.add_argument("--colmap_model", required=True, type=Path, help="Full-scene COLMAP sparse model dir or parent")
    parser.add_argument("--image_dir", type=Path, default=None, help="Original image directory for pixel scaling")
    parser.add_argument("--out_dir", required=True, type=Path)

    parser.add_argument("--cloud_source", choices=["sparse", "dense_anchor"], default="sparse")
    parser.add_argument("--use_relaxed", action="store_true", help="Export relaxed_points instead of support_points")
    parser.add_argument("--dense_stride", type=int, default=4)
    parser.add_argument("--dense_sample_mode", choices=["grid", "jittered_grid"], default="grid")
    parser.add_argument("--dense_conf_quantile", type=float, default=0.35)
    parser.add_argument("--dense_border", type=int, default=6)
    parser.add_argument("--dense_max_points_per_window", type=int, default=25000)
    parser.add_argument("--no_scale", action="store_true", help="Estimate SE(3) only; default is full Sim(3)")
    parser.add_argument("--conf_quantile", type=float, default=0.25)
    parser.add_argument("--min_corr", type=int, default=30)
    parser.add_argument("--min_inliers", type=int, default=20)
    parser.add_argument("--max_corr", type=int, default=30000)
    parser.add_argument("--robust_rounds", type=int, default=5)
    parser.add_argument("--max_rmse_frac", type=float, default=0.08, help="0 disables this rejection")
    parser.add_argument("--min_scale", type=float, default=1e-5)
    parser.add_argument("--max_scale", type=float, default=1e5)
    parser.add_argument("--affine_residual_correction", action="store_true")
    parser.add_argument("--affine_correction_strength", type=float, default=1.0)
    parser.add_argument("--max_affine_correction_frac", type=float, default=0.035)
    parser.add_argument("--regularize_window_normals", action="store_true")
    parser.add_argument("--normal_regularization_strength", type=float, default=0.85)
    parser.add_argument("--max_normal_rotation_deg", type=float, default=8.0)
    parser.add_argument("--export_uniform_grid", action="store_true")
    parser.add_argument("--uniform_grid_size", type=int, default=420)
    parser.add_argument("--minimal_outputs", action="store_true", help="Skip diagnostic PNG generation")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if args.cloud_source == "sparse" and args.sparse_dir is None:
        parser.error("--sparse_dir is required when --cloud_source sparse")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_dir, images, points3d = read_colmap_model(args.colmap_model)
    df = pd.read_csv(args.windows_csv)

    all_points = []
    all_colors = []
    records = []
    accepted_payloads = []
    for _, row in df.iterrows():
        window_id = str(row["window_id"])
        try:
            rec, points, colors = process_window(row, args, images, points3d)
            rec_idx = len(records)
            records.append(rec)
            all_points.append(points)
            all_colors.append(colors)
            accepted_payloads.append((rec_idx, points, colors))
            print(
                f"[ok] {window_id}: corr={rec['num_corr_inlier']}/{rec['num_corr_total']} "
                f"rmse_frac={rec['rmse_frac_inlier']:.4f} scale={rec['scale']:.6g}"
            )
        except Exception as exc:
            records.append({"window_id": window_id, "accepted": False, "failure_reason": str(exc)})
            print(f"[reject] {window_id}: {exc}")

    if all_points:
        pts = np.concatenate(all_points, axis=0)
        cols = np.concatenate(all_colors, axis=0)
    else:
        pts = np.empty((0, 3), dtype=np.float32)
        cols = np.empty((0, 3), dtype=np.uint8)

    normal_regularization_info = {"enabled": False}
    if args.regularize_window_normals and accepted_payloads and len(pts) >= 3:
        _, raw_pca = pca_align_points(pts)
        target_normal = np.asarray(raw_pca["axes"], dtype=np.float64)[:, 2]
        all_points = []
        all_colors = []
        normal_infos = []
        for rec_idx, points, colors in accepted_payloads:
            rec = records[rec_idx]
            refined_points, ninfo = regularize_window_normal(
                points,
                target_normal=target_normal,
                strength=args.normal_regularization_strength,
                max_angle_deg=args.max_normal_rotation_deg,
            )
            rec.update(ninfo)
            normal_infos.append(ninfo)
            all_points.append(refined_points)
            all_colors.append(colors)
            out_w = args.out_dir / rec["window_id"]
            write_ply(out_w / f"{rec['window_id']}_colmap_registered_{rec['cloud_kind']}.ply", refined_points, colors)

        pts = np.concatenate(all_points, axis=0)
        cols = np.concatenate(all_colors, axis=0)
        normal_regularization_info = {
            "enabled": True,
            "target_normal": target_normal.tolist(),
            "strength": float(args.normal_regularization_strength),
            "max_normal_rotation_deg": float(args.max_normal_rotation_deg),
            "mean_applied_deg": float(np.mean([x.get("normal_angle_applied_deg", 0.0) for x in normal_infos])),
            "max_applied_deg": float(np.max([x.get("normal_angle_applied_deg", 0.0) for x in normal_infos])),
        }

    write_ply(args.out_dir / "all_windows_colmap_registered.ply", pts, cols)
    pts_pca, pca_info = pca_align_points(pts)
    uniform_info = {"uniform_grid_enabled": False}
    if args.export_uniform_grid:
        pts_uniform, cols_uniform, uniform_info = uniform_plane_grid(
            pts,
            cols,
            pca_info=pca_info,
            grid_size=args.uniform_grid_size,
        )
        write_ply(args.out_dir / "all_windows_colmap_registered_uniform.ply", pts_uniform, cols_uniform)

    report = {
        "colmap_model_dir": str(model_dir),
        "num_colmap_images": int(len(images)),
        "num_colmap_points": int(len(points3d)),
        "params": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "num_windows": int(len(records)),
        "num_accepted": int(sum(1 for r in records if r.get("accepted"))),
        "normal_regularization": normal_regularization_info,
        "pca_alignment": pca_info,
        "uniform_grid": uniform_info,
        "windows": records,
    }
    with (args.out_dir / "colmap_registered_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    pd.DataFrame(records).to_csv(args.out_dir / "colmap_registered_summary.csv", index=False)

    print(f"[done] accepted={report['num_accepted']}/{report['num_windows']}")
    print(f"[out] {args.out_dir}")


if __name__ == "__main__":
    main()
