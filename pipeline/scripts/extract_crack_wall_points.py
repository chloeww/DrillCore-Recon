#!/usr/bin/env python3
"""
Extract crack/wall candidate points from original VGGT anchor point maps.

This is deliberately separate from height-field fusion.  It goes back to each
window's anchor_points/anchor_conf/anchor_rgb, detects dark + high-3D-gradient
crack candidates in anchor image space, registers those points with the same
window transform used for the kept registration, and then keeps only candidates
near the current crackline mask with meaningful height deviation from the thin
surface.

The output is a point cloud diagnostic, not a closed crack-wall mesh.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from scipy import ndimage as scipy_ndimage
except ImportError:
    scipy_ndimage = None


def write_ply_points(path: Path, points: np.ndarray, colors: np.ndarray):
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
        for p, c in zip(points, colors):
            f.write(
                f"{p[0]:.7f} {p[1]:.7f} {p[2]:.7f} "
                f"{int(c[0])} {int(c[1])} {int(c[2])}\n"
            )


def read_ply_vertices(path: Path):
    with path.open("r", encoding="utf-8") as f:
        n_vertices = None
        in_vertex = False
        for line in f:
            line = line.strip()
            if line.startswith("element vertex"):
                n_vertices = int(line.split()[-1])
                in_vertex = True
                continue
            if line.startswith("element ") and not line.startswith("element vertex"):
                in_vertex = False
            if line == "end_header":
                break
        if n_vertices is None:
            raise ValueError(f"No vertex count in {path}")
        data = np.loadtxt(f, dtype=np.float32, max_rows=n_vertices)
    if data.ndim == 1:
        data = data[None, :]
    points = data[:, :3].astype(np.float32)
    colors = np.clip(data[:, 3:6], 0, 255).astype(np.uint8) if data.shape[1] >= 6 else np.full((len(points), 3), 220, dtype=np.uint8)
    return points, colors


def pca_frame(points: np.ndarray):
    pts = points[np.isfinite(points).all(axis=1)].astype(np.float64)
    center = np.median(pts, axis=0)
    centered = pts - center
    cov = centered.T @ centered / max(len(centered) - 1, 1)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    return center, vecs, np.sqrt(np.maximum(vals, 0))


def rotation_matrix_axis_angle(axis: np.ndarray, angle_rad: float):
    axis = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12 or abs(angle_rad) < 1e-12:
        return np.eye(3, dtype=np.float64)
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


def normal_regularization_transform(points: np.ndarray, target_normal: np.ndarray, strength: float, max_angle_deg: float):
    if len(points) < 3:
        return np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64), {"applied": False}
    center, axes, _ = pca_frame(points)
    source_normal = axes[:, 2]
    target = np.asarray(target_normal, dtype=np.float64)
    target = target / max(float(np.linalg.norm(target)), 1e-12)
    if float(source_normal @ target) < 0:
        source_normal = -source_normal
    dot = float(np.clip(source_normal @ target, -1.0, 1.0))
    angle = math.acos(dot)
    max_angle = math.radians(max(0.0, max_angle_deg))
    apply_angle = min(angle, max_angle) * float(np.clip(strength, 0.0, 1.0))
    R = rotation_matrix_axis_angle(np.cross(source_normal, target), apply_angle)
    return center, R, {
        "applied": True,
        "angle_before_deg": float(math.degrees(angle)),
        "angle_applied_deg": float(math.degrees(apply_angle)),
    }


def apply_normal_transform(points: np.ndarray, center: np.ndarray, rotation: np.ndarray):
    return (((points.astype(np.float64) - center) @ rotation.T) + center).astype(np.float32)


def normalize_pixels_xy(xy: np.ndarray, width: int, height: int):
    xy = np.asarray(xy, dtype=np.float64)
    out = np.empty_like(xy, dtype=np.float64)
    out[:, 0] = (xy[:, 0] - (width - 1) * 0.5) / max(width * 0.5, 1.0)
    out[:, 1] = (xy[:, 1] - (height - 1) * 0.5) / max(height * 0.5, 1.0)
    return out


def apply_affine_residual(points_xyz: np.ndarray, pixels_xy: np.ndarray, coeff: np.ndarray, width: int, height: int, strength: float, max_norm: float):
    uv = normalize_pixels_xy(pixels_xy, width, height)
    design = np.column_stack([np.ones(len(uv)), uv])
    correction = design @ coeff
    norms = np.linalg.norm(correction, axis=1)
    if max_norm > 0:
        scale = np.minimum(1.0, max_norm / np.maximum(norms, 1e-12))
        correction = correction * scale[:, None]
    correction = correction * float(strength)
    return (points_xyz.astype(np.float64) + correction).astype(np.float32)


def transform_points(local_points: np.ndarray, pixels_xy: np.ndarray, rec: dict):
    rotation = np.asarray(rec["rotation"], dtype=np.float64)
    translation = np.asarray(rec["translation"], dtype=np.float64)
    scale = float(rec["scale"])
    out = scale * (local_points.astype(np.float64) @ rotation.T) + translation[None, :]
    coeff = rec.get("affine_coefficients")
    if coeff is not None:
        coeff = np.asarray(coeff, dtype=np.float64)
        w, h = rec["anchor_prediction_size"]
        max_norm = float(rec.get("affine_correction_max_allowed", 0.0))
        strength = float(rec.get("affine_correction_strength", 1.0))
        out = apply_affine_residual(out, pixels_xy, coeff, int(w), int(h), strength, max_norm)
    return out.astype(np.float32)


def sample_dense_anchor_cloud(anchor_points, anchor_conf, rgb, stride, conf_quantile, border, max_points, seed, sample_mode):
    h, w = anchor_points.shape[:2]
    rng = np.random.default_rng(seed)
    stride = max(1, int(stride))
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
    finite = np.isfinite(anchor_points[y, x]).all(axis=1) & np.isfinite(anchor_conf[y, x])
    if finite.sum() == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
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
    pixels = np.column_stack([x, y]).astype(np.float32)
    return points, pixels


def binary_dilate(mask: np.ndarray, radius: int):
    mask = np.asarray(mask, dtype=bool)
    radius = max(0, int(radius))
    if radius <= 0 or not np.any(mask):
        return mask.copy()
    out = mask.copy()
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            src_y0 = max(0, -dy)
            src_y1 = min(mask.shape[0], mask.shape[0] - dy)
            src_x0 = max(0, -dx)
            src_x1 = min(mask.shape[1], mask.shape[1] - dx)
            dst_y0 = src_y0 + dy
            dst_y1 = src_y1 + dy
            dst_x0 = src_x0 + dx
            dst_x1 = src_x1 + dx
            out[dst_y0:dst_y1, dst_x0:dst_x1] |= mask[src_y0:src_y1, src_x0:src_x1]
    return out


def connected_components(mask: np.ndarray):
    mask = np.asarray(mask, dtype=bool)
    if scipy_ndimage is not None:
        structure = np.ones((3, 3), dtype=np.uint8)
        scipy_labels, count = scipy_ndimage.label(mask, structure=structure)
        objects = scipy_ndimage.find_objects(scipy_labels, max_label=count)
        sizes = np.bincount(
            scipy_labels.ravel(), minlength=int(count) + 1
        )
        # Preserve the original contract: background=-1, components=0..N-1.
        labels = scipy_labels.astype(np.int32, copy=False) - 1
        components = []
        for scipy_label, slices in enumerate(objects, start=1):
            if slices is None:
                continue
            y_slice, x_slice = slices
            components.append(
                {
                    "label": scipy_label - 1,
                    "size": int(sizes[scipy_label]),
                    "span": int(
                        max(
                            y_slice.stop - y_slice.start,
                            x_slice.stop - x_slice.start,
                        )
                    ),
                }
            )
        return labels, components

    labels = np.full(mask.shape, -1, dtype=np.int32)
    components = []
    label = 0
    h, w = mask.shape
    for y0, x0 in zip(*np.nonzero(mask)):
        if labels[y0, x0] >= 0:
            continue
        stack = [(int(y0), int(x0))]
        labels[y0, x0] = label
        ys = []
        xs = []
        while stack:
            y, x = stack.pop()
            ys.append(y)
            xs.append(x)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    yy = y + dy
                    xx = x + dx
                    if yy < 0 or yy >= h or xx < 0 or xx >= w:
                        continue
                    if not mask[yy, xx] or labels[yy, xx] >= 0:
                        continue
                    labels[yy, xx] = label
                    stack.append((yy, xx))
        ys_arr = np.asarray(ys)
        xs_arr = np.asarray(xs)
        components.append(
            {
                "label": label,
                "size": int(len(ys)),
                "span": int(max(ys_arr.max() - ys_arr.min() + 1, xs_arr.max() - xs_arr.min() + 1)),
            }
        )
        label += 1
    return labels, components


def filter_components(mask: np.ndarray, min_cells: int, min_span: int):
    if not np.any(mask):
        return mask.copy(), {"num_components_input": 0, "num_components_kept": 0, "cells_input": 0, "cells_kept": 0}
    labels, comps = connected_components(mask)
    keep_labels = [c["label"] for c in comps if c["size"] >= min_cells or c["span"] >= min_span]
    keep = np.isin(labels, np.asarray(keep_labels, dtype=np.int32)) if keep_labels else np.zeros_like(mask, dtype=bool)
    return keep, {
        "component_backend": (
            "scipy_ndimage" if scipy_ndimage is not None else "python_fallback"
        ),
        "num_components_input": int(len(comps)),
        "num_components_kept": int(len(keep_labels)),
        "cells_input": int(mask.sum()),
        "cells_kept": int(keep.sum()),
    }


def neighbor_max_3d_diff(points: np.ndarray, finite: np.ndarray):
    grad = np.zeros(points.shape[:2], dtype=np.float32)
    h, w = grad.shape
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        src_y0 = max(0, -dy)
        src_y1 = min(h, h - dy)
        src_x0 = max(0, -dx)
        src_x1 = min(w, w - dx)
        dst_y0 = src_y0 + dy
        dst_y1 = src_y1 + dy
        dst_x0 = src_x0 + dx
        dst_x1 = src_x1 + dx
        src = points[src_y0:src_y1, src_x0:src_x1]
        dst = points[dst_y0:dst_y1, dst_x0:dst_x1]
        ok = finite[src_y0:src_y1, src_x0:src_x1] & finite[dst_y0:dst_y1, dst_x0:dst_x1]
        diff = np.zeros_like(ok, dtype=np.float32)
        diff[ok] = np.linalg.norm(src[ok] - dst[ok], axis=1)
        grad[dst_y0:dst_y1, dst_x0:dst_x1] = np.maximum(grad[dst_y0:dst_y1, dst_x0:dst_x1], diff)
    return grad


def candidate_pixels(anchor_points, anchor_conf, rgb, args):
    h, w = anchor_conf.shape
    if rgb.shape[:2] != (h, w):
        rgb = np.asarray(Image.fromarray(rgb).resize((w, h), Image.BILINEAR))
    finite = np.isfinite(anchor_points).all(axis=2) & np.isfinite(anchor_conf)
    if finite.sum() == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8), {}
    conf_thr = float(np.quantile(anchor_conf[finite], np.clip(args.anchor_conf_quantile, 0.0, 1.0)))
    conf_ok = finite & (anchor_conf >= conf_thr)
    gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)
    dark_pct = float(np.percentile(gray[conf_ok], np.clip(args.anchor_dark_percentile, 0.0, 100.0))) if np.any(conf_ok) else 80.0
    dark_cut = min(float(args.anchor_dark_threshold), dark_pct) if args.anchor_dark_threshold > 0 else dark_pct
    dark = conf_ok & (gray <= dark_cut)
    grad = neighbor_max_3d_diff(anchor_points, finite)
    grad_values = grad[conf_ok & (grad > 0)]
    grad_thr = float(np.percentile(grad_values, np.clip(args.anchor_gradient_percentile, 0.0, 100.0))) if len(grad_values) else 0.0
    strong_grad_thr = float(np.percentile(grad_values, np.clip(args.anchor_strong_gradient_percentile, 0.0, 100.0))) if len(grad_values) else 0.0
    candidate = (dark & (grad >= grad_thr)) | ((gray <= dark_cut * 0.72) & conf_ok & (grad >= grad_thr * 0.65)) | (dark & (grad >= strong_grad_thr))
    candidate, comp_info = filter_components(candidate, args.anchor_min_component_cells, args.anchor_min_component_span)
    candidate = binary_dilate(candidate, args.anchor_candidate_dilate) & conf_ok
    y, x = np.nonzero(candidate)
    if len(y) == 0:
        info = {
            "conf_thr": conf_thr,
            "dark_cut": dark_cut,
            "grad_thr": grad_thr,
            "strong_grad_thr": strong_grad_thr,
            **comp_info,
            "num_candidate_pixels": 0,
        }
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8), info
    if args.max_candidates_per_window > 0 and len(y) > args.max_candidates_per_window:
        order = np.argsort(grad[y, x])[::-1]
        order = np.sort(order[: args.max_candidates_per_window])
        y = y[order]
        x = x[order]
    pixels = np.column_stack([x, y]).astype(np.float32)
    points = anchor_points[y, x].astype(np.float32)
    colors = rgb[y, x].astype(np.uint8)
    info = {
        "conf_thr": conf_thr,
        "dark_cut": dark_cut,
        "grad_thr": grad_thr,
        "strong_grad_thr": strong_grad_thr,
        **comp_info,
        "num_candidate_pixels": int(len(points)),
    }
    return pixels, points, colors, info


def voxel_downsample(points: np.ndarray, colors: np.ndarray, extra: dict, voxel_size: float):
    if len(points) == 0 or voxel_size <= 0:
        return points, colors, extra
    keys = np.floor(points.astype(np.float64) / float(voxel_size)).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    idx = np.sort(idx)
    out_extra = {k: np.asarray(v)[idx] for k, v in extra.items()}
    return points[idx], colors[idx], out_extra


def load_windows_csv(path: Path):
    rows = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows[row["window_id"]] = row
    return rows


def load_thin_surface(thin_dir: Path):
    report = json.loads((thin_dir / "fused_heightfield_report.json").read_text(encoding="utf-8"))
    center = np.asarray(report["pca"]["center"], dtype=np.float64)
    axes = np.asarray(report["pca"]["axes"], dtype=np.float64)
    lo = np.asarray(report["grid"]["bounds_lo"], dtype=np.float64)
    cell = float(report["grid"]["cell_size"])
    grid_h = int(report["grid"]["grid_h"])
    grid_w = int(report["grid"]["grid_w"])
    points, _ = read_ply_vertices(thin_dir / "thin_surface_points.ply")
    local = (points.astype(np.float64) - center) @ axes
    ij = np.floor((local[:, :2] - lo) / cell).astype(np.int64)
    height = np.full((grid_h, grid_w), np.nan, dtype=np.float64)
    ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < grid_w) & (ij[:, 1] < grid_h)
    height[ij[ok, 1], ij[ok, 0]] = local[ok, 2]
    crack_path = thin_dir / "crack_mask.npy"
    if crack_path.exists():
        crack = np.asarray(np.load(crack_path), dtype=bool)
        if crack.shape != height.shape:
            raise ValueError(
                f"crack_mask.npy shape {crack.shape} does not match height grid {height.shape}"
            )
    else:
        crack = np.zeros_like(height, dtype=bool)
    return report, center, axes, lo, cell, height, crack


def residual_colors(delta: np.ndarray):
    delta = np.asarray(delta, dtype=np.float64)
    if len(delta) == 0:
        return np.empty((0, 3), dtype=np.uint8)
    scale = max(float(np.percentile(np.abs(delta), 95)), 1e-9)
    t = np.clip(delta / scale, -1.0, 1.0)
    colors = np.zeros((len(delta), 3), dtype=np.uint8)
    neg = t < 0
    pos = ~neg
    colors[neg, 2] = 255
    colors[neg, 1] = np.clip((1.0 + t[neg]) * 180, 0, 180).astype(np.uint8)
    colors[pos, 0] = 255
    colors[pos, 1] = np.clip((1.0 - t[pos]) * 180, 0, 180).astype(np.uint8)
    colors[:, 2] = np.where(pos, np.clip((1.0 - t) * 80, 0, 80), colors[:, 2]).astype(np.uint8)
    return colors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows_csv", required=True, type=Path)
    parser.add_argument("--vggt_dir", required=True, type=Path)
    parser.add_argument("--registered_dir", required=True, type=Path)
    parser.add_argument("--thin_dir", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--max_source_rmse_frac", type=float, default=0.02)
    parser.add_argument("--anchor_conf_quantile", type=float, default=0.12)
    parser.add_argument("--anchor_dark_percentile", type=float, default=16.0)
    parser.add_argument("--anchor_dark_threshold", type=float, default=105.0)
    parser.add_argument("--anchor_gradient_percentile", type=float, default=82.0)
    parser.add_argument("--anchor_strong_gradient_percentile", type=float, default=94.0)
    parser.add_argument("--anchor_min_component_cells", type=int, default=30)
    parser.add_argument("--anchor_min_component_span", type=int, default=14)
    parser.add_argument("--anchor_candidate_dilate", type=int, default=1)
    parser.add_argument("--max_candidates_per_window", type=int, default=6000)
    parser.add_argument("--crack_mask_dilate", type=int, default=2)
    parser.add_argument("--wall_min_abs_height_delta_frac", type=float, default=0.018)
    parser.add_argument("--wall_max_abs_height_delta_frac", type=float, default=0.45)
    parser.add_argument("--voxel_size", type=float, default=0.006)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    windows_csv = load_windows_csv(args.windows_csv)
    reg_report = json.loads((args.registered_dir / "colmap_registered_report.json").read_text(encoding="utf-8"))
    reg_params = reg_report["params"]
    target_normal = np.asarray(reg_report["normal_regularization"]["target_normal"], dtype=np.float64)
    normal_strength = float(reg_report["normal_regularization"]["strength"])
    normal_max_angle = float(reg_report["normal_regularization"]["max_normal_rotation_deg"])
    thin_report, thin_center, thin_axes, thin_lo, thin_cell, thin_height, crack_mask = load_thin_surface(args.thin_dir)
    crack_mask = binary_dilate(crack_mask, args.crack_mask_dilate)
    height_scale = float(thin_report["fusion"]["height_scale_p95_abs"])
    min_delta = max(height_scale * float(args.wall_min_abs_height_delta_frac), 1e-9)
    max_delta = max(height_scale * float(args.wall_max_abs_height_delta_frac), min_delta)

    all_candidate_points = []
    all_candidate_colors = []
    all_candidate_delta = []
    all_wall_points = []
    all_wall_rgb = []
    all_wall_delta = []
    summaries = []

    records = [r for r in reg_report["windows"] if r.get("accepted")]
    for rec in records:
        if args.max_source_rmse_frac is not None and float(rec.get("rmse_frac_inlier", 0.0)) > args.max_source_rmse_frac:
            continue
        wid = rec["window_id"]
        wdir = args.vggt_dir / wid
        anchor_points = np.load(wdir / "anchor_points.npy").astype(np.float32)
        anchor_conf = np.load(wdir / "anchor_conf.npy").astype(np.float32)
        rgb = np.asarray(Image.open(wdir / "anchor_rgb.png").convert("RGB"))
        if rgb.shape[:2] != anchor_points.shape[:2]:
            rgb = np.asarray(Image.fromarray(rgb).resize((anchor_points.shape[1], anchor_points.shape[0]), Image.BILINEAR))

        candidate_xy, candidate_local, candidate_rgb, cand_info = candidate_pixels(anchor_points, anchor_conf, rgb, args)
        if len(candidate_local) == 0:
            summaries.append({"window_id": wid, **cand_info, "num_near_global_crack": 0, "num_wall_points": 0})
            continue

        row = windows_csv.get(wid, {})
        window_index = int(row.get("window_index", int(wid.split("_W")[-1])))
        ref_points, ref_pixels = sample_dense_anchor_cloud(
            anchor_points,
            anchor_conf,
            rgb,
            stride=int(reg_params.get("dense_stride", 3)),
            conf_quantile=float(reg_params.get("dense_conf_quantile", 0.35)),
            border=int(reg_params.get("dense_border", 6)),
            max_points=int(reg_params.get("dense_max_points_per_window", 25000)),
            seed=int(reg_params.get("seed", 1234)) + window_index,
            sample_mode=str(reg_params.get("dense_sample_mode", "jittered_grid")),
        )
        ref_pre = transform_points(ref_points, ref_pixels, rec)
        norm_center, norm_rotation, norm_info = normal_regularization_transform(ref_pre, target_normal, normal_strength, normal_max_angle)

        candidate_pre = transform_points(candidate_local, candidate_xy, rec)
        candidate_global = apply_normal_transform(candidate_pre, norm_center, norm_rotation)
        local = (candidate_global.astype(np.float64) - thin_center) @ thin_axes
        ij = np.floor((local[:, :2] - thin_lo) / thin_cell).astype(np.int64)
        ok = (
            (ij[:, 0] >= 0)
            & (ij[:, 1] >= 0)
            & (ij[:, 0] < thin_height.shape[1])
            & (ij[:, 1] < thin_height.shape[0])
        )
        near = np.zeros(len(candidate_global), dtype=bool)
        surface_h = np.full(len(candidate_global), np.nan, dtype=np.float64)
        near[ok] = crack_mask[ij[ok, 1], ij[ok, 0]]
        surface_h[ok] = thin_height[ij[ok, 1], ij[ok, 0]]
        delta = local[:, 2] - surface_h
        finite_delta = np.isfinite(delta)
        near_crack = near & finite_delta
        wall = near_crack & (np.abs(delta) >= min_delta) & (np.abs(delta) <= max_delta)

        all_candidate_points.append(candidate_global[near_crack])
        all_candidate_colors.append(candidate_rgb[near_crack])
        all_candidate_delta.append(delta[near_crack])
        all_wall_points.append(candidate_global[wall])
        all_wall_rgb.append(candidate_rgb[wall])
        all_wall_delta.append(delta[wall])
        summaries.append(
            {
                "window_id": wid,
                **cand_info,
                "normal_regularization": norm_info,
                "num_near_global_crack": int(near_crack.sum()),
                "num_wall_points": int(wall.sum()),
                "delta_p50": float(np.percentile(delta[wall], 50)) if np.any(wall) else None,
                "delta_p95_abs": float(np.percentile(np.abs(delta[wall]), 95)) if np.any(wall) else None,
            }
        )

    candidate_points = np.concatenate(all_candidate_points, axis=0) if all_candidate_points else np.empty((0, 3), dtype=np.float32)
    candidate_colors = np.concatenate(all_candidate_colors, axis=0) if all_candidate_colors else np.empty((0, 3), dtype=np.uint8)
    candidate_delta = np.concatenate(all_candidate_delta, axis=0) if all_candidate_delta else np.empty((0,), dtype=np.float64)
    wall_points = np.concatenate(all_wall_points, axis=0) if all_wall_points else np.empty((0, 3), dtype=np.float32)
    wall_rgb = np.concatenate(all_wall_rgb, axis=0) if all_wall_rgb else np.empty((0, 3), dtype=np.uint8)
    wall_delta = np.concatenate(all_wall_delta, axis=0) if all_wall_delta else np.empty((0,), dtype=np.float64)

    write_ply_points(args.out_dir / "crack_candidate_points_rgb.ply", candidate_points, candidate_colors)
    write_ply_points(args.out_dir / "crack_candidate_points_delta.ply", candidate_points, residual_colors(candidate_delta))

    wall_extra = {"delta": wall_delta}
    wall_points_ds, wall_rgb_ds, wall_extra_ds = voxel_downsample(wall_points, wall_rgb, wall_extra, args.voxel_size)
    wall_delta_ds = wall_extra_ds["delta"]
    write_ply_points(args.out_dir / "crack_wall_deviation_points_rgb.ply", wall_points_ds, wall_rgb_ds)
    write_ply_points(args.out_dir / "crack_wall_deviation_points_delta.ply", wall_points_ds, residual_colors(wall_delta_ds))

    report = {
        "params": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "source_registered_dir": str(args.registered_dir),
        "source_thin_dir": str(args.thin_dir),
        "num_candidate_points_near_crack": int(len(candidate_points)),
        "num_wall_points_raw": int(len(wall_points)),
        "num_wall_points_downsampled": int(len(wall_points_ds)),
        "height_scale_p95_abs": float(height_scale),
        "min_abs_height_delta": float(min_delta),
        "max_abs_height_delta": float(max_delta),
        "wall_delta_p50": float(np.percentile(wall_delta, 50)) if len(wall_delta) else None,
        "wall_delta_p95_abs": float(np.percentile(np.abs(wall_delta), 95)) if len(wall_delta) else None,
        "windows": summaries,
    }
    with (args.out_dir / "crack_wall_points_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"[done] candidate_near_crack={len(candidate_points)} wall_raw={len(wall_points)} "
        f"wall_downsampled={len(wall_points_ds)}"
    )
    print(f"[out] {args.out_dir}")


if __name__ == "__main__":
    main()
