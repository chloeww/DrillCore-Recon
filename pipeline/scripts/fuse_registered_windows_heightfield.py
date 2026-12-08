#!/usr/bin/env python3
"""
Overlap-aware height-field fusion for registered VGGT windows.

Input is a directory produced by register_vggt_windows_to_colmap_support.py.
Each registered window has already been placed in one COLMAP/global frame.  This
script then fuses those overlapping local point clouds into a single uniform
2.5D surface:

1. Estimate a global PCA plane.
2. Project each window to that plane.
3. Aggregate each window inside grid cells with a robust per-window median.
4. Fuse overlapping window medians per grid cell.
5. Apply conservative confidence-aware smoothing on the height field.

This is aimed at reducing visual seams, uneven point density, and local
window-to-window surface tilt while avoiding another free-form registration pass.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def read_ply_vertices(path: Path):
    with path.open("r", encoding="utf-8") as f:
        n_vertices = None
        properties = []
        in_vertex = False
        for line in f:
            line = line.strip()
            if line.startswith("element vertex"):
                n_vertices = int(line.split()[-1])
                in_vertex = True
                continue
            if line.startswith("element ") and not line.startswith("element vertex"):
                in_vertex = False
            if in_vertex and line.startswith("property"):
                properties.append(line.split()[-1])
            if line == "end_header":
                break
        if n_vertices is None:
            raise ValueError(f"No vertex count in {path}")
        data = np.loadtxt(f, dtype=np.float32, max_rows=n_vertices)
    if data.ndim == 1:
        data = data[None, :]
    points = data[:, :3].astype(np.float32)
    if data.shape[1] >= 6:
        colors = np.clip(data[:, 3:6], 0, 255).astype(np.uint8)
    else:
        colors = np.full((len(points), 3), 220, dtype=np.uint8)
    return points, colors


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


def write_ply_mesh(path: Path, points: np.ndarray, colors: np.ndarray, faces: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.uint8)
    faces = np.asarray(faces, dtype=np.int64)
    with path.open("w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for p, c in zip(points, colors):
            f.write(
                f"{p[0]:.7f} {p[1]:.7f} {p[2]:.7f} "
                f"{int(c[0])} {int(c[1])} {int(c[2])}\n"
            )
        for a, b, c in faces:
            f.write(f"3 {int(a)} {int(b)} {int(c)}\n")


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


def weighted_median(values: np.ndarray, weights: np.ndarray):
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    order = np.argsort(values)
    values = values[order]
    weights = np.maximum(weights[order], 1e-12)
    cdf = np.cumsum(weights)
    cutoff = 0.5 * cdf[-1]
    return float(values[np.searchsorted(cdf, cutoff)])


def compute_quality_weight(rmse_frac, enabled: bool, ref_rmse: float, min_weight: float):
    if not enabled:
        return 1.0
    if rmse_frac is None or not np.isfinite(float(rmse_frac)):
        return 1.0
    ref = max(float(ref_rmse), 1e-9)
    weight = 1.0 / (1.0 + (float(rmse_frac) / ref) ** 2)
    return float(np.clip(weight, min_weight, 1.0))


def load_registered_windows(
    registered_dir: Path,
    max_source_rmse_frac,
    quality_weighting: bool,
    quality_ref_rmse_frac: float,
    min_quality_weight: float,
):
    report_path = registered_dir / "colmap_registered_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"Missing {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    windows = []
    skipped = []
    for rec in report.get("windows", []):
        if not rec.get("accepted"):
            continue
        rmse_frac = rec.get("rmse_frac_inlier")
        if max_source_rmse_frac is not None and rmse_frac is not None and float(rmse_frac) > max_source_rmse_frac:
            skipped.append(
                {
                    "window_id": rec.get("window_id"),
                    "reason": "rmse_frac_above_threshold",
                    "rmse_frac_inlier": float(rmse_frac),
                }
            )
            continue
        wid = rec["window_id"]
        kind = rec.get("cloud_kind", "relaxed")
        ply = registered_dir / wid / f"{wid}_colmap_registered_{kind}.ply"
        if not ply.exists():
            raise FileNotFoundError(f"Missing registered window PLY: {ply}")
        pts, colors = read_ply_vertices(ply)
        quality_weight = compute_quality_weight(
            rmse_frac,
            enabled=quality_weighting,
            ref_rmse=quality_ref_rmse_frac,
            min_weight=min_quality_weight,
        )
        windows.append(
            {
                "window_id": wid,
                "cloud_kind": kind,
                "points": pts,
                "colors": colors,
                "rmse_frac_inlier": None if rmse_frac is None else float(rmse_frac),
                "quality_weight": float(quality_weight),
            }
        )
    if not windows:
        raise RuntimeError(f"No accepted windows found in {registered_dir}")
    return report, windows, skipped


def make_window_cell_samples(
    local: np.ndarray,
    colors: np.ndarray,
    cell_ids: np.ndarray,
    min_cell_points: int,
    quality_weight: float,
):
    keep = cell_ids >= 0
    local = local[keep]
    colors = colors[keep]
    cell_ids = cell_ids[keep]
    if len(cell_ids) == 0:
        return []

    order = np.argsort(cell_ids)
    cell_ids = cell_ids[order]
    local = local[order]
    colors = colors[order]
    split = np.r_[0, np.flatnonzero(cell_ids[1:] != cell_ids[:-1]) + 1, len(cell_ids)]
    samples = []
    for a, b in zip(split[:-1], split[1:]):
        count = b - a
        if count < min_cell_points:
            continue
        chunk = local[a:b]
        cchunk = colors[a:b].astype(np.float64)
        samples.append(
            (
                int(cell_ids[a]),
                float(np.median(chunk[:, 2])),
                np.median(chunk[:, :2], axis=0),
                np.clip(np.mean(cchunk, axis=0), 0, 255),
                int(count),
                float(quality_weight),
            )
        )
    return samples


def fuse_cells(samples, grid_h: int, grid_w: int, min_window_count: int):
    if not samples:
        raise RuntimeError("No cell samples to fuse")
    samples = sorted(samples, key=lambda x: x[0])

    height = np.full((grid_h, grid_w), np.nan, dtype=np.float64)
    color = np.zeros((grid_h, grid_w, 3), dtype=np.float64)
    point_count = np.zeros((grid_h, grid_w), dtype=np.int32)
    window_count = np.zeros((grid_h, grid_w), dtype=np.int32)
    median_uv = np.zeros((grid_h, grid_w, 2), dtype=np.float64)
    height_spread = np.full((grid_h, grid_w), np.nan, dtype=np.float64)

    i = 0
    while i < len(samples):
        cid = samples[i][0]
        j = i + 1
        while j < len(samples) and samples[j][0] == cid:
            j += 1
        group = samples[i:j]
        if len(group) >= min_window_count:
            hvals = np.array([g[1] for g in group], dtype=np.float64)
            uvs = np.array([g[2] for g in group], dtype=np.float64)
            cols = np.array([g[3] for g in group], dtype=np.float64)
            counts = np.array([g[4] for g in group], dtype=np.float64)
            qualities = np.array([g[5] for g in group], dtype=np.float64)
            weight = np.sqrt(np.maximum(counts, 1.0)) * np.clip(qualities, 1e-6, 1.0)
            y = cid // grid_w
            x = cid - y * grid_w
            height[y, x] = weighted_median(hvals, weight)
            median_uv[y, x] = np.average(uvs, axis=0, weights=weight)
            color[y, x] = np.average(cols, axis=0, weights=weight)
            point_count[y, x] = int(np.sum(counts))
            window_count[y, x] = int(len(group))
            if len(group) > 1:
                height_spread[y, x] = float(np.percentile(hvals, 90) - np.percentile(hvals, 10))
            else:
                height_spread[y, x] = 0.0
        i = j

    return height, color, point_count, window_count, median_uv, height_spread


def binary_dilate(mask: np.ndarray, radius: int):
    mask = np.asarray(mask, dtype=bool)
    radius = max(0, int(radius))
    if radius <= 0 or not np.any(mask):
        return mask.copy()
    out = mask.copy()
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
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


def neighbor_max_abs_diff(height: np.ndarray):
    h = np.asarray(height, dtype=np.float64)
    grad = np.zeros_like(h, dtype=np.float64)
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        src_y0 = max(0, -dy)
        src_y1 = min(h.shape[0], h.shape[0] - dy)
        src_x0 = max(0, -dx)
        src_x1 = min(h.shape[1], h.shape[1] - dx)
        dst_y0 = src_y0 + dy
        dst_y1 = src_y1 + dy
        dst_x0 = src_x0 + dx
        dst_x1 = src_x1 + dx
        src = h[src_y0:src_y1, src_x0:src_x1]
        dst = h[dst_y0:dst_y1, dst_x0:dst_x1]
        valid = np.isfinite(src) & np.isfinite(dst)
        diff = np.where(valid, np.abs(src - dst), 0.0)
        grad[dst_y0:dst_y1, dst_x0:dst_x1] = np.maximum(grad[dst_y0:dst_y1, dst_x0:dst_x1], diff)
    return grad


def build_crack_mask(
    height: np.ndarray,
    color: np.ndarray,
    point_count: np.ndarray,
    window_count: np.ndarray,
    height_spread: np.ndarray,
    height_scale: float,
    args,
):
    valid = np.isfinite(height)
    empty = np.zeros_like(valid, dtype=bool)
    if not np.any(valid):
        return empty, {"crack_mask": empty}, {"enabled": True, "reason": "no_valid_cells"}

    gray = (
        0.299 * color[:, :, 0].astype(np.float64)
        + 0.587 * color[:, :, 1].astype(np.float64)
        + 0.114 * color[:, :, 2].astype(np.float64)
    )
    dark_percentile_cut = float(np.percentile(gray[valid], np.clip(args.crack_dark_percentile, 0.0, 100.0)))
    if args.crack_dark_threshold > 0:
        dark_cut = min(float(args.crack_dark_threshold), dark_percentile_cut)
    else:
        dark_cut = dark_percentile_cut
    dark = valid & (gray <= dark_cut)

    scale = max(float(height_scale), 1e-9)
    disagreement = (
        valid
        & (window_count >= max(2, int(args.crack_min_window_count)))
        & np.isfinite(height_spread)
        & (height_spread >= scale * float(args.crack_disagreement_frac))
    )
    strong_disagreement = (
        valid
        & (window_count >= max(2, int(args.crack_min_window_count)))
        & np.isfinite(height_spread)
        & (height_spread >= scale * float(args.crack_strong_disagreement_frac))
    )

    gradient_value = neighbor_max_abs_diff(height)
    gradient = valid & (gradient_value >= scale * float(args.crack_gradient_frac))
    strong_gradient = valid & (gradient_value >= scale * float(args.crack_strong_gradient_frac))

    low_support = empty
    if args.crack_low_point_count > 0:
        low_support = valid & (point_count > 0) & (point_count <= int(args.crack_low_point_count))

    geometry = disagreement | gradient | low_support
    candidate = (dark & geometry) | (strong_disagreement & gradient) | (dark & strong_gradient)
    filtered_candidate, component_info = filter_mask_components(
        candidate,
        min_cells=args.crack_min_component_cells,
        min_span=args.crack_min_component_span,
    )
    crack_mask = binary_dilate(filtered_candidate, args.crack_dilate_radius) & valid

    signals = {
        "crack_mask": crack_mask,
        "crack_candidate_raw": candidate,
        "crack_candidate_filtered": filtered_candidate,
        "crack_dark_signal": dark,
        "crack_disagreement_signal": disagreement,
        "crack_gradient_signal": gradient,
        "crack_low_support_signal": low_support,
    }
    info = {
        "enabled": True,
        "height_scale_for_thresholds": float(scale),
        "dark_percentile_cut": dark_percentile_cut,
        "dark_cut": float(dark_cut),
        "disagreement_threshold": float(scale * float(args.crack_disagreement_frac)),
        "strong_disagreement_threshold": float(scale * float(args.crack_strong_disagreement_frac)),
        "gradient_threshold": float(scale * float(args.crack_gradient_frac)),
        "strong_gradient_threshold": float(scale * float(args.crack_strong_gradient_frac)),
        "num_valid_cells_before_mask": int(valid.sum()),
        "num_dark_cells": int(dark.sum()),
        "num_disagreement_cells": int(disagreement.sum()),
        "num_gradient_cells": int(gradient.sum()),
        "num_low_support_cells": int(low_support.sum()),
        "num_candidate_cells": int(candidate.sum()),
        "num_candidate_cells_after_component_filter": int(filtered_candidate.sum()),
        "num_masked_cells": int(crack_mask.sum()),
        "masked_fraction_of_valid": float(crack_mask.sum() / max(int(valid.sum()), 1)),
        "component_filter": component_info,
    }
    return crack_mask, signals, info


def connected_components(mask: np.ndarray):
    mask = np.asarray(mask, dtype=bool)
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
        ys_arr = np.asarray(ys, dtype=np.int32)
        xs_arr = np.asarray(xs, dtype=np.int32)
        components.append(
            {
                "label": int(label),
                "size": int(len(ys)),
                "min_y": int(ys_arr.min()),
                "max_y": int(ys_arr.max()),
                "min_x": int(xs_arr.min()),
                "max_x": int(xs_arr.max()),
                "height": int(ys_arr.max() - ys_arr.min() + 1),
                "width": int(xs_arr.max() - xs_arr.min() + 1),
            }
        )
        label += 1
    return labels, components


def filter_mask_components(mask: np.ndarray, min_cells: int, min_span: int):
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return mask.copy(), {
            "num_components_input": 0,
            "num_components_kept": 0,
            "num_cells_input": 0,
            "num_cells_kept": 0,
        }
    min_cells = max(0, int(min_cells))
    min_span = max(0, int(min_span))
    labels, components = connected_components(mask)
    keep_labels = []
    for comp in components:
        span = max(comp["width"], comp["height"])
        if comp["size"] >= min_cells or span >= min_span:
            keep_labels.append(comp["label"])
    if keep_labels:
        keep = np.isin(labels, np.asarray(keep_labels, dtype=np.int32))
    else:
        keep = np.zeros_like(mask, dtype=bool)
    return keep, {
        "num_components_input": int(len(components)),
        "num_components_kept": int(len(keep_labels)),
        "num_cells_input": int(mask.sum()),
        "num_cells_kept": int(keep.sum()),
    }


def remove_small_valid_components(valid: np.ndarray, min_cells: int):
    valid = np.asarray(valid, dtype=bool)
    min_cells = max(0, int(min_cells))
    if min_cells <= 1 or not np.any(valid):
        return valid.copy(), {
            "enabled": False,
            "min_cells": int(min_cells),
            "num_components_input": 0,
            "num_components_kept": 0,
            "num_cells_removed": 0,
        }
    labels, components = connected_components(valid)
    keep_labels = [comp["label"] for comp in components if comp["size"] >= min_cells]
    if keep_labels:
        keep = np.isin(labels, np.asarray(keep_labels, dtype=np.int32))
    else:
        keep = np.zeros_like(valid, dtype=bool)
    return keep, {
        "enabled": True,
        "min_cells": int(min_cells),
        "num_components_input": int(len(components)),
        "num_components_kept": int(len(keep_labels)),
        "num_cells_removed": int(valid.sum() - keep.sum()),
    }


def make_thin_surface_height(
    height: np.ndarray,
    window_count: np.ndarray,
    block_mask: np.ndarray | None,
    height_scale: float,
    args,
):
    trend = smooth_height_bilateral(
        height,
        window_count,
        iterations=args.surface_trend_iterations,
        radius=args.surface_trend_radius,
        sigma_spatial=max(float(args.surface_trend_radius), 1.0),
        sigma_height=max(float(height_scale) * float(args.surface_trend_sigma_frac), 1e-6),
        strength=float(np.clip(args.surface_trend_strength, 0.0, 1.0)),
        block_mask=block_mask,
    )
    valid = np.isfinite(height) & np.isfinite(trend)
    residual = np.zeros_like(height, dtype=np.float64)
    residual[valid] = height[valid] - trend[valid]
    max_residual = max(float(height_scale) * float(args.surface_max_residual_frac), 1e-9)
    residual = np.clip(residual, -max_residual, max_residual)
    out = trend.copy()
    out[valid] = trend[valid] + residual[valid] * float(args.surface_residual_keep_frac)
    out[~np.isfinite(height)] = np.nan
    if block_mask is not None:
        out[np.asarray(block_mask, dtype=bool)] = np.nan
    info = {
        "enabled": True,
        "trend_iterations": int(args.surface_trend_iterations),
        "trend_radius": int(args.surface_trend_radius),
        "trend_sigma_height": float(max(float(height_scale) * float(args.surface_trend_sigma_frac), 1e-6)),
        "trend_strength": float(args.surface_trend_strength),
        "residual_keep_frac": float(args.surface_residual_keep_frac),
        "max_residual": float(max_residual),
        "input_residual_p95_abs": float(np.percentile(np.abs((height - trend)[valid]), 95)) if np.any(valid) else 0.0,
        "output_residual_p95_abs": float(np.percentile(np.abs((out - trend)[valid]), 95)) if np.any(valid) else 0.0,
    }
    return out, info


def fill_small_holes(
    height: np.ndarray,
    color: np.ndarray,
    window_count: np.ndarray,
    iterations: int,
    min_neighbors: int,
    block_mask: np.ndarray | None = None,
):
    h = height.copy()
    c = color.copy()
    wc = window_count.copy()
    blocked = np.zeros_like(h, dtype=bool) if block_mask is None else np.asarray(block_mask, dtype=bool)
    for _ in range(max(0, iterations)):
        valid = np.isfinite(h) & ~blocked
        new_h = h.copy()
        new_c = c.copy()
        new_wc = wc.copy()
        for y in range(1, h.shape[0] - 1):
            for x in range(1, h.shape[1] - 1):
                if valid[y, x] or blocked[y, x]:
                    continue
                neigh = valid[y - 1:y + 2, x - 1:x + 2]
                if int(neigh.sum()) >= min_neighbors:
                    vals = h[y - 1:y + 2, x - 1:x + 2][neigh]
                    cols = c[y - 1:y + 2, x - 1:x + 2][neigh]
                    new_h[y, x] = float(np.median(vals))
                    new_c[y, x] = np.mean(cols, axis=0)
                    new_wc[y, x] = 1
        h, c, wc = new_h, new_c, new_wc
    return h, c, wc


def smooth_height_bilateral(
    height: np.ndarray,
    window_count: np.ndarray,
    iterations: int,
    radius: int,
    sigma_spatial: float,
    sigma_height: float,
    strength: float,
    block_mask: np.ndarray | None = None,
):
    h = height.copy()
    blocked = np.zeros_like(h, dtype=bool) if block_mask is None else np.asarray(block_mask, dtype=bool)
    valid = np.isfinite(h) & ~blocked
    radius = max(1, int(radius))
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    spatial = np.exp(-(xx * xx + yy * yy) / max(2.0 * sigma_spatial * sigma_spatial, 1e-12))
    offsets = [(dy, dx, spatial[dy + radius, dx + radius]) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)]

    for _ in range(max(0, iterations)):
        accum = np.zeros_like(h, dtype=np.float64)
        weight_sum = np.zeros_like(h, dtype=np.float64)
        for dy, dx, sw in offsets:
            src_y0 = max(0, -dy)
            src_y1 = min(h.shape[0], h.shape[0] - dy)
            src_x0 = max(0, -dx)
            src_x1 = min(h.shape[1], h.shape[1] - dx)
            dst_y0 = src_y0 + dy
            dst_y1 = src_y1 + dy
            dst_x0 = src_x0 + dx
            dst_x1 = src_x1 + dx

            neigh = h[src_y0:src_y1, src_x0:src_x1]
            cur = h[dst_y0:dst_y1, dst_x0:dst_x1]
            neigh_valid = valid[src_y0:src_y1, src_x0:src_x1]
            cur_valid = valid[dst_y0:dst_y1, dst_x0:dst_x1]
            mask = neigh_valid & cur_valid
            if not np.any(mask):
                continue
            dw = np.exp(-((neigh - cur) ** 2) / max(2.0 * sigma_height * sigma_height, 1e-12))
            cw = np.sqrt(np.maximum(window_count[src_y0:src_y1, src_x0:src_x1], 1.0))
            w = sw * dw * cw * mask
            accum[dst_y0:dst_y1, dst_x0:dst_x1] += np.where(mask, neigh, 0.0) * w
            weight_sum[dst_y0:dst_y1, dst_x0:dst_x1] += w
        avg = np.divide(accum, np.maximum(weight_sum, 1e-12), out=h.copy(), where=weight_sum > 0)
        h[valid] = (1.0 - strength) * h[valid] + strength * avg[valid]
    return h


def height_grid_to_points(height: np.ndarray, color: np.ndarray, center: np.ndarray, axes: np.ndarray, lo: np.ndarray, cell: float):
    valid = np.isfinite(height)
    y, x = np.nonzero(valid)
    if len(y) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8), valid
    u = lo[0] + (x.astype(np.float64) + 0.5) * cell
    v = lo[1] + (y.astype(np.float64) + 0.5) * cell
    local = np.column_stack([u, v, height[y, x]])
    points = local @ axes.T + center
    colors = np.clip(color[y, x], 0, 255).astype(np.uint8)
    return points.astype(np.float32), colors, valid


def make_mesh_faces(
    valid: np.ndarray,
    height: np.ndarray,
    vertex_index: np.ndarray,
    max_height_jump: float,
    block_mask: np.ndarray | None = None,
):
    faces = []
    blocked = np.zeros_like(valid, dtype=bool) if block_mask is None else np.asarray(block_mask, dtype=bool)
    for y in range(valid.shape[0] - 1):
        for x in range(valid.shape[1] - 1):
            if not (valid[y, x] and valid[y, x + 1] and valid[y + 1, x] and valid[y + 1, x + 1]):
                continue
            if np.any(blocked[y:y + 2, x:x + 2]):
                continue
            hs = np.array([height[y, x], height[y, x + 1], height[y + 1, x], height[y + 1, x + 1]])
            if np.nanmax(hs) - np.nanmin(hs) > max_height_jump:
                continue
            a = vertex_index[y, x]
            b = vertex_index[y, x + 1]
            c = vertex_index[y + 1, x]
            d = vertex_index[y + 1, x + 1]
            faces.append((a, b, c))
            faces.append((b, d, c))
    return np.asarray(faces, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--registered_dir", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--grid_size", type=int, default=700)
    parser.add_argument("--bounds_quantile", type=float, default=0.01)
    parser.add_argument("--min_cell_points", type=int, default=2)
    parser.add_argument("--min_window_count", type=int, default=1)
    parser.add_argument("--fill_holes_iterations", type=int, default=1)
    parser.add_argument("--fill_min_neighbors", type=int, default=5)
    parser.add_argument("--smooth_iterations", type=int, default=4)
    parser.add_argument("--smooth_radius", type=int, default=2)
    parser.add_argument("--smooth_strength", type=float, default=0.55)
    parser.add_argument("--sigma_height_frac", type=float, default=0.035)
    parser.add_argument("--mesh_max_height_jump_frac", type=float, default=0.08)
    parser.add_argument("--quality_weighting", action="store_true")
    parser.add_argument("--quality_ref_rmse_frac", type=float, default=0.012)
    parser.add_argument("--min_quality_weight", type=float, default=0.15)
    parser.add_argument("--max_source_rmse_frac", type=float, default=None)
    parser.add_argument("--crack_aware", action="store_true")
    parser.add_argument("--keep_crack_points", action="store_true")
    parser.add_argument("--crack_dark_percentile", type=float, default=10.0)
    parser.add_argument("--crack_dark_threshold", type=float, default=85.0)
    parser.add_argument("--crack_min_window_count", type=int, default=2)
    parser.add_argument("--crack_disagreement_frac", type=float, default=0.12)
    parser.add_argument("--crack_strong_disagreement_frac", type=float, default=0.24)
    parser.add_argument("--crack_gradient_frac", type=float, default=0.24)
    parser.add_argument("--crack_strong_gradient_frac", type=float, default=0.40)
    parser.add_argument("--crack_low_point_count", type=int, default=0)
    parser.add_argument("--crack_dilate_radius", type=int, default=0)
    parser.add_argument("--crack_min_component_cells", type=int, default=18)
    parser.add_argument("--crack_min_component_span", type=int, default=10)
    parser.add_argument("--mesh_min_component_cells", type=int, default=0)
    parser.add_argument("--thin_surface_mesh", action="store_true")
    parser.add_argument("--surface_trend_iterations", type=int, default=12)
    parser.add_argument("--surface_trend_radius", type=int, default=5)
    parser.add_argument("--surface_trend_sigma_frac", type=float, default=0.22)
    parser.add_argument("--surface_trend_strength", type=float, default=0.85)
    parser.add_argument("--surface_residual_keep_frac", type=float, default=0.22)
    parser.add_argument("--surface_max_residual_frac", type=float, default=0.08)
    parser.add_argument("--minimal_outputs", action="store_true", help="Skip diagnostic PNG generation")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    source_report, windows, skipped_windows = load_registered_windows(
        args.registered_dir,
        max_source_rmse_frac=args.max_source_rmse_frac,
        quality_weighting=args.quality_weighting,
        quality_ref_rmse_frac=args.quality_ref_rmse_frac,
        min_quality_weight=args.min_quality_weight,
    )

    all_points = np.concatenate([w["points"] for w in windows], axis=0)
    center, axes, sigmas = pca_frame(all_points)

    samples = []
    q = float(np.clip(args.bounds_quantile, 0.0, 0.2))
    all_local = (all_points.astype(np.float64) - center) @ axes
    lo = np.quantile(all_local[:, :2], q, axis=0)
    hi = np.quantile(all_local[:, :2], 1.0 - q, axis=0)
    span = np.maximum(hi - lo, 1e-12)
    cell = float(np.max(span) / max(args.grid_size, 1))
    grid_w = int(math.ceil(span[0] / cell)) + 1
    grid_h = int(math.ceil(span[1] / cell)) + 1

    window_summaries = []
    for win_idx, win in enumerate(windows):
        local = (win["points"].astype(np.float64) - center) @ axes
        xy = local[:, :2]
        ij = np.floor((xy - lo) / max(cell, 1e-12)).astype(np.int64)
        in_bounds = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < grid_w) & (ij[:, 1] < grid_h)
        cell_ids = np.full((len(local),), -1, dtype=np.int64)
        cell_ids[in_bounds] = ij[in_bounds, 1] * grid_w + ij[in_bounds, 0]
        before = len(samples)
        samples.extend(
            make_window_cell_samples(
                local,
                win["colors"],
                cell_ids,
                args.min_cell_points,
                quality_weight=win["quality_weight"],
            )
        )
        window_summaries.append(
            {
                "window_id": win["window_id"],
                "cloud_kind": win["cloud_kind"],
                "rmse_frac_inlier": win["rmse_frac_inlier"],
                "quality_weight": win["quality_weight"],
                "num_points": int(len(win["points"])),
                "num_cell_samples": int(len(samples) - before),
            }
        )

    height, color, point_count, window_count, median_uv, height_spread = fuse_cells(
        samples,
        grid_h=grid_h,
        grid_w=grid_w,
        min_window_count=args.min_window_count,
    )
    raw_valid = np.isfinite(height)
    raw_valid_heights = height[raw_valid]
    raw_height_scale = (
        float(np.percentile(np.abs(raw_valid_heights - np.median(raw_valid_heights)), 95))
        if len(raw_valid_heights)
        else 1.0
    )
    crack_mask = np.zeros_like(height, dtype=bool)
    crack_signals = {}
    crack_info = {"enabled": False}
    if args.crack_aware:
        crack_mask, crack_signals, crack_info = build_crack_mask(
            height,
            color,
            point_count,
            window_count,
            height_spread,
            raw_height_scale,
            args,
        )
        if not args.keep_crack_points:
            height = height.copy()
            color = color.copy()
            point_count = point_count.copy()
            window_count = window_count.copy()
            height[crack_mask] = np.nan
            color[crack_mask] = 0
            point_count[crack_mask] = 0
            window_count[crack_mask] = 0

    height_filled, color_filled, window_count_filled = fill_small_holes(
        height,
        color,
        window_count,
        iterations=args.fill_holes_iterations,
        min_neighbors=args.fill_min_neighbors,
        block_mask=crack_mask if args.crack_aware else None,
    )
    valid_heights = height_filled[np.isfinite(height_filled)]
    height_scale = float(np.percentile(np.abs(valid_heights - np.median(valid_heights)), 95)) if len(valid_heights) else 1.0
    sigma_height = max(height_scale * args.sigma_height_frac, 1e-6)
    height_smooth = smooth_height_bilateral(
        height_filled,
        window_count_filled,
        iterations=args.smooth_iterations,
        radius=args.smooth_radius,
        sigma_spatial=max(float(args.smooth_radius), 1.0),
        sigma_height=sigma_height,
        strength=float(np.clip(args.smooth_strength, 0.0, 1.0)),
        block_mask=crack_mask if args.crack_aware else None,
    )

    fused_points, fused_colors, valid = height_grid_to_points(height_smooth, color_filled, center, axes, lo, cell)
    write_ply_points(args.out_dir / "fused_heightfield_points.ply", fused_points, fused_colors)

    mesh_valid, mesh_component_info = remove_small_valid_components(valid, args.mesh_min_component_cells)
    vertex_index = np.full(valid.shape, -1, dtype=np.int64)
    yy, xx = np.nonzero(mesh_valid)
    vertex_index[yy, xx] = np.arange(len(yy), dtype=np.int64)
    max_jump = max(height_scale * args.mesh_max_height_jump_frac, 1e-6)
    faces = make_mesh_faces(
        mesh_valid,
        height_smooth,
        vertex_index,
        max_jump,
        block_mask=crack_mask if args.crack_aware else None,
    )
    mesh_points, mesh_colors, _ = height_grid_to_points(
        np.where(mesh_valid, height_smooth, np.nan),
        color_filled,
        center,
        axes,
        lo,
        cell,
    )
    write_ply_mesh(args.out_dir / "fused_heightfield_mesh.ply", mesh_points, mesh_colors, faces)

    thin_surface_info = {"enabled": False}
    if args.thin_surface_mesh:
        thin_height, thin_surface_info = make_thin_surface_height(
            height_smooth,
            window_count_filled,
            block_mask=crack_mask if args.crack_aware else None,
            height_scale=height_scale,
            args=args,
        )
        thin_valid = np.isfinite(thin_height)
        thin_valid, thin_component_info = remove_small_valid_components(thin_valid, args.mesh_min_component_cells)
        thin_height_export = np.where(thin_valid, thin_height, np.nan)
        thin_points, thin_colors, _ = height_grid_to_points(thin_height_export, color_filled, center, axes, lo, cell)
        write_ply_points(args.out_dir / "thin_surface_points.ply", thin_points, thin_colors)
        thin_vertex_index = np.full(thin_valid.shape, -1, dtype=np.int64)
        thin_yy, thin_xx = np.nonzero(thin_valid)
        thin_vertex_index[thin_yy, thin_xx] = np.arange(len(thin_yy), dtype=np.int64)
        thin_faces = make_mesh_faces(
            thin_valid,
            thin_height,
            thin_vertex_index,
            max_jump,
            block_mask=crack_mask if args.crack_aware else None,
        )
        write_ply_mesh(args.out_dir / "thin_surface_mesh.ply", thin_points, thin_colors, thin_faces)
        thin_surface_info.update(
            {
                "num_points": int(len(thin_points)),
                "num_mesh_faces": int(len(thin_faces)),
                "component_filter": thin_component_info,
            }
        )

    if args.crack_aware:
        np.save(args.out_dir / "crack_mask.npy", crack_mask.astype(bool))

    report = {
        "source_registered_dir": str(args.registered_dir),
        "source_num_windows": int(len(windows)),
        "source_num_points": int(len(all_points)),
        "params": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "pca": {
            "center": center.tolist(),
            "axes": axes.tolist(),
            "sigmas": sigmas.tolist(),
            "thin_ratio": float(sigmas[2] / max(sigmas[0], 1e-12)),
        },
        "grid": {
            "grid_h": int(grid_h),
            "grid_w": int(grid_w),
            "cell_size": float(cell),
            "bounds_lo": lo.tolist(),
            "bounds_hi": hi.tolist(),
        },
        "fusion": {
            "num_window_cell_samples": int(len(samples)),
            "num_skipped_windows": int(len(skipped_windows)),
            "num_fused_cells_before_crack_mask": int(raw_valid.sum()),
            "num_crack_mask_cells": int(crack_mask.sum()),
            "num_fused_cells_after_crack_mask": int(np.isfinite(height).sum()),
            "num_fused_cells_before_fill": int(np.isfinite(height).sum()),
            "num_fused_cells_after_fill": int(np.isfinite(height_filled).sum()),
            "num_output_points": int(len(fused_points)),
            "num_mesh_points": int(len(mesh_points)),
            "num_mesh_faces": int(len(faces)),
            "mesh_component_filter": mesh_component_info,
            "multi_window_cell_fraction": float(np.mean(window_count[np.isfinite(height)] > 1)) if np.isfinite(height).any() else 0.0,
            "height_scale_p95_abs": float(height_scale),
            "sigma_height": float(sigma_height),
            "mesh_max_height_jump": float(max_jump),
        },
        "crack_aware": crack_info,
        "thin_surface": thin_surface_info,
        "skipped_windows": skipped_windows,
        "windows": window_summaries,
    }
    with (args.out_dir / "fused_heightfield_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[done] windows={len(windows)} source_points={len(all_points)} output_points={len(fused_points)} mesh_faces={len(faces)}")
    print(f"[out] {args.out_dir}")


if __name__ == "__main__":
    main()
