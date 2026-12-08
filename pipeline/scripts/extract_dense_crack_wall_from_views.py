#!/usr/bin/env python3
"""
Extract crack-wall evidence from all exported VGGT dense views.

Each dense view is registered directly to the COLMAP sparse model using that
image's 2D-3D observations.  This avoids treating side-view camera-frame points
as if they were anchor-frame points.  The output is still a conservative
diagnostic point cloud: wall evidence is kept only near the crack/no-data mask,
with meaningful height drop from the nearest top surface, and an optional voxel
consensus filter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

from extract_crack_wall_points import (
    binary_dilate,
    candidate_pixels,
    load_thin_surface,
    residual_colors,
    scipy_ndimage,
    write_ply_points,
)
from register_vggt_windows_to_colmap_support import (
    extract_colmap_support,
    find_anchor_path,
    find_anchor_record,
    read_colmap_model,
    robust_extent,
    robust_umeyama,
    sample_bilinear,
)


def stable_hash_int(text: str, modulus: int) -> int:
    digest = hashlib.sha1(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % modulus


def format_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    minutes, seconds = divmod(seconds, 60.0)
    hours, minutes = divmod(int(minutes), 60)
    if hours:
        return f"{hours:d}h {minutes:02d}m {seconds:04.1f}s"
    if minutes:
        return f"{minutes:d}m {seconds:04.1f}s"
    return f"{seconds:.1f}s"


def load_scalar(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    return arr.astype(np.float32)


def backproject_depth(depth: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    yy, xx = np.mgrid[0:h, 0:w]
    fx = float(intrinsics[0, 0])
    fy = float(intrinsics[1, 1])
    cx = float(intrinsics[0, 2])
    cy = float(intrinsics[1, 2])
    z = depth.astype(np.float32)
    x = (xx.astype(np.float32) - cx) / max(fx, 1e-12) * z
    y = (yy.astype(np.float32) - cy) / max(fy, 1e-12) * z
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def sample_backprojected_depth(
    depth: np.ndarray,
    xy: np.ndarray,
    intrinsics: np.ndarray,
):
    """Sample the implicit XYZ map without materialising an HxWx3 array.

    This is algebraically equivalent to bilinear sampling ``backproject_depth``
    at the requested pixels, but its memory and work scale with the number of
    COLMAP correspondences instead of the full dense-image resolution.
    """
    h, w = depth.shape
    x = xy[:, 0].astype(np.float64)
    y = xy[:, 1].astype(np.float64)
    valid = (x >= 0) & (y >= 0) & (x <= w - 1) & (y <= h - 1)

    x0 = np.floor(np.clip(x, 0, w - 1)).astype(np.int64)
    y0 = np.floor(np.clip(y, 0, h - 1)).astype(np.int64)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    wx = x - x0
    wy = y - y0

    d00 = depth[y0, x0].astype(np.float64)
    d10 = depth[y0, x1].astype(np.float64)
    d01 = depth[y1, x0].astype(np.float64)
    d11 = depth[y1, x1].astype(np.float64)
    fx = max(float(intrinsics[0, 0]), 1e-12)
    fy = max(float(intrinsics[1, 1]), 1e-12)
    cx = float(intrinsics[0, 2])
    cy = float(intrinsics[1, 2])

    def xyz(px: np.ndarray, py: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.stack(((px - cx) * z / fx, (py - cy) * z / fy, z), axis=1)

    p00 = xyz(x0, y0, d00)
    p10 = xyz(x1, y0, d10)
    p01 = xyz(x0, y1, d01)
    p11 = xyz(x1, y1, d11)
    wx = wx[:, None]
    wy = wy[:, None]
    out = (
        (1.0 - wx) * (1.0 - wy) * p00
        + wx * (1.0 - wy) * p10
        + (1.0 - wx) * wy * p01
        + wx * wy * p11
    )
    finite = np.isfinite(out).all(axis=1)
    return out.astype(np.float64), valid & finite


def apply_sim3(points: np.ndarray, rotation: np.ndarray, scale: float, translation: np.ndarray) -> np.ndarray:
    return (float(scale) * (points.astype(np.float64) @ rotation.T) + translation[None, :]).astype(np.float32)


def register_view_to_colmap(
    image_name: str,
    depth: np.ndarray,
    conf: np.ndarray,
    intrinsics: np.ndarray,
    images: dict,
    points3d: dict,
    image_dir: Path | None,
    args,
    return_point_map: bool = True,
):
    rec = find_anchor_record(images, image_name)
    if rec is None:
        raise RuntimeError(f"image not registered in COLMAP: {image_name}")

    colmap_pixels_orig, colmap_points, _ = extract_colmap_support(rec, points3d)
    if len(colmap_pixels_orig) < args.min_corr:
        raise RuntimeError(f"too few COLMAP support points: {len(colmap_pixels_orig)}")

    h, w = depth.shape
    image_path = find_anchor_path(image_name, image_dir)
    if image_path is not None:
        with Image.open(image_path) as im:
            orig_w, orig_h = im.size
    else:
        orig_w, orig_h = w, h

    xy = colmap_pixels_orig.copy()
    xy[:, 0] *= float(w) / max(float(orig_w), 1.0)
    xy[:, 1] *= float(h) / max(float(orig_h), 1.0)

    src, valid_pts = sample_backprojected_depth(depth, xy, intrinsics)
    conf_corr, valid_conf = sample_bilinear(conf, xy)
    finite = valid_pts & valid_conf & np.isfinite(colmap_points).all(axis=1) & np.isfinite(conf_corr)
    if finite.sum() < args.min_corr:
        raise RuntimeError(f"too few finite lifted correspondences: {int(finite.sum())}")

    conf_values = conf_corr[finite]
    conf_thr = float(np.quantile(conf_values, args.registration_conf_quantile)) if len(conf_values) else math.inf
    finite &= conf_corr >= conf_thr
    src = src[finite]
    dst = colmap_points[finite]
    weights = np.maximum(conf_corr[finite], 0.0).astype(np.float64)
    weights = weights / max(float(np.nanmedian(weights)), 1e-12)
    weights = np.clip(weights, 0.05, 20.0)

    if len(src) > args.max_corr:
        rng = np.random.default_rng(args.seed + stable_hash_int(image_name, 1000000))
        idx = rng.choice(len(src), size=args.max_corr, replace=False)
        src, dst, weights = src[idx], dst[idx], weights[idx]
    if len(src) < args.min_corr:
        raise RuntimeError(f"too few correspondences after confidence filter: {len(src)}")

    rotation, scale, translation, inliers, fit = robust_umeyama(
        src,
        dst,
        weights,
        with_scale=True,
        rounds=args.robust_rounds,
    )
    extent = robust_extent(dst)
    fit["rmse_frac_inlier"] = float(fit["rmse_inlier"] / extent) if np.isfinite(fit["rmse_inlier"]) else math.inf
    fit["colmap_extent"] = float(extent)
    fit["conf_threshold"] = float(conf_thr)
    fit["num_colmap_support"] = int(len(colmap_pixels_orig))
    fit["num_corr_after_conf"] = int(len(src))

    if fit["num_corr_inlier"] < args.min_inliers:
        raise RuntimeError(f"too few robust inliers: {fit['num_corr_inlier']} < {args.min_inliers}")
    if args.max_view_rmse_frac > 0 and fit["rmse_frac_inlier"] > args.max_view_rmse_frac:
        raise RuntimeError(f"view RMSE fraction too high: {fit['rmse_frac_inlier']:.5f}")

    point_map = backproject_depth(depth, intrinsics) if return_point_map else None
    return point_map, rotation, scale, translation, fit


def nearest_height_fill(height: np.ndarray, valid: np.ndarray, max_radius: int):
    filled = np.asarray(height, dtype=np.float64).copy()
    known = np.asarray(valid, dtype=bool).copy() & np.isfinite(filled)
    out_valid = known.copy()
    if not np.any(known):
        return filled, out_valid
    for _ in range(max(0, int(max_radius))):
        if out_valid.all():
            break
        new_values = filled.copy()
        new_valid = out_valid.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                sy0 = max(0, -dy)
                sy1 = min(filled.shape[0], filled.shape[0] - dy)
                sx0 = max(0, -dx)
                sx1 = min(filled.shape[1], filled.shape[1] - dx)
                dy0 = sy0 + dy
                dy1 = sy1 + dy
                dx0 = sx0 + dx
                dx1 = sx1 + dx
                dst_valid = new_valid[dy0:dy1, dx0:dx1]
                dst_values = new_values[dy0:dy1, dx0:dx1]
                src_valid = out_valid[sy0:sy1, sx0:sx1]
                src_values = filled[sy0:sy1, sx0:sx1]
                can_fill = (~dst_valid) & src_valid
                dst_values[can_fill] = src_values[can_fill]
                dst_valid[can_fill] = True
        if new_valid.sum() == out_valid.sum():
            break
        filled = new_values
        out_valid = new_valid
    return filled, out_valid


def binary_erode(mask: np.ndarray, radius: int):
    mask = np.asarray(mask, dtype=bool)
    radius = max(0, int(radius))
    if radius <= 0 or not np.any(mask):
        return mask.copy()
    return mask & ~binary_dilate(~mask, radius)


def voxel_consensus(points, colors, delta, source_ids, voxel_size, min_points, min_sources):
    if len(points) == 0 or voxel_size <= 0:
        support = np.ones(len(points), dtype=np.int32)
        return points, colors, delta, support
    keys = np.floor(points.astype(np.float64) / float(voxel_size)).astype(np.int64)
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    keys = keys[order]
    points = points[order]
    colors = colors[order]
    delta = delta[order]
    source_ids = source_ids[order]
    split = np.r_[0, np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1)) + 1, len(keys)]
    out_p = []
    out_c = []
    out_d = []
    out_s = []
    for a, b in zip(split[:-1], split[1:]):
        n = b - a
        ns = len(np.unique(source_ids[a:b]))
        if n < min_points or ns < min_sources:
            continue
        out_p.append(np.median(points[a:b], axis=0))
        out_c.append(np.clip(np.mean(colors[a:b].astype(np.float64), axis=0), 0, 255))
        out_d.append(float(np.median(delta[a:b])))
        out_s.append(int(ns))
    if not out_p:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.uint8),
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.int32),
        )
    return (
        np.asarray(out_p, dtype=np.float32),
        np.asarray(out_c, dtype=np.uint8),
        np.asarray(out_d, dtype=np.float64),
        np.asarray(out_s, dtype=np.int32),
    )


def support_colors(support: np.ndarray):
    support = np.asarray(support, dtype=np.float64)
    if len(support) == 0:
        return np.empty((0, 3), dtype=np.uint8)
    hi = max(float(np.percentile(support, 95)), 1.0)
    t = np.clip((support - 1.0) / max(hi - 1.0, 1e-9), 0.0, 1.0)
    colors = np.zeros((len(support), 3), dtype=np.uint8)
    colors[:, 0] = np.clip(255 * t, 0, 255).astype(np.uint8)
    colors[:, 1] = np.clip(180 * (1.0 - np.abs(t - 0.5) * 2), 0, 180).astype(np.uint8)
    colors[:, 2] = np.clip(255 * (1.0 - t), 0, 255).astype(np.uint8)
    return colors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense_dir", required=True, type=Path)
    parser.add_argument("--registered_dir", type=Path, default=None)
    parser.add_argument("--thin_dir", required=True, type=Path)
    parser.add_argument("--colmap_model", required=True, type=Path)
    parser.add_argument("--image_dir", type=Path, default=None)
    parser.add_argument("--out_dir", required=True, type=Path)

    parser.add_argument("--max_source_rmse_frac", type=float, default=0.02)
    parser.add_argument("--registration_conf_quantile", type=float, default=0.20)
    parser.add_argument("--min_corr", type=int, default=30)
    parser.add_argument("--min_inliers", type=int, default=20)
    parser.add_argument("--max_corr", type=int, default=30000)
    parser.add_argument("--robust_rounds", type=int, default=5)
    parser.add_argument("--max_view_rmse_frac", type=float, default=0.05)

    parser.add_argument("--anchor_conf_quantile", type=float, default=0.08)
    parser.add_argument("--anchor_dark_percentile", type=float, default=18.0)
    parser.add_argument("--anchor_dark_threshold", type=float, default=112.0)
    parser.add_argument("--anchor_gradient_percentile", type=float, default=80.0)
    parser.add_argument("--anchor_strong_gradient_percentile", type=float, default=93.0)
    parser.add_argument("--anchor_min_component_cells", type=int, default=18)
    parser.add_argument("--anchor_min_component_span", type=int, default=10)
    parser.add_argument("--anchor_candidate_dilate", type=int, default=1)
    parser.add_argument("--max_candidates_per_window", type=int, default=9000)

    parser.add_argument("--crack_mask_dilate", type=int, default=4)
    parser.add_argument("--crack_core_erosion_radius", type=int, default=0)
    parser.add_argument("--rim_keep_fraction", type=float, default=1.0)
    parser.add_argument("--rim_min_abs_height_delta_frac", type=float, default=None)
    parser.add_argument("--surface_fill_radius", type=int, default=12)
    parser.add_argument("--wall_min_abs_height_delta_frac", type=float, default=0.025)
    parser.add_argument("--wall_max_abs_height_delta_frac", type=float, default=0.60)
    parser.add_argument("--consensus_voxel_size", type=float, default=0.010)
    parser.add_argument("--consensus_min_points", type=int, default=2)
    parser.add_argument("--consensus_min_sources", type=int, default=2)
    parser.add_argument("--minimal_outputs", action="store_true", help="Write only RGB raw/consensus PLYs and the JSON report")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_dir, images, points3d = read_colmap_model(args.colmap_model)
    thin_report, thin_center, thin_axes, thin_lo, thin_cell, thin_height, crack_mask = load_thin_surface(args.thin_dir)
    height_scale = float(thin_report["fusion"]["height_scale_p95_abs"])
    crack_band = binary_dilate(crack_mask, args.crack_mask_dilate)
    crack_core = binary_erode(crack_mask, args.crack_core_erosion_radius)
    top_valid = np.isfinite(thin_height) & ~crack_mask
    ref_height, ref_valid = nearest_height_fill(thin_height, top_valid, args.surface_fill_radius)
    min_delta = max(height_scale * float(args.wall_min_abs_height_delta_frac), 1e-9)
    max_delta = max(height_scale * float(args.wall_max_abs_height_delta_frac), min_delta)
    rim_min_delta = min_delta
    if args.rim_min_abs_height_delta_frac is not None:
        rim_min_delta = max(height_scale * float(args.rim_min_abs_height_delta_frac), min_delta)

    allowed_windows = None
    if args.registered_dir is not None:
        reg_path = args.registered_dir / "colmap_registered_report.json"
        if reg_path.exists():
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            allowed_windows = {
                w["window_id"]
                for w in reg.get("windows", [])
                if w.get("accepted") and float(w.get("rmse_frac_inlier", 0.0)) <= float(args.max_source_rmse_frac)
            }

    all_points = []
    all_colors = []
    all_delta = []
    all_source = []
    all_candidate_points = []
    all_candidate_colors = []
    view_summaries = []
    source_map = {}

    window_dirs = sorted([p for p in args.dense_dir.iterdir() if p.is_dir()])
    eligible_views = 0
    for wdir in window_dirs:
        if allowed_windows is not None and wdir.name not in allowed_windows:
            continue
        meta_path = wdir / "dense_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            eligible_views += len(meta.get("views", []))
    print(
        f"[anomaly] eligible_views={eligible_views} resolution=full-export "
        f"component_backend="
        f"{'scipy_ndimage' if scipy_ndimage is not None else 'python_fallback'}",
        flush=True,
    )
    anomaly_started = time.perf_counter()
    previous_view_started = None
    recent_view_seconds = []
    view_number = 0
    for wdir in window_dirs:
        wid = wdir.name
        if allowed_windows is not None and wid not in allowed_windows:
            continue
        meta_path = wdir / "dense_meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for view in meta.get("views", []):
            now = time.perf_counter()
            if previous_view_started is not None:
                recent_view_seconds.append(now - previous_view_started)
                recent_view_seconds = recent_view_seconds[-10:]
            view_number += 1
            local_idx = int(view["local_view_index"])
            image_name = str(view["image_name"])
            prefix = f"view_{local_idx:02d}"
            median_seconds = (
                float(np.median(recent_view_seconds))
                if recent_view_seconds
                else None
            )
            eta = (
                format_duration(median_seconds * (eligible_views - view_number + 1))
                if median_seconds is not None
                else "estimating"
            )
            print(
                f"[progress-anomaly] view {view_number}/{eligible_views} "
                f"window={wid} local={local_idx} image={image_name} "
                f"elapsed={format_duration(now - anomaly_started)} ETA={eta}",
                flush=True,
            )
            previous_view_started = now
            depth_path = wdir / f"{prefix}_depth.npy"
            conf_path = wdir / f"{prefix}_conf.npy"
            rgb_path = wdir / f"{prefix}_rgb.png"
            intr_path = wdir / f"{prefix}_intrinsics.npy"
            summary = {
                "window_id": wid,
                "local_view_index": local_idx,
                "image_name": image_name,
            }
            try:
                depth = load_scalar(depth_path)
                conf = load_scalar(conf_path)
                intrinsics = np.load(intr_path).astype(np.float64)
                rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
                if rgb.shape[:2] != depth.shape:
                    rgb = np.asarray(Image.fromarray(rgb).resize((depth.shape[1], depth.shape[0]), Image.BILINEAR))
                point_map, rotation, scale, translation, fit = register_view_to_colmap(
                    image_name,
                    depth,
                    conf,
                    intrinsics,
                    images,
                    points3d,
                    args.image_dir,
                    args,
                )
                pixels, local_points, colors, cand_info = candidate_pixels(point_map, conf, rgb, args)
                if len(local_points) == 0:
                    summary.update({"accepted": True, **fit, **cand_info, "num_near_crack": 0, "num_wall_points": 0})
                    view_summaries.append(summary)
                    continue
                global_points = apply_sim3(local_points, rotation, scale, translation)
                local = (global_points.astype(np.float64) - thin_center) @ thin_axes
                ij = np.floor((local[:, :2] - thin_lo) / thin_cell).astype(np.int64)
                ok = (
                    (ij[:, 0] >= 0)
                    & (ij[:, 1] >= 0)
                    & (ij[:, 0] < thin_height.shape[1])
                    & (ij[:, 1] < thin_height.shape[0])
                )
                near = np.zeros(len(global_points), dtype=bool)
                core = np.zeros(len(global_points), dtype=bool)
                ref_ok = np.zeros(len(global_points), dtype=bool)
                surface_h = np.full(len(global_points), np.nan, dtype=np.float64)
                near[ok] = crack_band[ij[ok, 1], ij[ok, 0]]
                core[ok] = crack_core[ij[ok, 1], ij[ok, 0]]
                ref_ok[ok] = ref_valid[ij[ok, 1], ij[ok, 0]]
                surface_h[ok] = ref_height[ij[ok, 1], ij[ok, 0]]
                delta = local[:, 2] - surface_h
                near_crack = near & ref_ok & np.isfinite(delta)
                wall_base = near_crack & (np.abs(delta) >= min_delta) & (np.abs(delta) <= max_delta)
                core_wall = wall_base & core
                rim_wall = wall_base & ~core
                if rim_min_delta > min_delta:
                    rim_wall &= np.abs(delta) >= rim_min_delta
                rim_before_random = int(rim_wall.sum())
                rim_fraction = float(np.clip(args.rim_keep_fraction, 0.0, 1.0))
                if rim_fraction < 1.0 and np.any(rim_wall):
                    rim_idx = np.flatnonzero(rim_wall)
                    rng = np.random.default_rng(
                        int(args.seed) + int(local_idx) * 1009 + stable_hash_int(wid, 1000003)
                    )
                    keep_rim = rng.random(len(rim_idx)) < rim_fraction
                    rim_wall[:] = False
                    rim_wall[rim_idx[keep_rim]] = True
                wall = core_wall | rim_wall

                all_candidate_points.append(global_points[near_crack])
                all_candidate_colors.append(colors[near_crack])
                if np.any(wall):
                    source_key = (wid, local_idx, image_name)
                    if source_key not in source_map:
                        source_map[source_key] = len(source_map) + 1
                    sid = source_map[source_key]
                    all_points.append(global_points[wall])
                    all_colors.append(colors[wall])
                    all_delta.append(delta[wall])
                    all_source.append(np.full(int(wall.sum()), sid, dtype=np.int32))
                summary.update(
                    {
                        "accepted": True,
                        **fit,
                        **cand_info,
                        "num_near_crack": int(near_crack.sum()),
                        "num_wall_points": int(wall.sum()),
                        "num_wall_core_points": int(core_wall.sum()),
                        "num_wall_rim_points_before_sampling": rim_before_random,
                        "num_wall_rim_points": int(rim_wall.sum()),
                        "delta_p50": float(np.percentile(delta[wall], 50)) if np.any(wall) else None,
                        "delta_p95_abs": float(np.percentile(np.abs(delta[wall]), 95)) if np.any(wall) else None,
                    }
                )
            except Exception as exc:
                summary.update({"accepted": False, "failure_reason": str(exc)})
            view_summaries.append(summary)

    candidate_points = np.concatenate(all_candidate_points, axis=0) if all_candidate_points else np.empty((0, 3), dtype=np.float32)
    candidate_colors = np.concatenate(all_candidate_colors, axis=0) if all_candidate_colors else np.empty((0, 3), dtype=np.uint8)
    raw_points = np.concatenate(all_points, axis=0) if all_points else np.empty((0, 3), dtype=np.float32)
    raw_colors = np.concatenate(all_colors, axis=0) if all_colors else np.empty((0, 3), dtype=np.uint8)
    raw_delta = np.concatenate(all_delta, axis=0) if all_delta else np.empty((0,), dtype=np.float64)
    raw_source = np.concatenate(all_source, axis=0) if all_source else np.empty((0,), dtype=np.int32)

    cons_points, cons_colors, cons_delta, cons_support = voxel_consensus(
        raw_points,
        raw_colors,
        raw_delta,
        raw_source,
        args.consensus_voxel_size,
        args.consensus_min_points,
        args.consensus_min_sources,
    )

    write_ply_points(args.out_dir / "dense_crack_wall_raw_rgb.ply", raw_points, raw_colors)
    write_ply_points(args.out_dir / "dense_crack_wall_consensus_rgb.ply", cons_points, cons_colors)
    if not args.minimal_outputs:
        write_ply_points(args.out_dir / "dense_crack_candidates_rgb.ply", candidate_points, candidate_colors)
        write_ply_points(args.out_dir / "dense_crack_wall_raw_delta.ply", raw_points, residual_colors(raw_delta))
        write_ply_points(args.out_dir / "dense_crack_wall_consensus_delta.ply", cons_points, residual_colors(cons_delta))
        write_ply_points(args.out_dir / "dense_crack_wall_consensus_support.ply", cons_points, support_colors(cons_support))

    report = {
        "params": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "colmap_model_dir": str(model_dir),
        "source_dense_dir": str(args.dense_dir),
        "source_thin_dir": str(args.thin_dir),
        "height_scale_p95_abs": float(height_scale),
        "min_abs_height_delta": float(min_delta),
        "max_abs_height_delta": float(max_delta),
        "num_views_processed": int(len(view_summaries)),
        "num_views_accepted": int(sum(1 for x in view_summaries if x.get("accepted"))),
        "num_candidate_points_near_crack": int(len(candidate_points)),
        "num_wall_points_raw": int(len(raw_points)),
        "num_wall_points_consensus": int(len(cons_points)),
        "num_wall_core_points_raw": int(sum(x.get("num_wall_core_points", 0) for x in view_summaries)),
        "num_wall_rim_points_raw": int(sum(x.get("num_wall_rim_points", 0) for x in view_summaries)),
        "num_wall_rim_points_before_sampling": int(
            sum(x.get("num_wall_rim_points_before_sampling", 0) for x in view_summaries)
        ),
        "raw_delta_p50": float(np.percentile(raw_delta, 50)) if len(raw_delta) else None,
        "raw_delta_p95_abs": float(np.percentile(np.abs(raw_delta), 95)) if len(raw_delta) else None,
        "consensus_delta_p50": float(np.percentile(cons_delta, 50)) if len(cons_delta) else None,
        "consensus_delta_p95_abs": float(np.percentile(np.abs(cons_delta), 95)) if len(cons_delta) else None,
        "num_sources_with_wall_points": int(len(source_map)),
        "views": view_summaries,
    }
    with (args.out_dir / "dense_crack_wall_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"[done] views={report['num_views_accepted']}/{report['num_views_processed']} "
        f"candidate={len(candidate_points)} raw_wall={len(raw_points)} consensus={len(cons_points)}"
    )
    print(f"[out] {args.out_dir}")


if __name__ == "__main__":
    main()
