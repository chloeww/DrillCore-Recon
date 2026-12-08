#!/usr/bin/env python3
"""Canonical deduplicated, RMSE-weighted projective TSDF integration.

Every dense view is registered independently. Repeated predictions of the same
original image are deduplicated by registration RMSE, the retained observations
receive view-quality weights, and the supported zero crossing is extracted as
an open triangular surface. Grid coordinates are generated per chunk to avoid
holding a second full-volume coordinate array in memory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from extract_dense_crack_wall_from_views import load_scalar, register_view_to_colmap
from fuse_registered_windows_heightfield import write_ply_mesh, write_ply_points
from tsdf_support import (
    build_bounds,
    depth_gradient_map,
    extract_surface_nets,
    filter_small_components,
    iter_dense_views,
)
from register_vggt_windows_to_colmap_support import read_colmap_model, sample_bilinear
from torch_tsdf_backend import BackendChoice, TorchTsdfAccumulator, choose_backend


def integrate_projective_view(
    origin: np.ndarray,
    dims: np.ndarray,
    voxel_size: float,
    depth: np.ndarray,
    conf: np.ndarray,
    rgb: np.ndarray,
    intrinsics: np.ndarray,
    rotation: np.ndarray,
    scale: float,
    translation: np.ndarray,
    truncation: float,
    conf_quantile: float,
    chunk_size: int,
    view_weight: float,
    tsdf_sum: np.ndarray,
    weight_sum: np.ndarray,
    color_sum: np.ndarray,
    edge_preserve: bool,
    edge_depth_gradient_quantile: float,
    edge_truncation_scale: float,
) -> int:
    finite_conf = conf[np.isfinite(conf)]
    if len(finite_conf) == 0:
        return 0
    conf_thr = float(np.quantile(finite_conf, conf_quantile))
    conf_med = max(float(np.nanmedian(finite_conf)), 1e-6)

    if edge_preserve:
        depth_grad = depth_gradient_map(depth)
        finite_grad = depth_grad[np.isfinite(depth_grad) & np.isfinite(depth) & (depth > 1e-6)]
        edge_thr = (
            float(np.quantile(finite_grad, edge_depth_gradient_quantile))
            if len(finite_grad)
            else None
        )
    else:
        depth_grad = None
        edge_thr = None

    nx, ny, nz = (int(x) for x in dims)
    yz = ny * nz
    nvox = nx * yz
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
    used = 0

    for start in range(0, nvox, chunk_size):
        end = min(nvox, start + chunk_size)
        flat = np.arange(start, end, dtype=np.int64)
        ii = flat // yz
        rem = flat - ii * yz
        jj = rem // nz
        kk = rem - jj * nz
        centers = np.empty((len(flat), 3), dtype=np.float64)
        centers[:, 0] = origin[0] + (ii + 0.5) * voxel_size
        centers[:, 1] = origin[1] + (jj + 0.5) * voxel_size
        centers[:, 2] = origin[2] + (kk + 0.5) * voxel_size

        cam = ((centers - translation[None, :]) / max(float(scale), 1e-12)) @ rotation
        z = cam[:, 2]
        valid = np.isfinite(cam).all(axis=1) & (z > 1e-6)
        if not np.any(valid):
            continue
        xy = np.empty((len(cam), 2), dtype=np.float64)
        xy[:, 0] = fx * cam[:, 0] / np.maximum(z, 1e-12) + cx
        xy[:, 1] = fy * cam[:, 1] / np.maximum(z, 1e-12) + cy
        depth_s, depth_ok = sample_bilinear(depth, xy)
        conf_s, conf_ok = sample_bilinear(conf, xy)
        color_s, color_ok = sample_bilinear(rgb, xy)
        valid &= depth_ok & conf_ok & color_ok
        valid &= np.isfinite(depth_s) & np.isfinite(conf_s) & (depth_s > 1e-6)
        valid &= conf_s >= conf_thr

        if depth_grad is not None:
            grad_s, grad_ok = sample_bilinear(depth_grad, xy)
            valid &= grad_ok
        else:
            grad_s = None
        if not np.any(valid):
            continue

        sdf = float(scale) * (depth_s - z)
        local_trunc = np.full(len(sdf), float(truncation), dtype=np.float64)
        if grad_s is not None and edge_thr is not None:
            edge = np.isfinite(grad_s) & (grad_s >= edge_thr)
            local_trunc[edge] *= float(edge_truncation_scale)
        valid &= np.abs(sdf) <= local_trunc
        if not np.any(valid):
            continue

        dst = flat[valid]
        val = np.clip(
            sdf[valid] / np.maximum(local_trunc[valid], 1e-8), -1.0, 1.0
        ).astype(np.float32)
        conf_weight = np.clip(conf_s[valid] / conf_med, 0.05, 8.0).astype(np.float32)
        weight = conf_weight * np.float32(view_weight)
        tsdf_sum[dst] += weight * val
        weight_sum[dst] += weight
        color_sum[dst] += weight[:, None] * color_s[valid].astype(np.float32)
        used += int(len(dst))
    return used


def load_integration_arrays(item):
    depth = load_scalar(item["depth"])
    conf = load_scalar(item["conf"])
    intrinsics = np.load(item["intrinsics"]).astype(np.float64)
    rgb = np.asarray(Image.open(item["rgb"]).convert("RGB"))
    if rgb.shape[:2] != depth.shape:
        rgb = np.asarray(
            Image.fromarray(rgb).resize(
                (depth.shape[1], depth.shape[0]), Image.Resampling.BILINEAR
            )
        )
    return depth, conf, intrinsics, rgb


def integrate_selected_cpu(selected, origin, dims, nvox, args):
    tsdf_sum = np.zeros(nvox, dtype=np.float32)
    weight_sum = np.zeros(nvox, dtype=np.float32)
    color_sum = np.zeros((nvox, 3), dtype=np.float32)
    total_votes = 0
    for index, item in enumerate(selected, 1):
        depth, conf, intrinsics, rgb = load_integration_arrays(item)
        votes = integrate_projective_view(
            origin,
            dims,
            args.voxel_size,
            depth,
            conf,
            rgb,
            intrinsics,
            item["rotation"],
            item["scale"],
            item["translation"],
            args.truncation,
            args.integration_conf_quantile,
            args.projective_chunk_size,
            item["view_weight"],
            tsdf_sum,
            weight_sum,
            color_sum,
            args.edge_preserve,
            args.edge_depth_gradient_quantile,
            args.edge_truncation_scale,
        )
        total_votes += votes
        item["summary"]["num_splat_votes"] = int(votes)
        print(
            f"[integrate {index}/{len(selected)} cpu] {item['image_name']} "
            f"weight={item['view_weight']:.3f} votes={votes}"
        )
    return tsdf_sum, weight_sum, color_sum, total_votes


def integrate_selected_cuda(
    selected,
    origin,
    dims,
    nvox,
    args,
    choice: BackendChoice,
):
    accumulator = TorchTsdfAccumulator(nvox)
    total_votes = 0
    try:
        for index, item in enumerate(selected, 1):
            depth, conf, intrinsics, rgb = load_integration_arrays(item)
            depth_grad = depth_gradient_map(depth) if args.edge_preserve else None
            votes = accumulator.integrate(
                origin,
                dims,
                args.voxel_size,
                depth,
                conf,
                rgb,
                intrinsics,
                item["rotation"],
                item["scale"],
                item["translation"],
                args.truncation,
                args.integration_conf_quantile,
                choice.chunk_size,
                item["view_weight"],
                depth_grad,
                args.edge_depth_gradient_quantile,
                args.edge_truncation_scale,
            )
            total_votes += votes
            item["summary"]["num_splat_votes"] = int(votes)
            print(
                f"[integrate {index}/{len(selected)} cuda] {item['image_name']} "
                f"weight={item['view_weight']:.3f} votes={votes}"
            )
        arrays = accumulator.to_numpy()
    finally:
        accumulator.release()
    return arrays[0], arrays[1], arrays[2], total_votes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense_dir", required=True, type=Path)
    parser.add_argument("--colmap_model", required=True, type=Path)
    parser.add_argument("--image_dir", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--bounds_ply", required=True, type=Path)
    parser.add_argument("--voxel_size", type=float, default=0.025)
    parser.add_argument("--truncation", type=float, default=0.050)
    parser.add_argument("--bounds_pad", type=float, default=0.18)
    parser.add_argument("--integration_conf_quantile", type=float, default=0.30)
    parser.add_argument("--projective_chunk_size", type=int, default=200000)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--gpu_chunk_size", type=int, default=1000000)
    parser.add_argument("--registration_conf_quantile", type=float, default=0.10)
    parser.add_argument("--min_corr", type=int, default=30)
    parser.add_argument("--min_inliers", type=int, default=20)
    parser.add_argument("--max_corr", type=int, default=30000)
    parser.add_argument("--robust_rounds", type=int, default=5)
    parser.add_argument("--max_view_rmse_frac", type=float, default=0.045)
    parser.add_argument("--rmse_reference_quantile", type=float, default=0.25)
    parser.add_argument("--min_view_weight", type=float, default=0.20)
    parser.add_argument("--min_weight", type=float, default=1.20)
    parser.add_argument("--min_valid_corners", type=int, default=6)
    parser.add_argument("--min_component_faces", type=int, default=1700)
    parser.add_argument("--edge_preserve", action="store_true")
    parser.add_argument("--edge_depth_gradient_quantile", type=float, default=0.85)
    parser.add_argument("--edge_truncation_scale", type=float, default=0.50)
    parser.add_argument("--minimal_outputs", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _, images, points3d = read_colmap_model(args.colmap_model)
    views = list(iter_dense_views(args.dense_dir))

    registered = []
    summaries = []
    print(f"[registration] candidates={len(views)}")
    for index, view in enumerate(views, 1):
        summary = {
            "window_id": view["window_id"],
            "local_view_index": int(view["local_view_index"]),
            "image_name": view["image_name"],
        }
        try:
            depth = load_scalar(view["depth"])
            conf = load_scalar(view["conf"])
            intrinsics = np.load(view["intrinsics"]).astype(np.float64)
            _, rotation, scale, translation, fit = register_view_to_colmap(
                view["image_name"],
                depth,
                conf,
                intrinsics,
                images,
                points3d,
                args.image_dir,
                args,
                return_point_map=False,
            )
            accepted = float(fit.get("rmse_frac_inlier", 999.0)) <= args.max_view_rmse_frac
            summary.update({"registration_accepted": bool(accepted), **fit})
            if accepted:
                registered.append(
                    {
                        **view,
                        "rotation": rotation,
                        "scale": float(scale),
                        "translation": translation,
                        "fit": fit,
                        "summary": summary,
                    }
                )
        except Exception as exc:
            summary.update({"registration_accepted": False, "reason": str(exc)})
        summaries.append(summary)
        if index % 20 == 0:
            print(f"[registration {index}/{len(views)}] accepted={len(registered)}")

    best_by_image = {}
    for item in registered:
        name = item["image_name"]
        key = (
            float(item["fit"].get("rmse_inlier", np.inf)),
            -int(item["fit"].get("num_corr_inlier", 0)),
            item["window_id"],
        )
        if name not in best_by_image or key < best_by_image[name][0]:
            best_by_image[name] = (key, item)
    selected = [pair[1] for pair in best_by_image.values()]
    selected.sort(key=lambda x: (x["image_name"], x["window_id"]))
    selected_ids = {(x["window_id"], x["local_view_index"]) for x in selected}

    rmse = np.asarray([float(x["fit"]["rmse_inlier"]) for x in selected], dtype=np.float64)
    rmse_ref = float(np.quantile(rmse, args.rmse_reference_quantile)) if len(rmse) else 1.0
    for item in registered:
        ident = (item["window_id"], item["local_view_index"])
        item["summary"]["selected_for_integration"] = ident in selected_ids
        if ident not in selected_ids:
            item["summary"]["selection_reason"] = "duplicate_original_image"
    for item in selected:
        r = max(float(item["fit"]["rmse_inlier"]), 1e-8)
        view_weight = float(np.clip((rmse_ref / r) ** 2, args.min_view_weight, 1.0))
        item["view_weight"] = view_weight
        item["summary"]["view_weight"] = view_weight
        item["summary"]["selection_reason"] = "best_rmse_for_original_image"

    origin, hi, dims = build_bounds(args.bounds_ply, args.bounds_pad, args.voxel_size)
    nvox = int(np.prod(dims, dtype=np.int64))
    print(
        f"[selection] registered={len(registered)} unique_images={len(selected)} "
        f"rmse_reference={rmse_ref:.6f}"
    )
    print(f"[grid] dims={tuple(int(x) for x in dims)} voxels={nvox}")
    choice = choose_backend(args.device, nvox, args.gpu_chunk_size)
    backend_report = {
        "requested": choice.requested,
        "selected": choice.name,
        "chunk_size": int(choice.chunk_size),
        "reason": choice.reason,
        **choice.details,
    }
    print(
        f"[compute] requested={choice.requested} selected={choice.name} "
        f"chunk={choice.chunk_size} reason={choice.reason}"
    )
    if choice.name == "cuda":
        try:
            tsdf_sum, weight_sum, color_sum, total_votes = integrate_selected_cuda(
                selected, origin, dims, nvox, args, choice
            )
        except RuntimeError as exc:
            error_text = str(exc).lower()
            recoverable_cuda_error = any(
                marker in error_text
                for marker in (
                    "out of memory",
                    "cuda error",
                    "cuda driver",
                    "no kernel image",
                    "invalid device",
                )
            )
            if args.device != "auto" or not recoverable_cuda_error:
                raise
            print(
                "[compute] CUDA failed; restarting integration on CPU: "
                f"{exc}"
            )
            backend_report["selected"] = "cpu"
            backend_report["reason"] = "cuda_runtime_fallback_cpu"
            backend_report["cuda_error"] = str(exc)
            tsdf_sum, weight_sum, color_sum, total_votes = integrate_selected_cpu(
                selected, origin, dims, nvox, args
            )
    else:
        tsdf_sum, weight_sum, color_sum, total_votes = integrate_selected_cpu(
            selected, origin, dims, nvox, args
        )

    known = weight_sum > 0
    tsdf = np.ones(nvox, dtype=np.float32)
    tsdf[known] = tsdf_sum[known] / np.maximum(weight_sum[known], 1e-8)
    colors = np.zeros((nvox, 3), dtype=np.float32)
    colors[known] = color_sum[known] / np.maximum(weight_sum[known, None], 1e-8)
    shape = tuple(int(x) for x in dims)
    points, out_colors, faces = extract_surface_nets(
        tsdf.reshape(shape),
        weight_sum.reshape(shape),
        colors.reshape(shape + (3,)),
        origin,
        args.voxel_size,
        args.min_weight,
        args.min_valid_corners,
    )
    faces_before_filter = int(len(faces))
    points, out_colors, faces = filter_small_components(
        points, out_colors, faces, args.min_component_faces
    )
    mesh_path = args.out_dir / "tsdf_dedup_rmse_mesh.ply"
    write_ply_mesh(mesh_path, points, out_colors, faces)
    if not args.minimal_outputs:
        write_ply_points(args.out_dir / "tsdf_dedup_rmse_vertices.ply", points, out_colors)

    report = {
        "params": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "grid_origin": origin.tolist(),
        "grid_hi": hi.tolist(),
        "grid_dims": [int(x) for x in dims],
        "num_voxels": nvox,
        "num_known_voxels": int(np.count_nonzero(known)),
        "known_fraction": float(np.count_nonzero(known) / max(nvox, 1)),
        "num_candidate_views": len(views),
        "num_registered_views": len(registered),
        "num_unique_original_images": len(best_by_image),
        "num_selected_views": len(selected),
        "rmse_reference": rmse_ref,
        "selected_rmse_p50": float(np.percentile(rmse, 50)) if len(rmse) else None,
        "selected_rmse_p90": float(np.percentile(rmse, 90)) if len(rmse) else None,
        "num_splat_votes": int(total_votes),
        "compute_backend": backend_report,
        "num_vertices": int(len(points)),
        "num_faces_before_component_filter": faces_before_filter,
        "num_faces": int(len(faces)),
        "mesh": str(mesh_path),
        "views": summaries,
    }
    with (args.out_dir / "tsdf_dedup_rmse_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(
        f"[done] selected={len(selected)} known={report['num_known_voxels']} "
        f"vertices={len(points)} faces={len(faces)}"
    )
    print(f"[out] {args.out_dir}")


if __name__ == "__main__":
    main()
