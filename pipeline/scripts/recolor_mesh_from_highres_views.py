#!/usr/bin/env python3
"""
Recolor an existing mesh from the original high-resolution RGB images.

The TSDF mesh geometry can be acceptable while vertex colors still look blurred
because they were fused from low-resolution dense RGB and/or averaged across
views.  This script keeps the mesh geometry unchanged, projects each vertex back
into registered dense views, checks depth consistency, and assigns the sharpest
high-resolution original-image color from the best supporting view.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from extract_dense_crack_wall_from_views import load_scalar, register_view_to_colmap
from fuse_registered_windows_heightfield import write_ply_mesh, write_ply_points
from ply_io import read_ply_mesh
from register_vggt_windows_to_colmap_support import read_colmap_model, sample_bilinear


def iter_dense_views(dense_dir: Path):
    for wdir in sorted(p for p in dense_dir.iterdir() if p.is_dir()):
        meta_path = wdir / "dense_meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for view in meta.get("views", []):
            local_idx = int(view["local_view_index"])
            prefix = f"view_{local_idx:02d}"
            yield {
                "window_id": wdir.name,
                "local_view_index": local_idx,
                "image_name": str(view["image_name"]),
                "depth": wdir / f"{prefix}_depth.npy",
                "conf": wdir / f"{prefix}_conf.npy",
                "rgb": wdir / f"{prefix}_rgb.png",
                "intrinsics": wdir / f"{prefix}_intrinsics.npy",
            }


def sample_image_nearest(img: np.ndarray, xy: np.ndarray):
    h, w = img.shape[:2]
    x = np.rint(xy[:, 0]).astype(np.int64)
    y = np.rint(xy[:, 1]).astype(np.int64)
    valid = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    out = np.zeros((len(xy), 3), dtype=np.uint8)
    if np.any(valid):
        out[valid] = img[y[valid], x[valid]]
    return out, valid


def sample_image_bilinear(img: np.ndarray, xy: np.ndarray):
    vals, valid = sample_bilinear(img, xy)
    return np.clip(vals, 0, 255).astype(np.uint8), valid


def support_colors(support: np.ndarray):
    support = support.astype(np.float64)
    hi = max(float(np.percentile(support, 95)) if len(support) else 1.0, 1.0)
    t = np.clip(support / hi, 0.0, 1.0)
    colors = np.zeros((len(support), 3), dtype=np.uint8)
    colors[:, 0] = np.clip(255 * (1.0 - t), 0, 255).astype(np.uint8)
    colors[:, 1] = np.clip(80 + 160 * t, 0, 255).astype(np.uint8)
    colors[:, 2] = np.clip(40 + 60 * (1.0 - t), 0, 255).astype(np.uint8)
    return colors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", required=True, type=Path)
    parser.add_argument("--dense_dir", required=True, type=Path)
    parser.add_argument("--colmap_model", required=True, type=Path)
    parser.add_argument("--image_dir", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--depth_tolerance", type=float, default=0.055)
    parser.add_argument("--conf_quantile", type=float, default=0.55)
    parser.add_argument("--sample_mode", choices=["nearest", "bilinear"], default="nearest")
    parser.add_argument("--chunk_size", type=int, default=120000)
    parser.add_argument("--registration_conf_quantile", type=float, default=0.10)
    parser.add_argument("--min_corr", type=int, default=30)
    parser.add_argument("--min_inliers", type=int, default=20)
    parser.add_argument("--max_corr", type=int, default=30000)
    parser.add_argument("--robust_rounds", type=int, default=5)
    parser.add_argument("--max_view_rmse_frac", type=float, default=0.045)
    parser.add_argument("--minimal_outputs", action="store_true", help="Write only high-res RGB mesh/vertices and JSON report")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    points, original_colors, faces = read_ply_mesh(args.mesh)
    recolored = original_colors.copy()
    best_score = np.full(len(points), np.inf, dtype=np.float32)
    support = np.zeros(len(points), dtype=np.int32)

    _, images, points3d = read_colmap_model(args.colmap_model)
    view_summaries = []
    for view in iter_dense_views(args.dense_dir):
        summary = {
            "window_id": view["window_id"],
            "local_view_index": view["local_view_index"],
            "image_name": view["image_name"],
        }
        try:
            depth = load_scalar(view["depth"])
            conf = load_scalar(view["conf"])
            intrinsics = np.load(view["intrinsics"]).astype(np.float64)
            dense_h, dense_w = depth.shape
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
            if float(fit.get("rmse_frac_inlier", 999.0)) > args.max_view_rmse_frac:
                summary.update({"accepted": False, "reason": "rmse", **fit})
                view_summaries.append(summary)
                continue

            image_path = args.image_dir / view["image_name"]
            highres = np.asarray(Image.open(image_path).convert("RGB"))
            img_h, img_w = highres.shape[:2]
            conf_values = conf[np.isfinite(conf)]
            conf_thr = float(np.quantile(conf_values, args.conf_quantile)) if len(conf_values) else np.inf
            conf_med = max(float(np.nanmedian(conf_values)) if len(conf_values) else 1.0, 1e-6)
            num_visible = 0
            num_updated = 0
            for start in range(0, len(points), args.chunk_size):
                end = min(len(points), start + args.chunk_size)
                pts = points[start:end].astype(np.float64)
                cam = ((pts - translation[None, :]) / max(float(scale), 1e-12)) @ rotation
                z = cam[:, 2]
                valid = np.isfinite(cam).all(axis=1) & (z > 1e-6)
                xy = np.empty((len(pts), 2), dtype=np.float64)
                xy[:, 0] = float(intrinsics[0, 0]) * cam[:, 0] / np.maximum(z, 1e-12) + float(intrinsics[0, 2])
                xy[:, 1] = float(intrinsics[1, 1]) * cam[:, 1] / np.maximum(z, 1e-12) + float(intrinsics[1, 2])
                depth_s, depth_ok = sample_bilinear(depth, xy)
                conf_s, conf_ok = sample_bilinear(conf, xy)
                valid &= depth_ok & conf_ok & np.isfinite(depth_s) & np.isfinite(conf_s)
                valid &= (depth_s > 1e-6) & (conf_s >= conf_thr)
                if not np.any(valid):
                    continue
                depth_err = np.abs(depth_s - z) * float(scale)
                valid &= depth_err <= args.depth_tolerance
                if not np.any(valid):
                    continue

                orig_xy = xy.copy()
                orig_xy[:, 0] *= float(img_w) / max(float(dense_w), 1.0)
                orig_xy[:, 1] *= float(img_h) / max(float(dense_h), 1.0)
                if args.sample_mode == "nearest":
                    colors, color_ok = sample_image_nearest(highres, orig_xy)
                else:
                    colors, color_ok = sample_image_bilinear(highres, orig_xy)
                valid &= color_ok
                if not np.any(valid):
                    continue
                local_idx = np.flatnonzero(valid)
                global_idx = local_idx + start
                conf_norm = np.clip(conf_s[valid] / conf_med, 0.05, 8.0)
                score = (depth_err[valid] / max(args.depth_tolerance, 1e-8)) - 0.035 * conf_norm
                visible_idx = global_idx
                support[visible_idx] += 1
                better = score.astype(np.float32) < best_score[global_idx]
                if np.any(better):
                    chosen = global_idx[better]
                    best_score[chosen] = score[better].astype(np.float32)
                    recolored[chosen] = colors[local_idx[better]]
                    num_updated += int(np.count_nonzero(better))
                num_visible += int(len(local_idx))

            summary.update({"accepted": True, **fit, "num_visible_vertices": int(num_visible), "num_updated_vertices": int(num_updated)})
        except Exception as exc:
            summary.update({"accepted": False, "reason": str(exc)})
        view_summaries.append(summary)

    out_mesh = args.out_dir / "tsdf_open_surface_mesh_highres_rgb.ply"
    out_vertices = args.out_dir / "tsdf_open_surface_vertices_highres_rgb.ply"
    write_ply_mesh(out_mesh, points, recolored, faces)
    write_ply_points(out_vertices, points, recolored)
    if not args.minimal_outputs:
        write_ply_points(args.out_dir / "tsdf_open_surface_vertices_color_support.ply", points, support_colors(support))

    recolored_mask = np.isfinite(best_score)
    report = {
        "params": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "num_vertices": int(len(points)),
        "num_faces": int(len(faces)),
        "num_recolored_vertices": int(np.count_nonzero(recolored_mask)),
        "recolored_fraction": float(np.count_nonzero(recolored_mask) / max(len(points), 1)),
        "support_p50": float(np.percentile(support, 50)) if len(support) else 0.0,
        "support_p95": float(np.percentile(support, 95)) if len(support) else 0.0,
        "views": view_summaries,
    }
    with (args.out_dir / "tsdf_highres_recolor_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(
        f"[done] recolored={report['num_recolored_vertices']}/{report['num_vertices']} "
        f"fraction={report['recolored_fraction']:.3f}"
    )
    print(f"[out] {args.out_dir}")


if __name__ == "__main__":
    main()
