#!/usr/bin/env python3
"""Boundary- and feature-aware normal-direction mesh denoising.

The topology and vertex colours are preserved.  Vertex motion is restricted to
the locally estimated PCA normal, open boundaries (plus configurable one-ring
neighbours) are fixed, and edges with a large normal change receive no weight.
This targets high-frequency TSDF depth noise without bridging cracks or closing
holes.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from fuse_registered_windows_heightfield import write_ply_mesh
from ply_io import read_ply_mesh


PRESETS = {
    "light": {
        "iterations": 3,
        "step": 0.45,
        "max_step": 0.0030,
        "height_sigma": 0.012,
        "normal_sigma": 0.18,
        "feature_angle_deg": 38.0,
        "max_total_displacement": 0.008,
    },
    "medium": {
        "iterations": 6,
        "step": 0.50,
        "max_step": 0.0040,
        "height_sigma": 0.016,
        "normal_sigma": 0.22,
        "feature_angle_deg": 45.0,
        "max_total_displacement": 0.015,
    },
    "strong": {
        "iterations": 10,
        "step": 0.55,
        "max_step": 0.0050,
        "height_sigma": 0.022,
        "normal_sigma": 0.28,
        "feature_angle_deg": 55.0,
        "max_total_displacement": 0.025,
    },
}


def build_unique_edges(faces: np.ndarray):
    edges = np.concatenate(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0
    ).astype(np.int64)
    edges = np.sort(edges, axis=1)
    return np.unique(edges, axis=0, return_counts=True)


def boundary_mask(num_vertices: int, edges: np.ndarray, counts: np.ndarray, rings: int):
    boundary = np.zeros(num_vertices, dtype=bool)
    boundary_edges = edges[counts == 1]
    if len(boundary_edges):
        boundary[np.unique(boundary_edges)] = True
    frozen = boundary.copy()
    frontier = boundary.copy()
    for _ in range(max(0, int(rings))):
        touch = frontier[edges[:, 0]] | frontier[edges[:, 1]]
        next_frontier = np.zeros(num_vertices, dtype=bool)
        next_frontier[edges[touch].reshape(-1)] = True
        next_frontier &= ~frozen
        frozen |= next_frontier
        frontier = next_frontier
    return boundary, frozen


def pca_normals(points: np.ndarray, edges: np.ndarray) -> np.ndarray:
    num_vertices = len(points)
    a, b = edges[:, 0], edges[:, 1]
    d = points[b].astype(np.float64) - points[a].astype(np.float64)
    covariance = np.zeros((num_vertices, 3, 3), dtype=np.float64)
    for row in range(3):
        for col in range(row, 3):
            value = d[:, row] * d[:, col]
            np.add.at(covariance[:, row, col], a, value)
            np.add.at(covariance[:, row, col], b, value)
            if row != col:
                covariance[:, col, row] = covariance[:, row, col]
    _, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0]
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return normals


def normal_residual(points: np.ndarray, edges: np.ndarray, normals: np.ndarray):
    a, b = edges[:, 0], edges[:, 1]
    d = points[b].astype(np.float64) - points[a].astype(np.float64)
    dot = np.abs(np.einsum("ij,ij->i", normals[a], normals[b]))
    valid_edge = dot >= math.cos(math.radians(60.0))
    hi = np.einsum("ij,ij->i", d, normals[a])
    hj = np.einsum("ij,ij->i", -d, normals[b])
    total = np.zeros(len(points), dtype=np.float64)
    weight = np.zeros(len(points), dtype=np.float64)
    np.add.at(total, a[valid_edge], hi[valid_edge])
    np.add.at(total, b[valid_edge], hj[valid_edge])
    np.add.at(weight, a[valid_edge], 1.0)
    np.add.at(weight, b[valid_edge], 1.0)
    residual = np.abs(total / np.maximum(weight, 1.0))
    return residual


def bilateral_iteration(
    points: np.ndarray,
    original: np.ndarray,
    edges: np.ndarray,
    frozen: np.ndarray,
    median_edge: float,
    step: float,
    max_step: float,
    height_sigma: float,
    normal_sigma: float,
    feature_angle_deg: float,
    spatial_sigma: float,
    max_total_displacement: float,
):
    normals = pca_normals(points, edges)
    a, b = edges[:, 0], edges[:, 1]
    d = points[b].astype(np.float64) - points[a].astype(np.float64)
    length = np.linalg.norm(d, axis=1)
    normal_dot = np.abs(np.einsum("ij,ij->i", normals[a], normals[b]))
    feature_ok = normal_dot >= math.cos(math.radians(feature_angle_deg))
    normal_weight = np.exp(-0.5 * ((1.0 - normal_dot) / max(normal_sigma, 1e-8)) ** 2)
    spatial_weight = np.exp(
        -0.5 * (length / max(spatial_sigma * median_edge, 1e-8)) ** 2
    )
    common = normal_weight * spatial_weight * feature_ok.astype(np.float64)

    hi = np.einsum("ij,ij->i", d, normals[a])
    hj = np.einsum("ij,ij->i", -d, normals[b])
    wi = common * np.exp(-0.5 * (hi / max(height_sigma, 1e-8)) ** 2)
    wj = common * np.exp(-0.5 * (hj / max(height_sigma, 1e-8)) ** 2)
    scalar_sum = np.zeros(len(points), dtype=np.float64)
    weight_sum = np.zeros(len(points), dtype=np.float64)
    np.add.at(scalar_sum, a, wi * hi)
    np.add.at(scalar_sum, b, wj * hj)
    np.add.at(weight_sum, a, wi)
    np.add.at(weight_sum, b, wj)
    scalar = step * scalar_sum / np.maximum(weight_sum, 1e-12)
    scalar = np.clip(scalar, -max_step, max_step)
    scalar[frozen] = 0.0
    updated = points.astype(np.float64) + scalar[:, None] * normals

    displacement = updated - original.astype(np.float64)
    distance = np.linalg.norm(displacement, axis=1)
    over = distance > max_total_displacement
    if np.any(over):
        displacement[over] *= (
            max_total_displacement / np.maximum(distance[over], 1e-12)
        )[:, None]
        updated[over] = original[over].astype(np.float64) + displacement[over]
    updated[frozen] = original[frozen]
    return updated.astype(np.float32), normals, scalar


def percentiles(values):
    return {
        "p50": float(np.percentile(values, 50)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(np.max(values)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="medium")
    parser.add_argument("--boundary_rings", type=int, default=1)
    parser.add_argument("--spatial_sigma", type=float, default=1.8)
    parser.add_argument(
        "--max_step",
        type=float,
        default=None,
        help="Optional scene-scale-resolved override of the preset maximum step",
    )
    parser.add_argument(
        "--height_sigma",
        type=float,
        default=None,
        help="Optional scene-scale-resolved override of the preset height sigma",
    )
    parser.add_argument(
        "--max_total_displacement",
        type=float,
        default=None,
        help="Optional scene-scale-resolved override of the preset displacement cap",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    points, colors, faces = read_ply_mesh(args.mesh)
    original = points.copy()
    edges, edge_counts = build_unique_edges(faces)
    edge_length = np.linalg.norm(points[edges[:, 1]] - points[edges[:, 0]], axis=1)
    median_edge = float(np.median(edge_length))
    boundary, frozen = boundary_mask(
        len(points), edges, edge_counts, args.boundary_rings
    )
    config = dict(PRESETS[args.preset])
    for key in ("max_step", "height_sigma", "max_total_displacement"):
        value = getattr(args, key)
        if value is not None:
            if not np.isfinite(value) or value <= 0:
                parser.error(f"--{key} must be finite and positive")
            config[key] = float(value)
    before_normals = pca_normals(points, edges)
    before_residual = normal_residual(points, edges, before_normals)
    iteration_stats = []

    print(
        f"[mesh] vertices={len(points)} faces={len(faces)} edges={len(edges)} "
        f"boundary={int(np.count_nonzero(boundary))} frozen={int(np.count_nonzero(frozen))}"
    )
    for iteration in range(config["iterations"]):
        points, _, scalar = bilateral_iteration(
            points,
            original,
            edges,
            frozen,
            median_edge,
            config["step"],
            config["max_step"],
            config["height_sigma"],
            config["normal_sigma"],
            config["feature_angle_deg"],
            args.spatial_sigma,
            config["max_total_displacement"],
        )
        stat = {
            "iteration": iteration + 1,
            "step_abs_p50": float(np.percentile(np.abs(scalar), 50)),
            "step_abs_p95": float(np.percentile(np.abs(scalar), 95)),
            "step_abs_max": float(np.max(np.abs(scalar))),
        }
        iteration_stats.append(stat)
        print(
            f"[iteration {iteration + 1}/{config['iterations']}] "
            f"step_p95={stat['step_abs_p95']:.6f} max={stat['step_abs_max']:.6f}"
        )

    after_normals = pca_normals(points, edges)
    after_residual = normal_residual(points, edges, after_normals)
    displacement = np.linalg.norm(points - original, axis=1)
    output_mesh = args.out_dir / f"tsdf_dedup_rmse_mesh_denoised_{args.preset}.ply"
    write_ply_mesh(output_mesh, points, colors, faces)
    report = {
        "params": {
            "mesh": str(args.mesh),
            "out_dir": str(args.out_dir),
            "preset": args.preset,
            "boundary_rings": args.boundary_rings,
            "spatial_sigma": args.spatial_sigma,
            **config,
        },
        "num_vertices": int(len(points)),
        "num_faces": int(len(faces)),
        "num_edges": int(len(edges)),
        "num_boundary_vertices": int(np.count_nonzero(boundary)),
        "num_frozen_vertices": int(np.count_nonzero(frozen)),
        "median_edge_length": median_edge,
        "normal_residual_before": percentiles(before_residual[~frozen]),
        "normal_residual_after": percentiles(after_residual[~frozen]),
        "displacement": percentiles(displacement),
        "iteration_stats": iteration_stats,
        "output_mesh": str(output_mesh),
    }
    with (args.out_dir / f"denoise_report_{args.preset}.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(
        f"[done] preset={args.preset} residual_p90="
        f"{report['normal_residual_before']['p90']:.6f}->"
        f"{report['normal_residual_after']['p90']:.6f} "
        f"displacement_p95={report['displacement']['p95']:.6f}"
    )
    print(f"[out] {output_mesh}")


if __name__ == "__main__":
    main()
