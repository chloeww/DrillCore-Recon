#!/usr/bin/env python3
"""Estimate a deterministic similarity-covariant scale from registered points.

The estimator keeps the reconstruction in its original SfM coordinate frame.
It only measures a robust long-axis span that downstream stages use to convert
one fixed dimensionless parameter profile into scene-coordinate distances.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ply_io import read_ply_mesh


ESTIMATOR_NAME = "registered_pca_percentile_span_v1"


def estimate_scene_scale(
    points: np.ndarray,
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
    min_points: int = 1000,
) -> dict:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected Nx3 points, got shape {points.shape}")

    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    if len(points) < int(min_points):
        raise ValueError(
            f"Too few finite registered points for scale estimation: "
            f"{len(points)} < {int(min_points)}"
        )
    if not 0.0 <= lower_quantile < upper_quantile <= 1.0:
        raise ValueError(
            "Quantiles must satisfy 0 <= lower_quantile < upper_quantile <= 1"
        )

    center = np.median(points, axis=0)
    centered = points - center[None, :]
    covariance = centered.T @ centered / max(len(centered) - 1, 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    axis = eigenvectors[:, order[0]]

    # Make the reported axis sign deterministic. The measured span itself is
    # sign invariant, but a stable report is useful for reproducibility.
    dominant_component = int(np.argmax(np.abs(axis)))
    if axis[dominant_component] < 0:
        axis = -axis

    projection = centered @ axis
    lower = float(np.quantile(projection, lower_quantile))
    upper = float(np.quantile(projection, upper_quantile))
    span = upper - lower
    if not np.isfinite(span) or span <= np.finfo(np.float64).eps:
        raise ValueError(f"Degenerate registered-point span: {span}")

    second = max(float(eigenvalues[1]), np.finfo(np.float64).eps)
    return {
        "estimator": ESTIMATOR_NAME,
        "lower_quantile": float(lower_quantile),
        "upper_quantile": float(upper_quantile),
        "num_input_points": int(len(finite)),
        "num_finite_points": int(len(points)),
        "center": center.tolist(),
        "principal_axis": axis.tolist(),
        "eigenvalues": eigenvalues.tolist(),
        "principal_to_secondary_variance_ratio": float(eigenvalues[0] / second),
        "projected_lower": lower,
        "projected_upper": upper,
        "scene_scale": float(span),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registered_ply", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--lower_quantile", type=float, default=0.01)
    parser.add_argument("--upper_quantile", type=float, default=0.99)
    parser.add_argument("--min_points", type=int, default=1000)
    args = parser.parse_args()

    points, _, _ = read_ply_mesh(args.registered_ply)
    report = estimate_scene_scale(
        points,
        lower_quantile=args.lower_quantile,
        upper_quantile=args.upper_quantile,
        min_points=args.min_points,
    )
    report["registered_ply"] = str(args.registered_ply.resolve())
    report["report"] = str(args.report.resolve())

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[scene-scale] points={report['num_finite_points']} "
        f"span={report['scene_scale']:.12g} "
        f"q={report['lower_quantile']:.3f}/{report['upper_quantile']:.3f}"
    )
    print(f"[out] {args.report}")


if __name__ == "__main__":
    main()
