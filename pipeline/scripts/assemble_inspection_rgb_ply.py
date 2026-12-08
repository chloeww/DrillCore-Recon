#!/usr/bin/env python3
"""Assemble the inspection branch into one photographic RGB point-cloud PLY."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ply_io import read_ply_mesh, write_ply_points


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Combine RGB samples from the thin surface and consensus anomaly/"
            "fracture-wall evidence into one point-only RGB PLY. Input faces are "
            "deliberately discarded."
        )
    )
    parser.add_argument("--thin_mesh", required=True, type=Path)
    parser.add_argument("--anomaly_ply", required=True, type=Path)
    parser.add_argument("--out_ply", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    base_points, base_rgb, base_faces = read_ply_mesh(args.thin_mesh)
    anomaly_points, anomaly_rgb, anomaly_faces = read_ply_mesh(args.anomaly_ply)

    points = np.vstack([base_points, anomaly_points])
    colors = np.vstack([base_rgb, anomaly_rgb])
    write_ply_points(args.out_ply, points, colors)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "thin_mesh": str(args.thin_mesh),
        "anomaly_ply": str(args.anomaly_ply),
        "output_ply": str(args.out_ply),
        "num_thin_vertices": int(len(base_points)),
        "num_thin_faces": int(len(base_faces)),
        "num_anomaly_vertices": int(len(anomaly_points)),
        "num_anomaly_faces": int(len(anomaly_faces)),
        "num_output_vertices": int(len(points)),
        "num_output_faces": 0,
        "rgb_vertex_count": int(len(colors)),
        "output_type": "rgb_point_cloud",
        "input_faces_discarded": int(len(base_faces) + len(anomaly_faces)),
    }
    args.report.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[done] global_crack_surface_rgb vertices={len(points)} faces=0")
    print(f"[out] {args.out_ply}")


if __name__ == "__main__":
    main()
