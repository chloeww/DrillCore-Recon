"""Verify synthetic geometry, source deduplication and two-source RGB consensus."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline" / "scripts"))
from extract_dense_crack_wall_from_views import voxel_consensus
from ply_io import read_ply_mesh


def check(root):
    result = root / "result"
    timing = json.loads((result / "pipeline_timing.json").read_text())
    assert timing["summary"]["completed_stages"] == 8
    assert timing["summary"]["status"] == "ok"
    rgb, _, _ = read_ply_mesh(result / "global_crack_surface_rgb/global_crack_surface_rgb_vertices.ply")
    mesh, _, faces = read_ply_mesh(result / "tsdf_optimized_rgb/tsdf_optimized_rgb_mesh.ply")
    assert len(rgb) and len(mesh) and len(faces)
    assert np.isfinite(rgb).all() and np.isfinite(mesh).all()
    report = json.loads((result / "tsdf_optimized_rgb/tsdf_dedup_rmse_report.json").read_text())
    assert (report["num_registered_views"], report["num_selected_views"]) == (6, 4)

    points = np.array([[0.001, 0, 0], [0.003, 0, 0], [0.010, 0, 0], [0.011, 0, 0]])
    colours = np.full((4, 3), 120, dtype=np.uint8)
    centres, _, _, support = voxel_consensus(points, colours, np.zeros(4), np.array([0, 1, 1, 1]), 0.006, 2, 2)
    np.testing.assert_allclose(centres, [[0.002, 0, 0]])
    np.testing.assert_array_equal(support, [2])
    with (root / "evaluation/summary_metrics.csv").open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["model"] for row in rows} == {"RGB", "TSDF"}
    assert all(int(row["images"]) == 4 and float(row["mean_visible_pixel_pct"]) > 0 for row in rows)
    print(f"Passed: {len(rgb)} RGB vertices, {len(faces)} mesh faces, 4 selected views and 2 evaluated models.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    check(parser.parse_args().scene)

