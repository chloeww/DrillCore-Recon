"""Measure the effect of removing accepted recovery vertices from the original RGB crops."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from dip import trimmed_l1_plane
from dip_geometry import projected_angles, read_ply_points

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline" / "scripts"))
from ply_io import read_ply_mesh


def branch_index(case):
    full, full_rgb, _ = read_ply_mesh(case / "global_crack_surface_rgb/global_crack_surface_rgb_vertices.ply")
    thin, thin_rgb, _ = read_ply_mesh(case / "work/02_inspection_thin_surface/thin_surface_mesh.ply")
    recovered, recovered_rgb, _ = read_ply_mesh(case / "work/03_inspection_anomalies/dense_crack_wall_consensus_rgb.ply")
    np.testing.assert_allclose(full, np.vstack([thin, recovered]), rtol=0, atol=6e-7)
    np.testing.assert_array_equal(full_rgb, np.vstack([thin_rgb, recovered_rgb]))
    return cKDTree(full), len(thin)


def heightfield_mask(points, tree, boundary):
    distances, indices = tree.query(points)
    if np.any(distances != 0):
        raise ValueError("The crop must contain original assembled RGB vertices in the same coordinate frame.")
    keep = indices < boundary
    for nearby, retained in zip(tree.query_ball_point(points, 1e-6), keep):
        if np.any((np.asarray(nearby) < boundary) != retained):
            raise ValueError("Crop vertex has ambiguous branch membership.")
    return keep


def fit(points, frame, reference):
    result = trimmed_l1_plane(points)
    dip = np.nan
    if result["status"] == "ok":
        dip = projected_angles(result["normal"], frame)[1]
        if not np.isfinite(dip):
            raise ValueError("The estimator returned a nonfinite dip.")
    return {"status": result["status"], "accepted": result["status"] == "ok",
            "converged": result.get("converged"), "iterations": result.get("iterations"),
            "dip": dip, "ae": abs(dip - reference), "kept": result.get("n_kept")}


def evaluate(root, comparison):
    data = pd.read_csv(comparison, dtype={"rgb_id": str, "colmap_ids": str})
    paired = data.dropna(subset=["rgb_l1_dip_deg", "colmap_l1_dip_deg"])
    if paired.empty or paired[["case_internal", "rgb_id", "manual_dip_deg"]].isna().any().any():
        raise ValueError("Matched fractures require a case, RGB crop ID and manual reference.")
    if paired.duplicated(["case_internal", "rgb_id"]).any():
        raise ValueError("Duplicate RGB crop in matched fractures.")
    rows = []
    for case_id, group in paired.groupby("case_internal"):
        case = root / "testcase" / f"case{case_id}"
        tree, boundary = branch_index(case)
        raw = json.loads((case / "corebox_reference/corebox_reference_frame.json").read_text(encoding="utf-8"))
        frame = raw.get("chosen_reference_frame", raw)
        for row in group.itertuples():
            crop = read_ply_points(case / "fractures" / (row.rgb_id + ".ply"))
            keep = heightfield_mask(crop, tree, boundary)
            full = fit(crop, frame, row.manual_dip_deg)
            thin = fit(crop[keep], frame, row.manual_dip_deg)
            np.testing.assert_allclose(full["dip"], row.rgb_l1_dip_deg, atol=1e-6, rtol=0)
            rows.append(dict(case_internal=case_id, row=row.row, rgb_id=row.rgb_id, colmap_ids=row.colmap_ids,
                             manual_dip_deg=row.manual_dip_deg, full_count=len(crop), heightfield_count=keep.sum(),
                             recovered_count=(~keep).sum(), recovered_proportion=(~keep).mean(),
                             **{"full_" + key: value for key, value in full.items()},
                             **{"thin_" + key: value for key, value in thin.items()},
                             full_minus_heightfield_abs_error_deg=full["ae"] - thin["ae"]))
    return pd.DataFrame(rows)


def summarize(data):
    summaries = []
    for name, group in [("All", data), ("Recovery present", data[data.recovered_count > 0]),
                        ("No recovery", data[data.recovered_count == 0]),
                        ("Converged pairs only", data[data.full_converged.eq(True) & data.thin_converged.eq(True)])]:
        pairs = group[group.full_accepted & group.thin_accepted]
        delta = pairs.full_minus_heightfield_abs_error_deg
        summaries.append(dict(group=name, n=len(group), full_accepted=group.full_accepted.sum(),
                              thin_accepted=group.thin_accepted.sum(), full_mean=pairs.full_ae.mean(),
                              thin_mean=pairs.thin_ae.mean(), full_median=pairs.full_ae.median(),
                              thin_median=pairs.thin_ae.median(), mean_paired=delta.mean(),
                              median_paired=delta.median(), full_lower=(delta < -1e-10).sum(),
                              thin_lower=(delta > 1e-10).sum(), tied=(delta.abs() <= 1e-10).sum()))
    return pd.DataFrame(summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("output_dir", type=Path, help="New directory for fracture and summary CSV files")
    args = parser.parse_args()
    results = evaluate(args.archive, args.comparison)
    summary = summarize(results)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    results.to_csv(args.output_dir / "fractures.csv", index=False)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
