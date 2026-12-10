"""Paired fracture and tray-row bootstrap intervals for the paired RGB and COLMAP dip errors.

Both reconstruction methods use the same trimmed-L1 plane estimator.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def statistics(errors):
    rgb, colmap = errors[:, :, 0], errors[:, :, 1]
    difference = rgb - colmap
    med_rgb, med_colmap = np.median(rgb, axis=1), np.median(colmap, axis=1)
    return np.column_stack((rgb.mean(1), colmap.mean(1), difference.mean(1),
                            med_rgb, med_colmap, med_rgb - med_colmap,
                            np.median(difference, axis=1)))


def bootstrap(comparison):
    data = pd.read_csv(comparison, dtype={"rgb_id": str, "colmap_ids": str})
    paired = data.dropna(subset=["rgb_l1_dip_deg", "colmap_l1_dip_deg"]).reset_index(drop=True)
    keys = ["set", "row", "colmap_ids"]
    if paired.empty or paired[keys].isna().any().any() or paired.duplicated(keys).any():
        raise ValueError("Expected uniquely identified fracture pairs with validation set and tray row.")
    errors = paired[["rgb_l1_error_deg", "colmap_l1_error_deg"]].to_numpy()
    dips = paired[["rgb_l1_dip_deg", "colmap_l1_dip_deg"]].to_numpy()
    if not np.isfinite(errors).all():
        raise ValueError("Missing or nonfinite absolute error in a matched pair.")
    np.testing.assert_allclose(errors, np.abs(dips - paired.manual_dip_deg.to_numpy()[:, None]))

    draws = 20000
    rng = np.random.default_rng(20261209)
    strata = [group for _, group in paired.groupby("set")]
    sampled = np.column_stack([rng.choice(group.index, (draws, len(group))) for group in strata])
    fracture_draws = statistics(errors[sampled])
    blocks = [[row.index.to_numpy() for _, row in group.groupby("row")] for group in strata]
    row_draws = []
    for _ in range(draws):
        indices = np.concatenate([rows[j] for rows in blocks
                                  for j in rng.integers(len(rows), size=len(rows))])
        row_draws.append(statistics(errors[indices][None, :, :])[0])

    metrics = ["RGB MAE", "COLMAP MAE", "difference in MAE", "RGB median absolute error",
               "COLMAP median absolute error", "difference of median absolute errors",
               "median paired absolute-error difference"]
    results = pd.DataFrame({"metric": metrics, "estimate": statistics(errors[None, :, :])[0]})
    for name, samples in [("paired", fracture_draws), ("row_block", row_draws)]:
        results[[name + "_lo", name + "_hi"]] = np.percentile(samples, [2.5, 97.5], axis=0).T
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    result = bootstrap(args.comparison)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output_csv, index=False, mode="x")
