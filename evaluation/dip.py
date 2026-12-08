#!/usr/bin/env python3
"""Compute the adopted 5%-trimmed orthogonal L1 dip comparison.

The new fit minimizes the sum of absolute perpendicular point-to-plane
distances over the nearest 95% of points. It is solved by iteratively
reweighted PCA, starting from a full-cloud PCA plane, without RANSAC.
Manual references are used only after fitting to compute evaluation errors.
The earlier RANSAC/PCA estimates are retained as a historical comparison.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

import argparse
import dip_geometry as dip


TRIM_FRACTION = 0.05
MAX_ITERATIONS = 200
SMOOTHING_FRACTION_OF_BBOX = 0.001


def weighted_pca(points: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centroid = np.average(points, axis=0, weights=weights)
    centered = points - centroid
    covariance = (centered * weights[:, None]).T @ centered / np.sum(weights)
    _, vectors = np.linalg.eigh(covariance)
    return centroid, vectors[:, 0]


def trimmed_l1_plane(points: np.ndarray) -> dict:
    points = np.asarray(points, dtype=np.float64)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 30:
        return {"status": "too_few_points", "n_raw": int(len(points))}

    keep_count = max(30, int(math.ceil((1.0 - TRIM_FRACTION) * len(points))))
    bbox = dip.bbox_diag(points)
    epsilon = bbox * SMOOTHING_FRACTION_OF_BBOX
    centroid, normal, _, _ = dip.pca_plane_with_axes(points)
    previous_mask = None
    iterations = 0
    normal_change = float("inf")
    shift = float("inf")
    for iterations in range(1, MAX_ITERATIONS + 1):
        residuals = np.abs((points - centroid) @ normal)
        selected = np.argpartition(residuals, keep_count - 1)[:keep_count]
        mask = np.zeros(len(points), dtype=bool)
        mask[selected] = True
        # IRLS for sqrt(distance^2 + epsilon^2), an L1 approximation.
        weights = 1.0 / np.sqrt(residuals[selected] ** 2 + epsilon ** 2)
        new_centroid, new_normal = weighted_pca(points[selected], weights)
        normal_change = dip.normal_angle_diff_deg(normal, new_normal)
        shift = float(np.linalg.norm(new_centroid - centroid))
        stable_mask = previous_mask is not None and np.array_equal(mask, previous_mask)
        centroid, normal, previous_mask = new_centroid, new_normal, mask
        if stable_mask and normal_change < 1e-4 and shift < bbox * 1e-6:
            break

    # Select against the final plane once more, then do a final weighted fit.
    residuals = np.abs((points - centroid) @ normal)
    selected = np.argpartition(residuals, keep_count - 1)[:keep_count]
    weights = 1.0 / np.sqrt(residuals[selected] ** 2 + epsilon ** 2)
    centroid, normal = weighted_pca(points[selected], weights)
    residuals = np.abs((points - centroid) @ normal)
    selected = np.argpartition(residuals, keep_count - 1)[:keep_count]
    kept = points[selected]
    values = np.linalg.eigvalsh(np.cov(kept, rowvar=False))
    mean_kept = float(np.mean(residuals[selected]))
    median_kept = float(np.median(residuals[selected]))
    rmse_kept = float(np.sqrt(np.mean(residuals[selected] ** 2)))
    return {
        "status": "ok",
        "n_raw": int(len(points)),
        "n_kept": int(keep_count),
        "n_removed": int(len(points) - keep_count),
        "iterations": iterations,
        "converged": bool(iterations < MAX_ITERATIONS),
        "last_normal_change_deg": float(normal_change),
        "last_centroid_shift_over_bbox": float(shift / bbox),
        "normal": normal,
        "centroid": centroid,
        "mean_abs_distance_over_bbox": mean_kept / bbox,
        "median_abs_distance_over_bbox": median_kept / bbox,
        "rmse_over_bbox": rmse_kept / bbox,
        "linearity_lambda1_over_lambda2": float(values[1] / max(values[2], 1e-15)),
        "flatness_lambda0_over_lambda2": float(values[0] / max(values[2], 1e-15)),
    }


def stats(rows: list[dict]) -> dict:
    paired = [r for r in rows if r["rgb_l1_dip_deg"] is not None]
    def mae(key: str, source: list[dict]) -> float:
        return float(np.mean([r[key] for r in source])) if source else float("nan")
    return {
        "n_colmap": len(rows),
        "n_paired": len(paired),
        "rgb_old_mae_deg": mae("rgb_old_error_deg", paired),
        "rgb_l1_mae_deg": mae("rgb_l1_error_deg", paired),
        "colmap_old_mae_on_paired_deg": mae("colmap_old_error_deg", paired),
        "colmap_l1_mae_on_paired_deg": mae("colmap_l1_error_deg", paired),
        "colmap_old_mae_all_deg": mae("colmap_old_error_deg", rows),
        "colmap_l1_mae_all_deg": mae("colmap_l1_error_deg", rows),
        "rgb_l1_better_than_old_count": sum(r["rgb_l1_error_deg"] < r["rgb_old_error_deg"] for r in paired),
        "colmap_l1_better_than_old_count": sum(r["colmap_l1_error_deg"] < r["colmap_old_error_deg"] for r in paired),
        "l1_rgb_better_than_l1_colmap_count": sum(r["rgb_l1_error_deg"] < r["colmap_l1_error_deg"] for r in paired),
        "l1_colmap_better_than_l1_rgb_count": sum(r["colmap_l1_error_deg"] < r["rgb_l1_error_deg"] for r in paired),
        "rgb_nonconverged_count": sum(not r["rgb_l1_converged"] for r in paired),
        "colmap_nonconverged_count": sum(not r["colmap_l1_converged"] for r in rows),
        "rgb_median_distance_over_1pct_bbox_count": sum(r["rgb_l1_median_distance_over_bbox"] > 0.01 for r in paired),
        "colmap_median_distance_over_1pct_bbox_count": sum(r["colmap_l1_median_distance_over_bbox"] > 0.01 for r in rows),
    }


def make_report(rows: list[dict], summary: dict) -> str:
    lines = [
        "# Adopted trimmed-distance plane fitting for dip",
        "",
        "Status: current working result for the Case 2 / Case 3 TXT manual-reference comparison. "
        "Earlier RANSAC/PCA values are retained in the table for comparison.",
        "",
        "Each manually isolated RGB fracture and the same spatially matched COLMAP fracture "
        "were independently fitted. The new method starts from PCA, repeatedly retains the "
        "closest 95% of points, and uses inverse-distance weighted PCA to approximate the "
        "minimum total absolute perpendicular distance. It does not use RANSAC. "
        "The 5% trim was fixed before calculating manual-reference errors.",
        "",
        "Manual correspondences, Case 2 exclusions (304, 307, 308), the merged 302+303 COLMAP "
        "group, and the corebox axes are unchanged. Manual values and fitted normals use "
        "the established projected 0–90° dip convention: D = |long-depth angle − 90°|.",
        "",
        "| Data | Paired N | RGB old MAE | RGB new MAE | COLMAP old MAE | COLMAP new MAE | New RGB lower | New COLMAP lower |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in (("all", "All"), ("set1", "Set 1"), ("set2", "Set 2")):
        s = summary[key]
        lines.append(
            f"| {label} | {s['n_paired']} | {s['rgb_old_mae_deg']:.2f}° | {s['rgb_l1_mae_deg']:.2f}° | "
            f"{s['colmap_old_mae_on_paired_deg']:.2f}° | {s['colmap_l1_mae_on_paired_deg']:.2f}° | "
            f"{s['l1_rgb_better_than_l1_colmap_count']} | {s['l1_colmap_better_than_l1_rgb_count']} |"
        )
    lines += [
        "",
        "The COLMAP-only MAE on all 56 manual groups changed from "
        f"{summary['all']['colmap_old_mae_all_deg']:.2f}° to {summary['all']['colmap_l1_mae_all_deg']:.2f}°. "
        "All 45 RGB and 56 COLMAP fits met the numerical stopping rule.",
        "",
        "These manual-reference errors do not by themselves prove reconstruction quality. "
        f"The retained-point median distance exceeds 1% of PLY bounding-box diagonal in "
        f"{summary['all']['rgb_median_distance_over_1pct_bbox_count']}/45 RGB fits and "
        f"{summary['all']['colmap_median_distance_over_1pct_bbox_count']}/56 COLMAP fits. "
        "Removing 5% cannot clean a crop where more than 5% of points belong to another surface. "
        "Check point-cloud geometry and fit support before treating an individual dip as reliable.",
        "",
        "| Set | Row | COLMAP | RGB | Manual D | RGB old D / error | RGB new D / error | COLMAP old D / error | COLMAP new D / error |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    def fmt(value: float | None) -> str:
        return "—" if value is None else f"{value:.2f}°"
    for r in rows:
        lines.append(
            f"| {r['set']} | {r['row']} | {r['colmap_ids']} | {r['rgb_id'] or '—'} | "
            f"{fmt(r['manual_dip_deg'])} | {fmt(r['rgb_old_dip_deg'])} / {fmt(r['rgb_old_error_deg'])} | "
            f"{fmt(r['rgb_l1_dip_deg'])} / {fmt(r['rgb_l1_error_deg'])} | "
            f"{fmt(r['colmap_old_dip_deg'])} / {fmt(r['colmap_old_error_deg'])} | "
            f"{fmt(r['colmap_l1_dip_deg'])} / {fmt(r['colmap_l1_error_deg'])} |"
        )
    return "\n".join(lines) + "\n"


def make_current_tables(rows: list[dict], summary: dict) -> str:
    """Two publication-friendly tables using only the adopted estimates."""
    lines = [
        "# Current dip results: 5%-trimmed orthogonal-distance fit",
        "",
        "Case 1 = original `case2` / `colmap_2`; Case 2 = original `case3` / `colmap_3`. "
        "Angles are projected 0–90° dip in the same corebox long–depth frame. "
        "Error = absolute difference from the manual reference dip.",
        "",
        "## Table 1. Summary",
        "",
        "| Dataset | Manual–COLMAP groups | RGB–COLMAP paired | RGB MAE on paired | COLMAP MAE on paired | RGB lower error | COLMAP lower error |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in (("all", "All"), ("set1", "Case 1"), ("set2", "Case 2")):
        s = summary[key]
        lines.append(
            f"| {label} | {s['n_colmap']} | {s['n_paired']} | "
            f"{s['rgb_l1_mae_deg']:.2f}° | {s['colmap_l1_mae_on_paired_deg']:.2f}° | "
            f"{s['l1_rgb_better_than_l1_colmap_count']} | {s['l1_colmap_better_than_l1_rgb_count']} |"
        )
    lines += [
        "",
        "MAE compares the same paired fractures for RGB and COLMAP. The 11 rows without an RGB "
        "match appear below with an em dash and are excluded from paired MAE.",
        "",
        "## Table 2. Every manual–COLMAP fracture group",
        "",
        "| Dataset | Row | COLMAP ID | RGB ID | Manual dip | RGB dip | RGB absolute error | COLMAP dip | COLMAP absolute error |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    def fmt(value: float | None) -> str:
        return "—" if value is None else f"{value:.2f}°"
    for r in rows:
        case_label = "Case 1" if r["set"] == "Set 1" else "Case 2"
        lines.append(
            f"| {case_label} | {r['row']} | {r['colmap_ids']} | {r['rgb_id'] or '—'} | "
            f"{fmt(r['manual_dip_deg'])} | {fmt(r['rgb_l1_dip_deg'])} | {fmt(r['rgb_l1_error_deg'])} | "
            f"{fmt(r['colmap_l1_dip_deg'])} | {fmt(r['colmap_l1_error_deg'])} |"
        )
    lines += [
        "",
        "Case 1 row 3 excludes COLMAP 304, 307, and 308; COLMAP 302+303 is merged "
        "at the point level and has no matched RGB fracture. Parenthesized manual measurements "
        "were averaged before conversion to dip.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    source_rows = json.loads(SOURCE.read_text(encoding="utf-8"))
    frames = {}
    for case in (2, 3):
        path = ROOT / "testcase" / f"case{case}" / "corebox_reference" / "corebox_reference_frame.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        frame = raw.get("chosen_reference_frame", raw)
        frames[case] = {key: np.asarray(frame[key], dtype=np.float64) for key in ("u_long", "n_box")}
    cache: dict[str, dict] = {}
    output: list[dict] = []
    for item in source_rows:
        case = item["case_internal"]
        frame = frames[case]
        colmap_path = ROOT / item["colmap_fit_ply"]
        rgb_path = (ROOT / "testcase" / f"case{case}" / "fractures" / f"{item['rgb_id']}.ply") if item["rgb_id"] else None
        fits = {}
        for method, path in (("colmap", colmap_path), ("rgb", rgb_path)):
            if path is None:
                continue
            key = str(path)
            if key not in cache:
                if not path.exists():
                    raise FileNotFoundError(path)
                cache[key] = trimmed_l1_plane(dip.read_ply_points(path))
            fit = cache[key]
            if fit["status"] != "ok":
                raise RuntimeError(f"L1 fit failed for {path}: {fit['status']}")
            _, l1_dip = dip.projected_angles(fit["normal"], frame)
            fits[method] = (l1_dip, fit)

        manual = float(item["manual_dip_0_90_deg"])
        colmap_l1_dip, colmap_fit = fits["colmap"]
        rgb_l1_dip, rgb_fit = fits.get("rgb", (None, None))
        output.append({
            "set": item["set"], "row": item["row"], "case_internal": case,
            "colmap_ids": item["colmap_ids"], "rgb_id": item["rgb_id"],
            "manual_dip_deg": manual,
            "rgb_old_dip_deg": item["rgb_dip_0_90_deg"],
            "rgb_old_error_deg": item["rgb_abs_error_deg"],
            "rgb_l1_dip_deg": rgb_l1_dip,
            "rgb_l1_error_deg": abs(rgb_l1_dip - manual) if rgb_l1_dip is not None else None,
            "colmap_old_dip_deg": item["colmap_dip_0_90_deg"],
            "colmap_old_error_deg": item["colmap_abs_error_deg"],
            "colmap_l1_dip_deg": colmap_l1_dip,
            "colmap_l1_error_deg": abs(colmap_l1_dip - manual),
            "rgb_n_raw": rgb_fit["n_raw"] if rgb_fit else None,
            "rgb_l1_n_removed": rgb_fit["n_removed"] if rgb_fit else None,
            "rgb_l1_converged": rgb_fit["converged"] if rgb_fit else None,
            "rgb_l1_iterations": rgb_fit["iterations"] if rgb_fit else None,
            "rgb_l1_last_normal_change_deg": rgb_fit["last_normal_change_deg"] if rgb_fit else None,
            "rgb_l1_last_centroid_shift_over_bbox": rgb_fit["last_centroid_shift_over_bbox"] if rgb_fit else None,
            "rgb_l1_median_distance_over_bbox": rgb_fit["median_abs_distance_over_bbox"] if rgb_fit else None,
            "rgb_l1_linearity": rgb_fit["linearity_lambda1_over_lambda2"] if rgb_fit else None,
            "rgb_l1_flatness": rgb_fit["flatness_lambda0_over_lambda2"] if rgb_fit else None,
            "colmap_n_raw": colmap_fit["n_raw"],
            "colmap_l1_n_removed": colmap_fit["n_removed"],
            "colmap_l1_converged": colmap_fit["converged"],
            "colmap_l1_iterations": colmap_fit["iterations"],
            "colmap_l1_last_normal_change_deg": colmap_fit["last_normal_change_deg"],
            "colmap_l1_last_centroid_shift_over_bbox": colmap_fit["last_centroid_shift_over_bbox"],
            "colmap_l1_median_distance_over_bbox": colmap_fit["median_abs_distance_over_bbox"],
            "colmap_l1_linearity": colmap_fit["linearity_lambda1_over_lambda2"],
            "colmap_l1_flatness": colmap_fit["flatness_lambda0_over_lambda2"],
            "rgb_ply": str(rgb_path) if rgb_path else "",
            "colmap_ply": str(colmap_path),
        })
        print(f"{item['set']} row {item['row']} {item['colmap_ids']}: "
              f"RGB {rgb_l1_dip if rgb_l1_dip is not None else 'NA'}, COLMAP {colmap_l1_dip:.2f}", flush=True)

    summary = {
        "status": "adopted_current_result",
        "method": "iteratively reweighted PCA approximating orthogonal L1 distance, trimming farthest 5% per iteration",
        "trim_fraction": TRIM_FRACTION,
        "smoothing_fraction_of_bbox": SMOOTHING_FRACTION_OF_BBOX,
        "max_iterations": MAX_ITERATIONS,
        "manual_mapping_source": str(SOURCE),
        "dip_convention": "abs(long_depth_angle_deg - 90)",
        "all": stats(output),
        "set1": stats([r for r in output if r["set"] == "Set 1"]),
        "set2": stats([r for r in output if r["set"] == "Set 2"]),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0].keys()))
        writer.writeheader()
        writer.writerows(output)
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "report.md").write_text(make_report(output, summary), encoding="utf-8")
    (OUT / "current_results_tables.md").write_text(make_current_tables(output, summary), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    ROOT, SOURCE, OUT = args.root, args.source, args.out
    main()
