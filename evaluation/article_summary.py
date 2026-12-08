from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path


import argparse
parser = argparse.ArgumentParser(description="Summarize the archived 159-scene quality and timing records.")
parser.add_argument("root", type=Path, help="Directory containing new_results/ and results/")
parser.add_argument("--log-spans", type=Path, help="Portable CSV with scene,span_sec,completed (1 or 0) from original Windows logs")
args = parser.parse_args()
ROOT = args.root
QUALITY_CSV = (
    ROOT
    / "new_results"
    / "quality_eval_proposed_rgb_tsdf_colmap_mapanything"
    / "metrics"
    / "summary_metrics.csv"
)
TIMING_CSV = (
    ROOT
    / "new_results"
    / "timing_eval_proposed_rgb_tsdf_colmap_mapanything"
    / "timing_per_scene_four_outputs.csv"
)
TIMING_COMPONENTS_CSV = (
    ROOT
    / "new_results"
    / "timing_eval_proposed_rgb_tsdf_colmap_mapanything"
    / "timing_components_long.csv"
)
AUTHORITATIVE_SFM_CSV = (
    ROOT
    / "results"
    / "all_159_proposed_sfm_timing"
    / "all_159_pipeline_timing_per_scene.csv"
)
MAPANYTHING_LOG_DIR = ROOT / "new_results" / "_logs"

METHODS = (
    "COLMAP_MVS",
    "MapAnything_COLMAP",
    "Proposed_RGB_Surface",
    "Proposed_TSDF_Mesh",
)
PRIMARY_METHOD = "Proposed_TSDF_Mesh"
PRIMARY_COMPARATORS = ("COLMAP_MVS", "MapAnything_COLMAP")
RGB_METHOD = "Proposed_RGB_Surface"
METRICS = (
    "mean_coverage_pct",
    "mean_largest_component_2d_pct",
    "mean_visible_pixel_pct",
    "mean_mae_rgb_0_255",
    "mean_rmse_rgb_0_255",
    "mean_psnr_db",
)
HIGHER_IS_BETTER = {
    "mean_coverage_pct": True,
    "mean_largest_component_2d_pct": True,
    "mean_visible_pixel_pct": True,
    "mean_mae_rgb_0_255": False,
    "mean_rmse_rgb_0_255": False,
    "mean_psnr_db": True,
}
RGB_PREFIX_STAGE_KEYS = (
    "mesh_register_sec",
    "mesh_scene_scale_sec",
    "mesh_inspection_surface_sec",
    "mesh_inspection_anomalies_sec",
    "mesh_inspection_assemble_sec",
)
TSDF_TAIL_STAGE_KEYS = (
    "mesh_tsdf_sec",
    "mesh_denoise_sec",
    "mesh_recolor_sec",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def quantile(values: list[float], q: float) -> float:
    """NumPy/Pandas-style linear quantile (Hyndman-Fan type 7)."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("quantile of empty sequence")
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def describe(values: list[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("describe requires at least one value")
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "median": statistics.median(values),
        "q25": quantile(values, 0.25),
        "q75": quantile(values, 0.75),
        "min": min(values),
        "max": max(values),
    }


def exact_two_sided_sign_p(positive: int, negative: int) -> float:
    n = positive + negative
    if n == 0:
        return 1.0
    tail = min(positive, negative)
    cumulative = sum(math.comb(n, k) for k in range(tail + 1)) / (2**n)
    return min(1.0, 2.0 * cumulative)


def holm_adjust(pvalues: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvalues.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running_max = 0.0
    m = len(ordered)
    for rank, (name, pvalue) in enumerate(ordered):
        candidate = min(1.0, (m - rank) * pvalue)
        running_max = max(running_max, candidate)
        adjusted[name] = running_max
    return adjusted


def paired_sign_comparisons(
    by_scene: dict[int, dict[str, dict[str, str]]],
    target: str,
    comparators: tuple[str, ...],
) -> dict[str, dict[str, dict[str, float | int]]]:
    comparisons: dict[str, dict[str, dict[str, float | int]]] = {}
    raw_pvalues: dict[str, float] = {}
    for comparator in comparators:
        comparator_results: dict[str, dict[str, float | int]] = {}
        for metric in METRICS:
            differences = [
                float(rows[target][metric]) - float(rows[comparator][metric])
                for rows in by_scene.values()
                if rows[target][metric].strip() and rows[comparator][metric].strip()
            ]
            positive = sum(value > 0 for value in differences)
            negative = sum(value < 0 for value in differences)
            ties = len(differences) - positive - negative
            favorable = positive if HIGHER_IS_BETTER[metric] else negative
            unfavorable = negative if HIGHER_IS_BETTER[metric] else positive
            raw_p = exact_two_sided_sign_p(positive, negative)
            key = f"{target}:{comparator}:{metric}"
            raw_pvalues[key] = raw_p
            comparator_results[metric] = {
                "n": len(differences),
                "mean_difference_target_minus_comparator": statistics.fmean(
                    differences
                ),
                "median_difference_target_minus_comparator": statistics.median(
                    differences
                ),
                "target_higher": positive,
                "target_lower": negative,
                "ties": ties,
                "favorable_to_target": favorable,
                "unfavorable_to_target": unfavorable,
                "raw_exact_sign_p": raw_p,
            }
        comparisons[comparator] = comparator_results

    adjusted = holm_adjust(raw_pvalues)
    family_size = len(raw_pvalues)
    for comparator in comparators:
        for metric in METRICS:
            key = f"{target}:{comparator}:{metric}"
            comparisons[comparator][metric][
                f"holm_adjusted_p_across_{family_size}_tests"
            ] = adjusted[key]
    return comparisons


quality_rows = read_csv(QUALITY_CSV)
timing_rows = read_csv(TIMING_CSV)
timing_component_rows = read_csv(TIMING_COMPONENTS_CSV)
authoritative_sfm_rows = read_csv(AUTHORITATIVE_SFM_CSV)

by_scene: dict[int, dict[str, dict[str, str]]] = {}
for row in quality_rows:
    scene = int(row["scene"])
    by_scene.setdefault(scene, {})[row["model"]] = row

quality_validation = {
    "scene_count": len(by_scene),
    "row_count": len(quality_rows),
    "methods_per_scene": sorted({len(rows) for rows in by_scene.values()}),
    "image_counts": sorted({int(row["images"]) for row in quality_rows}),
    "missing_methods": {
        str(scene): sorted(set(METHODS) - set(rows))
        for scene, rows in by_scene.items()
        if set(rows) != set(METHODS)
    },
    "metric_missing_scenes": {
        method: {
            metric: [
                int(row["scene"])
                for row in quality_rows
                if row["model"] == method and not row[metric].strip()
            ]
            for metric in METRICS
        }
        for method in METHODS
    },
}

if quality_validation["scene_count"] != 159:
    raise ValueError("quality evaluation does not contain 159 scenes")
if quality_validation["missing_methods"]:
    raise ValueError("quality evaluation has missing method rows")

descriptives: dict[str, dict[str, dict[str, float | int]]] = {}
for method in METHODS:
    method_rows = [row for row in quality_rows if row["model"] == method]
    descriptives[method] = {
        metric: describe(
            [float(row[metric]) for row in method_rows if row[metric].strip()]
        )
        for metric in METRICS
    }

primary_comparisons = paired_sign_comparisons(
    by_scene, PRIMARY_METHOD, PRIMARY_COMPARATORS
)
rgb_to_tsdf_comparisons = paired_sign_comparisons(
    by_scene, PRIMARY_METHOD, (RGB_METHOD,)
)

timing_scene_ids = {int(row["scene_id"]) for row in timing_rows}
if timing_scene_ids != set(range(1, 160)):
    raise ValueError("timing table does not contain scenes 1-159 exactly once")

sfm_by_scene = {
    int(row["scene_id"]): float(row["sfm_total_sec"])
    for row in authoritative_sfm_rows
}
if set(sfm_by_scene) != timing_scene_ids:
    raise ValueError("authoritative SfM timing coverage does not match timing rows")


def proposed_component_by_scene(key: str) -> dict[int, float]:
    values: dict[int, float] = {}
    for row in timing_component_rows:
        if row["method"] != "Proposed" or row["key"] != key:
            continue
        scene = int(row["scene_id"])
        value = float(row["value_sec"])
        if scene in values and not math.isclose(values[scene], value):
            raise ValueError(f"conflicting {key} values for scene {scene}")
        values[scene] = value
    if set(values) != timing_scene_ids:
        raise ValueError(f"{key} does not cover all 159 timing scenes")
    return values


proposed_components = {
    key: proposed_component_by_scene(key)
    for key in (
        "sfm_total_sec",
        "vggt_total_elapsed_sec",
        "pipeline_stage_sum_sec",
        "pipeline_total_elapsed_sec",
        *RGB_PREFIX_STAGE_KEYS,
        *TSDF_TAIL_STAGE_KEYS,
    )
}

for scene in timing_scene_ids:
    if not math.isclose(
        proposed_components["sfm_total_sec"][scene],
        sfm_by_scene[scene],
        rel_tol=0.0,
        abs_tol=1e-6,
    ):
        raise ValueError(f"SfM timing mismatch for scene {scene}")

rgb_prefix_by_scene: dict[int, float] = {}
tsdf_tail_by_scene: dict[int, float] = {}
rgb_method_only_by_scene: dict[int, float] = {}
rgb_end_to_end_by_scene: dict[int, float] = {}
tsdf_method_only_by_scene: dict[int, float] = {}
tsdf_end_to_end_by_scene: dict[int, float] = {}

for scene in sorted(timing_scene_ids):
    tsdf_tail = sum(
        proposed_components[key][scene] for key in TSDF_TAIL_STAGE_KEYS
    )
    pipeline_total = proposed_components["pipeline_total_elapsed_sec"][scene]
    rgb_prefix = pipeline_total - tsdf_tail
    explicit_rgb_stage_sum = sum(
        proposed_components[key][scene] for key in RGB_PREFIX_STAGE_KEYS
    )
    pipeline_overhead = (
        pipeline_total - proposed_components["pipeline_stage_sum_sec"][scene]
    )
    if not math.isclose(
        rgb_prefix,
        explicit_rgb_stage_sum + pipeline_overhead,
        rel_tol=0.0,
        abs_tol=1e-6,
    ):
        raise ValueError(f"RGB prefix decomposition mismatch for scene {scene}")

    vggt = proposed_components["vggt_total_elapsed_sec"][scene]
    sfm = sfm_by_scene[scene]
    rgb_prefix_by_scene[scene] = rgb_prefix
    tsdf_tail_by_scene[scene] = tsdf_tail
    rgb_method_only_by_scene[scene] = vggt + rgb_prefix
    rgb_end_to_end_by_scene[scene] = sfm + vggt + rgb_prefix
    tsdf_method_only_by_scene[scene] = vggt + pipeline_total
    tsdf_end_to_end_by_scene[scene] = sfm + vggt + pipeline_total

log_span_by_scene: dict[int, float] = {}
log_completion_by_scene: dict[int, bool] = {}
if args.log_spans:
    for row in read_csv(args.log_spans):
        scene = int(row["scene"])
        if scene in log_span_by_scene:
            raise ValueError(f"Duplicate log span for scene {scene}")
        log_span_by_scene[scene] = float(row["span_sec"])
        log_completion_by_scene[scene] = row["completed"] == "1"
else:
    import os
    if os.name != "nt":
        raise ValueError("Use --log-spans with original creation-to-write durations outside Windows")
    for log_path in MAPANYTHING_LOG_DIR.glob("scene_*.log"):
        scene = int(log_path.stem.removeprefix("scene_"))
        stat = log_path.stat()
        log_span_by_scene[scene] = stat.st_mtime - stat.st_ctime
        log_completion_by_scene[scene] = "All outputs saved to:" in log_path.read_text(
            encoding="utf-8", errors="replace"
        )[-2000:]

if not all(log_completion_by_scene.values()) or any(v < 0 or not math.isfinite(v) for v in log_span_by_scene.values()):
    raise ValueError("Incomplete or invalid MapAnything timing records")
if set(log_span_by_scene) != timing_scene_ids:
    raise ValueError("MapAnything log coverage does not match the 159 scenes")

mapanything_completed = [
    row
    for row in timing_rows
    if row["mapanything_status"] == "completed"
    and float(row["mapanything_method_only_sec"]) > 0
]
calibration_differences = [
    log_span_by_scene[int(row["scene_id"])]
    - float(row["mapanything_method_only_sec"])
    for row in mapanything_completed
]

colmap_by_scene = {
    int(row["scene_id"]): float(row["colmap_end_to_end_sec"])
    for row in timing_rows
}
mapanything_end_to_end_by_scene = {
    scene: sfm_by_scene[scene] + log_span_by_scene[scene]
    for scene in timing_scene_ids
}

timing = {
    "validation": {
        "rows": len(timing_rows),
        "timing_components_rows": len(timing_component_rows),
        "mapanything_logs": len(log_span_by_scene),
        "mapanything_complete_logs": sum(log_completion_by_scene.values()),
        "log_span_calibration_records": len(calibration_differences),
        "log_span_minus_recorded_wall_mean_sec": statistics.fmean(
            calibration_differences
        ),
        "log_span_minus_recorded_wall_max_sec": max(calibration_differences),
    },
    "shared_sfm_all_159_sec": describe(list(sfm_by_scene.values())),
    "proposed_vggt_all_159_sec": describe(
        list(proposed_components["vggt_total_elapsed_sec"].values())
    ),
    "proposed_rgb_post_vggt_prefix_sec": describe(
        list(rgb_prefix_by_scene.values())
    ),
    "proposed_tsdf_post_rgb_tail_sec": describe(list(tsdf_tail_by_scene.values())),
    "proposed_tsdf_integration_only_sec": describe(
        list(proposed_components["mesh_tsdf_sec"].values())
    ),
    "proposed_rgb_method_only_sec": describe(
        list(rgb_method_only_by_scene.values())
    ),
    "proposed_rgb_end_to_end_sec": describe(
        list(rgb_end_to_end_by_scene.values())
    ),
    "proposed_tsdf_method_only_sec": describe(
        list(tsdf_method_only_by_scene.values())
    ),
    "proposed_tsdf_end_to_end_sec": describe(
        list(tsdf_end_to_end_by_scene.values())
    ),
    "colmap_end_to_end_sec": describe(list(colmap_by_scene.values())),
    "mapanything_method_only_log_span_sec": describe(
        list(log_span_by_scene.values())
    ),
    "mapanything_end_to_end_sec": describe(
        list(mapanything_end_to_end_by_scene.values())
    ),
    "paired_all_159": {
        "colmap_to_rgb_ratio_of_means": statistics.fmean(colmap_by_scene.values())
        / statistics.fmean(rgb_end_to_end_by_scene.values()),
        "colmap_to_tsdf_ratio_of_means": statistics.fmean(colmap_by_scene.values())
        / statistics.fmean(tsdf_end_to_end_by_scene.values()),
        "tsdf_to_rgb_ratio_of_means": statistics.fmean(
            tsdf_end_to_end_by_scene.values()
        )
        / statistics.fmean(rgb_end_to_end_by_scene.values()),
        "rgb_reduction_vs_colmap_pct": 100.0
        * (
            1.0
            - statistics.fmean(rgb_end_to_end_by_scene.values())
            / statistics.fmean(colmap_by_scene.values())
        ),
        "tsdf_reduction_vs_colmap_pct": 100.0
        * (
            1.0
            - statistics.fmean(tsdf_end_to_end_by_scene.values())
            / statistics.fmean(colmap_by_scene.values())
        ),
        "rgb_faster_than_colmap_scenes": sum(
            rgb_end_to_end_by_scene[scene] < colmap_by_scene[scene]
            for scene in timing_scene_ids
        ),
        "tsdf_faster_than_colmap_scenes": sum(
            tsdf_end_to_end_by_scene[scene] < colmap_by_scene[scene]
            for scene in timing_scene_ids
        ),
        "mapanything_faster_than_rgb_scenes": sum(
            mapanything_end_to_end_by_scene[scene] < rgb_end_to_end_by_scene[scene]
            for scene in timing_scene_ids
        ),
        "mapanything_faster_than_tsdf_scenes": sum(
            mapanything_end_to_end_by_scene[scene] < tsdf_end_to_end_by_scene[scene]
            for scene in timing_scene_ids
        ),
    },
    "dependency_notes": {
        "rgb_prefix": (
            "pipeline_total_elapsed minus TSDF integration, denoising, and "
            "recolouring; includes registration, scale estimation, RGB-surface "
            "construction, assembly, and measured runner overhead"
        ),
        "tsdf_tail": (
            "TSDF integration plus denoising plus recolouring; the reported "
            "69.46 s integration-only value is not the final TSDF branch total"
        ),
        "mapanything": (
            "method time recovered from each completed log creation-to-final-write "
            "span; zero-valued skipped-existing rows are not treated as runtimes"
        ),
    },
}

print(
    json.dumps(
        {
            "quality_validation": quality_validation,
            "descriptives": descriptives,
            "primary_tsdf_vs_external_baselines_sign_tests": primary_comparisons,
            "tsdf_vs_rgb_sign_tests": rgb_to_tsdf_comparisons,
            "timing": timing,
        },
        indent=2,
        sort_keys=True,
    )
)
