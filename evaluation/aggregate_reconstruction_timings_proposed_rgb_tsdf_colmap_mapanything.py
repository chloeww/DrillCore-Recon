#!/usr/bin/env python3
"""
Aggregate reconstruction timings for four final outputs belonging to three methods:

  1. Proposed_RGB_Surface
  2. Proposed_TSDF_Mesh
  3. COLMAP_MVS
  4. MapAnything_COLMAP

The two Proposed outputs share sparse SfM and the common proposed upstream.
Fair per-output timing is:

  Proposed RGB method-only  = shared proposed upstream + RGB branch
  Proposed TSDF method-only = shared proposed upstream + TSDF branch

End-to-end timing adds shared sparse SfM to each Proposed output.
MapAnything end-to-end is shared sparse SfM + MapAnything inference.
COLMAP MVS automatic reconstruction total is treated as end-to-end.

If an explicit shared-upstream time is missing, it is inferred only when the
combined proposed total and both branch-only times are available. Missing values
are left blank and calculation modes are recorded.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

DEFAULT_SCENES = list(range(1, 160))


def defaults() -> dict[str, Path]:
    if os.name == "nt":
        return {
            "common_root": Path("work/common_root"),
            "colmap_root": Path("work/colmap_root"),
            "map_root": Path("work/map_root"),
            "proposed_root": Path("work/proposed_root"),
            "output_dir": Path("work/output_dir"),
        }
    return {
        "common_root": Path("work/common_root"),
        "colmap_root": Path("work/colmap_root"),
        "map_root": Path("work/map_root"),
        "proposed_root": Path("work/proposed_root"),
        "output_dir": Path("work/output_dir"),
    }


def safe_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def flatten_json(value: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(value, dict):
        for key, child in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            out.update(flatten_json(child, name))
    elif isinstance(value, list):
        # Lists of per-window records are intentionally not summed here.
        if len(value) <= 20 and all(not isinstance(x, (dict, list)) for x in value):
            out[prefix] = value
    else:
        out[prefix] = value
    return out


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def scene_matches(row: dict[str, Any], scene: int) -> bool:
    for key in ("scene_id", "scene", "id", "scene_idx"):
        if key in row and str(row[key]).strip() == str(scene):
            return True
    return False


def file_depth(path: Path, root: Path) -> int:
    try:
        return len(path.relative_to(root).parts)
    except Exception:
        return 999


def candidate_files(scene_root: Path, root: Path) -> list[Path]:
    candidates: list[Path] = []
    if scene_root.exists():
        for p in scene_root.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in {".json", ".csv"}:
                continue
            if file_depth(p, scene_root) > 4:
                continue
            low = p.name.lower()
            if any(token in low for token in ("timing", "report", "summary", "runtime")):
                candidates.append(p)
    if root.exists():
        for p in root.glob("*.csv"):
            if any(token in p.name.lower() for token in ("timing", "report", "summary", "batch")):
                candidates.append(p)
        for p in root.glob("*.json"):
            if any(token in p.name.lower() for token in ("timing", "report", "summary", "batch")):
                candidates.append(p)
    return sorted(set(candidates))


def records_from_file(path: Path, scene: int) -> list[tuple[str, dict[str, Any]]]:
    records: list[tuple[str, dict[str, Any]]] = []
    if path.suffix.lower() == ".csv":
        rows = read_csv_rows(path)
        matched = [row for row in rows if scene_matches(row, scene)]
        if not matched and len(rows) == 1:
            matched = rows
        for index, row in enumerate(matched):
            records.append((f"{path}#row{index}", dict(row)))
    else:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return []
        if isinstance(payload, list):
            matched = [item for item in payload if isinstance(item, dict) and scene_matches(item, scene)]
            for index, item in enumerate(matched):
                records.append((f"{path}#item{index}", flatten_json(item)))
        elif isinstance(payload, dict):
            flat = flatten_json(payload)
            records.append((str(path), flat))
    return records


def discover_records(scene: int, scene_root: Path, method_root: Path) -> list[tuple[str, dict[str, Any]]]:
    records: list[tuple[str, dict[str, Any]]] = []
    for path in candidate_files(scene_root, method_root):
        records.extend(records_from_file(path, scene))
    return records


def normalized_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")


def choose_value(records: list[tuple[str, dict[str, Any]]], priorities: Iterable[str]) -> tuple[Optional[float], str, str]:
    normalized_priorities = [normalized_key(x) for x in priorities]
    matches: list[tuple[int, int, float, str, str]] = []
    for source_index, (source, record) in enumerate(records):
        for key, raw in record.items():
            value = safe_float(raw)
            if value is None:
                continue
            nk = normalized_key(key)
            for rank, wanted in enumerate(normalized_priorities):
                if nk == wanted or nk.endswith("_" + wanted):
                    matches.append((rank, source_index, value, source, key))
                    break
    if not matches:
        return None, "", ""
    rank, _, value, source, key = min(matches, key=lambda item: (item[0], item[1]))
    return value, source, key


def timing_components(scene: int, method: str, records: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    output = []
    for source, record in records:
        for key, raw in record.items():
            value = safe_float(raw)
            if value is None:
                continue
            nk = normalized_key(key)
            if any(token in nk for token in ("sec", "second", "runtime", "elapsed", "time")):
                output.append({
                    "scene_id": scene,
                    "method": method,
                    "source": source,
                    "key": key,
                    "value_sec": value,
                })
    return output


def status_from_records(records: list[tuple[str, dict[str, Any]]]) -> str:
    values = []
    for _, record in records:
        for key, value in record.items():
            if any(token in normalized_key(key) for token in ("status", "state", "result")):
                values.append(str(value))
    return " | ".join(dict.fromkeys(values))


def read_scene_ids(args: argparse.Namespace) -> list[int]:
    if args.scene_ids:
        return sorted(set(args.scene_ids))
    if args.scene_ids_file:
        return sorted({int(x) for x in re.findall(r"\d+", args.scene_ids_file.read_text(encoding="utf-8"))})
    if args.idx_start is not None or args.idx_end is not None:
        if args.idx_start is None or args.idx_end is None:
            raise ValueError("--idx_start and --idx_end must be supplied together")
        if args.idx_start > args.idx_end:
            raise ValueError("--idx_start must be <= --idx_end")
        return list(range(args.idx_start, args.idx_end + 1))
    return DEFAULT_SCENES.copy()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(per_scene: list[dict[str, Any]]) -> list[dict[str, Any]]:
    methods = [
        ("Proposed_RGB_Surface", "proposed_rgb_method_only_sec", "proposed_rgb_end_to_end_sec"),
        ("Proposed_TSDF_Mesh", "proposed_tsdf_method_only_sec", "proposed_tsdf_end_to_end_sec"),
        ("COLMAP_MVS", "colmap_method_only_sec", "colmap_end_to_end_sec"),
        ("MapAnything_COLMAP", "mapanything_method_only_sec", "mapanything_end_to_end_sec"),
    ]
    output = []
    for method, method_field, e2e_field in methods:
        row: dict[str, Any] = {"method": method}
        for label, field in (("method_only", method_field), ("end_to_end", e2e_field)):
            values = np.asarray([
                float(item[field]) for item in per_scene
                if item.get(field) not in (None, "") and safe_float(item.get(field)) is not None
            ], dtype=np.float64)
            row[f"n_{label}"] = int(values.size)
            if values.size:
                row[f"mean_{label}_sec"] = float(values.mean())
                row[f"median_{label}_sec"] = float(np.median(values))
                row[f"std_{label}_sec"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
                row[f"q25_{label}_sec"] = float(np.percentile(values, 25))
                row[f"q75_{label}_sec"] = float(np.percentile(values, 75))
                row[f"min_{label}_sec"] = float(values.min())
                row[f"max_{label}_sec"] = float(values.max())
            else:
                for prefix in ("mean", "median", "std", "q25", "q75", "min", "max"):
                    row[f"{prefix}_{label}_sec"] = None
        output.append(row)
    return output


def parse_args() -> argparse.Namespace:
    d = defaults()
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--scene_ids", type=int, nargs="*")
    p.add_argument("--scene_ids_file", type=Path)
    p.add_argument("--idx_start", type=int, default=None)
    p.add_argument("--idx_end", type=int, default=None)
    p.add_argument("--common_root", type=Path, default=d["common_root"])
    p.add_argument("--colmap_root", type=Path, default=d["colmap_root"])
    p.add_argument("--mapanything_root", type=Path, default=d["map_root"])
    p.add_argument("--proposed_root", type=Path, default=d["proposed_root"])
    p.add_argument("--proposed_timing_root", type=Path, default=None)
    p.add_argument("--output_dir", type=Path, default=d["output_dir"])
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.proposed_timing_root is None:
        args.proposed_timing_root = args.proposed_root
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scenes = read_scene_ids(args)
    per_scene: list[dict[str, Any]] = []
    components: list[dict[str, Any]] = []

    for scene in scenes:
        print(f"[scene {scene}]")
        sfm_records = discover_records(scene, args.common_root / str(scene), args.common_root)
        colmap_records = discover_records(scene, args.colmap_root / str(scene), args.colmap_root)
        map_records = discover_records(scene, args.mapanything_root / str(scene), args.mapanything_root)
        proposed_records = discover_records(scene, args.proposed_timing_root / str(scene), args.proposed_timing_root)

        sfm_total, sfm_source, sfm_key = choose_value(sfm_records, [
            "sfm_total_sec", "total_sec", "total_elapsed_sec", "elapsed_sec"
        ])
        colmap_total, colmap_source, colmap_key = choose_value(colmap_records, [
            "scene_total_sec", "elapsed_sec", "total_elapsed_sec", "total_sec", "wall_sec"
        ])
        map_total, map_source, map_key = choose_value(map_records, [
            "scene_total_sec", "total_elapsed_sec", "elapsed_sec", "wall_sec", "total_sec"
        ])
        proposed_total, proposed_source, proposed_key = choose_value(proposed_records, [
            "pipeline_total_sec", "scene_total_sec", "total_elapsed_sec", "total_sec", "elapsed_sec", "runtime_sec"
        ])

        # Branch-only timings: time spent after the shared upstream reconstruction
        # has already been produced.
        proposed_rgb, proposed_rgb_source, proposed_rgb_key = choose_value(proposed_records, [
            "global_crack_surface_rgb_sec", "rgb_branch_sec", "inspection_branch_sec", "global_surface_sec"
        ])
        proposed_tsdf, proposed_tsdf_source, proposed_tsdf_key = choose_value(proposed_records, [
            "tsdf_optimized_rgb_sec", "tsdf_branch_sec", "mesh_branch_sec", "tsdf_sec"
        ])

        # Prefer explicit end-of-shared-upstream and per-branch totals when they
        # are present. This avoids treating a post-fork branch time as a complete
        # method time.
        proposed_shared, proposed_shared_source, proposed_shared_key = choose_value(proposed_records, [
            "shared_upstream_sec", "common_upstream_sec", "pre_branch_sec",
            "local_prediction_registration_sec", "vggt_registration_sec",
            "shared_pipeline_sec"
        ])
        proposed_rgb_total, proposed_rgb_total_source, proposed_rgb_total_key = choose_value(proposed_records, [
            "global_crack_surface_rgb_total_sec", "rgb_pipeline_total_sec",
            "inspection_pipeline_total_sec", "rgb_method_total_sec"
        ])
        proposed_tsdf_total, proposed_tsdf_total_source, proposed_tsdf_total_key = choose_value(proposed_records, [
            "tsdf_optimized_rgb_total_sec", "tsdf_pipeline_total_sec",
            "mesh_pipeline_total_sec", "tsdf_method_total_sec"
        ])

        shared_mode = "explicit" if proposed_shared is not None else ""
        # Safe fallback: when the report gives one sequential total plus both
        # branch-only times, the non-negative remainder is the shared upstream
        # and other common overhead. The calculation mode is recorded explicitly.
        if proposed_shared is None and proposed_total is not None and proposed_rgb is not None and proposed_tsdf is not None:
            remainder = proposed_total - proposed_rgb - proposed_tsdf
            if remainder >= -1e-6:
                proposed_shared = max(0.0, remainder)
                proposed_shared_source = proposed_source
                proposed_shared_key = f"inferred:{proposed_key}-rgb_branch-tsdf_branch"
                shared_mode = "inferred_from_combined_total"

        if proposed_rgb_total is not None:
            proposed_rgb_method = proposed_rgb_total
            proposed_rgb_method_source = proposed_rgb_total_source
            proposed_rgb_method_key = proposed_rgb_total_key
            proposed_rgb_method_mode = "explicit_branch_pipeline_total"
        elif proposed_shared is not None and proposed_rgb is not None:
            proposed_rgb_method = proposed_shared + proposed_rgb
            proposed_rgb_method_source = f"{proposed_shared_source} | {proposed_rgb_source}"
            proposed_rgb_method_key = f"{proposed_shared_key} + {proposed_rgb_key}"
            proposed_rgb_method_mode = f"shared_plus_branch:{shared_mode or 'available'}"
        else:
            proposed_rgb_method = None
            proposed_rgb_method_source = ""
            proposed_rgb_method_key = ""
            proposed_rgb_method_mode = "missing_shared_or_branch_time"

        if proposed_tsdf_total is not None:
            proposed_tsdf_method = proposed_tsdf_total
            proposed_tsdf_method_source = proposed_tsdf_total_source
            proposed_tsdf_method_key = proposed_tsdf_total_key
            proposed_tsdf_method_mode = "explicit_branch_pipeline_total"
        elif proposed_shared is not None and proposed_tsdf is not None:
            proposed_tsdf_method = proposed_shared + proposed_tsdf
            proposed_tsdf_method_source = f"{proposed_shared_source} | {proposed_tsdf_source}"
            proposed_tsdf_method_key = f"{proposed_shared_key} + {proposed_tsdf_key}"
            proposed_tsdf_method_mode = f"shared_plus_branch:{shared_mode or 'available'}"
        else:
            proposed_tsdf_method = None
            proposed_tsdf_method_source = ""
            proposed_tsdf_method_key = ""
            proposed_tsdf_method_mode = "missing_shared_or_branch_time"

        row = {
            "scene_id": scene,
            "sfm_total_sec": sfm_total,
            "sfm_source": sfm_source,
            "sfm_key": sfm_key,
            "colmap_method_only_sec": colmap_total,
            "colmap_end_to_end_sec": colmap_total,
            "colmap_source": colmap_source,
            "colmap_key": colmap_key,
            "colmap_status": status_from_records(colmap_records),
            "mapanything_method_only_sec": map_total,
            "mapanything_end_to_end_sec": None if map_total is None or sfm_total is None else map_total + sfm_total,
            "mapanything_source": map_source,
            "mapanything_key": map_key,
            "mapanything_status": status_from_records(map_records),

            "proposed_status": status_from_records(proposed_records),

            # Shared upstream and raw post-fork branch timings.
            "proposed_shared_upstream_sec": proposed_shared,
            "proposed_shared_upstream_source": proposed_shared_source,
            "proposed_shared_upstream_key": proposed_shared_key,
            "proposed_shared_upstream_mode": shared_mode,
            "proposed_rgb_branch_only_sec": proposed_rgb,
            "proposed_rgb_branch_source": proposed_rgb_source,
            "proposed_rgb_branch_key": proposed_rgb_key,
            "proposed_tsdf_branch_only_sec": proposed_tsdf,
            "proposed_tsdf_branch_source": proposed_tsdf_source,
            "proposed_tsdf_branch_key": proposed_tsdf_key,

            # Fair per-output timing: common proposed upstream + one branch.
            "proposed_rgb_method_only_sec": proposed_rgb_method,
            "proposed_rgb_end_to_end_sec": None if proposed_rgb_method is None or sfm_total is None else proposed_rgb_method + sfm_total,
            "proposed_rgb_method_source": proposed_rgb_method_source,
            "proposed_rgb_method_key": proposed_rgb_method_key,
            "proposed_rgb_method_calculation": proposed_rgb_method_mode,
            "proposed_tsdf_method_only_sec": proposed_tsdf_method,
            "proposed_tsdf_end_to_end_sec": None if proposed_tsdf_method is None or sfm_total is None else proposed_tsdf_method + sfm_total,
            "proposed_tsdf_method_source": proposed_tsdf_method_source,
            "proposed_tsdf_method_key": proposed_tsdf_method_key,
            "proposed_tsdf_method_calculation": proposed_tsdf_method_mode,
        }
        required = [colmap_total, map_total, proposed_rgb_method, proposed_tsdf_method]
        row["all_four_output_totals_available"] = int(all(value is not None for value in required))
        per_scene.append(row)

        components.extend(timing_components(scene, "Shared_SfM", sfm_records))
        components.extend(timing_components(scene, "COLMAP_MVS", colmap_records))
        components.extend(timing_components(scene, "MapAnything_COLMAP", map_records))
        components.extend(timing_components(scene, "Proposed", proposed_records))

    summary = summarize(per_scene)

    branch_only_summary = []
    for method, field in (
        ("Proposed_RGB_Surface", "proposed_rgb_branch_only_sec"),
        ("Proposed_TSDF_Mesh", "proposed_tsdf_branch_only_sec"),
    ):
        values = np.asarray([
            float(item[field]) for item in per_scene
            if item.get(field) not in (None, "") and safe_float(item.get(field)) is not None
        ], dtype=np.float64)
        row = {"method": method, "scope": "post_fork_branch_only", "n": int(values.size)}
        if values.size:
            row.update({
                "mean_sec": float(values.mean()),
                "median_sec": float(np.median(values)),
                "std_sec": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                "q25_sec": float(np.percentile(values, 25)),
                "q75_sec": float(np.percentile(values, 75)),
                "min_sec": float(values.min()),
                "max_sec": float(values.max()),
            })
        branch_only_summary.append(row)

    paired = [row for row in per_scene if row["all_four_output_totals_available"]]
    write_csv(args.output_dir / "timing_per_scene_four_outputs.csv", per_scene)
    write_csv(args.output_dir / "timing_method_summary_four_outputs.csv", summary)
    write_csv(args.output_dir / "timing_proposed_branch_only_summary.csv", branch_only_summary)
    write_csv(args.output_dir / "timing_components_long.csv", components)
    write_csv(args.output_dir / "timing_paired_complete_scenes_four_outputs.csv", paired)
    report = {
        "scene_count": len(scenes),
        "paired_complete_scene_count": len(paired),
        "timing_scope": {
            "method_only_sec": "method execution after its required SfM input is available",
            "end_to_end_sec": "RGB-to-output; shared SfM is added separately for MapAnything, Proposed RGB, and Proposed TSDF",
            "proposed_branch_only_sec": "post-fork time for the individual RGB or TSDF branch only; not directly comparable to a complete method",
            "proposed_branch_method_only_sec": "shared proposed upstream plus the selected branch; this is the fair per-output Proposed timing",
            "warning": "Missing totals are left blank. Inferred proposed shared time is explicitly marked; inspect timing_components_long.csv and calculation columns.",
        },
        "summary": summary,
        "proposed_branch_only_summary": branch_only_summary,
        "per_scene": per_scene,
    }
    (args.output_dir / "timing_report_four_outputs.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[done] {args.output_dir}")
    print(f"[done] paired complete four-output scenes: {len(paired)}/{len(scenes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
