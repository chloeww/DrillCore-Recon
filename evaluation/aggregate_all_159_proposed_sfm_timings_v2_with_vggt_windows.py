#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aggregate timing data for all 159 drill-core scenes, including the complete VGGT-window stage, for:

  1. shared sparse SfM + undistortion,
  2. the proposed RGB surface branch,
  3. the proposed TSDF mesh branch,
  4. the sequential run that produces both proposed outputs.

This script DOES NOT rerun reconstruction. It scans existing CSV/JSON/log timing
reports, keeps one row for every scene ID 1..159, records source files and
calculation modes, and leaves unavailable values blank rather than inventing
numbers.

Expected branch directories:
    global_crack_surface_rgb
    tsdf_optimized_rgb

Run
---
    python aggregate_all_159_proposed_sfm_timings.py

Outputs
-------
    all_159_pipeline_timing_per_scene.csv
    all_159_pipeline_timing_summary.csv
    all_159_timing_components_long.csv
    all_159_missing_timing.csv
    all_159_pipeline_timing_report.json

Timing definitions
------------------
proposed_shared_upstream_sec:
    local VGGT prediction + global registration + any explicitly recorded
    shared pre-branch preparation.

proposed_rgb_method_only_sec:
    proposed_shared_upstream_sec + RGB branch-only time.

proposed_tsdf_method_only_sec:
    proposed_shared_upstream_sec + TSDF branch-only time.

proposed_*_end_to_end_sec:
    SfM total + corresponding method-only time.

The script prefers explicit totals. When a value is inferred, the calculation
mode and exact source fields are written beside it.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence


SCENE_IDS = list(range(1, 160))
TIMING_FILE_TOKENS = (
    "timing",
    "runtime",
    "elapsed",
    "report",
    "summary",
    "meta",
    "log",
)
TIMING_EXTENSIONS = {".csv", ".json", ".log", ".txt"}
SKIP_DIR_NAMES = {
    "depth_maps",
    "normal_maps",
    "consistency_graphs",
    "images",
    "visuals",
    "debug",
    "__pycache__",
}


@dataclass(frozen=True)
class TimingValue:
    value: Optional[float]
    source: str = ""
    key: str = ""
    mode: str = "missing"


def default_paths() -> dict[str, Path]:
    if os.name == "nt":
        return {
            "sfm_root": Path("work/sfm_root"),
            "local_vggt_root": Path("work/local_vggt_root"),
            "local_vggt_alt_root": Path("work/local_vggt_alt_root"),
            "proposed_root": Path("work/proposed_root"),
            "output_dir": Path("work/output_dir"),
        }
    return {
        "sfm_root": Path("work/sfm_root"),
        "local_vggt_root": Path("work/local_vggt_root"),
        "local_vggt_alt_root": Path("work/local_vggt_alt_root"),
        "proposed_root": Path("work/proposed_root"),
        "output_dir": Path("work/output_dir"),
    }


def safe_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def norm_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def flatten_json(value: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(value, dict):
        for key, child in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            out.update(flatten_json(child, name))
    elif isinstance(value, list):
        # Preserve short scalar lists but do not pretend they are seconds.
        if len(value) <= 50 and all(not isinstance(x, (dict, list)) for x in value):
            out[prefix] = value
        else:
            for index, child in enumerate(value):
                if isinstance(child, dict):
                    out.update(flatten_json(child, f"{prefix}[{index}]"))
    else:
        out[prefix] = value
    return out


def scene_matches(record: dict[str, Any], scene_id: int) -> bool:
    for key, raw in record.items():
        if norm_key(key) in {"scene", "scene_id", "scene_idx", "id"}:
            if str(raw).strip() == str(scene_id):
                return True
    return False


def read_csv_records(path: Path, scene_id: int, scene_local: bool) -> list[dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = [dict(row) for row in csv.DictReader(handle)]
    except Exception:
        return []
    if not rows:
        return []

    matched = [row for row in rows if scene_matches(row, scene_id)]
    if matched:
        return matched
    if scene_local:
        return rows
    if len(rows) == 1:
        return rows
    return []


def read_json_records(path: Path, scene_id: int, scene_local: bool) -> list[dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []

    if isinstance(payload, dict):
        # A batch report may contain per_scene/scenes lists.
        records: list[dict[str, Any]] = []
        for key in ("per_scene", "scenes", "results", "rows"):
            values = payload.get(key)
            if isinstance(values, list):
                for item in values:
                    if isinstance(item, dict) and (scene_local or scene_matches(item, scene_id)):
                        records.append(flatten_json(item))
        flat = flatten_json(payload)
        if scene_local or scene_matches(flat, scene_id) or not records:
            records.append(flat)
        return records

    if isinstance(payload, list):
        output = []
        for item in payload:
            if isinstance(item, dict) and (scene_local or scene_matches(item, scene_id)):
                output.append(flatten_json(item))
        return output
    return []


LOG_TIME_PATTERN = re.compile(
    r"(?P<key>[A-Za-z][A-Za-z0-9_ ./()\-]{1,90}?)\s*(?:=|:)\s*"
    r"(?P<value>[0-9]+(?:\.[0-9]+)?)\s*(?:s|sec|secs|second|seconds)\b",
    re.IGNORECASE,
)


def read_log_records(path: Path) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return []
    record: dict[str, Any] = {}
    for match in LOG_TIME_PATTERN.finditer(text):
        key = match.group("key").strip()
        value = match.group("value")
        # Keep the last occurrence of a labelled total/stage time.
        record[key] = value
    return [record] if record else []


def classify_scope(path: Path) -> str:
    low_parts = [part.lower() for part in path.parts]
    joined = "/".join(low_parts)
    if "global_crack_surface_rgb" in low_parts or "inspection" in joined:
        return "rgb_branch"
    if "tsdf_optimized_rgb" in low_parts or "tsdf" in joined:
        return "tsdf_branch"
    if "vggt_anchor" in low_parts or "vggt_dense" in low_parts or "local_vggt" in joined:
        return "local_vggt"
    return "shared"


def candidate_files(root: Path, max_depth: int) -> list[Path]:
    if not root.exists():
        return []
    candidates: list[Path] = []
    root_depth = len(root.parts)
    for current, dirs, files in os.walk(root):
        current_path = Path(current)
        depth = len(current_path.parts) - root_depth
        dirs[:] = [
            name for name in dirs
            if name.lower() not in SKIP_DIR_NAMES and depth < max_depth
        ]
        if depth > max_depth:
            continue
        for filename in files:
            path = current_path / filename
            if path.suffix.lower() not in TIMING_EXTENSIONS:
                continue
            low = filename.lower()
            # JSON metadata under local windows often contains runtime_sec.
            if not any(token in low for token in TIMING_FILE_TOKENS):
                continue
            candidates.append(path)
    return sorted(set(candidates))


def root_level_candidate_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    output = []
    for path in root.iterdir():
        if not path.is_file() or path.suffix.lower() not in TIMING_EXTENSIONS:
            continue
        if any(token in path.name.lower() for token in TIMING_FILE_TOKENS):
            output.append(path)
    return sorted(output)


def discover_records(scene_id: int, scene_root: Path, method_root: Path, max_depth: int = 7) -> list[tuple[str, str, dict[str, Any]]]:
    output: list[tuple[str, str, dict[str, Any]]] = []
    files = candidate_files(scene_root, max_depth=max_depth)
    files += root_level_candidate_files(method_root)
    for path in sorted(set(files)):
        scene_local = False
        try:
            path.relative_to(scene_root)
            scene_local = True
        except Exception:
            scene_local = False

        if path.suffix.lower() == ".csv":
            records = read_csv_records(path, scene_id, scene_local)
        elif path.suffix.lower() == ".json":
            records = read_json_records(path, scene_id, scene_local)
        else:
            records = read_log_records(path)

        scope = classify_scope(path)
        for index, record in enumerate(records):
            output.append((f"{path}#record{index}", scope, record))
    return output


def choose_value(
    records: Sequence[tuple[str, str, dict[str, Any]]],
    priorities: Iterable[str],
    scopes: Optional[set[str]] = None,
    exclude_key_tokens: Sequence[str] = (),
) -> TimingValue:
    wanted = [norm_key(item) for item in priorities]
    excluded = [norm_key(item) for item in exclude_key_tokens]
    matches: list[tuple[int, int, float, str, str]] = []
    for source_index, (source, scope, record) in enumerate(records):
        if scopes is not None and scope not in scopes:
            continue
        for key, raw in record.items():
            value = safe_float(raw)
            if value is None:
                continue
            nk = norm_key(key)
            if any(token and token in nk for token in excluded):
                continue
            for rank, target in enumerate(wanted):
                if nk == target or nk.endswith("_" + target):
                    matches.append((rank, source_index, value, source, key))
                    break
    if not matches:
        return TimingValue(None)
    rank, _, value, source, key = min(matches, key=lambda item: (item[0], item[1]))
    return TimingValue(value, source, key, f"explicit_priority_{rank}")


def sum_unique_window_runtime(records: Sequence[tuple[str, str, dict[str, Any]]]) -> TimingValue:
    """Fallback for local VGGT: sum one runtime_sec from each window metadata file."""
    per_source: dict[str, tuple[float, str]] = {}
    for source, scope, record in records:
        if scope != "local_vggt":
            continue
        low_source = source.lower()
        if not any(token in low_source for token in ("anchor_meta", "meta.json", "window")):
            continue
        candidates: list[tuple[int, float, str]] = []
        for key, raw in record.items():
            value = safe_float(raw)
            if value is None:
                continue
            nk = norm_key(key)
            if nk == "runtime_sec" or nk.endswith("_runtime_sec"):
                candidates.append((0, value, key))
            elif nk in {"inference_sec", "inference_runtime_sec"}:
                candidates.append((1, value, key))
        if candidates:
            _, value, key = min(candidates, key=lambda item: item[0])
            per_source[source] = (value, key)
    if not per_source:
        return TimingValue(None)
    total = sum(value for value, _ in per_source.values())
    sources = " | ".join(sorted(per_source))
    return TimingValue(total, sources, "sum_unique_window_runtime_sec", f"summed_{len(per_source)}_window_records")



def _source_base(source: str) -> str:
    return source.split("#record", 1)[0].split("#reverse_row", 1)[0]


def _source_preference(source: str) -> int:
    low = source.lower()
    # Prefer explicit scene/window reports, then anchor metadata. Sparse metadata
    # duplicates anchor metadata in this pipeline and must not be counted again.
    if "vggt_window_export_report.csv" in low or "timing" in Path(_source_base(source)).name.lower():
        return 0
    if "vggt_window_export_report.json" in low:
        return 1
    if "anchor_meta.json" in low:
        return 2
    if "dense_meta.json" in low:
        return 3
    if "sparse_meta.json" in low:
        return 4
    return 5


def _record_window_id(source: str, record: dict[str, Any]) -> str:
    for key, raw in record.items():
        nk = norm_key(key)
        if nk in {"window_id", "window", "window_name", "window_idx", "window_index"}:
            value = str(raw).strip()
            if value:
                return value
    low = source.replace("\\", "/")
    patterns = [
        r"(?:^|/)([0-9]+_W[0-9]+)(?:/|$)",
        r"(?:^|/)(W[0-9]+)(?:/|$)",
        r"(?:^|/)(window[_-]?[0-9]+)(?:/|$)",
        r"(?:^|/)(win[_-]?[0-9]+(?:_[0-9]+_[0-9]+)?)(?:/|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, low, flags=re.IGNORECASE)
        if match:
            return match.group(1)
    return ""


def _pick_from_record(record: dict[str, Any], priorities: Sequence[str]) -> tuple[Optional[float], str, int]:
    wanted = [norm_key(item) for item in priorities]
    matches: list[tuple[int, float, str]] = []
    for key, raw in record.items():
        value = safe_float(raw)
        if value is None:
            continue
        nk = norm_key(key)
        for rank, target in enumerate(wanted):
            if nk == target or nk.endswith("_" + target):
                matches.append((rank, value, key))
                break
    if not matches:
        return None, "", 999
    rank, value, key = min(matches, key=lambda item: item[0])
    return value, key, rank


def _scene_level_records(records: Sequence[tuple[str, str, dict[str, Any]]]) -> list[tuple[str, str, dict[str, Any]]]:
    out = []
    for source, scope, record in records:
        low = source.lower().replace("\\", "/")
        if any(token in low for token in (
            "/vggt_anchor/", "/vggt_sparse/", "/vggt_dense/",
            "anchor_meta.json", "sparse_meta.json", "dense_meta.json",
        )):
            continue
        # A CSV/JSON row that explicitly identifies one window is not a scene total.
        if _record_window_id(source, record):
            continue
        out.append((source, scope, record))
    return out


def summarize_vggt_windows(records: Sequence[tuple[str, str, dict[str, Any]]]) -> dict[str, Any]:
    """Summarise the VGGT local-window stage without double-counting metadata.

    Returns both pure GPU inference time and full wall-clock window-stage time.
    The latter is used in the proposed end-to-end total whenever available.
    """
    scene_records = _scene_level_records(records)
    explicit_scene_wall = choose_value(
        scene_records,
        [
            "vggt_windows_wall_sec",
            "vggt_window_stage_sec",
            "local_vggt_stage_sec",
            "local_vggt_total_sec",
            "vggt_total_sec",
            "scene_wall_sec",
            "scene_total_sec",
            "total_elapsed_sec",
            "elapsed_sec",
            "total_sec",
        ],
        scopes={"shared", "local_vggt"},
        exclude_key_tokens=("batch",),
    )
    model_load = choose_value(
        scene_records,
        ["model_load_sec", "load_model_sec", "checkpoint_load_sec"],
        scopes={"shared", "local_vggt"},
    )

    windows: dict[str, dict[str, Any]] = {}
    for source, scope, record in records:
        if scope != "local_vggt":
            continue
        window_id = _record_window_id(source, record)
        if not window_id:
            continue
        entry = windows.setdefault(window_id, {
            "window_id": window_id,
            "sources": set(),
            "status": "",
            "inference": None,
            "inference_key": "",
            "inference_source": "",
            "inference_score": (999, 999),
            "preprocess": None,
            "preprocess_key": "",
            "preprocess_source": "",
            "preprocess_score": (999, 999),
            "export": None,
            "export_key": "",
            "export_source": "",
            "export_score": (999, 999),
            "wall": None,
            "wall_key": "",
            "wall_source": "",
            "wall_score": (999, 999),
        })
        entry["sources"].add(_source_base(source))
        pref = _source_preference(source)

        for key, raw in record.items():
            nk = norm_key(key)
            if nk in {"status", "window_status", "state", "result"} or nk.endswith("_status"):
                status = str(raw).strip()
                if status:
                    entry["status"] = status

        specs = {
            "inference": [
                "window_inference_sec", "inference_sec", "inference_runtime_sec",
                "vggt_runtime_sec", "runtime_sec",
            ],
            "preprocess": [
                "window_preprocess_sec", "preprocess_sec", "image_load_sec", "loading_sec",
            ],
            "export": [
                "window_export_sec", "decode_export_sec", "postprocess_export_sec",
                "export_sec", "postprocess_sec",
            ],
            "wall": [
                "window_total_sec", "window_wall_sec", "window_elapsed_sec",
                "total_window_sec", "total_runtime_sec", "elapsed_sec", "total_sec",
            ],
        }
        for field, priorities in specs.items():
            value, key, rank = _pick_from_record(record, priorities)
            if value is None:
                continue
            score = (rank, pref)
            if score < entry[f"{field}_score"]:
                entry[field] = value
                entry[f"{field}_key"] = key
                entry[f"{field}_source"] = source
                entry[f"{field}_score"] = score

    ordered = [windows[key] for key in sorted(windows)]
    inference_values = [float(w["inference"]) for w in ordered if w["inference"] is not None]
    preprocess_values = [float(w["preprocess"]) for w in ordered if w["preprocess"] is not None]
    export_values = [float(w["export"]) for w in ordered if w["export"] is not None]
    wall_values = [float(w["wall"]) for w in ordered if w["wall"] is not None]

    inference_total = TimingValue(
        sum(inference_values) if inference_values else None,
        " | ".join(w["inference_source"] for w in ordered if w["inference_source"]),
        "sum_per_window_inference_sec" if inference_values else "",
        f"summed_{len(inference_values)}_unique_windows" if inference_values else "missing",
    )
    preprocess_total = TimingValue(
        sum(preprocess_values) if preprocess_values else None,
        " | ".join(w["preprocess_source"] for w in ordered if w["preprocess_source"]),
        "sum_per_window_preprocess_sec" if preprocess_values else "",
        f"summed_{len(preprocess_values)}_unique_windows" if preprocess_values else "missing",
    )
    export_total = TimingValue(
        sum(export_values) if export_values else None,
        " | ".join(w["export_source"] for w in ordered if w["export_source"]),
        "sum_per_window_export_sec" if export_values else "",
        f"summed_{len(export_values)}_unique_windows" if export_values else "missing",
    )
    window_wall_total = TimingValue(
        sum(wall_values) if wall_values else None,
        " | ".join(w["wall_source"] for w in ordered if w["wall_source"]),
        "sum_per_window_wall_sec" if wall_values else "",
        f"summed_{len(wall_values)}_unique_windows" if wall_values else "missing",
    )

    # Full VGGT-window stage used in the pipeline total.
    if explicit_scene_wall.value is not None:
        stage_total = TimingValue(
            explicit_scene_wall.value,
            explicit_scene_wall.source,
            explicit_scene_wall.key,
            "explicit_scene_vggt_window_wall_time",
        )
    elif window_wall_total.value is not None:
        if model_load.value is not None:
            stage_total = add_values([model_load, window_wall_total], "model_load_plus_summed_unique_window_wall")
        else:
            stage_total = TimingValue(
                window_wall_total.value,
                window_wall_total.source,
                window_wall_total.key,
                "summed_unique_window_wall_without_recorded_model_load",
            )
    elif inference_total.value is not None:
        if model_load.value is not None:
            stage_total = add_values([model_load, inference_total], "model_load_plus_inference_only_lower_bound")
        else:
            stage_total = TimingValue(
                inference_total.value,
                inference_total.source,
                inference_total.key,
                "inference_only_lower_bound_no_wall_time",
            )
    else:
        stage_total = TimingValue(None)

    return {
        "windows": ordered,
        "window_count": len(ordered),
        "window_inference_count": len(inference_values),
        "window_wall_count": len(wall_values),
        "inference_total": inference_total,
        "preprocess_total": preprocess_total,
        "export_total": export_total,
        "window_wall_total": window_wall_total,
        "model_load": model_load,
        "stage_total": stage_total,
    }


def resolve_scene_roots(base_root: Path, scene_id: int) -> list[Path]:
    """Return plausible scene directories under a VGGT batch root."""
    candidates = [
        base_root / str(scene_id),
        base_root / f"scene_{scene_id}",
        base_root / f"{scene_id}_res768",
        base_root / f"scene_{scene_id}_res768",
    ]
    if base_root.name in {str(scene_id), f"scene_{scene_id}", f"{scene_id}_res768", f"scene_{scene_id}_res768"}:
        candidates.insert(0, base_root)
    out = []
    for path in candidates:
        if path.exists() and path not in out:
            out.append(path)
    return out


def add_values(values: Sequence[TimingValue], mode: str) -> TimingValue:
    if any(item.value is None for item in values):
        return TimingValue(None)
    return TimingValue(
        sum(float(item.value) for item in values if item.value is not None),
        " | ".join(item.source for item in values if item.source),
        " + ".join(item.key for item in values if item.key),
        mode,
    )


def infer_remainder(total: TimingValue, subtract: Sequence[TimingValue], mode: str) -> TimingValue:
    if total.value is None or any(item.value is None for item in subtract):
        return TimingValue(None)
    remainder = float(total.value) - sum(float(item.value) for item in subtract if item.value is not None)
    if remainder < -1e-5:
        return TimingValue(None, total.source, total.key, "invalid_negative_remainder")
    return TimingValue(
        max(0.0, remainder),
        " | ".join([total.source] + [item.source for item in subtract if item.source]),
        f"{total.key} - " + " - ".join(item.key for item in subtract),
        mode,
    )


def status_value(records: Sequence[tuple[str, str, dict[str, Any]]]) -> str:
    values: list[str] = []
    for _, _, record in records:
        for key, raw in record.items():
            nk = norm_key(key)
            if nk in {"status", "state", "result", "scene_status"} or nk.endswith("_status"):
                value = str(raw).strip()
                if value and value not in values:
                    values.append(value)
    return " | ".join(values)


def all_timing_components(scene_id: int, method: str, records: Sequence[tuple[str, str, dict[str, Any]]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for source, scope, record in records:
        for key, raw in record.items():
            value = safe_float(raw)
            if value is None:
                continue
            nk = norm_key(key)
            if any(token in nk for token in ("sec", "second", "runtime", "elapsed", "time")):
                output.append({
                    "scene_id": scene_id,
                    "method": method,
                    "scope": scope,
                    "source": source,
                    "key": key,
                    "value_sec": value,
                })
    return output


def exact_sfm_records(scene_id: int, scene_root: Path, sfm_root: Path) -> list[tuple[str, str, dict[str, Any]]]:
    preferred = [
        scene_root / "timing_summary.csv",
        scene_root / "sfm_timing.csv",
        scene_root / "sfm_timing_summary.csv",
    ]
    records: list[tuple[str, str, dict[str, Any]]] = []
    for path in preferred:
        if path.is_file():
            rows = read_csv_records(path, scene_id, scene_local=True)
            # A timing_summary may append multiple retries; use the final row first.
            for index, row in enumerate(reversed(rows)):
                records.append((f"{path}#reverse_row{index}", "sfm", row))
    if records:
        return records
    return [
        (source, "sfm", record)
        for source, _, record in discover_records(scene_id, scene_root, sfm_root, max_depth=3)
    ]


def summary_stats(values: Sequence[float]) -> dict[str, Any]:
    clean = sorted(float(v) for v in values if math.isfinite(float(v)))
    if not clean:
        return {
            "n": 0,
            "mean_sec": None,
            "median_sec": None,
            "std_sec": None,
            "q25_sec": None,
            "q75_sec": None,
            "min_sec": None,
            "max_sec": None,
            "total_sec": None,
        }

    def percentile(p: float) -> float:
        if len(clean) == 1:
            return clean[0]
        position = (len(clean) - 1) * p
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            return clean[lower]
        weight = position - lower
        return clean[lower] * (1.0 - weight) + clean[upper] * weight

    return {
        "n": len(clean),
        "mean_sec": statistics.fmean(clean),
        "median_sec": statistics.median(clean),
        "std_sec": statistics.stdev(clean) if len(clean) > 1 else 0.0,
        "q25_sec": percentile(0.25),
        "q75_sec": percentile(0.75),
        "min_sec": min(clean),
        "max_sec": max(clean),
        "total_sec": sum(clean),
    }


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if value is None else value for key, value in row.items()})


def parse_args() -> argparse.Namespace:
    defaults = default_paths()
    parser = argparse.ArgumentParser(
        description="Aggregate SfM + proposed RGB/TSDF timing for all 159 scenes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--scene_start", type=int, default=1)
    parser.add_argument("--scene_end", type=int, default=159)
    parser.add_argument("--scene_ids", type=int, nargs="*")
    parser.add_argument("--sfm_root", type=Path, default=defaults["sfm_root"])
    parser.add_argument("--local_vggt_root", type=Path, default=defaults["local_vggt_root"])
    parser.add_argument("--local_vggt_alt_root", type=Path, default=defaults["local_vggt_alt_root"])
    parser.add_argument(
        "--additional_local_vggt_roots",
        type=Path,
        nargs="*",
        default=[],
        help="Additional batch roots to scan for per-scene VGGT-window timing reports.",
    )
    parser.add_argument("--proposed_root", type=Path, default=defaults["proposed_root"])
    parser.add_argument("--output_dir", type=Path, default=defaults["output_dir"])
    parser.add_argument("--max_scan_depth", type=int, default=7)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.scene_ids:
        scenes = sorted(set(args.scene_ids))
    else:
        if args.scene_start > args.scene_end:
            raise SystemExit("--scene_start must be <= --scene_end")
        scenes = list(range(args.scene_start, args.scene_end + 1))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_scene: list[dict[str, Any]] = []
    components_long: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []

    for index, scene_id in enumerate(scenes, start=1):
        print(f"[{index:03d}/{len(scenes):03d}] scene {scene_id}")
        sfm_scene_root = args.sfm_root / str(scene_id)
        proposed_scene_root = args.proposed_root / str(scene_id)

        sfm_records = exact_sfm_records(scene_id, sfm_scene_root, args.sfm_root)
        proposed_records = discover_records(
            scene_id, proposed_scene_root, args.proposed_root, max_depth=args.max_scan_depth
        )

        # Scan all plausible VGGT-window roots. The earlier script only checked
        # one hard-coded location, which could leave the VGGT time blank even
        # though vggt_anchor/*/anchor_meta.json existed elsewhere.
        local_base_roots = [
            args.local_vggt_root,
            args.local_vggt_alt_root,
            *args.additional_local_vggt_roots,
        ]
        local_scene_roots: list[Path] = []
        local_records: list[tuple[str, str, dict[str, Any]]] = []
        for base_root in local_base_roots:
            for scene_root in resolve_scene_roots(base_root, scene_id):
                if scene_root not in local_scene_roots:
                    local_scene_roots.append(scene_root)
                    local_records.extend(discover_records(
                        scene_id, scene_root, base_root, max_depth=args.max_scan_depth
                    ))

        # Some batch layouts store local VGGT folders inside the final scene
        # output. Include only records classified as local_vggt to avoid mixing
        # registration/fusion totals into the window stage.
        local_records.extend(
            item for item in proposed_records if item[1] == "local_vggt"
        )
        dedup_records = {}
        for source, scope, record in local_records:
            dedup_records[(source, json.dumps(record, sort_keys=True, default=str))] = (source, scope, record)
        local_records = list(dedup_records.values())
        local_scene_root = local_scene_roots[0] if local_scene_roots else args.local_vggt_root / str(scene_id)

        # ---- SfM stage components ----
        sfm_feature = choose_value(sfm_records, ["feature_sec", "feature_extraction_sec"])
        sfm_matching = choose_value(sfm_records, ["matching_sec", "exhaustive_matching_sec", "matcher_sec"])
        sfm_mapper = choose_value(sfm_records, ["mapper_sec", "mapping_sec", "sparse_mapper_sec"])
        sfm_export_sparse = choose_value(sfm_records, ["export_sparse_txt_sec", "model_converter_sec"])
        sfm_undistort = choose_value(sfm_records, ["undistort_sec", "image_undistorter_sec"])
        sfm_export_undist = choose_value(sfm_records, ["export_undistorted_txt_sec", "export_undist_txt_sec"])
        sfm_total = choose_value(
            sfm_records,
            ["sfm_total_sec", "total_sec", "total_elapsed_sec", "elapsed_sec"],
            exclude_key_tokens=("batch",),
        )
        if sfm_total.value is None:
            available_stage_values = [
                sfm_feature, sfm_matching, sfm_mapper,
                sfm_export_sparse, sfm_undistort, sfm_export_undist,
            ]
            if all(item.value is not None for item in available_stage_values):
                sfm_total = add_values(available_stage_values, "sum_sfm_stage_components")

        sfm_image_count = choose_value(sfm_records, ["image_count", "num_images"])
        sfm_registered_images = choose_value(sfm_records, ["registered_images", "num_registered_images"])

        # ---- Complete local VGGT-window stage ----
        # Keep pure GPU inference and full wall-clock time separately. The full
        # stage time is used in the end-to-end proposed pipeline total.
        vggt_window_summary = summarize_vggt_windows(local_records)
        local_vggt_total = vggt_window_summary["stage_total"]
        local_vggt_inference = vggt_window_summary["inference_total"]
        local_vggt_preprocess = vggt_window_summary["preprocess_total"]
        local_vggt_export = vggt_window_summary["export_total"]
        local_vggt_window_wall = vggt_window_summary["window_wall_total"]
        local_vggt_model_load = vggt_window_summary["model_load"]

        # ---- Shared registration/preparation after VGGT ----
        registration = choose_value(
            proposed_records,
            [
                "registration_total_sec",
                "global_registration_sec",
                "sim3_registration_sec",
                "register_sec",
                "registration_sec",
            ],
            scopes={"shared"},
        )
        shared_other = choose_value(
            proposed_records,
            [
                "shared_preparation_sec",
                "registered_dense_preparation_sec",
                "registered_dense_views_sec",
                "pre_branch_preparation_sec",
                "common_post_registration_sec",
            ],
            scopes={"shared"},
        )
        explicit_shared = choose_value(
            proposed_records,
            [
                "shared_upstream_sec",
                "common_upstream_sec",
                "pre_branch_sec",
                "local_prediction_registration_sec",
                "vggt_registration_sec",
                "shared_pipeline_sec",
            ],
            scopes={"shared"},
        )

        # ---- Branch-only totals ----
        rgb_branch = choose_value(
            proposed_records,
            [
                "global_crack_surface_rgb_sec",
                "rgb_branch_sec",
                "inspection_branch_sec",
                "global_surface_sec",
                "branch_total_sec",
                "scene_total_sec",
                "elapsed_sec",
                "total_sec",
                "runtime_sec",
            ],
            scopes={"rgb_branch"},
            exclude_key_tokens=("load", "read", "save", "write"),
        )
        tsdf_branch = choose_value(
            proposed_records,
            [
                "tsdf_optimized_rgb_sec",
                "tsdf_branch_sec",
                "mesh_branch_sec",
                "tsdf_sec",
                "branch_total_sec",
                "scene_total_sec",
                "elapsed_sec",
                "total_sec",
                "runtime_sec",
            ],
            scopes={"tsdf_branch"},
            exclude_key_tokens=("load", "read", "save", "write"),
        )

        rgb_pipeline_explicit = choose_value(
            proposed_records,
            [
                "global_crack_surface_rgb_total_sec",
                "rgb_pipeline_total_sec",
                "inspection_pipeline_total_sec",
                "rgb_method_total_sec",
            ],
            scopes={"shared", "rgb_branch"},
        )
        tsdf_pipeline_explicit = choose_value(
            proposed_records,
            [
                "tsdf_optimized_rgb_total_sec",
                "tsdf_pipeline_total_sec",
                "mesh_pipeline_total_sec",
                "tsdf_method_total_sec",
            ],
            scopes={"shared", "tsdf_branch"},
        )
        combined_proposed = choose_value(
            proposed_records,
            [
                "pipeline_total_sec",
                "combined_pipeline_total_sec",
                "both_branches_total_sec",
                "scene_total_sec",
                "total_elapsed_sec",
                "elapsed_sec",
                "total_sec",
            ],
            scopes={"shared"},
            exclude_key_tokens=("batch", "sfm"),
        )

        # Determine shared proposed upstream.
        proposed_shared = explicit_shared
        if proposed_shared.value is None:
            shared_parts = [local_vggt_total]
            if registration.value is not None:
                shared_parts.append(registration)
            if shared_other.value is not None:
                shared_parts.append(shared_other)
            if all(item.value is not None for item in shared_parts):
                proposed_shared = add_values(shared_parts, "local_vggt_plus_available_shared_components")

        if (
            proposed_shared.value is None
            and combined_proposed.value is not None
            and rgb_branch.value is not None
            and tsdf_branch.value is not None
        ):
            proposed_shared = infer_remainder(
                combined_proposed,
                [rgb_branch, tsdf_branch],
                "inferred_combined_minus_two_branches",
            )

        # Per-output proposed method-only totals.
        if rgb_pipeline_explicit.value is not None:
            rgb_method = TimingValue(
                rgb_pipeline_explicit.value,
                rgb_pipeline_explicit.source,
                rgb_pipeline_explicit.key,
                "explicit_rgb_pipeline_total",
            )
        else:
            rgb_method = add_values([proposed_shared, rgb_branch], "shared_plus_rgb_branch")

        if tsdf_pipeline_explicit.value is not None:
            tsdf_method = TimingValue(
                tsdf_pipeline_explicit.value,
                tsdf_pipeline_explicit.source,
                tsdf_pipeline_explicit.key,
                "explicit_tsdf_pipeline_total",
            )
        else:
            tsdf_method = add_values([proposed_shared, tsdf_branch], "shared_plus_tsdf_branch")

        # Combined sequential run producing both outputs.
        if combined_proposed.value is None:
            combined_proposed = add_values(
                [proposed_shared, rgb_branch, tsdf_branch],
                "shared_plus_both_branches",
            )

        rgb_end_to_end = add_values([sfm_total, rgb_method], "sfm_plus_rgb_method")
        tsdf_end_to_end = add_values([sfm_total, tsdf_method], "sfm_plus_tsdf_method")
        both_end_to_end = add_values([sfm_total, combined_proposed], "sfm_plus_both_branches")

        sfm_status = status_value(sfm_records)
        proposed_status = status_value(proposed_records)
        local_status = status_value(local_records)

        row = {
            "scene_id": scene_id,
            "sfm_scene_exists": int(sfm_scene_root.exists()),
            "local_vggt_scene_exists": int(bool(local_scene_roots)),
            "local_vggt_scene_roots": " | ".join(str(p) for p in local_scene_roots),
            "proposed_scene_exists": int(proposed_scene_root.exists()),
            "rgb_output_dir_exists": int((proposed_scene_root / "global_crack_surface_rgb").exists()),
            "tsdf_output_dir_exists": int((proposed_scene_root / "tsdf_optimized_rgb").exists()),
            "sfm_status": sfm_status,
            "local_vggt_status": local_status,
            "proposed_status": proposed_status,
            "image_count": sfm_image_count.value,
            "registered_images": sfm_registered_images.value,

            "sfm_feature_sec": sfm_feature.value,
            "sfm_matching_sec": sfm_matching.value,
            "sfm_mapper_sec": sfm_mapper.value,
            "sfm_export_sparse_txt_sec": sfm_export_sparse.value,
            "sfm_undistort_sec": sfm_undistort.value,
            "sfm_export_undistorted_txt_sec": sfm_export_undist.value,
            "sfm_total_sec": sfm_total.value,
            "sfm_total_source": sfm_total.source,
            "sfm_total_key": sfm_total.key,
            "sfm_total_mode": sfm_total.mode,

            "vggt_windows_detected": vggt_window_summary["window_count"],
            "vggt_windows_with_inference_time": vggt_window_summary["window_inference_count"],
            "vggt_windows_with_wall_time": vggt_window_summary["window_wall_count"],
            "vggt_windows_inference_sec": local_vggt_inference.value,
            "vggt_windows_inference_source": local_vggt_inference.source,
            "vggt_windows_inference_mode": local_vggt_inference.mode,
            "vggt_windows_preprocess_sec": local_vggt_preprocess.value,
            "vggt_windows_export_sec": local_vggt_export.value,
            "vggt_windows_wall_sum_sec": local_vggt_window_wall.value,
            "vggt_model_load_sec": local_vggt_model_load.value,
            "local_vggt_prediction_sec": local_vggt_total.value,
            "local_vggt_stage_sec": local_vggt_total.value,
            "local_vggt_source": local_vggt_total.source,
            "local_vggt_key": local_vggt_total.key,
            "local_vggt_mode": local_vggt_total.mode,
            "registration_sec": registration.value,
            "registration_source": registration.source,
            "registration_key": registration.key,
            "shared_other_preparation_sec": shared_other.value,
            "proposed_shared_upstream_sec": proposed_shared.value,
            "proposed_shared_source": proposed_shared.source,
            "proposed_shared_key": proposed_shared.key,
            "proposed_shared_mode": proposed_shared.mode,

            "rgb_branch_only_sec": rgb_branch.value,
            "rgb_branch_source": rgb_branch.source,
            "rgb_branch_key": rgb_branch.key,
            "tsdf_branch_only_sec": tsdf_branch.value,
            "tsdf_branch_source": tsdf_branch.source,
            "tsdf_branch_key": tsdf_branch.key,

            "proposed_rgb_method_only_sec": rgb_method.value,
            "proposed_rgb_method_source": rgb_method.source,
            "proposed_rgb_method_key": rgb_method.key,
            "proposed_rgb_method_mode": rgb_method.mode,
            "proposed_rgb_end_to_end_sec": rgb_end_to_end.value,
            "proposed_rgb_end_to_end_mode": rgb_end_to_end.mode,

            "proposed_tsdf_method_only_sec": tsdf_method.value,
            "proposed_tsdf_method_source": tsdf_method.source,
            "proposed_tsdf_method_key": tsdf_method.key,
            "proposed_tsdf_method_mode": tsdf_method.mode,
            "proposed_tsdf_end_to_end_sec": tsdf_end_to_end.value,
            "proposed_tsdf_end_to_end_mode": tsdf_end_to_end.mode,

            "proposed_both_method_only_sec": combined_proposed.value,
            "proposed_both_method_source": combined_proposed.source,
            "proposed_both_method_key": combined_proposed.key,
            "proposed_both_method_mode": combined_proposed.mode,
            "proposed_both_end_to_end_sec": both_end_to_end.value,
            "proposed_both_end_to_end_mode": both_end_to_end.mode,

            "rgb_complete_timing": int(
                sfm_total.value is not None and rgb_method.value is not None
            ),
            "tsdf_complete_timing": int(
                sfm_total.value is not None and tsdf_method.value is not None
            ),
            "both_complete_timing": int(
                sfm_total.value is not None and combined_proposed.value is not None
            ),
        }
        per_scene.append(row)

        components_long.extend(all_timing_components(scene_id, "Shared_SfM", sfm_records))
        components_long.extend(all_timing_components(scene_id, "Local_VGGT", local_records))
        components_long.extend(all_timing_components(scene_id, "Proposed", proposed_records))

        missing: list[str] = []
        for field in (
            "sfm_total_sec",
            "local_vggt_prediction_sec",
            "proposed_shared_upstream_sec",
            "rgb_branch_only_sec",
            "tsdf_branch_only_sec",
            "proposed_rgb_end_to_end_sec",
            "proposed_tsdf_end_to_end_sec",
        ):
            if row[field] is None:
                missing.append(field)
        if missing:
            missing_rows.append({
                "scene_id": scene_id,
                "missing_fields": "|".join(missing),
                "sfm_scene_root": str(sfm_scene_root),
                "local_vggt_scene_root": str(local_scene_root),
                "local_vggt_scene_roots_checked": " | ".join(str(p) for p in local_scene_roots),
                "proposed_scene_root": str(proposed_scene_root),
            })

    summary_fields = [
        ("Shared_SfM", "sfm_total_sec", "shared_sparse_sfm_and_undistortion"),
        ("Local_VGGT_Windows_GPU_Inference", "vggt_windows_inference_sec", "sum_of_unique_window_gpu_inference"),
        ("Local_VGGT_Windows_Wall_Clock", "local_vggt_stage_sec", "complete_vggt_window_stage_used_by_pipeline"),
        ("Local_VGGT_Prediction", "local_vggt_prediction_sec", "alias_of_complete_vggt_window_stage"),
        ("Proposed_Shared_Upstream", "proposed_shared_upstream_sec", "local_prediction_registration_and_shared_preparation"),
        ("Proposed_RGB_Branch_Only", "rgb_branch_only_sec", "post_fork_branch_only"),
        ("Proposed_TSDF_Branch_Only", "tsdf_branch_only_sec", "post_fork_branch_only"),
        ("Proposed_RGB_Surface_Method_Only", "proposed_rgb_method_only_sec", "shared_upstream_plus_rgb_branch"),
        ("Proposed_TSDF_Mesh_Method_Only", "proposed_tsdf_method_only_sec", "shared_upstream_plus_tsdf_branch"),
        ("Proposed_RGB_Surface_End_to_End", "proposed_rgb_end_to_end_sec", "sfm_plus_shared_upstream_plus_rgb_branch"),
        ("Proposed_TSDF_Mesh_End_to_End", "proposed_tsdf_end_to_end_sec", "sfm_plus_shared_upstream_plus_tsdf_branch"),
        ("Proposed_Both_Branches_Method_Only", "proposed_both_method_only_sec", "shared_upstream_plus_both_branches"),
        ("Proposed_Both_Branches_End_to_End", "proposed_both_end_to_end_sec", "sfm_plus_sequential_two_branch_pipeline"),
    ]
    summary_rows: list[dict[str, Any]] = []
    for method, field, scope in summary_fields:
        values = [
            float(row[field])
            for row in per_scene
            if row.get(field) is not None and safe_float(row.get(field)) is not None
        ]
        summary_rows.append({
            "method": method,
            "field": field,
            "scope": scope,
            **summary_stats(values),
        })

    per_scene_path = args.output_dir / "all_159_pipeline_timing_per_scene.csv"
    summary_path = args.output_dir / "all_159_pipeline_timing_summary.csv"
    components_path = args.output_dir / "all_159_timing_components_long.csv"
    missing_path = args.output_dir / "all_159_missing_timing.csv"
    report_path = args.output_dir / "all_159_pipeline_timing_report.json"

    write_csv(per_scene_path, per_scene)
    write_csv(summary_path, summary_rows)
    write_csv(components_path, components_long)
    write_csv(missing_path, missing_rows)

    report = {
        "scene_range": scenes,
        "scene_count": len(scenes),
        "roots": {
            "sfm_root": str(args.sfm_root),
            "local_vggt_root": str(args.local_vggt_root),
            "local_vggt_alt_root": str(args.local_vggt_alt_root),
            "additional_local_vggt_roots": [str(p) for p in args.additional_local_vggt_roots],
            "proposed_root": str(args.proposed_root),
            "output_dir": str(args.output_dir),
        },
        "complete_counts": {
            "sfm_total": sum(row["sfm_total_sec"] is not None for row in per_scene),
            "vggt_window_stage": sum(row["local_vggt_stage_sec"] is not None for row in per_scene),
            "rgb_end_to_end": sum(row["rgb_complete_timing"] for row in per_scene),
            "tsdf_end_to_end": sum(row["tsdf_complete_timing"] for row in per_scene),
            "both_end_to_end": sum(row["both_complete_timing"] for row in per_scene),
            "scenes_with_any_missing_field": len(missing_rows),
        },
        "definitions": {
            "sfm_total_sec": "feature extraction + matching + mapper + model export + undistortion, using the recorded SfM total where available",
            "vggt_windows_inference_sec": "sum of one deduplicated GPU inference runtime for every local VGGT window",
            "local_vggt_stage_sec": "full VGGT-window wall-clock stage where recorded; otherwise model load + summed per-window wall time; inference-only fallback is labelled as a lower bound",
            "proposed_shared_upstream_sec": "complete local VGGT-window stage + global registration + shared pre-branch preparation",
            "proposed_rgb_method_only_sec": "shared proposed upstream + global_crack_surface_rgb branch",
            "proposed_tsdf_method_only_sec": "shared proposed upstream + tsdf_optimized_rgb branch",
            "end_to_end_sec": "SfM total + corresponding proposed method-only time",
            "warning": "Explicit totals are preferred. Inferred and summed values are labelled in *_mode and traced through *_source/*_key fields.",
        },
        "summary": summary_rows,
        "per_scene": per_scene,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"Scenes scanned                 : {len(scenes)}")
    print(f"SfM totals available          : {report['complete_counts']['sfm_total']}/{len(scenes)}")
    print(f"VGGT-window stage available   : {report['complete_counts']['vggt_window_stage']}/{len(scenes)}")
    print(f"RGB end-to-end available      : {report['complete_counts']['rgb_end_to_end']}/{len(scenes)}")
    print(f"TSDF end-to-end available     : {report['complete_counts']['tsdf_end_to_end']}/{len(scenes)}")
    print(f"Both-branch totals available  : {report['complete_counts']['both_end_to_end']}/{len(scenes)}")
    print(f"Per-scene CSV                 : {per_scene_path}")
    print(f"Summary CSV                   : {summary_path}")
    print(f"Missing-data CSV              : {missing_path}")
    print(f"Full component audit          : {components_path}")
    print(f"JSON report                   : {report_path}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
