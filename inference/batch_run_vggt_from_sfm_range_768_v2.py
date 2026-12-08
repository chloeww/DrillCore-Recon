#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
batch_run_vggt_from_sfm_range_768_v2.py

Run the 768-px local-window VGGT exporter for an inclusive scene-ID range using
exactly the output layout produced by run_colmap_sfm_plus_undistort_range_timed_v2.bat.

Expected SfM BAT layout for scene <ID>:
  work/sfm/<ID>/mvs/images/
  work/sfm/<ID>/mvs/sparse_txt/
  work/sfm/<ID>/timing_summary.csv   (optional)

Minimal use: see README.md.

The range is inclusive. Scenes are processed sequentially on one GPU. Per-scene
VGGT wall-clock time and internal runner timing are saved separately. Existing
complete scenes are skipped; incomplete scenes resume through --skip_existing.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SFM_TXT_FILES = ("cameras.txt", "images.txt", "points3D.txt")
DEFAULT_WORKSPACE_ROOT = Path("work/sfm")
DEFAULT_OUTPUT_ROOT = Path("work/vggt")
DEFAULT_CHECKPOINT = Path("external/vggt-omega/vggt_omega_1b_512.pt")
DEFAULT_RUNNER = Path(__file__).with_name(
    "run_vggt_local_windows_anchor_overlap_dense_posemeta_timed_sets_sfm_768_v5.py"
)
DEFAULT_RUNNER_CWD = Path("external/vggt-omega")


def format_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes:d}m {secs:02d}s"
    return f"{seconds:.2f}s"


def count_images(image_dir: Path) -> int:
    if not image_dir.is_dir():
        return 0
    return sum(1 for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def valid_sfm_txt(model_dir: Path) -> bool:
    return model_dir.is_dir() and all((model_dir / name).is_file() for name in SFM_TXT_FILES)


def registered_image_count(images_txt: Path) -> int:
    """COLMAP images.txt has two non-comment lines per registered image."""
    if not images_txt.is_file():
        return 0
    non_comment = 0
    with images_txt.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if line and not line.startswith("#"):
                non_comment += 1
    return non_comment // 2


def load_json(path: Path) -> Optional[Dict]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_runner_report(output_dir: Path) -> Optional[Dict]:
    return load_json(output_dir / "vggt_window_export_report.json")


def report_is_complete(report: Optional[Dict]) -> bool:
    if not report:
        return False
    summary = report.get("timing_summary") or {}
    total = int(summary.get("total_windows", 0) or 0)
    ok = int(summary.get("ok_windows", 0) or 0)
    skipped = int(summary.get("skipped_windows", 0) or 0)
    failed = int(summary.get("failed_windows", 0) or 0)
    return total > 0 and failed == 0 and ok + skipped == total


def runner_metrics(report: Optional[Dict]) -> Dict[str, object]:
    summary = (report or {}).get("timing_summary") or {}
    return {
        "runner_total_windows": int(summary.get("total_windows", 0) or 0),
        "runner_ok_windows": int(summary.get("ok_windows", 0) or 0),
        "runner_skipped_windows": int(summary.get("skipped_windows", 0) or 0),
        "runner_failed_windows": int(summary.get("failed_windows", 0) or 0),
        "runner_model_load_sec": float(summary.get("model_load_sec", 0.0) or 0.0),
        "runner_window_loop_sec": float(summary.get("window_loop_sec", 0.0) or 0.0),
        "runner_total_elapsed_sec": float(summary.get("total_elapsed_sec", 0.0) or 0.0),
        "runner_mean_window_sec": float(summary.get("mean_window_sec", 0.0) or 0.0),
        "runner_median_window_sec": float(summary.get("median_window_sec", 0.0) or 0.0),
        "effective_loader_mode": (report or {}).get("effective_loader_mode", ""),
        "effective_image_resolution": (report or {}).get("effective_image_resolution", ""),
        "expected_hw": json.dumps((report or {}).get("expected_hw", "")),
        "runner_script_version": (report or {}).get("script_version", ""),
    }


def read_sfm_timing(path: Path) -> Dict[str, object]:
    """Read the one-row timing_summary.csv written by the range SfM BAT, if present."""
    result: Dict[str, object] = {
        "sfm_status": "",
        "sfm_feature_sec": "",
        "sfm_matching_sec": "",
        "sfm_mapper_sec": "",
        "sfm_undistort_sec": "",
        "sfm_total_sec": "",
    }
    if not path.is_file():
        return result
    try:
        with path.open("r", newline="", encoding="utf-8-sig", errors="replace") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return result
        row = rows[-1]
        result.update({
            "sfm_status": row.get("status", ""),
            "sfm_feature_sec": row.get("feature_sec", ""),
            "sfm_matching_sec": row.get("matching_sec", ""),
            "sfm_mapper_sec": row.get("mapper_sec", ""),
            "sfm_undistort_sec": row.get("undistort_sec", ""),
            "sfm_total_sec": row.get("total_sec", ""),
        })
    except (OSError, csv.Error):
        pass
    return result


def write_reports(output_root: Path, payload: Dict, rows: Sequence[Dict]) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "batch_vggt_range_report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    csv_path = output_root / "batch_vggt_range_report.csv"
    if not rows:
        return
    fields: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_and_tee(command: Sequence[str], log_path: Path, cwd: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        header = (
            f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] COMMAND\n"
            f"{shlex.join(command)}\n\n"
        )
        print(header, end="")
        log.write(header)
        process = subprocess.Popen(
            list(command),
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        try:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="")
                log.write(line)
            return process.wait()
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
            raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=(
            "Run VGGT for every scene ID in an inclusive range, using the exact "
            "mvs/images and mvs/sparse_txt outputs of the COLMAP range BAT."
        ),
    )
    parser.add_argument("idx_start", type=int, help="First scene ID, inclusive.")
    parser.add_argument("idx_end", type=int, help="Last scene ID, inclusive.")
    parser.add_argument("--workspace_root", type=Path, default=DEFAULT_WORKSPACE_ROOT)
    parser.add_argument("--output_root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--runner", type=Path, default=DEFAULT_RUNNER)
    parser.add_argument("--runner_cwd", type=Path, default=DEFAULT_RUNNER_CWD)
    parser.add_argument("--python_executable", type=Path, default=Path(sys.executable))

    parser.add_argument("--image_resolution", type=int, default=768)
    parser.add_argument("--loader_mode", choices=["max_size", "balanced"], default="max_size")
    parser.add_argument("--window_preset", default="w3_s1")
    parser.add_argument("--anchor_pos", default="middle")
    parser.add_argument("--max_windows", type=int, default=0, help="0 means every window.")
    parser.add_argument("--support_stride", type=int, default=4)
    parser.add_argument("--dense_stride", type=int, default=4)
    parser.add_argument("--support_conf_quantile", type=float, default=0.55)
    parser.add_argument("--relaxed_conf_quantile", type=float, default=0.40)
    parser.add_argument("--dense_conf_quantile", type=float, default=0.40)
    parser.add_argument("--max_support_points", type=int, default=100000)
    parser.add_argument("--max_relaxed_extra_points", type=int, default=100000)
    parser.add_argument("--dense_max_points_per_view", type=int, default=100000)

    parser.add_argument("--no_export_all_views_dense", dest="export_all_views_dense", action="store_false")
    parser.set_defaults(export_all_views_dense=True)
    parser.add_argument("--no_skip_existing", dest="skip_existing", action="store_false")
    parser.set_defaults(skip_existing=True)
    parser.add_argument("--rerun_completed", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--save_diagnostics", action="store_true")
    parser.add_argument("--stop_on_error", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument(
        "--extra_runner_args",
        nargs=argparse.REMAINDER,
        default=[],
        help="Extra runner arguments; this option must be last.",
    )
    args = parser.parse_args()
    if args.idx_start < 0 or args.idx_end < 0:
        parser.error("idx_start and idx_end must be non-negative")
    if args.idx_start > args.idx_end:
        parser.error("idx_start must be <= idx_end")
    return args


def build_command(
    args: argparse.Namespace,
    scene_id: str,
    image_dir: Path,
    sfm_model_dir: Path,
    output_dir: Path,
) -> List[str]:
    command = [
        str(args.python_executable),
        str(args.runner),
        "--image_dir", str(image_dir),
        "--sfm_model_dir", str(sfm_model_dir),
        "--require_sfm_model",
        "--out_root", str(output_dir),
        "--scene_id", scene_id,
        "--checkpoint", str(args.checkpoint),
        "--resolution_mode", "configured",
        "--loader_mode", args.loader_mode,
        "--image_resolution", str(args.image_resolution),
        "--window_preset", args.window_preset,
        "--anchor_pos", args.anchor_pos,
        "--max_windows", str(args.max_windows),
        "--support_stride", str(args.support_stride),
        "--dense_stride", str(args.dense_stride),
        "--support_conf_quantile", str(args.support_conf_quantile),
        "--relaxed_conf_quantile", str(args.relaxed_conf_quantile),
        "--dense_conf_quantile", str(args.dense_conf_quantile),
        "--max_support_points", str(args.max_support_points),
        "--max_relaxed_extra_points", str(args.max_relaxed_extra_points),
        "--dense_max_points_per_view", str(args.dense_max_points_per_view),
    ]
    if args.export_all_views_dense:
        command.append("--export_all_views_dense")
    if args.skip_existing:
        command.append("--skip_existing")
    if args.force:
        command.append("--force")
    if args.save_diagnostics:
        command.append("--save_diagnostics")
    command.extend(args.extra_runner_args)
    return command


def main() -> int:
    args = parse_args()
    batch_start = time.perf_counter()
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")

    args.workspace_root = args.workspace_root.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.runner = args.runner.expanduser().resolve()
    args.runner_cwd = args.runner_cwd.expanduser().resolve()
    args.python_executable = args.python_executable.expanduser().resolve()

    if not args.workspace_root.is_dir():
        raise FileNotFoundError(f"Workspace root not found: {args.workspace_root}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not args.runner.is_file():
        raise FileNotFoundError(f"VGGT runner not found: {args.runner}")
    if not args.runner_cwd.is_dir():
        raise FileNotFoundError(f"VGGT runner cwd not found: {args.runner_cwd}")

    scene_ids = [str(i) for i in range(args.idx_start, args.idx_end + 1)]
    args.output_root.mkdir(parents=True, exist_ok=True)
    log_root = args.output_root / "_batch_logs"
    log_root.mkdir(parents=True, exist_ok=True)

    rows: List[Dict] = []
    payload: Dict[str, object] = {
        "started_at": started_at,
        "idx_start": args.idx_start,
        "idx_end": args.idx_end,
        "inclusive": True,
        "workspace_root": str(args.workspace_root),
        "output_root": str(args.output_root),
        "runner": str(args.runner),
        "runner_cwd": str(args.runner_cwd),
        "checkpoint": str(args.checkpoint),
        "scene_ids": scene_ids,
        "params": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "scenes": rows,
    }

    print(f"[batch] inclusive range={args.idx_start}..{args.idx_end} ({len(scene_ids)} scenes)")
    print(f"[batch] SfM workspace root={args.workspace_root}")
    print("[batch] expected image path=<workspace>/<ID>/mvs/images")
    print("[batch] expected SfM path=<workspace>/<ID>/mvs/sparse_txt")
    print(f"[batch] VGGT={args.loader_mode}:{args.image_resolution}, windows={args.window_preset}")
    print(f"[batch] output_root={args.output_root}")

    failures = 0
    completed = 0
    skipped_complete = 0
    finished_scene_times: List[float] = []

    for index, scene_id in enumerate(scene_ids, start=1):
        scene_start = time.perf_counter()
        workspace = args.workspace_root / scene_id
        image_dir = workspace / "mvs" / "images"
        sfm_model_dir = workspace / "mvs" / "sparse_txt"
        sfm_timing_csv = workspace / "timing_summary.csv"
        output_dir = args.output_root / scene_id
        log_path = log_root / f"{scene_id}.log"
        image_count = count_images(image_dir)
        reg_count = registered_image_count(sfm_model_dir / "images.txt")

        row: Dict[str, object] = {
            "scene_index": index,
            "scene_id": scene_id,
            "status": "pending",
            "workspace": str(workspace),
            "image_dir": str(image_dir),
            "image_count": image_count,
            "sfm_model_dir": str(sfm_model_dir),
            "sfm_registered_images": reg_count,
            "sfm_timing_csv": str(sfm_timing_csv),
            "output_dir": str(output_dir),
            "log_path": str(log_path),
            "return_code": "",
            "vggt_scene_wall_sec": 0.0,
            "error": "",
        }
        row.update(read_sfm_timing(sfm_timing_csv))

        print("\n" + "=" * 96)
        print(f"[scene] {index}/{len(scene_ids)} ID={scene_id}")
        print(f"[scene] images={image_dir}")
        print(f"[scene] sfm={sfm_model_dir}")
        print("=" * 96)

        if image_count < 3:
            row["status"] = "missing_or_too_few_undistorted_images"
            row["error"] = f"Need at least 3 images; found {image_count}"
            failures += 1
            row["vggt_scene_wall_sec"] = time.perf_counter() - scene_start
            rows.append(row)
            payload["scenes"] = rows
            write_reports(args.output_root, payload, rows)
            print(f"[scene:{scene_id}] SKIP: {row['error']}")
            if args.stop_on_error:
                break
            continue

        if not valid_sfm_txt(sfm_model_dir):
            row["status"] = "missing_sfm_txt"
            row["error"] = "Missing cameras.txt/images.txt/points3D.txt"
            failures += 1
            row["vggt_scene_wall_sec"] = time.perf_counter() - scene_start
            rows.append(row)
            payload["scenes"] = rows
            write_reports(args.output_root, payload, rows)
            print(f"[scene:{scene_id}] SKIP: {row['error']}")
            if args.stop_on_error:
                break
            continue

        existing = load_runner_report(output_dir)
        if report_is_complete(existing) and not args.rerun_completed and not args.force:
            row["status"] = "skipped_complete"
            row.update(runner_metrics(existing))
            row["vggt_scene_wall_sec"] = time.perf_counter() - scene_start
            skipped_complete += 1
            rows.append(row)
            payload["scenes"] = rows
            write_reports(args.output_root, payload, rows)
            print(f"[scene:{scene_id}] SKIP complete")
            continue

        command = build_command(args, scene_id, image_dir, sfm_model_dir, output_dir)
        row["command"] = shlex.join(command)

        if args.dry_run:
            row["status"] = "dry_run"
            row["vggt_scene_wall_sec"] = time.perf_counter() - scene_start
            rows.append(row)
            payload["scenes"] = rows
            write_reports(args.output_root, payload, rows)
            print(shlex.join(command))
            continue

        try:
            return_code = run_and_tee(command, log_path, args.runner_cwd)
            row["return_code"] = return_code
        except KeyboardInterrupt:
            row["status"] = "interrupted"
            row["error"] = "KeyboardInterrupt"
            row["vggt_scene_wall_sec"] = time.perf_counter() - scene_start
            rows.append(row)
            payload["scenes"] = rows
            payload["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            payload["interrupted"] = True
            write_reports(args.output_root, payload, rows)
            print("\n[batch] Interrupted; reports saved.")
            return 130

        final_report = load_runner_report(output_dir)
        row.update(runner_metrics(final_report))
        row["vggt_scene_wall_sec"] = time.perf_counter() - scene_start

        if return_code != 0:
            row["status"] = "process_failed"
            row["error"] = f"Runner returned {return_code}"
            failures += 1
        elif report_is_complete(final_report):
            row["status"] = "completed"
            completed += 1
            finished_scene_times.append(float(row["vggt_scene_wall_sec"]))
        elif final_report is None:
            row["status"] = "missing_final_report"
            row["error"] = "Runner exited without a readable final report"
            failures += 1
        else:
            row["status"] = "completed_with_failed_windows"
            row["error"] = f"Failed windows={row.get('runner_failed_windows', 0)}"
            failures += 1

        remaining = len(scene_ids) - index
        if finished_scene_times and remaining > 0:
            recent = sorted(finished_scene_times[-5:])
            median = recent[len(recent) // 2]
            row["estimated_remaining_batch_sec"] = median * remaining
        else:
            row["estimated_remaining_batch_sec"] = 0.0

        rows.append(row)
        payload["scenes"] = rows
        payload["elapsed_sec"] = time.perf_counter() - batch_start
        write_reports(args.output_root, payload, rows)
        print(
            f"[scene:{scene_id}] status={row['status']} | "
            f"VGGT wall={format_duration(float(row['vggt_scene_wall_sec']))} | "
            f"runner total={format_duration(float(row.get('runner_total_elapsed_sec', 0.0) or 0.0))}"
        )
        eta = float(row.get("estimated_remaining_batch_sec", 0.0) or 0.0)
        if eta > 0:
            print(f"[batch] estimated remaining={format_duration(eta)}")

        if args.stop_on_error and row["status"] != "completed":
            break

    total_elapsed = time.perf_counter() - batch_start
    payload.update({
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "batch_total_elapsed_sec": total_elapsed,
        "completed_scenes": completed,
        "skipped_complete_scenes": skipped_complete,
        "failed_or_missing_scenes": failures,
        "scene_records": len(rows),
    })
    write_reports(args.output_root, payload, rows)

    print("\n[BATCH DONE]")
    print(
        f"[batch-summary] total={format_duration(total_elapsed)}, "
        f"completed={completed}, skipped_complete={skipped_complete}, failed_or_missing={failures}"
    )
    print(f"csv:  {args.output_root / 'batch_vggt_range_report.csv'}")
    print(f"json: {args.output_root / 'batch_vggt_range_report.json'}")
    print(f"logs: {log_root}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
