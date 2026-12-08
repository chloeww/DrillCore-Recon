#!/usr/bin/env python3
"""
Timed wrapper for the official MapAnything demo that consumes COLMAP poses and
calibration. This is the official COLMAP-conditioned MVS-style method the user
was recalling; it is MapAnything, not VGGT-Omega.

The wrapper intentionally calls the upstream script unchanged:
  scripts/demo_inference_on_colmap_outputs.py

By default it attempts scenes 1 through 159. Scenes without the custom
full-COLMAP completion marker are skipped. It writes per-scene logs plus
CSV/JSON timing summaries.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

ALL_159 = list(range(1, 160))
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


@dataclass
class SceneResult:
    scene_id: int
    status: str
    full_colmap_workspace: str
    colmap_input: str
    output_dir: str
    image_count: int = 0
    wall_sec: float = 0.0
    exit_code: int = -1
    log_file: str = ""
    error: str = ""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Batch official MapAnything inference using COLMAP poses/calibration."
    )
    p.add_argument(
        "--workspace_root",
        type=Path,
        default=Path("work/mvs"),
    )
    p.add_argument(
        "--output_root",
        type=Path,
        default=Path("work/mapanything"),
    )
    p.add_argument(
        "--mapanything_repo",
        type=Path,
        default=Path("external/map-anything"),
        help="Path to the official facebookresearch/map-anything clone.",
    )
    p.add_argument(
        "--python_exe",
        default=sys.executable,
        help="Python executable from the MapAnything conda environment.",
    )
    p.add_argument("--scene_ids", type=int, nargs="*", default=None)
    p.add_argument("--idx_start", type=int, default=None)
    p.add_argument("--idx_end", type=int, default=None)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--skip_existing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save_glb", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save_colmap", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--verbose", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def choose_scene_ids(args: argparse.Namespace) -> list[int]:
    if args.scene_ids:
        return list(dict.fromkeys(args.scene_ids))
    if args.idx_start is not None or args.idx_end is not None:
        if args.idx_start is None or args.idx_end is None:
            raise ValueError("--idx_start and --idx_end must be supplied together")
        if args.idx_start > args.idx_end:
            raise ValueError("--idx_start must be <= --idx_end")
        return list(range(args.idx_start, args.idx_end + 1))
    return ALL_159.copy()


def count_images(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def has_bin_sparse(folder: Path) -> bool:
    return folder.is_dir() and all(
        (folder / name).is_file() for name in ("cameras.bin", "images.bin", "points3D.bin")
    )


def find_dense_colmap_input(workspace: Path) -> Path | None:
    preferred = [workspace / "dense" / "0", workspace / "dense", workspace / "mvs"]
    candidates: list[Path] = []
    for c in preferred:
        if c.is_dir():
            candidates.append(c)
    if workspace.is_dir():
        for image_dir in workspace.rglob("images"):
            if image_dir.parent not in candidates:
                candidates.append(image_dir.parent)
    valid: list[tuple[int, int, Path]] = []
    for c in candidates:
        n = count_images(c / "images")
        if n > 0 and has_bin_sparse(c / "sparse"):
            valid.append((1 if c in preferred else 0, n, c))
    if not valid:
        return None
    valid.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return valid[0][2]


def write_reports(root: Path, results: Sequence[SceneResult], batch_sec: float) -> None:
    root.mkdir(parents=True, exist_ok=True)
    fields = list(SceneResult.__dataclass_fields__.keys())
    with (root / "batch_mapanything_colmap_conditioned_report.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow(asdict(r))
    payload = {
        "method": "official_mapanything_colmap_conditioned_mvs",
        "uses_colmap_pose_input": True,
        "uses_colmap_calibration_input": True,
        "batch_wall_sec": batch_sec,
        "results": [asdict(r) for r in results],
    }
    (root / "batch_mapanything_colmap_conditioned_report.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def stream_subprocess(cmd: list[str], cwd: Path, log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        log.write("COMMAND:\n" + subprocess.list2cmdline(cmd) + "\n\n")
        log.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
        return proc.wait()


def main() -> int:
    args = parse_args()
    args.mapanything_repo = args.mapanything_repo.resolve()
    args.workspace_root = args.workspace_root.resolve()
    args.output_root = args.output_root.resolve()
    scene_ids = choose_scene_ids(args)
    demo_script = args.mapanything_repo / "scripts" / "demo_inference_on_colmap_outputs.py"
    if not demo_script.is_file():
        print(
            f"[FATAL] Official MapAnything demo not found: {demo_script}\n"
            "Clone facebookresearch/map-anything or pass --mapanything_repo.",
            file=sys.stderr,
        )
        return 2
    args.output_root.mkdir(parents=True, exist_ok=True)
    batch_start = time.perf_counter()
    results: list[SceneResult] = []

    print("=" * 88)
    print("Official MapAnything COLMAP-conditioned MVS batch")
    print(f"Full COLMAP root: {args.workspace_root}")
    print(f"Output root: {args.output_root}")
    print(f"Official demo: {demo_script}")
    print(f"Requested scenes: {len(scene_ids)} ({scene_ids[0]}..{scene_ids[-1]})")
    print("=" * 88)

    for ordinal, sid in enumerate(scene_ids, start=1):
        workspace = args.workspace_root / str(sid)
        out_dir = args.output_root / str(sid)
        marker = workspace / "automatic_reconstruction_complete.marker"
        result = SceneResult(
            scene_id=sid,
            status="pending",
            full_colmap_workspace=str(workspace),
            colmap_input="",
            output_dir=str(out_dir),
        )
        if not marker.is_file():
            result.status = "skipped_no_full_colmap_completion_marker"
            results.append(result)
            write_reports(args.output_root, results, time.perf_counter() - batch_start)
            print(f"[SKIP] scene={sid}: no full-COLMAP completion marker")
            continue
        colmap_input = find_dense_colmap_input(workspace)
        if colmap_input is None:
            result.status = "skipped_dense_colmap_input_not_found"
            results.append(result)
            write_reports(args.output_root, results, time.perf_counter() - batch_start)
            print(f"[SKIP] scene={sid}: no images/+sparse/ COLMAP input found")
            continue
        result.colmap_input = str(colmap_input)
        result.image_count = count_images(colmap_input / "images")
        output_marker = out_dir / "official_mapanything_colmap_complete.marker"
        if args.skip_existing and output_marker.is_file():
            result.status = "skipped_existing"
            results.append(result)
            write_reports(args.output_root, results, time.perf_counter() - batch_start)
            print(f"[SKIP] scene={sid}: existing MapAnything completion marker")
            continue

        log_path = args.output_root / "_logs" / f"scene_{sid}.log"
        result.log_file = str(log_path)
        cmd = [
            args.python_exe,
            str(demo_script),
            "--colmap_path", str(colmap_input),
            "--ext", ".bin",
            "--stride", str(args.stride),
            "--output_directory", str(out_dir),
        ]
        if args.save_colmap:
            cmd.append("--save_colmap")
        if args.save_glb:
            cmd.append("--save_glb")
        if args.verbose:
            cmd.append("--verbose")

        print("\n" + "=" * 88)
        print(f"[SCENE {sid}] {ordinal}/{len(scene_ids)} | images={result.image_count}")
        print(f"[INPUT] {colmap_input}")
        print(f"[OUTPUT] {out_dir}")
        print("[COMMAND] " + subprocess.list2cmdline(cmd))
        print("=" * 88)
        if args.dry_run:
            result.status = "dry_run"
            results.append(result)
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        try:
            exit_code = stream_subprocess(cmd, args.mapanything_repo, log_path)
            result.wall_sec = time.perf_counter() - t0
            result.exit_code = exit_code
            sparse_ok = (out_dir / "sparse" / "cameras.bin").is_file() or (
                out_dir / "sparse" / "cameras.txt"
            ).is_file()
            glb_ok = any(out_dir.glob("*.glb")) if args.save_glb else True
            if exit_code == 0 and (sparse_ok if args.save_colmap else True) and glb_ok:
                result.status = "completed"
                output_marker.write_text(
                    f"completed scene={sid} wall_sec={result.wall_sec:.6f}\n",
                    encoding="utf-8",
                )
                print(f"[OK] scene={sid} wall={result.wall_sec:.2f}s")
            else:
                result.status = "failed_output_check" if exit_code == 0 else "failed_exit_code"
                result.error = f"exit_code={exit_code}, sparse_ok={sparse_ok}, glb_ok={glb_ok}"
                print(f"[FAIL] scene={sid}: {result.error}", file=sys.stderr)
        except Exception as exc:  # noqa: BLE001
            result.wall_sec = time.perf_counter() - t0
            result.status = "failed_wrapper_exception"
            result.error = f"{type(exc).__name__}: {exc}"
            print(f"[FAIL] scene={sid}: {result.error}", file=sys.stderr)
        results.append(result)
        write_reports(args.output_root, results, time.perf_counter() - batch_start)

    batch_sec = time.perf_counter() - batch_start
    write_reports(args.output_root, results, batch_sec)
    completed = sum(r.status == "completed" for r in results)
    failed = sum(r.status.startswith("failed") for r in results)
    print("\n" + "=" * 88)
    print(f"[DONE] completed={completed} failed={failed} batch={batch_sec:.2f}s")
    print(f"[REPORT] {args.output_root / 'batch_mapanything_colmap_conditioned_report.csv'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
