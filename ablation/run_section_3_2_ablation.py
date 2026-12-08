#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the two clean Section 3.2 ablations from existing proposed outputs.

This script reuses the exact registered local predictions and resolved parameters
stored by the completed proposed pipeline. It does NOT rerun SfM, VGGT, or local-
to-global registration.

Ablations
---------
RGB_no_crack_aware:
    Re-runs the inspection surface with parameters.inspection_surface.crack_aware
    disabled. The original multi-view anomaly point set is reused unchanged, so
    the comparison isolates the crack-aware surface-fusion mask.

TSDF_single_view_permissive:
    Re-runs TSDF with min_weight=0.20 instead of the proposed 1.20. Because every
    selected view weight is clipped to [0.20, 1.00], 0.20 permits voxels supported
    by a single selected view, while 1.20 requires greater accumulated confidence-weighted support.

Examples
--------
python section_3_2/run_section_3_2_ablation.py --scenes 100 114 121 127 --dry-run
python section_3_2/run_section_3_2_ablation.py --scene-file selected_30.txt --variant all
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PACKAGE_ROOT / 'pipeline' / 'scripts'


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--scenes', nargs='*', default=[])
    p.add_argument('--scene-file', type=Path)
    p.add_argument('--variant', choices=('all', 'rgb', 'tsdf'), default='all')
    p.add_argument('--original-root', type=Path,
                   default=Path('work/mesh'))
    p.add_argument('--ablation-root', type=Path,
                   default=Path('work/ablation'))
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--tsdf-baseline-min-weight', type=float, default=0.20)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--force', action='store_true')
    p.add_argument('--stop-on-error', action='store_true')
    return p.parse_args()


def scene_ids(args: argparse.Namespace) -> list[str]:
    values = [str(v).strip() for v in args.scenes if str(v).strip()]
    if args.scene_file:
        for line in args.scene_file.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if line and not line.startswith('#'):
                values.append(line.split()[0])
    values = list(dict.fromkeys(values))
    if not values:
        raise ValueError('No scenes supplied. Use --scenes or --scene-file.')
    return values


def append_options(command: list[str], values: dict[str, Any]) -> list[str]:
    command = list(command)
    for key, value in values.items():
        if value is None:
            continue
        option = '--' + key
        if isinstance(value, bool):
            if value:
                command.append(option)
        else:
            command.extend([option, str(value)])
    return command


def command_text(command: list[str]) -> str:
    return shlex.join([str(v) for v in command])


def completed(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 100


def clean_or_guard(directory: Path, force: bool) -> None:
    if directory.exists() and any(directory.iterdir()):
        if not force:
            raise FileExistsError(
                f'Non-empty output exists: {directory}. Use --force to replace it.'
            )
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)


def load_original(scene_root: Path) -> tuple[dict, dict, dict]:
    manifest_path = scene_root / 'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'Missing completed pipeline manifest: {manifest_path}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    config_path = Path(manifest['config'])
    if not config_path.is_file():
        raise FileNotFoundError(f'Missing resolved scene config recorded in manifest: {config_path}')
    config = json.loads(config_path.read_text(encoding='utf-8'))
    parameters = manifest.get('parameters')
    if not isinstance(parameters, dict):
        raise ValueError(f'Manifest has no resolved parameters: {manifest_path}')
    inputs = config.get('inputs', {})
    return manifest, parameters, inputs


def run_step(name: str, command: list[str], cwd: Path, log_path: Path, dry_run: bool) -> dict:
    print(f'[{name}] {command_text(command)}')
    started = time.perf_counter()
    if dry_run:
        return {'step': name, 'status': 'dry_run', 'seconds': 0.0,
                'returncode': 0, 'command': command_text(command), 'log': str(log_path)}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('w', encoding='utf-8') as log:
        proc = subprocess.run(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, text=True)
    seconds = time.perf_counter() - started
    if proc.returncode != 0:
        raise RuntimeError(f'{name} failed with code {proc.returncode}; see {log_path}')
    return {'step': name, 'status': 'ok', 'seconds': seconds,
            'returncode': proc.returncode, 'command': command_text(command), 'log': str(log_path)}


def run_rgb(scene: str, scene_root: Path, out_root: Path, params: dict, python: str,
            force: bool, dry_run: bool) -> tuple[list[dict], Path]:
    target = out_root / 'rgb_no_crack_aware' / scene
    final_ply = target / 'global_crack_surface_rgb' / 'global_crack_surface_rgb_vertices.ply'
    if completed(final_ply) and not force:
        print(f'[skip] RGB ablation complete: {final_ply}')
        return [], final_ply
    if not dry_run:
        clean_or_guard(target, force)

    registered = scene_root / 'work' / '01_registered_anchor_windows'
    anomaly_ply = scene_root / 'work' / '03_inspection_anomalies' / 'dense_crack_wall_consensus_rgb.ply'
    if not registered.is_dir():
        raise FileNotFoundError(f'Missing registered windows: {registered}')
    if not anomaly_ply.is_file():
        raise FileNotFoundError(f'Missing original anomaly point set: {anomaly_ply}')

    thin = target / 'work' / '02_inspection_thin_surface'
    inspection = target / 'global_crack_surface_rgb'
    report = inspection / 'global_crack_surface_report.json'
    if not dry_run:
        thin.mkdir(parents=True, exist_ok=True)
        inspection.mkdir(parents=True, exist_ok=True)

    surface_params = json.loads(json.dumps(params['inspection_surface']))
    surface_params['crack_aware'] = False
    # keep_crack_points has no effect when crack_aware=False; remove for clarity.
    surface_params['keep_crack_points'] = False

    fuse = append_options([
        python, str(SCRIPTS / 'fuse_registered_windows_heightfield.py'),
        '--registered_dir', str(registered), '--out_dir', str(thin)
    ], surface_params)
    assemble = [
        python, str(SCRIPTS / 'assemble_inspection_rgb_ply.py'),
        '--thin_mesh', str(thin / 'thin_surface_mesh.ply'),
        '--anomaly_ply', str(anomaly_ply),
        '--out_ply', str(final_ply), '--report', str(report)
    ]
    logs = target / 'logs'
    records = [
        run_step('rgb_fuse_no_crack_aware', fuse, SCRIPTS, logs / '01_fuse.log', dry_run),
        run_step('rgb_assemble', assemble, SCRIPTS, logs / '02_assemble.log', dry_run),
    ]
    if not dry_run:
        metadata = {
            'scene': scene,
            'variant': 'RGB_no_crack_aware',
            'source_scene_root': str(scene_root),
            'changed_parameter': {'inspection_surface.crack_aware': False},
            'unchanged_anomaly_ply': str(anomaly_ply),
            'output': str(final_ply),
            'steps': records,
        }
        (target / 'ablation_manifest.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return records, final_ply


def run_tsdf(scene: str, scene_root: Path, out_root: Path, params: dict, inputs: dict,
             python: str, baseline_min_weight: float, force: bool, dry_run: bool) -> tuple[list[dict], Path]:
    target = out_root / 'tsdf_single_view_permissive' / scene
    final_ply = target / 'tsdf_optimized_rgb' / 'tsdf_optimized_rgb_mesh.ply'
    if completed(final_ply) and not force:
        print(f'[skip] TSDF ablation complete: {final_ply}')
        return [], final_ply
    if not dry_run:
        clean_or_guard(target, force)

    bounds_ply = scene_root / 'global_crack_surface_rgb' / 'global_crack_surface_rgb_vertices.ply'
    if not bounds_ply.is_file():
        raise FileNotFoundError(f'Missing proposed RGB bounds PLY: {bounds_ply}')
    dense_dir = Path(inputs['vggt_tsdf_dense_dir'])
    colmap_model = Path(inputs['colmap_model_dir'])
    image_dir = Path(inputs['image_dir'])
    for p, label in ((dense_dir, 'VGGT dense'), (colmap_model, 'COLMAP model'), (image_dir, 'images')):
        if not p.exists():
            raise FileNotFoundError(f'Missing {label}: {p}')

    tsdf_dir = target / 'work' / '05_tsdf_dedup_rmse'
    denoise_dir = target / 'work' / '06_tsdf_mesh_denoised'
    recolor_dir = target / 'work' / '07_tsdf_highres_rgb'
    geometry_dir = target / 'tsdf_optimized_rgb'
    if not dry_run:
        for d in (tsdf_dir, denoise_dir, recolor_dir, geometry_dir): d.mkdir(parents=True, exist_ok=True)

    tsdf_params = json.loads(json.dumps(params['tsdf']))
    proposed_min_weight = float(tsdf_params.get('min_weight', 1.20))
    tsdf_params['min_weight'] = float(baseline_min_weight)
    tsdf = append_options([
        python, str(SCRIPTS / 'integrate_tsdf_dedup_rmse_highres.py'),
        '--dense_dir', str(dense_dir), '--colmap_model', str(colmap_model),
        '--image_dir', str(image_dir), '--out_dir', str(tsdf_dir),
        '--bounds_ply', str(bounds_ply)
    ], tsdf_params)

    denoise_params = params['mesh_denoise']
    denoise = append_options([
        python, str(SCRIPTS / 'denoise_mesh_normal_bilateral.py'),
        '--mesh', str(tsdf_dir / 'tsdf_dedup_rmse_mesh.ply'),
        '--out_dir', str(denoise_dir)
    ], denoise_params)
    preset = str(denoise_params['preset'])
    recolor = append_options([
        python, str(SCRIPTS / 'recolor_mesh_from_highres_views.py'),
        '--mesh', str(denoise_dir / f'tsdf_dedup_rmse_mesh_denoised_{preset}.ply'),
        '--dense_dir', str(dense_dir), '--colmap_model', str(colmap_model),
        '--image_dir', str(image_dir), '--out_dir', str(recolor_dir)
    ], params['recolor'])

    logs = target / 'logs'
    records = [
        run_step('tsdf_single_view_permissive', tsdf, SCRIPTS, logs / '01_tsdf.log', dry_run),
        run_step('tsdf_denoise', denoise, SCRIPTS, logs / '02_denoise.log', dry_run),
        run_step('tsdf_recolor', recolor, SCRIPTS, logs / '03_recolor.log', dry_run),
    ]
    if not dry_run:
        source = recolor_dir / 'tsdf_open_surface_mesh_highres_rgb.ply'
        if not source.is_file():
            raise FileNotFoundError(f'Recoloured TSDF output missing: {source}')
        shutil.copy2(source, final_ply)
        for report_path in (
            tsdf_dir / 'tsdf_dedup_rmse_report.json',
            denoise_dir / f'denoise_report_{preset}.json',
            recolor_dir / 'tsdf_highres_recolor_report.json',
        ):
            if report_path.is_file(): shutil.copy2(report_path, geometry_dir / report_path.name)
        metadata = {
            'scene': scene,
            'variant': 'TSDF_single_view_permissive',
            'source_scene_root': str(scene_root),
            'changed_parameter': {
                'tsdf.min_weight_proposed': proposed_min_weight,
                'tsdf.min_weight_ablation': float(baseline_min_weight),
            },
            'interpretation': (
                'Per-view weights are clipped to [min_view_weight, 1.0]. '
                'The ablation threshold permits single-view-supported voxels; '
                'the proposed threshold greater than 1.0 excludes them.'
            ),
            'bounds_ply': str(bounds_ply),
            'output': str(final_ply),
            'steps': records,
        }
        (target / 'ablation_manifest.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return records, final_ply


def write_report(root: Path, rows: list[dict]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    json_path = root / f'ablation_run_{stamp}.json'
    csv_path = root / f'ablation_run_{stamp}.csv'
    json_path.write_text(json.dumps(rows, indent=2), encoding='utf-8')
    keys = ['scene', 'variant', 'status', 'seconds', 'output', 'error']
    with csv_path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for row in rows: w.writerow({k: row.get(k, '') for k in keys})
    print(f'[report] {json_path}')


def main() -> int:
    args = parse_args()
    scenes = scene_ids(args)
    rows: list[dict] = []
    for index, scene in enumerate(scenes, 1):
        print(f'\n[scene {index}/{len(scenes)}] {scene}')
        scene_root = args.original_root / scene
        try:
            _, params, inputs = load_original(scene_root)
            if args.variant in ('all', 'rgb'):
                started = time.perf_counter()
                _, output = run_rgb(scene, scene_root, args.ablation_root, params,
                                    args.python, args.force, args.dry_run)
                rows.append({'scene': scene, 'variant': 'RGB_no_crack_aware',
                             'status': 'dry_run' if args.dry_run else 'ok',
                             'seconds': time.perf_counter()-started, 'output': str(output)})
            if args.variant in ('all', 'tsdf'):
                started = time.perf_counter()
                _, output = run_tsdf(scene, scene_root, args.ablation_root, params, inputs,
                                     args.python, args.tsdf_baseline_min_weight,
                                     args.force, args.dry_run)
                rows.append({'scene': scene, 'variant': 'TSDF_single_view_permissive',
                             'status': 'dry_run' if args.dry_run else 'ok',
                             'seconds': time.perf_counter()-started, 'output': str(output)})
        except Exception as exc:
            print(f'[error] scene={scene}: {type(exc).__name__}: {exc}')
            rows.append({'scene': scene, 'variant': args.variant, 'status': 'failed',
                         'seconds': 0.0, 'output': '',
                         'error': f'{type(exc).__name__}: {exc}'})
            if args.stop_on_error:
                write_report(args.ablation_root, rows)
                return 2
    if not args.dry_run:
        write_report(args.ablation_root, rows)
    return 0 if all(r['status'] != 'failed' for r in rows) else 2


if __name__ == '__main__':
    raise SystemExit(main())
