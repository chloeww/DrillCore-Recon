#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_vggt_local_windows_anchor_overlap_dense_posemeta_timed_sets_sfm_768_v5.py

Production local-window VGGT-Omega exporter for the drill-core pipeline.

Defaults:
  - resolution_mode=configured
  - loader_mode=max_size
  - image_resolution=768
    For the 3648x2736 drill-core images this normally produces 768x576 model input.
  - window_size=3, window_step=1: overlapping three-view windows.
  - max_windows=0: process every window in the scene.

Minimal full-scene run: see README.md.

To override the default and run exact original resolution, pass:
  --resolution_mode original

Confidence-set outputs per anchor window:
  high_conf_support.ply
      High-confidence support used for registration and stable continuous surface.
  relaxed_candidate_extra_only.ply
      Only the lower-confidence band newly admitted by the relaxed threshold.
  relaxed_candidate_combined.ply
      Exact disjoint union of support and relaxed-extra candidates.
  sparse_reconstruction.ply / relaxed_reconstruction.ply
      Backward-compatible aliases for support / combined.

Timing:
  The console, CSV and JSON reports include model-loading time, image loading and
  preprocessing, host-to-device transfer, model inference, anchor decoding,
  confidence-set construction, support export, dense-view export, metadata I/O,
  total time per window, cumulative elapsed time and estimated remaining time.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path.cwd()))

import numpy as np
from PIL import Image
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vggt_omega.models.vggt_omega import VGGTOmega
from vggt_omega.utils.load_fn import load_and_preprocess_images
from vggt_omega.utils.pose_enc import encoding_to_camera


SCRIPT_VERSION = "sfm_768_v5"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

POINT_KEYS = [
    "world_points",
    "world_points_from_depth",
    "point_map_by_unprojection",
    "point_map",
    "points",
    "pred_world_points",
]
CONF_KEYS = [
    "world_points_conf",
    "point_conf",
    "point_map_conf",
    "depth_conf",
    "conf",
    "confidence",
    "pred_conf",
]


def format_duration(seconds: float) -> str:
    """Human-readable duration used by progress and timing reports."""
    seconds = max(0.0, float(seconds))
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:d}h {minutes:02d}m {secs:02d}s"
    if minutes > 0:
        return f"{minutes:d}m {secs:02d}s"
    return f"{seconds:.2f}s"


def estimate_eta(window_times: Sequence[float], remaining: int) -> float:
    """Robust ETA from recent completed non-skipped windows."""
    if remaining <= 0 or not window_times:
        return 0.0
    recent = np.asarray(window_times[-10:], dtype=np.float64)
    return float(np.median(recent) * remaining)


def list_images(image_dir: Path) -> List[Path]:
    imgs = sorted([p for p in image_dir.iterdir() if p.suffix.lower() in IMG_EXTS], key=lambda p: p.name)
    if not imgs:
        raise FileNotFoundError(f"No images found in {image_dir}")
    return imgs

def load_crop_manifest(path: Optional[Path]) -> Dict[str, Dict]:
    """
    Optional crop manifest from make_vggt_highres_crops.py.
    Keyed by crop_image_name. Values contain original image name and crop box.
    """
    if path is None or str(path).strip() == "" or not Path(path).exists():
        return {}
    out = {}
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = row.get("crop_image_name") or Path(row.get("crop_image", "")).name
            if not key:
                continue
            out[key] = row
    return out


def build_preprocess_transform(image_path: Path, processed_hw: Tuple[int, int], crop_lookup: Dict[str, Dict]) -> Dict:
    """
    Save the actual mapping used by this exporter between:
      processed VGGT depth/RGB pixels <-> input image pixels <-> original DJI pixels.

    The VGGT loader returns processed depth shape H,W. This script writes RGB by
    resizing the input image to exactly H,W, so the exported dense maps use:
      input_x = processed_u * input_w / processed_w
      input_y = processed_v * input_h / processed_h

    If image_path is a crop created by make_vggt_highres_crops.py, crop_manifest
    then gives:
      orig_x = crop_x1 + input_x * crop_w / input_w
      orig_y = crop_y1 + input_y * crop_h / input_h
    """
    H, W = processed_hw
    with Image.open(image_path) as im:
        input_w, input_h = im.size

    row = crop_lookup.get(image_path.name, {})
    is_crop = bool(row)
    if is_crop:
        crop_x1 = float(row.get("crop_x1", 0))
        crop_y1 = float(row.get("crop_y1", 0))
        crop_w = float(row.get("crop_w", input_w))
        crop_h = float(row.get("crop_h", input_h))
        original_w = int(float(row.get("original_w", input_w)))
        original_h = int(float(row.get("original_h", input_h)))
        original_name = row.get("original_image_name", "")
    else:
        crop_x1 = 0.0
        crop_y1 = 0.0
        crop_w = float(input_w)
        crop_h = float(input_h)
        original_w = int(input_w)
        original_h = int(input_h)
        original_name = image_path.name

    return {
        "input_image_name": image_path.name,
        "input_w": int(input_w),
        "input_h": int(input_h),
        "processed_w": int(W),
        "processed_h": int(H),
        "is_crop": bool(is_crop),
        "original_image_name": original_name,
        "original_w": int(original_w),
        "original_h": int(original_h),
        "crop_x1": float(crop_x1),
        "crop_y1": float(crop_y1),
        "crop_w": float(crop_w),
        "crop_h": float(crop_h),
        "processed_to_input": {
            "x_scale": float(input_w / max(W, 1)),
            "y_scale": float(input_h / max(H, 1)),
            "formula": "input_x=(u+0.5)*input_w/processed_w-0.5; input_y=(v+0.5)*input_h/processed_h-0.5",
        },
        "processed_to_original": {
            "x_scale": float(crop_w / max(W, 1)),
            "y_scale": float(crop_h / max(H, 1)),
            "x_offset": float(crop_x1),
            "y_offset": float(crop_y1),
            "formula": "orig_x=crop_x1+(u+0.5)*crop_w/processed_w-0.5; orig_y=crop_y1+(v+0.5)*crop_h/processed_h-0.5",
        },
    }


def extract_cameras_from_pose(pred: Dict, image_hw: Tuple[int, int]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Return extrinsics and intrinsics from VGGT pose encoding, if available.
    Shapes after squeeze:
      extrinsics: [S,3,4]
      intrinsics: [S,3,3]
    """
    if "pose_enc" not in pred:
        return None, None
    camera = encoding_to_camera(pred["pose_enc"], image_hw, build_intrinsics=True)
    if not isinstance(camera, (tuple, list)) or len(camera) < 2:
        return None, None
    extr = squeeze_batch(camera[0]).astype(np.float32)
    intr = squeeze_batch(camera[1]).astype(np.float32)
    return extr, intr



def parse_window_preset(preset: str) -> Optional[Tuple[int, int]]:
    """
    Parse presets like:
      w3_s1 -> window_size=3, window_step=1
      w5_s2 -> window_size=5, window_step=2
    """
    preset = (preset or "").strip().lower()
    if not preset:
        return None
    if not (preset.startswith("w") and "_s" in preset):
        raise ValueError(f"Bad --window_preset {preset!r}; expected format like w3_s1 or w5_s2")
    a, b = preset.split("_s", 1)
    w = int(a[1:])
    s = int(b)
    if w <= 0 or s <= 0:
        raise ValueError(f"Bad --window_preset {preset!r}; window and step must be positive")
    return w, s


def make_windows(n: int, window_size: int, window_step: int) -> List[List[int]]:
    """
    Sliding-window generator. Overlap is enabled by window_step < window_size.

    w3_s3: [0,1,2], [3,4,5], ...      no adjacent overlap
    w3_s1: [0,1,2], [1,2,3], ...      2-image adjacent overlap
    w5_s2: [0,1,2,3,4], [2,3,4,5,6]  3-image adjacent overlap
    """
    if window_size <= 0 or window_step <= 0:
        raise ValueError("window_size and window_step must be positive")
    out = []
    start = 0
    while start + window_size <= n:
        out.append(list(range(start, start + window_size)))
        start += window_step
    if out and out[-1][-1] != n - 1:
        out.append(list(range(max(0, n - window_size), n)))
    if not out:
        out = [list(range(n))]
    uniq = []
    seen = set()
    for w in out:
        key = tuple(w)
        if key not in seen:
            uniq.append(w)
            seen.add(key)
    return uniq


def compute_window_overlap_rows(windows: List[List[int]], scene_id: str, image_paths: Sequence[Path]) -> Tuple[List[Dict], Dict]:
    rows = []
    total_pairs = 0
    overlap_pairs = 0
    adjacent_overlap_counts = []

    for i, wi in enumerate(windows):
        set_i = set(wi)
        if i > 0:
            adjacent_overlap_counts.append(len(set_i.intersection(windows[i - 1])))

        for j in range(i + 1, len(windows)):
            total_pairs += 1
            wj = windows[j]
            shared = sorted(set_i.intersection(wj))
            if shared:
                overlap_pairs += 1
            rows.append({
                "src_window_id": f"{scene_id}_W{i+1:04d}",
                "dst_window_id": f"{scene_id}_W{j+1:04d}",
                "src_window_index": i + 1,
                "dst_window_index": j + 1,
                "index_gap": j - i,
                "num_shared_images": len(shared),
                "shared_global_indices": " ".join(map(str, shared)),
                "shared_image_names": "|".join(image_paths[k].name for k in shared),
                "src_global_indices": " ".join(map(str, wi)),
                "dst_global_indices": " ".join(map(str, wj)),
            })

    summary = {
        "num_windows": len(windows),
        "total_window_pairs": total_pairs,
        "overlap_pairs": overlap_pairs,
        "overlap_pair_fraction": float(overlap_pairs / max(total_pairs, 1)),
        "adjacent_overlap_counts": adjacent_overlap_counts,
        "mean_adjacent_overlap": float(np.mean(adjacent_overlap_counts)) if adjacent_overlap_counts else 0.0,
        "min_adjacent_overlap": int(np.min(adjacent_overlap_counts)) if adjacent_overlap_counts else 0,
        "max_adjacent_overlap": int(np.max(adjacent_overlap_counts)) if adjacent_overlap_counts else 0,
    }
    return rows, summary


def anchor_local_index(window_len: int, anchor_pos: str) -> int:
    anchor_pos = str(anchor_pos).lower()
    if anchor_pos == "first":
        return 0
    if anchor_pos == "last":
        return window_len - 1
    if anchor_pos == "middle":
        return window_len // 2
    i = int(anchor_pos)
    if i < 0:
        i = window_len + i
    if i < 0 or i >= window_len:
        raise ValueError(f"anchor_pos {anchor_pos} out of range for window length {window_len}")
    return i


def get_autocast_dtype(device: str):
    if device == "cuda":
        major = torch.cuda.get_device_capability()[0]
        return torch.bfloat16 if major >= 8 else torch.float16
    return None


def load_model(checkpoint: Path, device: str):
    model = VGGTOmega()
    print(f"[model] checkpoint: {checkpoint}")
    ckpt = torch.load(str(checkpoint), map_location="cpu")
    if isinstance(ckpt, dict):
        print(f"[model] checkpoint top keys: {list(ckpt.keys())[:16]}")
        for key in ["model", "state_dict", "model_state_dict", "net", "module"]:
            if key in ckpt and isinstance(ckpt[key], dict):
                print(f"[model] using nested checkpoint key: {key}")
                ckpt = ckpt[key]
                break
    if not isinstance(ckpt, dict):
        raise TypeError(f"Unsupported checkpoint type: {type(ckpt)}")

    cleaned = {}
    for k, v in ckpt.items():
        nk = k
        for prefix in ["module.", "model.", "net."]:
            if nk.startswith(prefix):
                nk = nk[len(prefix):]
        cleaned[nk] = v

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    print(f"[model] missing keys: {len(missing)}, unexpected keys: {len(unexpected)}")
    if missing:
        print(f"[model] first missing: {missing[:8]}")
    if unexpected:
        print(f"[model] first unexpected: {unexpected[:8]}")
    return model.to(device).eval()


def call_loader(paths: Sequence[Path], mode: str, image_resolution: int, patch_size: int):
    """Call the official loader without silently discarding resolution args."""
    names = [str(p) for p in paths]
    try:
        sig = inspect.signature(load_and_preprocess_images)
        params = sig.parameters
    except (TypeError, ValueError) as e:
        raise RuntimeError(f"Cannot inspect load_and_preprocess_images signature: {e}") from e

    required = {"mode", "image_resolution", "patch_size"}
    missing = sorted(required.difference(params.keys()))
    if missing:
        raise RuntimeError(
            "Your local vggt_omega.utils.load_fn.load_and_preprocess_images is older "
            f"and does not support {missing}. Update the VGGT-Omega repository before "
            "running this exporter; refusing to silently discard the requested resolution. "
            f"Detected signature: {sig}"
        )

    return load_and_preprocess_images(
        names,
        mode=mode,
        image_resolution=image_resolution,
        patch_size=patch_size,
    )


def read_common_original_hw(paths: Sequence[Path]) -> Tuple[int, int]:
    """Return common original (H, W); exact full-res mode requires equal sizes."""
    shapes = []
    for p in paths:
        with Image.open(p) as im:
            shapes.append((int(im.height), int(im.width)))
    unique = sorted(set(shapes))
    if len(unique) != 1:
        raise ValueError(
            "--resolution_mode original requires all images to share one resolution; "
            f"found {unique[:8]}{' ...' if len(unique) > 8 else ''}"
        )
    return unique[0]


def resolve_loader_resolution(image_paths: Sequence[Path], args) -> Tuple[str, int, Optional[Tuple[int, int]]]:
    """
    Resolve actual loader settings.

    original:
      use official mode=max_size and set the longest side to the original
      longest side. With patch-divisible input dimensions, the output is exact.

    configured:
      use --loader_mode and --image_resolution as provided.
    """
    if args.resolution_mode == "configured":
        return args.loader_mode, int(args.image_resolution), None

    H, W = read_common_original_hw(image_paths)
    if H % args.patch_size != 0 or W % args.patch_size != 0:
        raise ValueError(
            "Exact original-resolution mode needs both dimensions divisible by "
            f"patch_size={args.patch_size}; got HxW={H}x{W}."
        )
    return "max_size", int(max(H, W)), (H, W)


def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x)


def squeeze_batch(arr):
    arr = to_numpy(arr)
    if arr.ndim >= 1 and arr.shape[0] == 1 and arr.ndim in (4, 5):
        arr = arr[0]
    return arr


def shape_of(x):
    if isinstance(x, torch.Tensor):
        return tuple(x.detach().shape)
    if isinstance(x, (tuple, list)):
        return [shape_of(v) for v in x]
    return tuple(np.asarray(x).shape) if hasattr(x, "__array__") else str(type(x))


def pick_key(pred: Dict, candidates: Sequence[str]) -> Optional[str]:
    for k in candidates:
        if k in pred:
            return k
    lower = [(k.lower(), k) for k in pred.keys()]
    for cand in candidates:
        c = cand.lower()
        for lk, orig in lower:
            if c in lk:
                return orig
    return None


def normalize_points_array(arr) -> np.ndarray:
    arr = squeeze_batch(arr)
    if arr.ndim != 4:
        raise ValueError(f"point map should be 4D after squeeze, got {arr.shape}")
    if arr.shape[-1] == 3:
        return arr.astype(np.float32)
    if arr.shape[1] == 3:
        return np.moveaxis(arr, 1, -1).astype(np.float32)
    raise ValueError(f"cannot infer point layout: {arr.shape}")


def normalize_conf_array(arr, target_shape: Tuple[int, int, int]) -> np.ndarray:
    S, H, W = target_shape
    if arr is None:
        return np.ones((S, H, W), np.float32)

    arr = squeeze_batch(arr)
    if arr.ndim == 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    elif arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0]
    elif arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]

    if arr.ndim != 3:
        raise ValueError(f"confidence should be 3D after squeeze, got {arr.shape}")

    if arr.shape != (S, H, W):
        out = np.zeros((S, H, W), np.float32)
        ss = min(S, arr.shape[0])
        hh = min(H, arr.shape[1])
        ww = min(W, arr.shape[2])
        out[:ss, :hh, :ww] = arr[:ss, :hh, :ww]
        return out
    return arr.astype(np.float32)


def decode_depth_array(depth) -> np.ndarray:
    d = squeeze_batch(depth)
    if d.ndim == 4 and d.shape[-1] == 1:
        d = d[..., 0]
    if d.ndim != 3:
        raise ValueError(f"depth should be [S,H,W] after squeeze, got {d.shape}")
    return d.astype(np.float32)


def extract_intrinsics_from_pose(pred: Dict, image_hw: Tuple[int, int]) -> np.ndarray:
    if "pose_enc" not in pred:
        raise KeyError("pose_enc missing; cannot get intrinsics for depth backprojection")
    camera = encoding_to_camera(pred["pose_enc"], image_hw, build_intrinsics=True)
    if not isinstance(camera, (tuple, list)) or len(camera) < 2:
        raise ValueError(f"encoding_to_camera did not return (extrinsics, intrinsics): {shape_of(camera)}")
    intr = squeeze_batch(camera[1])
    if intr.ndim != 3 or intr.shape[-2:] != (3, 3):
        raise ValueError(f"bad intrinsics shape: {intr.shape}")
    return intr.astype(np.float32)


def backproject_depth_to_anchor_camera(depth_img: np.ndarray, K: np.ndarray) -> np.ndarray:
    """
    Backproject depth to the anchor camera coordinate system only.
    No VGGT extrinsics are used here.
    """
    H, W = depth_img.shape
    yy, xx = np.mgrid[0:H, 0:W]
    z = depth_img.astype(np.float32)

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    if abs(fx) < 1e-8 or abs(fy) < 1e-8:
        raise ValueError(f"bad focal length: fx={fx}, fy={fy}")

    x = ((xx.astype(np.float32) - cx) / fx) * z
    y = ((yy.astype(np.float32) - cy) / fy) * z
    pts = np.stack([x, y, z], axis=-1)
    return pts.astype(np.float32)


def confidence_threshold(conf: np.ndarray, q: float) -> float:
    vals = conf[np.isfinite(conf)]
    if vals.size == 0:
        return float("inf")
    return float(np.quantile(vals, np.clip(q, 0, 1)))


def save_anchor_rgb(path: Path, image_path: Path, size_hw: Tuple[int, int]) -> np.ndarray:
    H, W = size_hw
    img = Image.open(image_path).convert("RGB").resize((W, H), Image.BILINEAR)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return np.asarray(img, dtype=np.uint8)


def _sample_indices(indices: np.ndarray, max_points: int, seed: int) -> np.ndarray:
    """Deterministically sample a 1-D index array without replacement."""
    indices = np.asarray(indices, dtype=np.int64)
    if max_points > 0 and indices.size > max_points:
        rng = np.random.default_rng(seed)
        indices = rng.choice(indices, size=max_points, replace=False)
    return np.sort(indices)


def _gather_point_set(
    indices: np.ndarray,
    anchor_points: np.ndarray,
    anchor_conf: np.ndarray,
    anchor_rgb: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
):
    """Gather points, pixels, colours, confidence and flat indices."""
    indices = np.asarray(indices, dtype=np.int64)
    pts = anchor_points.reshape(-1, 3)[indices].astype(np.float32)
    pix = np.stack(
        [xx.reshape(-1)[indices], yy.reshape(-1)[indices]], axis=-1
    ).astype(np.int32)
    col = anchor_rgb.reshape(-1, 3)[indices].astype(np.uint8)
    conf = anchor_conf.reshape(-1)[indices].astype(np.float32)
    return {
        "points": pts,
        "pixels": pix,
        "colors": col,
        "conf": conf,
        "flat_indices": indices.astype(np.int64),
    }


def build_nested_confidence_sets(
    anchor_points: np.ndarray,
    anchor_conf: np.ndarray,
    anchor_rgb: np.ndarray,
    stride: int,
    support_conf_quantile: float,
    relaxed_conf_quantile: float,
    max_support_points: int,
    max_relaxed_extra_points: int,
    border: int,
    seed: int,
):
    """
    Build three disjoint/nested anchor-frame point sets in one pass.

    support:
        confidence >= support threshold
    relaxed_extra:
        relaxed threshold <= confidence < support threshold
    relaxed_combined:
        sampled support union sampled relaxed_extra

    Sampling happens separately for support and extra. The combined output is
    then formed by concatenating those two sampled disjoint sets, so every
    sampled support point is guaranteed to occur in relaxed_combined.
    """
    if stride <= 0:
        raise ValueError("stride must be positive")
    if relaxed_conf_quantile > support_conf_quantile:
        raise ValueError(
            "relaxed_conf_quantile must be <= support_conf_quantile; "
            f"got relaxed={relaxed_conf_quantile}, support={support_conf_quantile}"
        )

    H, W, _ = anchor_points.shape
    yy, xx = np.mgrid[0:H, 0:W]
    grid = (yy % stride == 0) & (xx % stride == 0)

    if border > 0:
        grid[:border, :] = False
        grid[-border:, :] = False
        grid[:, :border] = False
        grid[:, -border:] = False

    support_th = confidence_threshold(anchor_conf, support_conf_quantile)
    relaxed_th = confidence_threshold(anchor_conf, relaxed_conf_quantile)

    finite = (
        grid
        & np.isfinite(anchor_points).all(axis=-1)
        & np.isfinite(anchor_conf)
    )
    support_mask = finite & (anchor_conf >= support_th)
    extra_mask = finite & (anchor_conf >= relaxed_th) & (anchor_conf < support_th)

    support_all = np.flatnonzero(support_mask.reshape(-1))
    extra_all = np.flatnonzero(extra_mask.reshape(-1))

    support_idx = _sample_indices(support_all, max_support_points, seed)
    extra_idx = _sample_indices(extra_all, max_relaxed_extra_points, seed + 10000)
    combined_idx = np.sort(np.concatenate([support_idx, extra_idx]))

    # Defensive checks: the two sampled sets must be disjoint and every support
    # point must occur in the combined set.
    if np.intersect1d(support_idx, extra_idx).size != 0:
        raise RuntimeError("support and relaxed_extra index sets unexpectedly overlap")
    if not np.all(np.isin(support_idx, combined_idx)):
        raise RuntimeError("relaxed_combined does not contain all support points")

    return {
        "support": _gather_point_set(
            support_idx, anchor_points, anchor_conf, anchor_rgb, xx, yy
        ),
        "relaxed_extra": _gather_point_set(
            extra_idx, anchor_points, anchor_conf, anchor_rgb, xx, yy
        ),
        "relaxed_combined": _gather_point_set(
            combined_idx, anchor_points, anchor_conf, anchor_rgb, xx, yy
        ),
        "support_threshold": float(support_th),
        "relaxed_threshold": float(relaxed_th),
        "support_candidates_before_sampling": int(support_all.size),
        "relaxed_extra_candidates_before_sampling": int(extra_all.size),
    }


def sample_support(
    anchor_points: np.ndarray,
    anchor_conf: np.ndarray,
    anchor_rgb: np.ndarray,
    stride: int,
    conf_quantile: float,
    max_points: int,
    border: int,
    seed: int,
):
    """Generic single-threshold sampler used by per-view dense evidence export."""
    H, W, _ = anchor_points.shape
    yy, xx = np.mgrid[0:H, 0:W]
    grid = (yy % stride == 0) & (xx % stride == 0)
    if border > 0:
        grid[:border, :] = False
        grid[-border:, :] = False
        grid[:, :border] = False
        grid[:, -border:] = False

    th = confidence_threshold(anchor_conf, conf_quantile)
    valid = (
        grid
        & np.isfinite(anchor_points).all(axis=-1)
        & np.isfinite(anchor_conf)
        & (anchor_conf >= th)
    )
    idx = _sample_indices(np.flatnonzero(valid.reshape(-1)), max_points, seed)
    data = _gather_point_set(idx, anchor_points, anchor_conf, anchor_rgb, xx, yy)
    return (
        data["points"],
        data["pixels"],
        data["colors"],
        data["conf"],
        float(th),
    )


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.asarray(points, np.float32)
    colors = np.asarray(colors, np.uint8)
    with path.open("w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {points.shape[0]}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for p, c in zip(points, colors):
            f.write(f"{p[0]:.7f} {p[1]:.7f} {p[2]:.7f} {int(c[0])} {int(c[1])} {int(c[2])}\n")


def save_projection(path: Path, points: np.ndarray, colors: np.ndarray, title: str = "", seed: int = 1234):
    path.parent.mkdir(parents=True, exist_ok=True)
    if points.shape[0] == 0:
        return
    rng = np.random.default_rng(seed)
    idx = np.arange(points.shape[0])
    if idx.size > 200000:
        idx = rng.choice(idx, 200000, replace=False)
    p = points[idx]
    c = colors[idx].astype(np.float32) / 255.0
    fig, axes = plt.subplots(1, 3, figsize=(21, 7), dpi=150)
    for ax, (name, a, b) in zip(axes, [("XY", 0, 1), ("XZ", 0, 2), ("YZ", 1, 2)]):
        ax.scatter(p[:, a], p[:, b], s=0.12, c=c, linewidths=0, rasterized=True)
        ax.set_title(name)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)



def export_all_view_dense_evidence(
    dense_dir: Path,
    window_id: str,
    paths: Sequence[Path],
    global_indices: Sequence[int],
    depth_all: np.ndarray,
    conf_all: np.ndarray,
    intr_all: Optional[np.ndarray],
    extr_all: Optional[np.ndarray],
    points_all: Optional[np.ndarray],
    points_frame: str,
    crop_lookup: Dict[str, Dict],
    args,
    seed: int,
) -> List[Dict]:
    """
    Export all local views in one VGGT window for later local fracture modelling.

    Evidence policy:
      - save depth/conf/RGB for every local view;
      - save sampled high-confidence points where possible;
      - do NOT mesh fracture walls here;
      - do NOT fill unsupported/no-data openings.

    Coordinate-frame warning:
      native_pointmap: points come from model-native point map.
      view_camera_depth: each view's points are in its own camera coordinates.
    """
    dense_dir.mkdir(parents=True, exist_ok=True)
    S, H, W = depth_all.shape
    rows = []

    for local_i in range(S):
        tag = f"view_{local_i:02d}"
        rgb_path = dense_dir / f"{tag}_rgb.png"
        depth_path = dense_dir / f"{tag}_depth.npy"
        conf_path = dense_dir / f"{tag}_conf.npy"
        intr_path = dense_dir / f"{tag}_intrinsics.npy"
        extr_path = dense_dir / f"{tag}_extrinsics.npy"
        preprocess_path = dense_dir / f"{tag}_preprocess_transform.json"
        points_path = dense_dir / f"{tag}_points.npy"
        sample_points_path = dense_dir / f"{tag}_evidence_points.npy"
        sample_pixels_path = dense_dir / f"{tag}_evidence_pixels.npy"
        sample_colors_path = dense_dir / f"{tag}_evidence_colors.npy"
        sample_conf_path = dense_dir / f"{tag}_evidence_conf.npy"
        sample_ply_path = dense_dir / f"{tag}_evidence_points.ply"
        sample_png_path = dense_dir / f"{tag}_evidence_projection.png"

        rgb = save_anchor_rgb(rgb_path, paths[local_i], (H, W))
        depth = depth_all[local_i].astype(np.float32)
        conf = conf_all[local_i].astype(np.float32)
        np.save(depth_path, depth)
        np.save(conf_path, conf)

        if intr_all is not None:
            np.save(intr_path, intr_all[local_i].astype(np.float32))
        if extr_all is not None:
            np.save(extr_path, extr_all[local_i].astype(np.float32))

        preprocess_transform = build_preprocess_transform(paths[local_i], (H, W), crop_lookup)
        with preprocess_path.open("w", encoding="utf-8") as f:
            json.dump(preprocess_transform, f, indent=2)

        view_points = None
        view_points_frame = points_frame

        if points_all is not None:
            view_points = points_all[local_i].astype(np.float32)
        elif intr_all is not None:
            # Fallback points are per-view camera coordinates, not a fused window cloud.
            view_points = backproject_depth_to_anchor_camera(depth, intr_all[local_i])
            view_points_frame = "view_camera_depth"

        sampled_n = 0
        if view_points is not None:
            pts, pix, col, cval, th = sample_support(
                view_points,
                conf,
                rgb,
                stride=args.dense_stride,
                conf_quantile=args.dense_conf_quantile,
                max_points=args.dense_max_points_per_view,
                border=args.border,
                seed=seed + local_i,
            )
            np.save(sample_points_path, pts.astype(np.float32))
            np.save(sample_pixels_path, pix.astype(np.int32))
            np.save(sample_colors_path, col.astype(np.uint8))
            np.save(sample_conf_path, cval.astype(np.float32))
            write_ply(sample_ply_path, pts, col)
            save_projection(sample_png_path, pts, col, title=f"{window_id} {tag} dense evidence", seed=seed + local_i)
            sampled_n = int(pts.shape[0])

            if args.save_dense_full_points:
                np.save(points_path, view_points.astype(np.float32))

        rows.append({
            "window_id": window_id,
            "local_view_index": local_i,
            "global_index": int(global_indices[local_i]),
            "image_name": paths[local_i].name,
            "rgb": str(rgb_path),
            "depth": str(depth_path),
            "conf": str(conf_path),
            "intrinsics": str(intr_path) if intr_all is not None else "",
            "extrinsics": str(extr_path) if extr_all is not None else "",
            "preprocess_transform": str(preprocess_path),
            "original_image_name": preprocess_transform.get("original_image_name", ""),
            "is_crop": preprocess_transform.get("is_crop", False),
            "crop_x1": preprocess_transform.get("crop_x1", 0),
            "crop_y1": preprocess_transform.get("crop_y1", 0),
            "crop_w": preprocess_transform.get("crop_w", preprocess_transform.get("input_w", 0)),
            "crop_h": preprocess_transform.get("crop_h", preprocess_transform.get("input_h", 0)),
            "points": str(points_path) if args.save_dense_full_points and view_points is not None else "",
            "sample_points": str(sample_points_path) if view_points is not None else "",
            "sample_pixels": str(sample_pixels_path) if view_points is not None else "",
            "sample_colors": str(sample_colors_path) if view_points is not None else "",
            "sample_conf": str(sample_conf_path) if view_points is not None else "",
            "sample_ply": str(sample_ply_path) if view_points is not None else "",
            "sample_projection": str(sample_png_path) if view_points is not None else "",
            "sampled_points": sampled_n,
            "points_frame": view_points_frame if view_points is not None else "depth_conf_only",
            "depth_shape": f"{H} {W}",
        })

    manifest = dense_dir / "dense_views_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with (dense_dir / "dense_meta.json").open("w", encoding="utf-8") as f:
        json.dump({
            "window_id": window_id,
            "num_views": S,
            "image_hw": [H, W],
            "points_frame": points_frame,
            "has_intrinsics": bool(intr_all is not None),
            "has_extrinsics": bool(extr_all is not None),
            "camera_convention": "unknown; downstream consistency filter must test c2w vs w2c or use --camera_convention after validation",
            "dense_stride": args.dense_stride,
            "dense_conf_quantile": args.dense_conf_quantile,
            "note": "For local fracture-wall/rim modelling. Build wall strips only where multi-window/view evidence is consistent; keep unsupported openings empty.",
            "views": rows,
        }, f, indent=2)

    return rows

def run_vggt_window(
    model,
    paths: Sequence[Path],
    device: str,
    dtype,
    loader_mode: str,
    image_resolution: int,
    patch_size: int,
    expected_hw: Optional[Tuple[int, int]] = None,
):
    load_start = time.perf_counter()
    images = call_loader(paths, loader_mode, image_resolution, patch_size)
    loader_preprocess_sec = time.perf_counter() - load_start

    image_hw = tuple(int(v) for v in images.shape[-2:])
    if expected_hw is not None and image_hw != tuple(expected_hw):
        raise RuntimeError(
            "Full-resolution assertion failed: "
            f"requested original HxW={tuple(expected_hw)}, loader produced {image_hw}. "
            "Check that mode=max_size, the longest edge is correct, and both dimensions "
            "are divisible by patch size."
        )

    transfer_start = time.perf_counter()
    images = images.to(device, non_blocking=True)
    if device == "cuda":
        torch.cuda.synchronize()
    transfer_sec = time.perf_counter() - transfer_start

    inference_start = time.perf_counter()
    with torch.inference_mode():
        if device == "cuda":
            with torch.autocast(device_type="cuda", dtype=dtype):
                pred = model(images)
        else:
            pred = model(images)
    if device == "cuda":
        torch.cuda.synchronize()
    inference_sec = time.perf_counter() - inference_start

    if not isinstance(pred, dict):
        raise TypeError(f"Expected dict from model, got {type(pred)}")
    meta = {
        "runtime_sec": inference_sec,  # backward-compatible field
        "loader_preprocess_sec": loader_preprocess_sec,
        "transfer_sec": transfer_sec,
        "inference_sec": inference_sec,
        "input_shape": list(images.shape),
        "image_hw": list(image_hw),
        "loader_mode": loader_mode,
        "image_resolution": int(image_resolution),
        "expected_hw": list(expected_hw) if expected_hw is not None else None,
        "pred_keys": list(pred.keys()),
    }
    if device == "cuda":
        meta["gpu_name"] = torch.cuda.get_device_name(0)
        meta["max_memory_allocated_mb"] = float(torch.cuda.max_memory_allocated() / 1024 / 1024)
    return pred, meta


def inspect_sfm_model(model_dir: Optional[Path]) -> Dict[str, object]:
    """Validate a COLMAP TXT/BIN sparse model and read registered image names when TXT is available."""
    info: Dict[str, object] = {
        "sfm_model_dir": str(model_dir) if model_dir else "",
        "sfm_model_format": "",
        "sfm_registered_image_count": 0,
        "sfm_registered_image_names": [],
    }
    if model_dir is None:
        return info
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"SfM model directory not found: {model_dir}")

    txt_files = [model_dir / "cameras.txt", model_dir / "images.txt", model_dir / "points3D.txt"]
    bin_files = [model_dir / "cameras.bin", model_dir / "images.bin", model_dir / "points3D.bin"]
    if all(path.is_file() for path in txt_files):
        info["sfm_model_format"] = "txt"
        names: List[str] = []
        record_index = 0
        with (model_dir / "images.txt").open("r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if record_index % 2 == 0:
                    parts = line.split(maxsplit=9)
                    if len(parts) >= 10:
                        names.append(parts[9])
                record_index += 1
        info["sfm_registered_image_names"] = names
        info["sfm_registered_image_count"] = len(names)
        return info
    if all(path.is_file() for path in bin_files):
        info["sfm_model_format"] = "bin"
        return info
    raise FileNotFoundError(
        f"No complete COLMAP sparse model in {model_dir}; expected cameras/images/points3D as TXT or BIN."
    )


def compare_images_with_sfm(image_paths: Sequence[Path], sfm_info: Dict[str, object]) -> Dict[str, object]:
    """Compare the undistorted image directory with registered names from images.txt."""
    registered = [str(x) for x in sfm_info.get("sfm_registered_image_names", [])]
    if not registered:
        return {
            "sfm_image_name_check_available": False,
            "sfm_matched_image_count": 0,
            "sfm_missing_from_image_dir": [],
            "image_dir_unlisted_in_sfm": [],
        }
    image_names = {p.name for p in image_paths}
    registered_basenames = {Path(name).name for name in registered}
    missing = sorted(registered_basenames - image_names)
    unlisted = sorted(image_names - registered_basenames)
    return {
        "sfm_image_name_check_available": True,
        "sfm_matched_image_count": len(image_names & registered_basenames),
        "sfm_missing_from_image_dir": missing,
        "image_dir_unlisted_in_sfm": unlisted,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", required=True, type=Path)
    parser.add_argument("--out_root", required=True, type=Path)
    parser.add_argument("--scene_id", default="121")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--sfm_model_dir",
        type=Path,
        default=None,
        help=(
            "COLMAP sparse model associated with --image_dir. For the range SfM BAT output, "
            "use <workspace>/<scene>/mvs/sparse_txt. The model is validated and recorded; "
            "VGGT inference itself still consumes the undistorted RGB images."
        ),
    )
    parser.add_argument(
        "--require_sfm_model",
        action="store_true",
        help="Fail if --sfm_model_dir is omitted or invalid.",
    )
    parser.add_argument("--crop_manifest", type=Path, default=None,
                        help="Optional crop_manifest.csv from make_vggt_highres_crops.py; saves processed->original pixel mapping.")

    parser.add_argument("--window_preset", default="", help="Optional preset like w3_s1 or w5_s2. Overrides --window_size/--window_step.")
    parser.add_argument("--window_size", type=int, default=3)
    parser.add_argument("--window_step", type=int, default=1)
    parser.add_argument("--anchor_pos", default="middle", help="first/middle/last or integer local index")
    parser.add_argument("--skip_existing", action="store_true", help="Skip a window if anchor outputs and all nested confidence-set outputs already exist.")
    parser.add_argument("--force", action="store_true", help="Re-run existing windows even when --skip_existing is set.")

    parser.add_argument(
        "--resolution_mode",
        choices=["original", "configured"],
        default="configured",
        help=(
            "original: force exact original HxW via official max_size loader; "
            "configured: use --loader_mode/--image_resolution (default: max_size, 768)."
        ),
    )
    parser.add_argument("--loader_mode", choices=["balanced", "max_size"], default="max_size")
    parser.add_argument("--image_resolution", type=int, default=768)
    parser.add_argument("--patch_size", type=int, default=16)

    parser.add_argument("--point_mode", choices=["auto", "native", "anchor_camera_depth"], default="auto")
    parser.add_argument("--support_stride", type=int, default=16)
    parser.add_argument("--support_conf_quantile", type=float, default=0.55)
    parser.add_argument("--relaxed_conf_quantile", type=float, default=0.40)

    # Export all local views for local fracture-wall/rim modelling.
    # This keeps no-data openings as evidence gaps; it does not mesh or fill walls.
    parser.add_argument("--export_all_views_dense", action="store_true",
                        help="Export RGB/depth/conf for every view in every local window.")
    parser.add_argument("--dense_stride", type=int, default=16,
                        help="Sampling stride for per-view dense evidence points.")
    parser.add_argument("--dense_conf_quantile", type=float, default=0.40,
                        help="Confidence quantile for per-view dense evidence samples.")
    parser.add_argument("--dense_max_points_per_view", type=int, default=12000)
    parser.add_argument("--save_dense_full_points", action="store_true",
                        help="Also save full HxWx3 per-view points; can be large.")

    parser.add_argument("--max_support_points", type=int, default=12000,
                        help="Maximum sampled points in the high-confidence support set; <=0 keeps all candidates.")
    parser.add_argument(
        "--max_relaxed_extra_points",
        type=int,
        default=-1,
        help=(
            "Maximum sampled points in relaxed-extra-only. Default -1 reuses "
            "--max_support_points; 0 keeps all relaxed-extra candidates."
        ),
    )
    parser.add_argument("--border", type=int, default=4)
    parser.add_argument("--max_windows", type=int, default=0, help="0 processes the complete scene; positive values are for probes only.")
    parser.add_argument("--save_diagnostics", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)

    args = parser.parse_args()
    program_start = time.perf_counter()
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")

    args.image_dir = args.image_dir.expanduser().resolve()
    args.out_root = args.out_root.expanduser().resolve()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    if args.sfm_model_dir is not None:
        args.sfm_model_dir = args.sfm_model_dir.expanduser().resolve()
    if args.require_sfm_model and args.sfm_model_dir is None:
        parser.error("--require_sfm_model requires --sfm_model_dir")
    sfm_info = inspect_sfm_model(args.sfm_model_dir)

    if args.relaxed_conf_quantile > args.support_conf_quantile:
        parser.error(
            "--relaxed_conf_quantile must be <= --support_conf_quantile "
            "so that relaxed-extra is a lower-confidence extension of support."
        )
    if args.max_relaxed_extra_points < 0:
        args.max_relaxed_extra_points = args.max_support_points

    preset = parse_window_preset(args.window_preset)
    if preset is not None:
        args.window_size, args.window_step = preset

    args.out_root.mkdir(parents=True, exist_ok=True)
    anchor_root = args.out_root / "vggt_anchor"
    sparse_root = args.out_root / "vggt_sparse"
    dense_root = args.out_root / "vggt_dense"
    anchor_root.mkdir(parents=True, exist_ok=True)
    sparse_root.mkdir(parents=True, exist_ok=True)
    if args.export_all_views_dense:
        dense_root.mkdir(parents=True, exist_ok=True)

    image_paths = list_images(args.image_dir)
    sfm_image_check = compare_images_with_sfm(image_paths, sfm_info)
    sfm_info.update(sfm_image_check)
    if args.sfm_model_dir is not None:
        print(
            f"[sfm] model={args.sfm_model_dir}, format={sfm_info['sfm_model_format']}, "
            f"registered_images={sfm_info['sfm_registered_image_count']}, "
            f"matched_undistorted_images={sfm_info['sfm_matched_image_count']}"
        )
        missing = sfm_info.get("sfm_missing_from_image_dir", [])
        unlisted = sfm_info.get("image_dir_unlisted_in_sfm", [])
        if missing:
            print(f"[sfm][warn] registered images missing from image_dir: {len(missing)}; first={missing[:5]}")
        if unlisted:
            print(f"[sfm][warn] image_dir files not listed in images.txt: {len(unlisted)}; first={unlisted[:5]}")
    crop_lookup = load_crop_manifest(args.crop_manifest)
    effective_loader_mode, effective_image_resolution, expected_hw = resolve_loader_resolution(image_paths, args)
    print(
        "[resolution] "
        f"mode={args.resolution_mode}, loader_mode={effective_loader_mode}, "
        f"image_resolution={effective_image_resolution}, expected_hw={expected_hw}"
    )
    windows = make_windows(len(image_paths), args.window_size, args.window_step)
    if args.max_windows > 0:
        windows = windows[:args.max_windows]

    windows_csv = args.out_root / f"local_windows_{args.scene_id}_w{args.window_size}_s{args.window_step}.csv"
    overlap_csv = args.out_root / f"local_window_overlaps_{args.scene_id}_w{args.window_size}_s{args.window_step}.csv"
    overlap_json = args.out_root / f"window_overlap_summary_{args.scene_id}_w{args.window_size}_s{args.window_step}.json"

    overlap_rows, overlap_summary = compute_window_overlap_rows(windows, args.scene_id, image_paths)
    overlap_summary.update({
        "scene_id": args.scene_id,
        "window_size": args.window_size,
        "window_step": args.window_step,
        "is_overlapping": bool(args.window_step < args.window_size),
        "expected_adjacent_overlap": max(0, args.window_size - args.window_step),
    })

    with windows_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "window_id", "window_index", "start_index", "end_index",
            "global_indices", "image_names",
            "anchor_local_index", "anchor_global_index", "anchor_image",
            "prev_shared_count", "prev_shared_indices",
            "next_shared_count", "next_shared_indices",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for wi, w in enumerate(windows, start=1):
            aidx = anchor_local_index(len(w), args.anchor_pos)
            wid = f"{args.scene_id}_W{wi:04d}"
            prev_shared = sorted(set(w).intersection(windows[wi - 2])) if wi > 1 else []
            next_shared = sorted(set(w).intersection(windows[wi])) if wi < len(windows) else []
            writer.writerow({
                "window_id": wid,
                "window_index": wi,
                "start_index": w[0],
                "end_index": w[-1],
                "global_indices": " ".join(map(str, w)),
                "image_names": "|".join(image_paths[i].name for i in w),
                "anchor_local_index": aidx,
                "anchor_global_index": w[aidx],
                "anchor_image": image_paths[w[aidx]].name,
                "prev_shared_count": len(prev_shared),
                "prev_shared_indices": " ".join(map(str, prev_shared)),
                "next_shared_count": len(next_shared),
                "next_shared_indices": " ".join(map(str, next_shared)),
            })

    with overlap_csv.open("w", newline="", encoding="utf-8") as f:
        if overlap_rows:
            writer = csv.DictWriter(f, fieldnames=list(overlap_rows[0].keys()))
            writer.writeheader()
            writer.writerows(overlap_rows)

    with overlap_json.open("w", encoding="utf-8") as f:
        json.dump(overlap_summary, f, indent=2)

    print(f"[data] images={len(image_paths)} windows={len(windows)}")
    print(f"[data] window_size={args.window_size}, window_step={args.window_step}, overlapping={args.window_step < args.window_size}")
    print(f"[data] expected adjacent overlap={max(0, args.window_size - args.window_step)} image(s)")
    print(f"[data] overlap pair fraction={overlap_summary['overlap_pair_fraction']:.3f}")
    print(f"[data] windows_csv={windows_csv}")
    print(f"[data] overlap_csv={overlap_csv}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = get_autocast_dtype(device)
    print(f"[device] {device}, dtype={dtype}")
    if device == "cuda":
        print(f"[gpu] {torch.cuda.get_device_name(0)}")

    model_load_start = time.perf_counter()
    model = load_model(args.checkpoint, device)
    model_load_sec = time.perf_counter() - model_load_start
    print(f"[timing] model_load={format_duration(model_load_sec)}")

    rows = []
    window_times: List[float] = []
    loop_start = time.perf_counter()
    total_windows = len(windows)
    report = {
        "script_version": SCRIPT_VERSION,
        "image_dir": str(args.image_dir),
        "sfm_model_dir": str(args.sfm_model_dir) if args.sfm_model_dir else "",
        "sfm_info": sfm_info,
        "out_root": str(args.out_root),
        "anchor_root": str(anchor_root),
        "sparse_root": str(sparse_root),
        "dense_root": str(dense_root) if args.export_all_views_dense else "",
        "crop_manifest": str(args.crop_manifest) if args.crop_manifest else "",
        "num_crop_manifest_rows": len(crop_lookup),
        "resolution_mode": args.resolution_mode,
        "effective_loader_mode": effective_loader_mode,
        "effective_image_resolution": int(effective_image_resolution),
        "expected_hw": list(expected_hw) if expected_hw is not None else None,
        "windows_csv": str(windows_csv),
        "overlap_csv": str(overlap_csv),
        "overlap_summary_json": str(overlap_json),
        "overlap_summary": overlap_summary,
        "started_at": started_at,
        "model_load_sec": model_load_sec,
        "params": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "windows": [],
    }

    for wi, w in enumerate(windows, start=1):
        window_start = time.perf_counter()
        wid = f"{args.scene_id}_W{wi:04d}"
        adir = anchor_root / wid
        sdir = sparse_root / wid
        ddir = dense_root / wid
        adir.mkdir(parents=True, exist_ok=True)
        sdir.mkdir(parents=True, exist_ok=True)
        if args.export_all_views_dense:
            ddir.mkdir(parents=True, exist_ok=True)

        existing_ok = (
            (adir / "anchor_points.npy").exists()
            and (adir / "anchor_rgb.png").exists()
            and (adir / "anchor_conf.npy").exists()
            and (sdir / "support_points.npy").exists()
            and (sdir / "support_pixels.npy").exists()
            and (sdir / "support_colors.npy").exists()
            and (sdir / "relaxed_extra_points.npy").exists()
            and (sdir / "relaxed_combined_points.npy").exists()
            and ((not args.export_all_views_dense) or (ddir / "dense_views_manifest.csv").exists())
        )

        a_local = anchor_local_index(len(w), args.anchor_pos)
        a_global = w[a_local]
        paths = [image_paths[i] for i in w]

        print("\n" + "=" * 88)
        print(f"[progress] window {wi}/{total_windows} ({100.0 * wi / max(total_windows, 1):.1f}%)")
        print(f"[{wid}] indices={w}, anchor={a_global}:{image_paths[a_global].name}")
        print("=" * 88)

        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        row = {
            "window_id": wid,
            "status": "unknown",
            "error": "",
            "global_indices": " ".join(map(str, w)),
            "anchor_global_index": a_global,
            "anchor_image": image_paths[a_global].name,
            "point_source": "",
            "support_points": 0,
            "relaxed_extra_points": 0,
            "relaxed_combined_points": 0,
            "relaxed_points": 0,
            "runtime_sec": 0.0,
            "loader_preprocess_sec": 0.0,
            "transfer_sec": 0.0,
            "inference_sec": 0.0,
            "anchor_decode_sec": 0.0,
            "confidence_sets_sec": 0.0,
            "support_export_sec": 0.0,
            "dense_export_sec": 0.0,
            "metadata_write_sec": 0.0,
            "postprocess_sec": 0.0,
            "window_total_sec": 0.0,
            "cumulative_elapsed_sec": 0.0,
            "eta_sec": 0.0,
            "max_memory_allocated_mb": 0.0,
        }
        rec = dict(row)

        if args.skip_existing and existing_ok and not args.force:
            try:
                support_n = int(np.load(sdir / "support_points.npy", mmap_mode="r").shape[0])
                extra_n = int(np.load(sdir / "relaxed_extra_points.npy", mmap_mode="r").shape[0])
                combined_n = int(np.load(sdir / "relaxed_combined_points.npy", mmap_mode="r").shape[0])
                row["status"] = "skipped_existing"
                row["support_points"] = support_n
                row["relaxed_extra_points"] = extra_n
                row["relaxed_combined_points"] = combined_n
                row["relaxed_points"] = combined_n  # compatibility report field
                row["point_source"] = "existing"
                rec.update(row)
                rec["status"] = "skipped_existing"
                row["window_total_sec"] = time.perf_counter() - window_start
                row["cumulative_elapsed_sec"] = time.perf_counter() - loop_start
                row["eta_sec"] = estimate_eta(window_times, total_windows - wi)
                rec.update(row)
                rows.append(row)
                report["windows"].append(rec)
                print(
                    f"[{wid}] SKIP existing, support={support_n}, "
                    f"extra={extra_n}, combined={combined_n}"
                )
                print(
                    f"[timing] window={format_duration(row['window_total_sec'])} | "
                    f"elapsed={format_duration(row['cumulative_elapsed_sec'])} | "
                    f"ETA={format_duration(row['eta_sec'])}"
                )
                continue
            except Exception as e:
                print(f"[{wid}] existing check failed; re-running. reason={e}")

        try:
            postprocess_start = None
            pred, meta = run_vggt_window(
                model,
                paths,
                device,
                dtype,
                effective_loader_mode,
                effective_image_resolution,
                args.patch_size,
                expected_hw=expected_hw,
            )
            row["runtime_sec"] = float(meta["runtime_sec"])
            row["loader_preprocess_sec"] = float(meta.get("loader_preprocess_sec", 0.0))
            row["transfer_sec"] = float(meta.get("transfer_sec", 0.0))
            row["inference_sec"] = float(meta.get("inference_sec", meta["runtime_sec"]))
            row["max_memory_allocated_mb"] = float(meta.get("max_memory_allocated_mb", 0.0))
            postprocess_start = time.perf_counter()
            anchor_decode_start = time.perf_counter()

            if args.save_diagnostics:
                diag = {k: str(shape_of(v)) for k, v in pred.items()}
                with (adir / "prediction_shapes.json").open("w", encoding="utf-8") as f:
                    json.dump({"meta": meta, "shapes": diag}, f, indent=2)

            # depth/conf always saved when available
            if "depth" not in pred:
                raise KeyError(f"pred has no depth; keys={list(pred.keys())}")

            depth_all = decode_depth_array(pred["depth"])
            conf_key = pick_key(pred, CONF_KEYS)
            conf_all = normalize_conf_array(pred[conf_key] if conf_key else None, depth_all.shape)
            S, H, W = depth_all.shape

            extr = None
            intr = None
            if "pose_enc" in pred:
                extr, intr = extract_cameras_from_pose(pred, (H, W))

            anchor_depth = depth_all[a_local]
            anchor_conf = conf_all[a_local]
            anchor_rgb = save_anchor_rgb(adir / "anchor_rgb.png", image_paths[a_global], (H, W))

            np.save(adir / "anchor_depth.npy", anchor_depth.astype(np.float32))
            np.save(adir / "anchor_conf.npy", anchor_conf.astype(np.float32))

            # anchor_points
            point_source = None
            point_key = pick_key(pred, POINT_KEYS)
            points_all = None

            if args.point_mode in ("auto", "native") and point_key is not None:
                points_all = normalize_points_array(pred[point_key])
                anchor_points = points_all[a_local].astype(np.float32)
                point_source = f"native:{point_key}"
                dense_points_frame = "native_pointmap"

            elif args.point_mode == "native":
                raise KeyError(f"--point_mode native requested but no native point map found; keys={list(pred.keys())}")

            else:
                if intr is None:
                    intr = extract_intrinsics_from_pose(pred, (H, W))
                anchor_K = intr[a_local]
                np.save(adir / "anchor_intrinsics.npy", anchor_K.astype(np.float32))
                anchor_points = backproject_depth_to_anchor_camera(anchor_depth, anchor_K)
                point_source = "anchor_camera_depth"
                dense_points_frame = "view_camera_depth"

            np.save(adir / "anchor_points.npy", anchor_points.astype(np.float32))
            if intr is not None:
                np.save(adir / "window_intrinsics.npy", intr.astype(np.float32))
            if extr is not None:
                np.save(adir / "window_extrinsics.npy", extr.astype(np.float32))
            row["point_source"] = point_source
            row["anchor_decode_sec"] = time.perf_counter() - anchor_decode_start

            # Build nested confidence sets once, so the relationship is exact:
            confidence_sets_start = time.perf_counter()
            # relaxed_combined = support union relaxed_extra.
            sets = build_nested_confidence_sets(
                anchor_points=anchor_points,
                anchor_conf=anchor_conf,
                anchor_rgb=anchor_rgb,
                stride=args.support_stride,
                support_conf_quantile=args.support_conf_quantile,
                relaxed_conf_quantile=args.relaxed_conf_quantile,
                max_support_points=args.max_support_points,
                max_relaxed_extra_points=args.max_relaxed_extra_points,
                border=args.border,
                seed=args.seed + wi,
            )
            support = sets["support"]
            extra = sets["relaxed_extra"]
            combined = sets["relaxed_combined"]
            support_th = sets["support_threshold"]
            relaxed_th = sets["relaxed_threshold"]
            row["confidence_sets_sec"] = time.perf_counter() - confidence_sets_start

            support_export_start = time.perf_counter()
            # Canonical array outputs.
            for prefix, data in [
                ("support", support),
                ("relaxed_extra", extra),
                ("relaxed_combined", combined),
            ]:
                np.save(sdir / f"{prefix}_points.npy", data["points"].astype(np.float32))
                np.save(sdir / f"{prefix}_pixels.npy", data["pixels"].astype(np.int32))
                np.save(sdir / f"{prefix}_colors.npy", data["colors"].astype(np.uint8))
                np.save(sdir / f"{prefix}_conf.npy", data["conf"].astype(np.float32))
                np.save(sdir / f"{prefix}_flat_indices.npy", data["flat_indices"].astype(np.int64))

            # Backward-compatible relaxed_* arrays now mean the combined set.
            np.save(sdir / "relaxed_points.npy", combined["points"].astype(np.float32))
            np.save(sdir / "relaxed_pixels.npy", combined["pixels"].astype(np.int32))
            np.save(sdir / "relaxed_colors.npy", combined["colors"].astype(np.uint8))
            np.save(sdir / "relaxed_conf.npy", combined["conf"].astype(np.float32))

            # Clear semantic filenames.
            write_ply(sdir / "high_conf_support.ply", support["points"], support["colors"])
            write_ply(sdir / "relaxed_candidate_extra_only.ply", extra["points"], extra["colors"])
            write_ply(sdir / "relaxed_candidate_combined.ply", combined["points"], combined["colors"])

            # Compatibility aliases used by earlier downstream scripts:
            # sparse_reconstruction == high_conf_support
            # relaxed_reconstruction == relaxed_candidate_combined
            write_ply(sdir / "sparse_reconstruction.ply", support["points"], support["colors"])
            write_ply(sdir / "relaxed_reconstruction.ply", combined["points"], combined["colors"])

            save_projection(
                sdir / "high_conf_support_projection.png",
                support["points"],
                support["colors"],
                title=f"{wid} high-confidence support",
                seed=args.seed + wi,
            )
            save_projection(
                sdir / "relaxed_extra_only_projection.png",
                extra["points"],
                extra["colors"],
                title=f"{wid} relaxed extra only",
                seed=args.seed + 10000 + wi,
            )
            save_projection(
                sdir / "relaxed_combined_projection.png",
                combined["points"],
                combined["colors"],
                title=f"{wid} relaxed combined",
                seed=args.seed + 20000 + wi,
            )
            # Keep the original preview filename as a support-set alias.
            save_projection(
                sdir / "sparse_projection.png",
                support["points"],
                support["colors"],
                title=wid,
                seed=args.seed + wi,
            )

            row["support_export_sec"] = time.perf_counter() - support_export_start

            dense_views = []
            dense_export_start = time.perf_counter()
            if args.export_all_views_dense:
                dense_views = export_all_view_dense_evidence(
                    ddir,
                    wid,
                    paths,
                    w,
                    depth_all,
                    conf_all,
                    intr,
                    extr,
                    points_all,
                    dense_points_frame,
                    crop_lookup,
                    args,
                    seed=args.seed + 50000 + wi * 100,
                )
            row["dense_export_sec"] = time.perf_counter() - dense_export_start

            metadata_write_start = time.perf_counter()
            meta_out = {
                "window_id": wid,
                "global_indices": w,
                "image_names": [p.name for p in paths],
                "anchor_local_index": a_local,
                "anchor_global_index": a_global,
                "anchor_image": image_paths[a_global].name,
                "point_source": point_source,
                "point_key": point_key,
                "conf_key": conf_key,
                "image_hw": [H, W],
                "support_conf_quantile": args.support_conf_quantile,
                "support_conf_threshold": support_th,
                "relaxed_conf_quantile": args.relaxed_conf_quantile,
                "relaxed_conf_threshold": relaxed_th,
                "support_candidates_before_sampling": sets["support_candidates_before_sampling"],
                "relaxed_extra_candidates_before_sampling": sets["relaxed_extra_candidates_before_sampling"],
                "support_points": int(support["points"].shape[0]),
                "relaxed_extra_points": int(extra["points"].shape[0]),
                "relaxed_combined_points": int(combined["points"].shape[0]),
                "relaxed_points": int(combined["points"].shape[0]),
                "set_relationship": "relaxed_combined = support union relaxed_extra; support and relaxed_extra are disjoint",
                "legacy_sparse_reconstruction_semantics": "high_conf_support",
                "legacy_relaxed_reconstruction_semantics": "relaxed_candidate_combined",
                "export_all_views_dense": bool(args.export_all_views_dense),
                "dense_dir": str(ddir) if args.export_all_views_dense else "",
                "dense_views": dense_views,
                "has_intrinsics": bool(intr is not None),
                "has_extrinsics": bool(extr is not None),
                "crop_manifest": str(args.crop_manifest) if args.crop_manifest else "",
                "dense_preprocess_transform_saved": bool(args.export_all_views_dense),
                "timing": {
                    "loader_preprocess_sec": row["loader_preprocess_sec"],
                    "transfer_sec": row["transfer_sec"],
                    "inference_sec": row["inference_sec"],
                    "anchor_decode_sec": row["anchor_decode_sec"],
                    "confidence_sets_sec": row["confidence_sets_sec"],
                    "support_export_sec": row["support_export_sec"],
                    "dense_export_sec": row["dense_export_sec"],
                },
                "vggt_meta": meta,
            }
            with (adir / "anchor_meta.json").open("w", encoding="utf-8") as f:
                json.dump(meta_out, f, indent=2)
            with (sdir / "sparse_meta.json").open("w", encoding="utf-8") as f:
                json.dump(meta_out, f, indent=2)
            row["metadata_write_sec"] = time.perf_counter() - metadata_write_start
            row["postprocess_sec"] = time.perf_counter() - postprocess_start

            support_n = int(support["points"].shape[0])
            extra_n = int(extra["points"].shape[0])
            combined_n = int(combined["points"].shape[0])
            row["support_points"] = support_n
            row["relaxed_extra_points"] = extra_n
            row["relaxed_combined_points"] = combined_n
            row["relaxed_points"] = combined_n  # compatibility report field
            row["status"] = "ok"
            rec.update(meta_out)
            rec["status"] = "ok"

            print(
                f"[{wid}] OK source={point_source}, support={support_n}, "
                f"extra={extra_n}, combined={combined_n}"
            )
            print(
                "[timing-stage] "
                f"load={format_duration(row['loader_preprocess_sec'])}, "
                f"transfer={format_duration(row['transfer_sec'])}, "
                f"infer={format_duration(row['inference_sec'])}, "
                f"anchor={format_duration(row['anchor_decode_sec'])}, "
                f"sets={format_duration(row['confidence_sets_sec'])}, "
                f"support_export={format_duration(row['support_export_sec'])}, "
                f"dense_export={format_duration(row['dense_export_sec'])}, "
                f"meta={format_duration(row['metadata_write_sec'])}"
            )

        except torch.cuda.OutOfMemoryError as e:
            row["status"] = "cuda_oom"
            row["error"] = str(e)
            rec["status"] = "cuda_oom"
            rec["error"] = str(e)
            print(f"[{wid}] CUDA OOM at effective HxW={expected_hw or 'configured'}: {e}")
            if device == "cuda":
                torch.cuda.empty_cache()
        except Exception as e:
            row["status"] = "exception"
            row["error"] = str(e)
            rec["status"] = "exception"
            rec["error"] = str(e)
            print(f"[{wid}] ERROR: {e}")
            if device == "cuda":
                torch.cuda.empty_cache()

        row["window_total_sec"] = time.perf_counter() - window_start
        row["cumulative_elapsed_sec"] = time.perf_counter() - loop_start
        if row["status"] != "skipped_existing":
            window_times.append(row["window_total_sec"])
        row["eta_sec"] = estimate_eta(window_times, total_windows - wi)
        rec.update(row)
        rec["timing"] = {
            "loader_preprocess_sec": row["loader_preprocess_sec"],
            "transfer_sec": row["transfer_sec"],
            "inference_sec": row["inference_sec"],
            "anchor_decode_sec": row["anchor_decode_sec"],
            "confidence_sets_sec": row["confidence_sets_sec"],
            "support_export_sec": row["support_export_sec"],
            "dense_export_sec": row["dense_export_sec"],
            "metadata_write_sec": row["metadata_write_sec"],
            "postprocess_sec": row["postprocess_sec"],
            "window_total_sec": row["window_total_sec"],
            "cumulative_elapsed_sec": row["cumulative_elapsed_sec"],
            "eta_sec": row["eta_sec"],
        }
        rows.append(row)
        report["windows"].append(rec)
        print(
            f"[timing] window={format_duration(row['window_total_sec'])} | "
            f"elapsed={format_duration(row['cumulative_elapsed_sec'])} | "
            f"ETA={format_duration(row['eta_sec'])}"
        )

        # Write a resumable progress snapshot after each completed window.
        progress_path = args.out_root / "vggt_window_export_progress.json"
        progress_payload = {
            "started_at": started_at,
            "image_dir": str(args.image_dir),
            "sfm_model_dir": str(args.sfm_model_dir) if args.sfm_model_dir else "",
            "completed_windows": wi,
            "total_windows": total_windows,
            "last_window_id": wid,
            "last_status": row["status"],
            "elapsed_sec": row["cumulative_elapsed_sec"],
            "eta_sec": row["eta_sec"],
            "windows": report["windows"],
        }
        with progress_path.open("w", encoding="utf-8") as f:
            json.dump(progress_payload, f, indent=2)

    total_elapsed_sec = time.perf_counter() - program_start
    loop_elapsed_sec = time.perf_counter() - loop_start
    ok_count = sum(r["status"] == "ok" for r in rows)
    skipped_count = sum(r["status"] == "skipped_existing" for r in rows)
    failed_count = len(rows) - ok_count - skipped_count
    report["timing_summary"] = {
        "started_at": started_at,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_load_sec": model_load_sec,
        "window_loop_sec": loop_elapsed_sec,
        "total_elapsed_sec": total_elapsed_sec,
        "mean_window_sec": float(np.mean(window_times)) if window_times else 0.0,
        "median_window_sec": float(np.median(window_times)) if window_times else 0.0,
        "ok_windows": ok_count,
        "skipped_windows": skipped_count,
        "failed_windows": failed_count,
        "total_windows": total_windows,
    }

    csv_path = args.out_root / "vggt_window_export_report.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = args.out_root / "vggt_window_export_report.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n[DONE]")
    print(
        f"[timing-summary] total={format_duration(total_elapsed_sec)}, "
        f"model_load={format_duration(model_load_sec)}, "
        f"window_loop={format_duration(loop_elapsed_sec)}, "
        f"median_window={format_duration(report['timing_summary']['median_window_sec'])}, "
        f"ok={ok_count}, skipped={skipped_count}, failed={failed_count}"
    )
    print(f"windows_csv: {windows_csv}")
    print(f"overlap_csv: {overlap_csv}")
    print(f"overlap_json: {overlap_json}")
    print(f"anchor_dir:  {anchor_root}")
    print(f"sparse_dir:  {sparse_root}")
    if args.export_all_views_dense:
        print(f"dense_dir:   {dense_root}")
    print(f"csv:         {csv_path}")
    print(f"json:        {json_path}")


if __name__ == "__main__":
    main()
