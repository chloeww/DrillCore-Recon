#!/usr/bin/env python3
"""Optional PyTorch CUDA backend for projective TSDF integration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def as_writable_numpy(array) -> np.ndarray:
    """Return a NumPy view unless PyTorch requires a writable copy."""
    value = np.asarray(array)
    return value if value.flags.writeable else value.copy()


@dataclass
class BackendChoice:
    name: str
    requested: str
    chunk_size: int
    reason: str
    details: dict


def choose_backend(
    requested: str,
    nvox: int,
    requested_chunk_size: int,
) -> BackendChoice:
    if int(nvox) <= 0:
        raise ValueError("nvox must be positive")
    if int(requested_chunk_size) <= 0:
        raise ValueError("requested_chunk_size must be positive")
    requested = str(requested).lower()
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Unsupported device: {requested}")
    if requested == "cpu":
        return BackendChoice("cpu", requested, requested_chunk_size, "forced_cpu", {})

    try:
        import torch
    except Exception as exc:
        if requested == "cuda":
            raise RuntimeError(
                "CUDA was requested, but PyTorch cannot be imported. "
                "Install a CUDA-enabled PyTorch build or use --device cpu."
            ) from exc
        return BackendChoice(
            "cpu",
            requested,
            requested_chunk_size,
            f"pytorch_unavailable: {exc}",
            {},
        )

    if not torch.cuda.is_available():
        if requested == "cuda":
            raise RuntimeError(
                "CUDA was requested, but torch.cuda.is_available() is False. "
                "Check the NVIDIA driver and the installed PyTorch CUDA build."
            )
        return BackendChoice(
            "cpu",
            requested,
            requested_chunk_size,
            "torch_cuda_unavailable",
            {
                "torch_version": torch.__version__,
                "torch_cuda_version": torch.version.cuda,
            },
        )

    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        gpu_name = torch.cuda.get_device_name(0)
    except Exception as exc:
        if requested == "cuda":
            raise RuntimeError(f"CUDA initialization failed: {exc}") from exc
        return BackendChoice(
            "cpu",
            requested,
            requested_chunk_size,
            f"cuda_initialization_failed: {exc}",
            {
                "torch_version": torch.__version__,
                "torch_cuda_version": torch.version.cuda,
            },
        )
    accumulator_bytes = int(nvox) * 20
    reserve_bytes = 768 * 1024**2
    bytes_per_chunk_item = 192
    safe_chunk = int(
        max(0, free_bytes - accumulator_bytes - reserve_bytes)
        // bytes_per_chunk_item
    )
    chunk_size = min(int(requested_chunk_size), safe_chunk)
    min_chunk = min(50_000, int(requested_chunk_size))
    details = {
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "gpu_name": gpu_name,
        "gpu_free_bytes_at_start": int(free_bytes),
        "gpu_total_bytes": int(total_bytes),
        "estimated_accumulator_bytes": accumulator_bytes,
    }
    if chunk_size < min_chunk:
        reason = (
            "insufficient_vram: "
            f"free={free_bytes / 1024**3:.2f}GiB "
            f"estimated_accumulators={accumulator_bytes / 1024**3:.2f}GiB"
        )
        if requested == "cuda":
            raise RuntimeError(reason)
        return BackendChoice("cpu", requested, requested_chunk_size, reason, details)

    chunk_size = max(min_chunk, chunk_size)
    reason = "cuda_available"
    if chunk_size < requested_chunk_size:
        reason = f"cuda_available_chunk_reduced_to_{chunk_size}"
    return BackendChoice("cuda", requested, chunk_size, reason, details)


def cuda_diagnostics() -> dict:
    result = {
        "pytorch_importable": False,
        "cuda_available": False,
    }
    try:
        import torch
    except Exception as exc:
        result["reason"] = str(exc)
        return result
    result.update(
        {
            "pytorch_importable": True,
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
        }
    )
    if torch.cuda.is_available():
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            result.update(
                {
                    "gpu_name": torch.cuda.get_device_name(0),
                    "gpu_free_gib": free_bytes / 1024**3,
                    "gpu_total_gib": total_bytes / 1024**3,
                }
            )
        except Exception as exc:
            result["cuda_available"] = False
            result["reason"] = f"CUDA initialization failed: {exc}"
    return result


class TorchTsdfAccumulator:
    """Keep the large TSDF accumulators on one CUDA device."""

    def __init__(self, nvox: int, device: str = "cuda"):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.tsdf_sum = torch.zeros(nvox, dtype=torch.float32, device=self.device)
        self.weight_sum = torch.zeros(nvox, dtype=torch.float32, device=self.device)
        self.color_sum = torch.zeros(
            (nvox, 3), dtype=torch.float32, device=self.device
        )

    def _sample_bilinear(self, arr, x, y):
        torch = self.torch
        h, w = arr.shape[:2]
        valid = (x >= 0) & (y >= 0) & (x <= w - 1) & (y <= h - 1)
        x0 = torch.floor(torch.clamp(x, 0, w - 1)).to(torch.long)
        y0 = torch.floor(torch.clamp(y, 0, h - 1)).to(torch.long)
        x1 = torch.clamp(x0 + 1, 0, w - 1)
        y1 = torch.clamp(y0 + 1, 0, h - 1)
        wx = x - x0.to(x.dtype)
        wy = y - y0.to(y.dtype)

        v00 = arr[y0, x0]
        v10 = arr[y0, x1]
        v01 = arr[y1, x0]
        v11 = arr[y1, x1]
        if arr.ndim == 2:
            out = (
                (1 - wx) * (1 - wy) * v00
                + wx * (1 - wy) * v10
                + (1 - wx) * wy * v01
                + wx * wy * v11
            )
            finite = torch.isfinite(out)
        else:
            wx = wx[:, None]
            wy = wy[:, None]
            out = (
                (1 - wx) * (1 - wy) * v00
                + wx * (1 - wy) * v10
                + (1 - wx) * wy * v01
                + wx * wy * v11
            )
            finite = torch.isfinite(out).all(dim=1)
        return out, valid & finite

    def integrate(
        self,
        origin: np.ndarray,
        dims: np.ndarray,
        voxel_size: float,
        depth: np.ndarray,
        conf: np.ndarray,
        rgb: np.ndarray,
        intrinsics: np.ndarray,
        rotation: np.ndarray,
        scale: float,
        translation: np.ndarray,
        truncation: float,
        conf_quantile: float,
        chunk_size: int,
        view_weight: float,
        depth_grad: np.ndarray | None,
        edge_depth_gradient_quantile: float,
        edge_truncation_scale: float,
    ) -> int:
        torch = self.torch
        finite_conf = conf[np.isfinite(conf)]
        if len(finite_conf) == 0:
            return 0
        conf_thr = float(np.quantile(finite_conf, conf_quantile))
        conf_med = max(float(np.nanmedian(finite_conf)), 1e-6)
        if depth_grad is not None:
            finite_grad = depth_grad[
                np.isfinite(depth_grad) & np.isfinite(depth) & (depth > 1e-6)
            ]
            edge_thr = (
                float(np.quantile(finite_grad, edge_depth_gradient_quantile))
                if len(finite_grad)
                else None
            )
        else:
            edge_thr = None

        # PIL-backed arrays can be read-only. PyTorch warns that wrapping such
        # arrays is unsafe even though this integration path only reads them.
        # Copy only the read-only inputs so normal writable arrays retain the
        # previous zero-copy CPU behaviour.
        depth_t = torch.as_tensor(
            as_writable_numpy(depth), dtype=torch.float32, device=self.device
        )
        conf_t = torch.as_tensor(
            as_writable_numpy(conf), dtype=torch.float32, device=self.device
        )
        rgb_t = torch.as_tensor(
            as_writable_numpy(rgb), dtype=torch.float32, device=self.device
        )
        grad_t = (
            torch.as_tensor(
                as_writable_numpy(depth_grad),
                dtype=torch.float32,
                device=self.device,
            )
            if depth_grad is not None
            else None
        )
        # Match the NumPy reference path: geometry, projection coordinates and
        # bilinear weights are float64; only final TSDF votes are accumulated
        # as float32. This avoids threshold/border decisions changing solely
        # because the CUDA path used lower-precision camera coordinates.
        origin_t = torch.as_tensor(
            as_writable_numpy(origin), dtype=torch.float64, device=self.device
        )
        rotation_t = torch.as_tensor(
            as_writable_numpy(rotation), dtype=torch.float64, device=self.device
        )
        translation_t = torch.as_tensor(
            as_writable_numpy(translation),
            dtype=torch.float64,
            device=self.device,
        )

        nx, ny, nz = (int(x) for x in dims)
        yz = ny * nz
        nvox = nx * yz
        fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
        cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
        used = 0

        with torch.inference_mode():
            for start in range(0, nvox, chunk_size):
                end = min(nvox, start + chunk_size)
                flat = torch.arange(
                    start, end, dtype=torch.long, device=self.device
                )
                ii = torch.div(flat, yz, rounding_mode="floor")
                rem = flat - ii * yz
                jj = torch.div(rem, nz, rounding_mode="floor")
                kk = rem - jj * nz
                centers = torch.empty(
                    (len(flat), 3), dtype=torch.float64, device=self.device
                )
                centers[:, 0] = (
                    origin_t[0] + (ii.to(torch.float64) + 0.5) * voxel_size
                )
                centers[:, 1] = (
                    origin_t[1] + (jj.to(torch.float64) + 0.5) * voxel_size
                )
                centers[:, 2] = (
                    origin_t[2] + (kk.to(torch.float64) + 0.5) * voxel_size
                )

                cam = ((centers - translation_t[None, :]) / max(scale, 1e-12)) @ rotation_t
                z = cam[:, 2]
                valid = torch.isfinite(cam).all(dim=1) & (z > 1e-6)
                safe_z = torch.clamp(z, min=1e-12)
                x = fx * cam[:, 0] / safe_z + cx
                y = fy * cam[:, 1] / safe_z + cy
                depth_s, depth_ok = self._sample_bilinear(depth_t, x, y)
                conf_s, conf_ok = self._sample_bilinear(conf_t, x, y)
                color_s, color_ok = self._sample_bilinear(rgb_t, x, y)
                valid &= depth_ok & conf_ok & color_ok
                valid &= (
                    torch.isfinite(depth_s)
                    & torch.isfinite(conf_s)
                    & (depth_s > 1e-6)
                    & (conf_s >= conf_thr)
                )
                if grad_t is not None:
                    grad_s, grad_ok = self._sample_bilinear(grad_t, x, y)
                    valid &= grad_ok
                else:
                    grad_s = None
                if not bool(valid.any()):
                    continue

                sdf = float(scale) * (depth_s - z)
                local_trunc = torch.full_like(sdf, float(truncation))
                if grad_s is not None and edge_thr is not None:
                    edge = torch.isfinite(grad_s) & (grad_s >= edge_thr)
                    local_trunc[edge] *= float(edge_truncation_scale)
                valid &= torch.abs(sdf) <= local_trunc
                if not bool(valid.any()):
                    continue

                dst = flat[valid]
                val = torch.clamp(
                    sdf[valid] / torch.clamp(local_trunc[valid], min=1e-8),
                    -1.0,
                    1.0,
                ).to(torch.float32)
                conf_weight = torch.clamp(
                    conf_s[valid] / conf_med, 0.05, 8.0
                ).to(torch.float32)
                weight = conf_weight * torch.tensor(
                    float(view_weight), dtype=torch.float32, device=self.device
                )
                self.tsdf_sum[dst] += weight * val
                self.weight_sum[dst] += weight
                self.color_sum[dst] += (
                    weight[:, None] * color_s[valid].to(torch.float32)
                )
                used += int(dst.numel())
        return used

    def to_numpy(self):
        torch = self.torch
        torch.cuda.synchronize(self.device)
        tsdf_sum = self.tsdf_sum.cpu().numpy()
        weight_sum = self.weight_sum.cpu().numpy()
        color_sum = self.color_sum.cpu().numpy()
        return tsdf_sum, weight_sum, color_sum

    def release(self) -> None:
        torch = self.torch
        del self.tsdf_sum
        del self.weight_sum
        del self.color_sum
        torch.cuda.empty_cache()
