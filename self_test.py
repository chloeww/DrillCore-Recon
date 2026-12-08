#!/usr/bin/env python3
"""Fast numerical smoke test; uses CUDA too when it is available."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "pipeline" / "scripts"))

from extract_dense_crack_wall_from_views import (  # noqa: E402
    backproject_depth,
    sample_backprojected_depth,
)
from extract_crack_wall_points import (  # noqa: E402
    connected_components,
    scipy_ndimage,
)
from integrate_tsdf_dedup_rmse_highres import integrate_projective_view  # noqa: E402
from register_vggt_windows_to_colmap_support import sample_bilinear  # noqa: E402
from torch_tsdf_backend import (  # noqa: E402
    TorchTsdfAccumulator,
    as_writable_numpy,
    cuda_diagnostics,
)


def registration_sampling_test() -> dict:
    rng = np.random.default_rng(7)
    depth = rng.uniform(0.2, 5.0, (19, 23)).astype(np.float32)
    xy = np.column_stack(
        (rng.uniform(-1, 24, 500), rng.uniform(-1, 20, 500))
    )
    intrinsics = np.array(
        [[640.0, 0.0, 11.3], [0.0, 635.0, 9.2], [0.0, 0.0, 1.0]]
    )
    full, full_valid = sample_bilinear(
        backproject_depth(depth, intrinsics), xy
    )
    sparse, sparse_valid = sample_backprojected_depth(depth, xy, intrinsics)
    error = float(np.max(np.abs(full[full_valid] - sparse[full_valid])))
    passed = bool(
        np.array_equal(full_valid, sparse_valid)
        and np.allclose(full[full_valid], sparse[full_valid], rtol=1e-6, atol=1e-7)
    )
    return {"passed": passed, "max_abs_error": error}


def connected_components_test() -> dict:
    mask = np.zeros((12, 14), dtype=bool)
    mask[1:3, 1:4] = True
    mask[3, 4] = True  # Diagonally joins the first component under 8-connectivity.
    mask[7:11, 9:13] = True
    labels, components = connected_components(mask)
    observed = sorted(
        (item["size"], item["span"]) for item in components
    )
    expected = [(7, 4), (16, 4)]
    passed = bool(
        observed == expected
        and np.all(labels[~mask] == -1)
        and len(np.unique(labels[mask])) == 2
    )
    return {
        "passed": passed,
        "backend": (
            "scipy_ndimage" if scipy_ndimage is not None else "python_fallback"
        ),
        "components": observed,
    }


def writable_numpy_adapter_test() -> dict:
    writable = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    readonly = writable.copy()
    readonly.setflags(write=False)
    writable_result = as_writable_numpy(writable)
    readonly_result = as_writable_numpy(readonly)
    passed = bool(
        writable_result is writable
        and readonly_result is not readonly
        and readonly_result.flags.writeable
        and np.array_equal(readonly_result, readonly)
    )
    return {
        "passed": passed,
        "writable_reused": bool(writable_result is writable),
        "readonly_copied": bool(readonly_result is not readonly),
        "result_writeable": bool(readonly_result.flags.writeable),
    }


def synthetic_inputs():
    origin = np.array([-0.5, -0.5, 0.0])
    dims = np.array([10, 10, 20])
    depth = np.full((64, 64), 2.0, np.float32)
    # Keep the synthetic projected region comfortably above the quantile
    # threshold. A fully constant confidence map makes the threshold exactly
    # 1.0, so harmless CPU/GPU bilinear rounding can reject isolated samples.
    conf = np.ones((64, 64), np.float32)
    conf[0, 0] = 0.0
    rgb = np.full((64, 64, 3), 128, np.uint8)
    intrinsics = np.array(
        [[30.0, 0.0, 32.0], [0.0, 30.0, 32.0], [0.0, 0.0, 1.0]]
    )
    return origin, dims, depth, conf, rgb, intrinsics


def cpu_integration_test():
    origin, dims, depth, conf, rgb, intrinsics = synthetic_inputs()
    nvox = int(np.prod(dims))
    tsdf_sum = np.zeros(nvox, np.float32)
    weight_sum = np.zeros(nvox, np.float32)
    color_sum = np.zeros((nvox, 3), np.float32)
    votes = integrate_projective_view(
        origin,
        dims,
        0.1,
        depth,
        conf,
        rgb,
        intrinsics,
        np.eye(3),
        1.0,
        np.zeros(3),
        0.3,
        0.0,
        257,
        1.0,
        tsdf_sum,
        weight_sum,
        color_sum,
        False,
        0.85,
        0.5,
    )
    passed = bool(
        votes > 0
        and votes == np.count_nonzero(weight_sum)
        and np.isfinite(tsdf_sum).all()
        and np.isfinite(weight_sum).all()
        and np.isfinite(color_sum).all()
    )
    return {
        "passed": passed,
        "votes": int(votes),
        "known_voxels": int(np.count_nonzero(weight_sum)),
    }, (tsdf_sum, weight_sum, color_sum)


def cuda_integration_test(cpu_arrays) -> dict:
    diagnostics = cuda_diagnostics()
    if not diagnostics.get("cuda_available"):
        return {"passed": None, "skipped": True, "diagnostics": diagnostics}
    origin, dims, depth, conf, rgb, intrinsics = synthetic_inputs()
    nvox = int(np.prod(dims))
    accumulator = TorchTsdfAccumulator(nvox)
    try:
        votes = accumulator.integrate(
            origin,
            dims,
            0.1,
            depth,
            conf,
            rgb,
            intrinsics,
            np.eye(3),
            1.0,
            np.zeros(3),
            0.3,
            0.0,
            257,
            1.0,
            None,
            0.85,
            0.5,
        )
        gpu_arrays = accumulator.to_numpy()
    finally:
        accumulator.release()
    max_errors = [
        float(np.max(np.abs(cpu - gpu)))
        for cpu, gpu in zip(cpu_arrays, gpu_arrays)
    ]
    passed = bool(
        votes == np.count_nonzero(cpu_arrays[1])
        and all(
            np.allclose(cpu, gpu, rtol=2e-4, atol=2e-5)
            for cpu, gpu in zip(cpu_arrays, gpu_arrays)
        )
    )
    return {
        "passed": passed,
        "skipped": False,
        "votes": int(votes),
        "max_abs_errors": max_errors,
        "diagnostics": diagnostics,
    }


def main() -> int:
    sampling = registration_sampling_test()
    components = connected_components_test()
    writable_adapter = writable_numpy_adapter_test()
    cpu, cpu_arrays = cpu_integration_test()
    cuda = cuda_integration_test(cpu_arrays)
    report = {
        "registration_sampling": sampling,
        "connected_components": components,
        "writable_numpy_adapter": writable_adapter,
        "cpu_tsdf": cpu,
        "cuda_tsdf": cuda,
    }
    print(json.dumps(report, indent=2))
    required_passed = (
        sampling["passed"]
        and components["passed"]
        and writable_adapter["passed"]
        and cpu["passed"]
    )
    cuda_passed = cuda["passed"] in (None, True)
    return 0 if required_passed and cuda_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
