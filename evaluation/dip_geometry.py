from __future__ import annotations
import math
from pathlib import Path
import numpy as np

PLY_DTYPE_MAP = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "<i2",
    "int16": "<i2",
    "ushort": "<u2",
    "uint16": "<u2",
    "int": "<i4",
    "int32": "<i4",
    "uint": "<u4",
    "uint32": "<u4",
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
}

def unit(vector: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm < eps:
        raise ValueError(f"Cannot normalize vector: {vector.tolist()}")
    return vector / norm

def read_ply_header(handle) -> tuple[list[str], int]:
    lines: list[str] = []
    while True:
        line = handle.readline()
        if not line:
            raise ValueError("PLY header ended before end_header")
        text = line.decode("ascii", errors="ignore").strip()
        lines.append(text)
        if text == "end_header":
            return lines, handle.tell()

def parse_ply_vertex_layout(header_lines: list[str]) -> tuple[str, int, list[tuple[str, str]]]:
    fmt = ""
    vertex_count = 0
    vertex_props: list[tuple[str, str]] = []
    current = None
    for line in header_lines:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format" and len(parts) >= 2:
            fmt = parts[1]
        elif parts[0] == "element" and len(parts) >= 3:
            current = parts[1]
            if current == "vertex":
                vertex_count = int(parts[2])
        elif parts[0] == "property" and current == "vertex":
            if len(parts) >= 3 and parts[1] != "list":
                vertex_props.append((parts[2], parts[1]))
    if vertex_count <= 0:
        raise ValueError("PLY has no vertex element")
    if not {"x", "y", "z"}.issubset({name for name, _ in vertex_props}):
        raise ValueError("PLY vertex properties must include x, y, z")
    return fmt, vertex_count, vertex_props

def read_ply_points(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        header_lines, data_start = read_ply_header(handle)
        fmt, vertex_count, vertex_props = parse_ply_vertex_layout(header_lines)
        prop_names = [name for name, _ in vertex_props]
        if fmt == "binary_little_endian":
            dtype_fields = []
            for name, typ in vertex_props:
                if typ not in PLY_DTYPE_MAP:
                    raise ValueError(f"Unsupported PLY property type {typ} in {path}")
                dtype_fields.append((name, PLY_DTYPE_MAP[typ]))
            dtype = np.dtype(dtype_fields)
            handle.seek(data_start)
            arr = np.fromfile(handle, dtype=dtype, count=vertex_count)
            return np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
        if fmt == "ascii":
            rows = []
            for _ in range(vertex_count):
                line = handle.readline().decode("ascii", errors="ignore").strip()
                if line:
                    rows.append(line.split())
            idx = {name: i for i, name in enumerate(prop_names)}
            return np.asarray(
                [[float(row[idx["x"]]), float(row[idx["y"]]), float(row[idx["z"]])] for row in rows],
                dtype=np.float64,
            )
    raise ValueError(f"Unsupported PLY format {fmt!r} in {path}")

def pca_plane_with_axes(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    centroid = np.mean(points, axis=0)
    centered = points - centroid
    cov = (centered.T @ centered) / max(len(points) - 1, 1)
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)
    values = values[order]
    vectors = vectors[:, order]
    return centroid, unit(vectors[:, 0]), values, vectors

def bbox_diag(points: np.ndarray) -> float:
    if len(points) == 0:
        return 1e-12
    diag = float(np.linalg.norm(np.nanmax(points, axis=0) - np.nanmin(points, axis=0)))
    return max(diag, 1e-12) if np.isfinite(diag) else 1e-12

def normal_angle_diff_deg(a: np.ndarray, b: np.ndarray) -> float:
    try:
        aa = unit(a)
        bb = unit(b)
    except Exception:
        return float("nan")
    return float(math.degrees(math.acos(float(np.clip(abs(aa @ bb), 0.0, 1.0)))))

def projected_angles(normal: np.ndarray, frame: dict[str, np.ndarray]) -> tuple[float, float]:
    normal = np.asarray(normal, dtype=np.float64)
    if float(normal @ frame["n_box"]) < 0:
        normal = -normal
    n_long = float(normal @ frame["u_long"])
    n_height = float(normal @ frame["n_box"])
    raw = float(np.degrees(np.arctan2(n_long, -n_height)) % 180.0)
    return raw, abs(raw - 90.0)
