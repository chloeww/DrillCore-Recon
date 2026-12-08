#!/usr/bin/env python3
"""Small ASCII PLY reader/writer shared by the portable pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def read_ply_mesh(path: Path):
    """Read xyz, optional RGB, and triangular faces from an ASCII PLY."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as stream:
        first = stream.readline().strip()
        if first != "ply":
            raise ValueError(f"Not a PLY file: {path}")

        fmt = None
        vertex_count = None
        face_count = 0
        vertex_properties: list[str] = []
        current_element = None
        for raw in stream:
            line = raw.strip()
            if line.startswith("format "):
                fmt = line.split()[1]
            elif line.startswith("element "):
                _, current_element, count = line.split()[:3]
                if current_element == "vertex":
                    vertex_count = int(count)
                elif current_element == "face":
                    face_count = int(count)
            elif line.startswith("property ") and current_element == "vertex":
                vertex_properties.append(line.split()[-1])
            elif line == "end_header":
                break

        if fmt != "ascii":
            raise ValueError(f"Only ASCII PLY is supported, got {fmt!r}: {path}")
        if vertex_count is None:
            raise ValueError(f"PLY has no vertex element: {path}")

        vertex_data = np.loadtxt(stream, dtype=np.float64, max_rows=vertex_count)
        if vertex_count == 0:
            vertex_data = np.empty((0, len(vertex_properties)), dtype=np.float64)
        elif vertex_data.ndim == 1:
            vertex_data = vertex_data[None, :]

        prop_index = {name: i for i, name in enumerate(vertex_properties)}
        missing_xyz = [name for name in ("x", "y", "z") if name not in prop_index]
        if missing_xyz:
            raise ValueError(f"PLY is missing coordinates {missing_xyz}: {path}")
        xyz = vertex_data[:, [prop_index["x"], prop_index["y"], prop_index["z"]]].astype(np.float32)

        color_names = ("red", "green", "blue")
        if all(name in prop_index for name in color_names):
            rgb = np.clip(
                vertex_data[:, [prop_index["red"], prop_index["green"], prop_index["blue"]]],
                0,
                255,
            ).astype(np.uint8)
        else:
            rgb = np.full((len(xyz), 3), 220, dtype=np.uint8)

        faces: list[list[int]] = []
        for _ in range(face_count):
            line = stream.readline()
            if not line:
                raise ValueError(f"Unexpected end of file while reading faces: {path}")
            parts = line.split()
            count = int(parts[0])
            indices = [int(value) for value in parts[1 : 1 + count]]
            if count == 3:
                faces.append(indices)
            elif count > 3:
                for idx in range(1, count - 1):
                    faces.append([indices[0], indices[idx], indices[idx + 1]])

    return xyz, rgb, np.asarray(faces, dtype=np.int64).reshape(-1, 3)


def write_ply_mesh(path: Path, points: np.ndarray, colors: np.ndarray, faces: np.ndarray) -> None:
    """Write an ASCII RGB PLY with optional triangular faces."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    colors = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(points) != len(colors):
        raise ValueError("Point and RGB counts differ")
    if len(faces) and (faces.min() < 0 or faces.max() >= len(points)):
        raise ValueError("Face index is outside the vertex array")

    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("ply\n")
        stream.write("format ascii 1.0\n")
        stream.write(f"element vertex {len(points)}\n")
        stream.write("property float x\nproperty float y\nproperty float z\n")
        stream.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        stream.write(f"element face {len(faces)}\n")
        stream.write("property list uchar int vertex_indices\n")
        stream.write("end_header\n")
        for point, color in zip(points, colors):
            stream.write(
                f"{point[0]:.8g} {point[1]:.8g} {point[2]:.8g} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )
        for face in faces:
            stream.write(f"3 {int(face[0])} {int(face[1])} {int(face[2])}\n")


def write_ply_points(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    """Write the canonical inspection RGB point-cloud format.

    This intentionally has no face element in the header.  The seven-decimal
    coordinate formatting matches the established global_crack_surface_rgb
    artifact contract.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    colors = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    if len(points) != len(colors):
        raise ValueError("Point and RGB counts differ")

    with path.open("w", encoding="utf-8") as stream:
        stream.write("ply\n")
        stream.write("format ascii 1.0\n")
        stream.write(f"element vertex {len(points)}\n")
        stream.write("property float x\nproperty float y\nproperty float z\n")
        stream.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        stream.write("end_header\n")
        for point, color in zip(points, colors):
            stream.write(
                f"{point[0]:.7f} {point[1]:.7f} {point[2]:.7f} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )
