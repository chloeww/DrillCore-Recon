"""Generate analytic depth maps, colours and pixel-linked sparse observations for two windows."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def generate(root):
    root.mkdir(parents=True, exist_ok=False)
    model = root / "model"
    images = root / "images"
    model.mkdir()
    images.mkdir()
    width, height = 144, 96
    y, x = np.indices((height, width))
    depth = (2.0 + 0.05 * np.cos(x / 11) + 0.012 * np.sin(y / 4)).astype("float32")
    k = np.array([[160., 0., 72.], [0., 160., 48.], [0., 0., 1.]])
    points = np.stack(((x-72)*depth/160, (y-48)*depth/160, depth), axis=-1)
    rgb = np.stack((80 + x % 91, 50 + y % 67, 70 + (x+y) % 71), axis=-1).astype("uint8")
    confidence = np.ones_like(depth)
    names = [f"view{i}.png" for i in range(4)]
    for name in names:
        Image.fromarray(rgb).save(images / name)
    (model / "cameras.txt").write_text("1 PINHOLE 144 96 160 160 72 48\n")
    tracks, xyz = [], []
    for j in range(6, height-6, 4):
        for i in range(6, width-6, 4):
            pid = len(xyz) + 1
            tracks.extend((str(i), str(j), str(pid)))
            coords = " ".join(map(str, points[j, i]))
            track = " ".join(f"{v} {pid-1}" for v in range(1,5))
            xyz.append(f"{pid} {coords} 100 100 100 0 {track}")
    (model / "points3D.txt").write_text("\n".join(xyz) + "\n")
    poses = [f"{v} 1 0 0 0 0 0 0 1 {name}\n{' '.join(tracks)}" for v,name in enumerate(names,1)]
    (model / "images.txt").write_text("\n".join(poses) + "\n")
    export = root / "predictions"
    for idx in range(2):
        wid = f"window_{idx}"
        anchor = export / "vggt_anchor" / wid
        dense = export / "vggt_dense" / wid
        anchor.mkdir(parents=True)
        dense.mkdir(parents=True)
        np.save(anchor / "anchor_points.npy", points.astype("float32"))
        np.save(anchor / "anchor_conf.npy", confidence)
        Image.fromarray(rgb).save(anchor / "anchor_rgb.png")
        views = []
        for local, name in enumerate(names[idx:idx+3]):
            views.append(dict(local_view_index=local, image_name=name))
            prefix = f"view_{local:02d}"
            for key, array in (("conf", confidence), ("depth", depth), ("intrinsics", k)):
                np.save(dense / f"{prefix}_{key}.npy", array)
            Image.fromarray(rgb).save(dense / f"{prefix}_rgb.png")
        (dense / "dense_meta.json").write_text(json.dumps({"views": views}))
        with (dense / "dense_views_manifest.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=views[0])
            writer.writeheader()
            writer.writerows(views)
    (export / "windows.csv").write_text("window_id,window_index,anchor_image\nwindow_0,0,view1.png\nwindow_1,1,view2.png\n")
    config = dict(inputs=dict(vggt_export_dir="predictions", colmap_model_dir="model", image_dir="images"),
                  output_dir="result", quality=dict(voxel_size=0.015, truncation=0.03, denoise="light"),
                  compute=dict(device="cpu"), advanced_parameters=dict(
                      registration=dict(uniform_grid_size=48, dense_stride=1), inspection_surface=dict(grid_size=48, mesh_min_component_cells=6)))
    (root / "scene.json").write_text(json.dumps(config, indent=2))
    models = [
        dict(name="RGB", path="result/global_crack_surface_rgb/global_crack_surface_rgb_vertices.ply", representation="points"),
        dict(name="TSDF", path="result/tsdf_optimized_rgb/tsdf_optimized_rgb_mesh.ply", representation="mesh"),
    ]
    evaluation = dict(output_dir="evaluation", device="cpu", grid_px=24, max_image_side=1024,
                      scenes=[dict(name="analytic", image_dir="images", colmap_model="model",
                                   images=names, roi=dict(type="full"), models=models)])
    (root / "evaluation.json").write_text(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_directory", type=Path)
    generate(parser.parse_args().new_directory)


