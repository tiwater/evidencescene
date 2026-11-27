"""Illustrate recorded dynamic geometry and the two measured occlusion meshes."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from matplotlib.collections import PolyCollection
from plot_v3_architecture import ROOT, TEAL, MUTED, picture, plt, save, text


def carton_and_cup(ax):
    scene = ROOT / "docs/assets/scene3d"
    meta = json.loads((scene / "scene_meta.json").read_text())
    raw = (scene / "scene_rgb_points.bin").read_bytes()
    frame = next(f for f in meta["frames"] if f["src_frame_index"] == 270)
    transform = np.array(frame["table_from_initial_object"]).reshape(3, 4)
    clouds, colors = [], []
    for name in ("held_carton", "target_cup"):
        desc = meta["rgb_point_clouds"][name]
        n = desc["count"]
        q = np.frombuffer(raw, "<u2", n * 3, desc["pos_byte_offset"]).reshape(-1, 3)
        color = np.frombuffer(raw, "u1", n * 3, desc["col_byte_offset"]).reshape(-1, 3)
        points = desc["pmin"] + q / 65535 * (np.array(desc["pmax"]) - desc["pmin"])
        if name == "held_carton":
            points = points @ transform[:, :3].T + transform[:, 3]
        clouds.append(points)
        colors.append(color / 255)
    x, y, z = np.vstack(clouds).T
    order = np.argsort(y)
    ax.scatter(
        (x + 0.28 * y)[order],
        (-z + 0.22 * y)[order],
        c=np.vstack(colors)[order],
        s=0.48,
        linewidths=0,
        rasterized=True,
    )
    ax.set_aspect("equal")


def render(mesh_dir):
    receipt = json.loads(
        (
            ROOT / "benchmarks/surface_mesh/recorded-persistent-planar-v3-phase0.json"
        ).read_text()
    )
    fig = plt.figure(figsize=(7, 2.42))
    carton_and_cup(picture(fig, [0.008, 0.17, 0.309, 0.635]))
    text(fig, 0.012, 0.91, "Tracked object", 11, weight="bold")
    text(fig, 0.012, 0.102, "Carton and cup · frame 270", 8.2, MUTED)
    subjects = [
        ("baseline_during_occlusion", "Single observation"),
        ("persistent_during_occlusion", "Persistent surface"),
    ]
    planes = []
    for key, title in subjects:
        info = receipt["artifacts"][key]
        mesh = trimesh.load(mesh_dir / info["path"], process=False)
        assert (
            len(mesh.faces) == info["triangles"]
            and len(mesh.vertices) == info["vertices"]
        )
        x, y, z = mesh.vertices.T
        projected = np.column_stack((x - 0.38 * y, 0.54 * y + 0.18 * x + z))
        planes.append((title, info, mesh, projected))
    points = np.vstack([p[-1] for p in planes])
    for i, (title, info, mesh, projected) in enumerate(planes):
        x0 = 0.344 + 0.333 * i
        text(fig, x0, 0.91, title, 11, weight="bold")
        ax = picture(fig, [x0, 0.19, 0.316, 0.585])
        color = mesh.visual.vertex_colors[mesh.faces, :3].mean(axis=1) / 255
        ax.add_collection(
            PolyCollection(
                projected[mesh.faces],
                facecolors=color,
                edgecolors="face",
                linewidths=0.13,
                rasterized=True,
            )
        )
        ax.set_xlim(points[:, 0].min() - 0.005, points[:, 0].max() + 0.005)
        ax.set_ylim(points[:, 1].min() - 0.005, points[:, 1].max() + 0.005)
        ax.set_aspect("equal")
        text(fig, x0, 0.102, f"{info['area_m2']:.3f} m²", 11.5, TEAL, weight="bold")
        text(fig, x0 + 0.13, 0.102, "mesh area", 8.2, MUTED)
    save(fig, "surface-producers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meshes", type=Path)
    render(parser.parse_args().meshes)
