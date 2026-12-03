"""Build the project-page camera crop and solid model from the archived SDK result."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

EXAMPLE = Path(__file__).resolve().parents[1] / "docs/assets/examples/red-cylinder"


def cylinder(primitive):
    angles = np.arange(64) * (2 * np.pi / 64)
    xy = primitive["radius_m"] * np.column_stack((np.cos(angles), np.sin(angles)))
    vertices = np.concatenate([np.column_stack((xy, np.full(len(xy), primitive[key])))
                               for key in ("z_min_m", "z_max_m")])
    n = len(xy)
    faces = [[i, (i + 1) % n, (i + 1) % n + n, i + n] for i in range(n)]
    faces.extend([list(reversed(range(n))), list(range(n, 2 * n))])
    return vertices, faces


def render_model(vertices, faces, color):
    # Orthographic projection of the same world-frame polygons written to the OBJ.
    right = np.array([.8, .6, 0.])
    eye = np.array([.6, -.8, .48])
    eye /= np.linalg.norm(eye)
    up = np.cross(eye, right)
    xy = np.column_stack((vertices @ right, -vertices @ up))
    xy -= (xy.max(axis=0) + xy.min(axis=0)) / 2
    xy = xy * (480 / np.ptp(xy, axis=0)[1]) + [400, 310]
    image = Image.new("RGB", (800, 620), (235, 241, 240))
    pen = ImageDraw.Draw(image)
    light = np.array([-.12, -.72, .68])
    for face in sorted(faces, key=lambda f: np.mean(vertices[f] @ eye)):
        a, b, c = vertices[face[:3]]
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal)
        shade = .68 + .55 * max(0., normal @ light)
        rgb = tuple(np.clip(255 * np.array(color) * shade, 0, 255).astype(int))
        pen.polygon([tuple(point) for point in xy[face]], fill=rgb)
    image.resize((400, 310), Image.Resampling.LANCZOS).save(EXAMPLE / "model.webp", lossless=True)


def main():
    record = json.loads((EXAMPLE / "state.json").read_text())
    capture = EXAMPLE / record["capture"]["input"]
    if hashlib.sha256(capture.read_bytes()).hexdigest() != record["capture"]["sha256"]:
        raise ValueError("The archived object and input capture differ")
    entity = record["entity"]
    primitive = entity["measured_primitive"]
    vertices, faces = cylinder(primitive)
    transform = np.array(entity["scene_from_entity"])
    world = vertices @ transform[:3, :3].T + transform[:3, 3]
    snap = record["snapshot"]
    with (EXAMPLE / "model.obj").open("w") as obj:
        print("# Frame", snap["frame_id"], "· metres", file=obj)
        print("# Cursor", json.dumps(snap["cursor"]), file=obj)
        print("# Geometry", json.dumps(entity["geometry_ref"]), file=obj)
        print("# Observation", entity["observation_id"], file=obj)
        print("o", entity["entity_id"], file=obj)
        for point in world:
            print("v", *(f"{x:.8f}" for x in point), file=obj)
        for face in faces:
            print("f", *(i + 1 for i in face), file=obj)
    render_model(world, faces, primitive["mean_rgb"])
    with np.load(capture, allow_pickle=False) as inputs:
        camera = Image.fromarray(inputs["wrist_rgb_u8"])
        # Fixed crop of this archived 800 x 450 observation. The original is in rgbd.npz.
        camera.crop((110, 140, 510, 450)).save(EXAMPLE / "wrist.webp", quality=92)


if __name__ == "__main__":
    main()
