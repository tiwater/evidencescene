"""Use the frozen RGB-D scene solver to propose a physically verified handoff offset."""

import hashlib
import importlib
import json
import subprocess
import sys
import types
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from initialization_handoff import center
from live_gauge_handoff import SDK


def solver(repo):
    if (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()
        != SDK
    ):
        raise ValueError("wrong scene solver")
    subprocess.run(
        ["git", "diff", "--exit-code", "HEAD", "--", "evidencescene/tracking"],
        cwd=repo,
        check=True,
    )
    package = types.ModuleType("frozen_scene_gauge")
    package.__path__ = [str(repo / "evidencescene/tracking")]
    sys.modules[package.__name__] = package
    return importlib.import_module(
        package.__name__ + "._scene_motion_link"
    ).SceneMotionLink


def scene_proposal(
    folder, obj, primary, alternate, dec, *, condition, link_type, load_image
):
    cam = json.loads((folder / "_camera_settings.json").read_bytes())[
        "camera_settings"
    ][0]["intrinsic_settings"]
    k = np.array(
        [[cam["fx"], cam.get("s", 0), cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1]]
    )
    (oid,) = [
        x["segmentation_class_id"]
        for x in json.loads((folder / "_object_settings.json").read_bytes())[
            "exported_objects"
        ]
        if x["class"] == obj
    ]
    first = alternate["first_visible"]

    def frame(i):
        rgb, gray, mask, _ = load_image(folder, i, oid)
        with Image.open(folder / f"{i:06d}.depth.png") as im:
            depth = np.rint(np.asarray(im, dtype=float) / 10).astype(np.uint16)
        if i == first and condition == "drop-first":
            depth.fill(0)
        h = hashlib.sha256()
        for a in (rgb, depth, mask):
            h.update(a)
        return SimpleNamespace(
            color_rgb=rgb,
            depth_mm=depth,
            mask=mask,
            intrinsics=k,
            evidence_hash=h.hexdigest(),
        ), gray

    initial, _ = frame(first)
    model = link_type(initial)
    base = np.array(alternate["poses"][first])
    original = np.array(dec["offset"])
    trial = None
    evidence = []
    evaluated = []
    for w in dec["witness"]:
        i = w["frame"]
        obs, gray = frame(i)
        cv2.setRNGSeed(0)
        bg = model.estimate_background(obs)
        row = dict(frame=i, background_verified=bg is not None)
        evidence.append(row)
        if bg is None:
            continue
        linked = model.link_target(obs, bg)
        row["target_verified"] = linked is not None
        if linked is None:
            continue
        now, report = linked
        arm = np.array(primary["poses"][i])
        row["support"] = report
        ordinary = model.verify_target(
            gray,
            obs.mask.astype(np.uint8),
            obs.depth_mm,
            base @ np.linalg.inv(arm @ original),
        )
        row["original_verified"] = ordinary is not None
        if trial is None:
            trial = np.linalg.solve(arm, now @ base)
            continue
        point = center(folder, i, oid, k)
        residual = (arm @ trial) @ np.linalg.inv(now @ base)
        if point is None:
            raise ValueError("missing range in registered witness")
        deg = float(
            np.degrees(np.arccos(np.clip((np.trace(residual[:3, :3]) - 1) / 2, -1, 1)))
        )
        mm = float(
            1000 * np.linalg.norm(residual[:3, :3] @ point + residual[:3, 3] - point)
        )
        row.update(degrees=deg, center_mm=mm)
        evaluated.append(row)
    accept = (
        len(evaluated) >= 3
        and all(r["degrees"] <= 3 and r["center_mm"] <= 8 for r in evaluated)
        and sum(not r["original_verified"] for r in evaluated) >= 3
    )
    return dict(
        verification=dec["frame"],
        offset=trial.tolist() if accept else None,
        observations=evidence,
    )
