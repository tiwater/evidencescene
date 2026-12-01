"""Replay a single open YCB-M target with the registered first-observation selector."""

import argparse
import gzip
import hashlib
import importlib
from importlib.machinery import ModuleSpec
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import types

from PIL import Image


def run(
    repo,
    alternate,
    inputs,
    scene,
    target,
    first,
    arm,
    condition,
    output,
    previously_opened=False,
):
    from evidencescene.tracking import (
        InitializationFallbackBackend,
        MultiviewRgbdBackend,
    )

    bench = repo / "benchmarks/replacements/dense-rgbd-odometry"
    sys.path.insert(0, str(bench))
    import ycbm_validation as driver

    parts = driver.SPLIT["partitions"]
    allowed = (
        parts["opened"] + parts["validation"]
        if previously_opened
        else parts["development"]
    )
    if scene not in allowed or scene in parts["reserved_test"]:
        raise ValueError("recording outside the selected open partition")
    driver.SCENES = [scene]
    env = {
        k: os.environ.pop(k) for k in list(os.environ) if k.startswith("EVIDENCESCENE_")
    }
    selection = []
    first_hash = None
    fallback_loaded = False

    def alternate_factory():
        nonlocal fallback_loaded
        fallback_loaded = True
        os.environ.update(env)
        package = types.ModuleType("es_expanded_sdk")
        package.__path__ = [str(alternate / "evidencescene/tracking")]
        package.__spec__ = ModuleSpec(package.__name__, loader=None, is_package=True)
        sys.modules[package.__name__] = package
        mod = importlib.import_module(package.__name__ + ".multiview_rgbd")
        return mod.MultiviewRgbdBackend(device="cuda")

    def open_tracker(stack, backend):
        if backend != "sdk-cuda":
            raise ValueError("expected CUDA backend")
        primary = MultiviewRgbdBackend(device="cuda")
        owner = (
            InitializationFallbackBackend(primary, alternate_factory)
            if arm == "on"
            else primary
        )
        stack.callback(owner.close)

        class Trace:
            def track_registered(self, frame):
                nonlocal first_hash
                row = owner.track_registered(frame)
                if first_hash is None:
                    first_hash = frame.evidence_hash
                if row["input_evidence_hash"] != frame.evidence_hash:
                    raise ValueError("stale output")
                if arm == "on":
                    choice = row["initialization_choice"]
                    if choice["source_hash"] != first_hash or (
                        selection and selection[0] != choice
                    ):
                        raise ValueError("changed first-view owner or gauge")
                    if not selection:
                        selection.append(choice)
                return row

        return Trace()

    driver.open_tracker = open_tracker
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        source = inputs
        if condition == "drop-first":
            source = tmp / "inputs"
            (source / scene).mkdir(parents=True)
            wanted = f"{first:06d}.depth.png"
            for entry in (inputs / scene).iterdir():
                allowed = re.fullmatch(
                    r"\d{6}\.(?:jpg|seg\.png|depth\.png)", entry.name
                )
                if not (
                    allowed
                    or entry.name in ("_camera_settings.json", "_object_settings.json")
                ):
                    continue
                dest = source / scene / entry.name
                if entry.name == wanted:
                    with Image.open(entry) as im:
                        Image.new("I;16", im.size).save(dest)
                else:
                    dest.symlink_to(entry.resolve())
        driver.run(
            source,
            tmp / "result",
            backend_name="sdk-cuda",
            scene_name=scene,
            target=target,
            measure_resources=True,
        )
        raw = json.loads(
            gzip.decompress(
                (tmp / "result" / scene / (target + ".json.gz")).read_bytes()
            )
        )
        if (
            raw["first_visible"] != first
            or not first_hash
            or (arm == "on" and not selection)
        ):
            raise ValueError("missing or different initial observation")
        raw["first_evidence_sha256"] = first_hash
        raw["initialization_trial"] = dict(
            arm=arm,
            condition=condition,
            alternate_constructed=fallback_loaded,
            choice=selection[0] if selection else None,
        )
        if fallback_loaded:
            folder = (alternate / "evidencescene/tracking").resolve()
            modules = {}
            for name, mod in sys.modules.items():
                if name.startswith("es_expanded_sdk.") and getattr(
                    mod, "__file__", None
                ):
                    p = Path(mod.__file__).resolve()
                    if not p.is_relative_to(folder):
                        raise ValueError(f"alternate module outside pinned SDK {name}")
                    modules[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
            raw["initialization_trial"]["alternate_modules"] = modules
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as local:
            staged = Path(local) / "receipt"
            staged.write_bytes(
                gzip.compress(json.dumps(raw, allow_nan=False).encode(), mtime=0)
            )
            staged.replace(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "alternate", "inputs"):
        p.add_argument(key, type=Path)
    for key in ("scene", "target"):
        p.add_argument(key)
    p.add_argument("first", type=int)
    p.add_argument("arm", choices=("on", "off"))
    p.add_argument("condition", choices=("original", "drop-first"))
    p.add_argument("output", type=Path)
    p.add_argument("--previously-opened", action="store_true")
    run(**vars(p.parse_args()))
