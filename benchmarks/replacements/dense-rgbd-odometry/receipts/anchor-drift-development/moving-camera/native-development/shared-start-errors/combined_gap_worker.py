"""Exercise the normal composed SDK through an isolated, registered benchmark worker."""

import gzip
import hashlib
import importlib
from importlib.machinery import ModuleSpec
import json
import os
from pathlib import Path
import sys
import types


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(repo, alternate, packet, target, output, kind="dex", scene=None):
    import evidencescene.tracking as tracking
    import replay_dex_observations as dex
    import ycbm_validation as moving

    env = {
        k: os.environ.pop(k) for k in list(os.environ) if k.startswith("EVIDENCESCENE_")
    }
    weights = Path(env["EVIDENCESCENE_OCCLUSION_FLOW_WEIGHTS"])
    choice = []
    gaps = []
    transitions = []
    used = False

    def alternate_factory():
        nonlocal used
        used = True
        os.environ.update(env)
        pkg = types.ModuleType("expanded_gap_worker")
        pkg.__path__ = [str(alternate / "evidencescene/tracking")]
        pkg.__spec__ = ModuleSpec(pkg.__name__, loader=None, is_package=True)
        sys.modules[pkg.__name__] = pkg
        mod = importlib.import_module(pkg.__name__ + ".multiview_rgbd")
        return mod.MultiviewRgbdBackend(device="cuda")

    def open_tracker(stack, name):
        if name != "sdk-cuda":
            raise ValueError("expected SDK")
        primary = tracking.MultiviewRgbdBackend(device="cuda")
        init = tracking.InitializationFallbackBackend(
            primary, alternate_factory, measured_handoff=True
        )
        owner = tracking.MeasuredGapRecoveryBackend(init, flow_weights=weights)
        stack.callback(owner.close)

        class Logged:
            def track_registered(self, frame):
                r = owner.track_registered(frame)
                decision = r["initialization_choice"]
                if not choice:
                    choice.append(decision)
                if (
                    decision != choice[0]
                    or r["input_evidence_hash"] != frame.evidence_hash
                ):
                    raise ValueError("changed first view or stale observation")
                if report := r.get("gap_bearing_evidence"):
                    rows = {
                        x["backend_frame_id"]: x
                        for x in r["retained_pose_snapshot"]["observations"]
                    }
                    if (
                        rows[f"{report['source_frame']:06d}"]["input_evidence_hash"]
                        != report["source_hash"]
                        or rows[r["backend_frame_id"]]["camera_from_object"]
                        != r["camera_from_object"]
                        or report["target_hash"] != frame.evidence_hash
                    ):
                        raise ValueError("missing matching source or current pose")
                    gaps.append(dict(frame=r["output_index"], **report))
                if r.get("measured_gauge_handoff") and not transitions:
                    transitions.append(r["measured_gauge_handoff"])
                return r

        return Logged()

    if kind == "dex":
        dex.open_tracker = open_tracker
        dex.run(packet, "sdk-cuda", int(target), output)
    else:
        allowed = (
            moving.SPLIT["partitions"]["opened"]
            + moving.SPLIT["partitions"]["validation"]
        )
        if scene not in allowed:
            raise ValueError("scene outside opened transfer panel")
        moving.SCENES = [scene]
        moving.open_tracker = open_tracker
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            moving.run(
                packet, Path(tmp), "sdk-cuda", scene, target, measure_resources=True
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes((Path(tmp) / scene / (target + ".json.gz")).read_bytes())
    raw = json.loads(gzip.decompress(output.read_bytes()))
    extra = {}
    if used:
        folder = (alternate / "evidencescene/tracking").resolve()
        for mod in tuple(sys.modules.values()):
            f = getattr(mod, "__file__", None)
            if f and Path(f).parent.resolve() == folder and f.endswith(".py"):
                extra[Path(f).name] = digest(Path(f))
        assets = [Path(env["EVIDENCESCENE_GRASP_HAND_MODEL"]), weights]
        assets.extend(
            Path(env["EVIDENCESCENE_BOOTSTRAP_MODEL"]) / n
            for n in ("model.safetensors", "config.json", "preprocessor_config.json")
        )
        extra["assets"] = {f.name: digest(f) for f in assets}
    raw["composed_sdk"] = dict(
        choice=choice[0],
        alternate_loaded=used,
        alternate_sources=extra,
        weights_sha256=digest(weights),
        gaps=gaps,
        handoff=transitions,
    )
    output.write_bytes(
        gzip.compress(json.dumps(raw, allow_nan=False).encode(), mtime=0)
    )


if __name__ == "__main__":
    repo, alternate, packet = map(Path, sys.argv[1:4])
    target = sys.argv[4]
    output = Path(sys.argv[5])
    run(repo, alternate, packet, target, output, *sys.argv[6:])
