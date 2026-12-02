"""Check an installed wheel against frozen SDK sources and an opened GPU trajectory."""

import argparse
import gzip
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

import evidencescene
from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from evidencescene.tracking.object_centric_observation_session import (
    ObjectCentricObservationSession,
)


class SuppliedMasks:
    """Pass the registered benchmark mask through the session's mask-provider API."""

    def __init__(self):
        self.last_diagnostic = {}

    def advance(self, frame, *, initialize):
        return frame

    def close(self):
        pass


def verify_sources(repo, revision, wheel, site):
    if not Path(evidencescene.__file__).resolve().is_relative_to(site.resolve()):
        raise ValueError("SDK was imported from outside the supplied installation")
    git = ["git", "-C", str(repo)]
    names = subprocess.check_output(
        [*git, "ls-tree", "-r", "--name-only", revision, "evidencescene"], text=True
    ).splitlines()
    with ZipFile(wheel) as archive:
        modules = {name for name in names if name.endswith(".py")}
        if modules != {
            n
            for n in archive.namelist()
            if n.startswith("evidencescene/") and n.endswith(".py")
        }:
            raise ValueError("wheel Python module roster differs from the SDK")
        for name in sorted(modules):
            src = subprocess.check_output([*git, "show", f"{revision}:{name}"])
            if archive.read(name) != src or (site / name).read_bytes() != src:
                raise ValueError(f"installed source differs from revision for {name}")
    return len(modules)


def decoded(archive, name, flags):
    result = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), flags)
    if result is None:
        raise ValueError(f"invalid image {name}")
    return result


def verify_session(packet, reference):
    digest = hashlib.sha256(packet.read_bytes()).hexdigest()
    if digest != reference["archive_sha256"]:
        raise ValueError("different observation packet")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    target = reference["target"]
    published = 0
    with (
        ZipFile(packet) as data,
        ObjectCentricObservationSession(masks=SuppliedMasks()) as session,
    ):
        tracker = session.poses
        if tracker.registration_device != "cuda" or any(
            x is None
            for x in (
                tracker._bootstrap,
                tracker._motion_hypotheses,
                tracker._grasp_support,
            )
        ):
            raise ValueError(
                "session did not select the configured CUDA tracker and models"
            )
        info = json.loads(data.read("camera.json"))
        k = np.array(info["intrinsics"], dtype=np.float64)
        sequence = hashlib.sha256(k.tobytes())
        if len(reference["poses"]) != info["frames"]:
            raise ValueError("reference trajectory length differs from input")
        for i, expected in enumerate(reference["poses"]):
            stem = f"{i:06d}"
            rgb = cv2.cvtColor(
                decoded(data, f"rgb/{stem}.jpg", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB
            )
            depth = decoded(data, f"depth/{stem}.png", cv2.IMREAD_UNCHANGED)
            mask = decoded(data, f"seg/{stem}.png", cv2.IMREAD_UNCHANGED) == target
            identity = hashlib.sha256(stem.encode())
            for grid in (rgb, depth, mask):
                identity.update(grid)
            sequence.update(identity.digest())
            ts = 1_000_000_000 + i * 33_333_333
            frame = RegisteredBundleTrackInput(
                ("dexycb", digest, "cam", "epoch", "color", "rgbd", target),
                ts,
                ts,
                rgb,
                depth,
                mask,
                k,
                identity.hexdigest(),
            )
            pose = session.advance(frame, initialize=(i == 0))["camera_from_object"]
            if (pose is None) != (expected is None) or (
                expected is not None
                and np.array(pose, dtype="<f8").tobytes()
                != np.array(expected, dtype="<f8").tobytes()
            ):
                raise ValueError(f"installed session trajectory differs at frame {i}")
            published += pose is not None
    if sequence.hexdigest() != reference["decoded_inputs_sha256"]:
        raise ValueError("decoded observation grids differ")
    return {
        "frames": info["frames"],
        "published": published,
        "abstained": info["frames"] - published,
        "decoded_inputs_sha256": sequence.hexdigest(),
        "packet_sha256": digest,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("repo", "wheel", "site", "packet", "tracks"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("revision")
    parser.add_argument("member")
    args = parser.parse_args()
    count = verify_sources(args.repo, args.revision, args.wheel, args.site)
    with tarfile.open(args.tracks, "r:gz") as archive:
        blob = archive.extractfile(args.member).read()
    result = verify_session(args.packet, json.loads(gzip.decompress(blob)))
    print(
        json.dumps(
            dict(
                sdk_revision=args.revision,
                wheel=args.wheel.name,
                wheel_sha256=hashlib.sha256(args.wheel.read_bytes()).hexdigest(),
                verified_python_modules=count,
                entry_point="ObjectCentricObservationSession.advance",
                mask_provider="registered segmentation supplied by the benchmark",
                target_member=args.member,
                reference_trajectory_sha256=hashlib.sha256(blob).hexdigest(),
                **result,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
