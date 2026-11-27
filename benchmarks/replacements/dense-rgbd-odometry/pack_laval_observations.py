"""Build an observation-only Laval archive and bind its decoded frames to the SDK control."""

import argparse
import hashlib
import io
import json
import tarfile
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZipInfo
from qualify import default_paths
from suite_common import open_laval_observations


def write_member(archive, name, stream, size):
    info = tarfile.TarInfo(name)
    info.size = size
    archive.addfile(info, stream)


def add_file(archive, name, path):
    with path.open("rb") as stream:
        write_member(archive, name, stream, path.stat().st_size)


def add_json(archive, name, value):
    raw = json.dumps(value, allow_nan=False).encode()
    write_member(archive, name, io.BytesIO(raw), len(raw))


def pack(scene, out):
    source = default_paths()["laval_root"] / scene
    frames, k = open_laval_observations(source)
    original = hashlib.sha256(k.tobytes())
    expected = json.loads(
        (
            Path(__file__).parent
            / "receipts/sdk-cuda-edges/laval"
            / scene
            / "score.json"
        ).read_bytes()
    )
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pending = Path(temp) / out.name
        records = []
        with tarfile.open(pending, "w") as tar:
            add_json(
                tar,
                scene + "/sample/camera.json",
                dict(focalX=k[0, 0], focalY=k[1, 1], centerX=k[0, 2], centerY=k[1, 2]),
            )
            for i, frame in enumerate(frames):
                for field in ("rgb", "depth_mm", "mask"):
                    original.update(frame[field])
                add_file(tar, f"{scene}/sample/{i}.png", source / "sample" / f"{i}.png")
                rec = frames.records[i]
                if rec["status"] == "available" and rec.get("mask_artifact"):
                    # Exclude all sidecar fields except the two consumed arrays.
                    dest = f"{i}.npz"
                    buf = io.BytesIO()
                    with (
                        ZipFile(source / "sam-owner" / rec["mask_artifact"]) as old,
                        ZipFile(buf, "w") as new,
                    ):
                        for name in ("depth_mm.npy", "mask.npy"):
                            new.writestr(
                                ZipInfo(name),
                                old.read(name),
                                compress_type=old.getinfo(name).compress_type,
                            )
                    size = buf.tell()
                    buf.seek(0)
                    write_member(tar, f"{scene}/sam-owner/{dest}", buf, size)
                    records.append(dict(status="available", mask_artifact=dest))
                else:
                    add_file(
                        tar, f"{scene}/sample/{i}d.png", source / "sample" / f"{i}d.png"
                    )
                    records.append(dict(status=rec["status"]))
            add_json(tar, scene + "/sam-owner/results.json", dict(records=records))
        if (
            original.hexdigest() != expected["decoded_inputs_sha256"]
            or len(records) != expected["candidate"]["denominator"] + 1
        ):
            raise ValueError("Laval observations differ from the registered control")
        pending.replace(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", choices=("clock-hard", "clock-full", "cookiejar"))
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pack(args.scene, args.output)
