"""Reconstruct per-frame publication and physical-error groups for the opened sixth cohort."""

import argparse
import io
import json
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from analyze_dex_paired_coverage import analyze


def assess(data, native):
    report = json.loads((HERE / "archived-native-accuracy.json").read_bytes())
    native_rows = json.loads((native / "rows.json").read_bytes())
    local_rows = json.loads((HERE / "summary.json").read_bytes())["rows"]

    def key(row):
        return tuple(row[k] for k in ("subject", "session", "camera", "target"))

    local = {key(row): row for row in local_rows}
    rows = []
    with TemporaryDirectory() as tmp:
        staging = Path(tmp)
        with (
            tarfile.open(HERE / "candidate-tracks.tar.gz") as sdk,
            tarfile.open(native / "paired-tracks.tar.gz") as previous,
            tarfile.open(staging / "paired-tracks.tar.gz", "w:gz") as pair,
        ):
            for ref in native_rows:
                subject, scene, camera, target = key(ref)
                row = local.pop(key(ref))
                base = f"{subject}--{scene}--{camera}/{target}.json.gz"
                for tag, blob in (
                    ("control", previous.extractfile("results/control/" + base).read()),
                    (
                        "candidate",
                        sdk.extractfile(
                            f"{subject}/{scene}/{camera}/{target}.json.gz"
                        ).read(),
                    ),
                ):
                    info = tarfile.TarInfo(f"results/{tag}/{base}")
                    info.size = len(blob)
                    pair.addfile(info, io.BytesIO(blob))
                record = {
                    k: ref[k]
                    for k in (
                        "subject",
                        "session",
                        "camera",
                        "target",
                        "grasp_target",
                        "model_sha256",
                        "status",
                        "bundletrack",
                    )
                }
                record["sdk-cuda"] = row["candidate"]
                record["trajectory_sha256"] = {
                    "sdk-cuda": row["candidate"]["trajectory_sha256"],
                    "bundletrack": ref["trajectory_sha256"]["bundletrack"],
                }
                rows.append(record)
        if local or len(rows) != 32:
            raise ValueError("incomplete opened cohort")
        (staging / "rows.json").write_text(json.dumps(rows))
        (staging / "summary.json").write_text(
            json.dumps({s: {"paired": report[s]} for s in ("all", "grasped")})
        )
        return analyze(data, staging, geometry=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development_inputs", type=Path)
    parser.add_argument("archived_native", type=Path)
    args = parser.parse_args()
    (HERE / "coverage.json").write_text(
        json.dumps(
            assess(args.development_inputs, args.archived_native),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
