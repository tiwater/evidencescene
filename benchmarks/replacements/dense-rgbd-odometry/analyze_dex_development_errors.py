"""Separate common-pose error and missing-pose error in a local SDK versus archived native comparison."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from analyze_dex_paired_coverage import analyze


def key(row):
    return tuple(row[field] for field in ("subject", "session", "camera", "target"))


def analyze_development(data, sdk, native):
    local = {key(row): row for row in json.loads((sdk / "summary.json").read_text())["rows"]}
    native_rows = json.loads((native / "rows.json").read_text())
    comparison = json.loads((sdk / "archived-native-accuracy.json").read_text())
    if len(native_rows) != len(local) or comparison["native_receipt"] != native.name:
        raise ValueError("inconsistent native comparison")
    with TemporaryDirectory() as folder:
        folder = Path(folder)
        summary = {name: {"paired": comparison[name]} for name in ("all", "grasped")}
        (folder / "summary.json").write_text(json.dumps(summary))
        with (tarfile.open(sdk / "candidate-tracks.tar.gz") as a,
              tarfile.open(native / "paired-tracks.tar.gz") as b,
              tarfile.open(folder / "paired-tracks.tar.gz", "w:gz") as dest):
            for row in native_rows:
                subject, session, camera, obj = key(row)
                sdk_row = local.pop(key(row))["candidate"]
                entry = f"{subject}--{session}--{camera}/{obj}.json.gz"
                x = a.extractfile(f"{subject}/{session}/{camera}/{obj}.json.gz").read()
                y = b.extractfile("results/control/" + entry).read()
                row["trajectory_sha256"]["sdk-cuda"] = sdk_row["trajectory_sha256"]
                row["sdk-cuda"] = {k: sdk_row[k] for k in ("auc", "denominator", "published", "over90")}
                observations = [json.loads(gzip.decompress(blob))["decoded_inputs_sha256"] for blob in (x, y)]
                if observations[0] != observations[1]:
                    raise ValueError(f"input differs at {entry}")
                for arm, backend, raw in (("control", "bundletrack", y), ("candidate", "sdk-cuda", x)):
                    if hashlib.sha256(raw).hexdigest() != row["trajectory_sha256"][backend]:
                        raise ValueError(f"trajectory differs at {arm}/{entry}")
                    info = tarfile.TarInfo(f"results/{arm}/{entry}")
                    info.size = len(raw)
                    dest.addfile(info, io.BytesIO(raw))
        (folder / "rows.json").write_text(json.dumps(native_rows))
        return analyze(data, folder, geometry=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "sdk", "native", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    results = analyze_development(args.data, args.sdk, args.native)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
