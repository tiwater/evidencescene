"""Publish a reproducible, verified download for one complete T4 mask condition."""

import argparse
import json
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from summarize_cloud_suite import ARMS, summarize


def package(source, mode, output):
    summary = summarize(source / mode, mode)
    scorecard = source / f"{mode}-summary.json"
    if summary != json.loads(scorecard.read_bytes()):
        raise ValueError("archived summary differs from the verified trajectories")
    files = [source / "README.md", scorecard]
    environment = source.parent / "colab-cracker"
    for name in ("environment.json", "native.sha256", "nvcc.txt"):
        files.append(environment / name)
    for name in sorted(summary["per_sequence"]):
        folder = source / mode / name
        files.append(folder / "paired-score.json")
        files.extend(folder / f"{arm}-poses.json.gz" for arm in ARMS)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "receipts.zip"
        with ZipFile(path, "w") as archive:
            for file in files:
                name = file.relative_to(source) if file.is_relative_to(source) else Path("environment") / file.name
                archive.writestr(ZipInfo(name.as_posix()), file.read_bytes(), compress_type=ZIP_DEFLATED)
        path.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reference", "generated"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package(Path(__file__).parent / "receipts/colab-ycb-suite", args.mode, args.output)
