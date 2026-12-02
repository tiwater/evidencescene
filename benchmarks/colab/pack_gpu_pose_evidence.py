"""Pack the opened GPU pose comparison for the companion evidence notebook."""

import argparse
import io
import json
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

REVISION = "b5efdcb3c76a12d1ad5c38da6d5ce714b22abbe8"
BENCH = Path("benchmarks/replacements/dense-rgbd-odometry")
RECEIPTS = BENCH / "receipts/anchor-drift-development"


def pack(repo, dest):
    dex = RECEIPTS / "dex-development"
    summary = dex / "pairs-e88bf9c-six-cohort-aggregate.json"
    record = subprocess.check_output(
        ["git", "-C", repo, "show", f"{REVISION}:{summary}"]
    )
    paths = {
        summary,
        *(
            BENCH / name
            for name in (
                "cache_dex_s0.py",
                "publication_comparison.py",
                "compare_dex_development_accuracy.py",
                "summarize_open_dex_cohorts.py",
            )
        ),
    }
    for source in json.loads(record)["sources"]:
        for name in (
            "summary.json",
            "candidate-tracks.tar.gz",
            "archived-native-accuracy.json",
            "revisions.json",
        ):
            paths.add(dex / source["sdk"] / name)
        for name in ("paired-tracks.tar.gz", "rows.json"):
            paths.add(dex / source["native"] / name)
    speed = RECEIPTS / "matched-t4/oriented-pair-search"
    paths.update([speed / "stream-results.json", speed / "raw-trials.tar.gz"])
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / "evidence.tar"
        with tarfile.open(staged, "w", format=tarfile.USTAR_FORMAT) as archive:
            for path in sorted(paths):
                blob = subprocess.check_output(
                    ["git", "-C", repo, "show", f"{REVISION}:{path.as_posix()}"]
                )
                member = tarfile.TarInfo(path.as_posix())
                member.size = len(blob)
                archive.addfile(member, io.BytesIO(blob))
        digest = sha256(staged.read_bytes()).hexdigest()
        staged.replace(dest)
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(pack(Path(__file__).resolve().parents[2], args.output), args.output)
