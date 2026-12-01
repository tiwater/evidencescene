"""Run the pinned offline scorers after every registered pair clears the collection audit."""

import argparse
import gzip
import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from collect_colab import BENCH, HERE, REPO, full_audit
from publication_pair import checksum

SCORER_REVISION = "fffe570ec05736fa3c838023969df125727233d5"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "score"
        staged.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        staged.replace(path)


def extract_models(source, output, names):
    wanted = set(names)
    with tarfile.open(source, "r|gz") as archive:
        for item in archive:
            path = Path(item.name)
            if (
                not item.isfile()
                or path.name != "points.xyz"
                or path.parent.name not in wanted
            ):
                continue
            name = path.parent.name
            model = output / name / path.name
            model.parent.mkdir(parents=True, exist_ok=True)
            model.write_bytes(archive.extractfile(item).read())
            wanted.remove(name)
            if not wanted:
                return
    raise ValueError(f"missing original models {sorted(wanted)}")


def evaluate(args):
    roster = gzip.decompress((HERE / "observations.json.gz").read_bytes())
    lockfile = HERE / "workers.json"
    if (
        hashlib.sha256(roster).hexdigest()
        != "6e9fca2b2e3f9a03b5b0097900fb823ae95ff2b019d596bec3aea7a57c32f60c"
        or checksum(lockfile)
        != "fadf055617b629661cf1a796a519ee0127bc54a21df0732210c98e09a1d3f234"
    ):
        raise ValueError("frozen roster or worker lock changed")
    clips = json.loads(roster)["clips"]
    lock = json.loads(lockfile.read_bytes())
    full_audit(clips, lock, args.pairs)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as tmp:
        work = Path(tmp)
        bench = BENCH.relative_to(REPO)
        source = subprocess.check_output(
            [
                "git",
                "-C",
                str(REPO),
                "archive",
                SCORER_REVISION,
                str(bench / "*.py"),
                str(bench / "receipts/ycbm-scene-split.json"),
                "benchmarks/competitors/2026-11-21-public-suite/*.py",
                "evidencescene",
            ]
        )
        with tarfile.open(fileobj=io.BytesIO(source)) as tree:
            tree.extractall(work / "src", filter="data")
        frozen = work / "src" / bench
        sys.path.insert(0, str(frozen))
        from score_dex_pair import MODELS, score_pair
        from summarize_dex_s0 import summarize as summarize_dex
        from summarize_ycbm_reserved import summarize as summarize_ycb

        extract_models(
            args.dex_original / "models-complete.tar.gz", work / "models", MODELS
        )
        plan = {}
        dex_rows = args.output / "dex-s0-rows"
        moving = args.output / "ycb-m"
        for clip in clips:
            key = clip["sha256"]
            for target in clip["targets"]:
                with tarfile.open(args.pairs / f"{key}-{target}.tar") as packet:
                    blobs = {
                        arm: packet.extractfile(arm + ".json.gz").read()
                        for arm in ("sdk-cuda", "bundletrack")
                    }
                    receipt = json.load(packet.extractfile("pair.json"))
                if clip["dataset"] == "ycb-m":
                    plan[clip["session"]] = clip["targets"]
                    for arm, tag in (
                        ("sdk-cuda", "candidate"),
                        ("bundletrack", "control"),
                    ):
                        path = moving / tag / clip["session"] / (target + ".json.gz")
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(blobs[arm])
                    continue
                subject, session, camera = (
                    clip[k] for k in ("subject", "session", "camera")
                )
                rowfile = dex_rows / subject / session / camera / f"{target}.json"
                files = []
                for arm, blob in blobs.items():
                    if hashlib.sha256(blob).hexdigest() != receipt["raw_sha256"][arm]:
                        raise ValueError("trajectory checksum mismatch during scoring")
                    path = work / (arm + ".json.gz")
                    path.write_bytes(blob)
                    files.append(path)
                row = score_pair(
                    args.dex_shards / subject / (session + ".tar"),
                    args.dex_original / "calibration.tar.gz",
                    camera,
                    work / "models",
                    files,
                    "bundletrack",
                )
                save(rowfile, dict(row, subject=subject))
        subprocess.run(
            [
                sys.executable,
                str(frozen / "ycbm_validation.py"),
                "--reserved-test",
                "score",
                str(args.ycb_work),
                str(args.ycb_original),
                str(moving),
            ],
            check=True,
        )
        dex_report = summarize_dex(args.dex_shards, dex_rows, lock)
        moving_report = summarize_ycb(
            plan, json.loads((moving / "paired-score.json").read_bytes()), lock
        )
        save(args.output / "dex-s0.json", dex_report)
        save(args.output / "ycb-m.json", moving_report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "pairs",
        "dex_shards",
        "dex_original",
        "ycb_work",
        "ycb_original",
        "output",
    ):
        parser.add_argument(arg, type=Path)
    evaluate(parser.parse_args())
