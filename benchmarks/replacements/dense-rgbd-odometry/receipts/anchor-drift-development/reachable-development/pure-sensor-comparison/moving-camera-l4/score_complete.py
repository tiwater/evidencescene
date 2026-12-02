"""Validate all 189 moving-camera pairs before scoring the frozen L4 comparison."""
import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

from prepare import BENCH, LOCK, WORKER_TREE, sha

REFERENCES = "b585a97e29e1fb4228724c4384b14f465c79e7939a779e640205b74ace9f5825"
PLAN = "aa7e447a7377aeaca86c806b1ffbea83ac968eb9b043c3f0aba59397074b695d"


def score(cache, pairs, original, output):
    assets = Path(__file__).resolve().parent
    cache, original, output = (path.resolve() for path in (cache, original, output))
    plan = assets / "plan.json.gz"
    lock = assets / "workers.json"
    if sha(plan) != PLAN or sha(lock) != LOCK:
        raise ValueError("changed inputs or worker lock")
    clips = json.loads(gzip.decompress(plan.read_bytes()))["clips"]
    expected = {f"{clip['sha256']}-{target}.tar": (clip, target) for clip in clips for target in clip["targets"]}
    files = {p.name: p for p in pairs.glob("*.tar")}
    if len(expected) != 189 or files.keys() != expected.keys():
        count = len(files.keys() & expected.keys())
        raise ValueError(f"complete matched returns required, verified roster has {count}/189 slots")
    if output.exists():
        raise FileExistsError(output)
    repo = cache / "runners-pure-sensor/frozen"
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if revision != WORKER_TREE:
        raise ValueError("changed scorer checkout")
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "benchmarks", "evidencescene"], cwd=repo, check=True)
    bench = repo / BENCH
    sys.path.insert(0, str(bench))
    from publication_pair import verify_packet
    from summarize_ycbm_reserved import summarize
    from verify_publication_references import check_moving_labels

    workers = json.loads(lock.read_bytes())
    receipts = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "result"
        for name, (clip, target) in expected.items():
            receipt = verify_packet(files[name], clip, target, workers)
            with tarfile.open(files[name]) as archive:
                for arm, role in (("bundletrack", "control"), ("sdk-cuda", "candidate")):
                    blob = archive.extractfile(arm + ".json.gz").read()
                    if sha256(blob).hexdigest() != receipt["raw_sha256"][arm]:
                        raise ValueError(f"trajectory changed after verification: {name}")
                    path = staged / role / clip["session"] / (target + ".json.gz")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(blob)
            receipts[name] = receipt

        refs = bench / "receipts/publication-e88bf9c/reference-assets.json"
        if sha(refs) != REFERENCES:
            raise ValueError("changed reference manifest")
        source = json.loads(refs.read_bytes())
        work = cache / "holdout-e88bf9c/ycbm"
        for name, checksum in source["ycb_original"].items():
            if sha(original / name) != checksum:
                raise ValueError(f"different official reference archive {name}")
        frames = {c["session"]: c["frames"] for c in clips}
        labels = check_moving_labels(original / "realsense_r200_annotations.tar.gz", work / "truth", frames)
        if labels != source["ycb_staged_truth"]:
            raise ValueError("staged reference poses differ")
        paths = (repo, bench, repo / "benchmarks/competitors/2026-11-21-public-suite")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)))
        subprocess.run([sys.executable, str(bench / "ycbm_validation.py"), "--reserved-test", "score",
                        str(work), str(original), str(staged)], cwd=repo, env=env, check=True)
        rows = json.loads((staged / "paired-score.json").read_bytes())
        report = summarize({c["session"]: c["targets"] for c in clips}, rows, workers)
        (staged / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        evidence = dict(reference_manifest=REFERENCES, scorer=WORKER_TREE, plan_sha256=PLAN,
                        hardware_lock_sha256=LOCK, pairs=receipts)
        (staged / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
        staged.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "pairs", "original", "output"):
        parser.add_argument(name, type=Path)
    score(**vars(parser.parse_args()))
