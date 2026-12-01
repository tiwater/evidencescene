"""Verify every archived local SDK trajectory against its actual Git sources and replay harness."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def expected_sources(repo, revision, harness):
    tracking = "evidencescene/tracking"
    paths = [tracking, "evidencescene/primitives/bundletrack_live_input.py"]
    packed = subprocess.check_output(["git","-C",str(repo),"archive",revision,*paths])
    with tarfile.open(fileobj=io.BytesIO(packed)) as archive:
        sources = {Path(m.name).name:sha(archive.extractfile(m).read()) for m in archive
                   if m.isfile() and m.name.endswith(".py")
                   and (str(Path(m.name).parent)==tracking or m.name.endswith("/bundletrack_live_input.py"))}
    adapter = "benchmarks/replacements/dense-rgbd-odometry/registered_replay_backend.py"
    sources["registered_replay_backend.py"] = sha(subprocess.check_output(["git","-C",str(repo),"show","ae3443c:"+adapter]))
    sources["replay_dex_observations.py"] = sha(harness.read_bytes())
    return sources


def audit(repo, receipt):
    revisions = json.loads((receipt/"revisions.json").read_bytes())
    rows = json.loads((receipt/"summary.json").read_bytes())["rows"]
    result = {}
    for arm in ("control","candidate"):
        expected = expected_sources(repo,revisions[arm],receipt/"replay_dex_with_stationarity_diagnostic.py")
        identity = None
        with tarfile.open(receipt/(arm+"-tracks.tar.gz")) as packed:
            for row in rows:
                sub,action,cam,obj = (row[k] for k in ("subject","session","camera","target"))
                path = f"{sub}/{action}/{cam}/{obj}.json.gz"
                blob = packed.extractfile(path).read()
                if sha(blob) != row[arm]["trajectory_sha256"]:
                    raise ValueError(path)
                raw = json.loads(gzip.decompress(blob))
                actual = raw["implementation"]
                if actual["python_sources"] != expected:
                    wrong = sorted(k for k in actual["python_sources"].keys() | expected.keys()
                                   if actual["python_sources"].get(k) != expected.get(k))
                    raise ValueError(f"{arm} {receipt.name} {path}: mismatched sources {wrong}")
                if identity is not None and identity != actual:
                    raise ValueError(f"mixed worker identity in {receipt} {arm}")
                identity = actual
        result[arm] = dict(git_revision=revisions[arm], verified=len(rows),
                           worker_sha256=sha(json.dumps(identity,sort_keys=True).encode()))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo",type=Path)
    p.add_argument("receipts",nargs="+",type=Path)
    a=p.parse_args()
    print(json.dumps({r.name:audit(a.repo,r) for r in a.receipts},indent=2))
