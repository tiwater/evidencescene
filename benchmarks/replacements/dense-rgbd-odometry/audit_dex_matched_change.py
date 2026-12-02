"""Rescore two archived SDKs on original DexYCB labels with an identical native comparator."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from audit_dex_recovery import audit


def index_rows(folder):
    rows = json.loads((folder / "rows.json").read_text())
    index = {(r["subject"], r["session"], r["camera"], r["target"]): r for r in rows}
    if len(rows) != len(index):
        raise ValueError("duplicate track in matched comparison")
    return index


def build_arm(folder, previous, current, which, packed):
    with tarfile.open(folder / "paired-tracks.tar.gz") as source, tarfile.open(packed, "w:gz") as dest:
        for key, row in current.items():
            subject, session, camera, target = key
            cohort = "--".join((subject, session, camera))
            prior = previous[key]
            for item in ("observation_sha256", "action_sha256", "model_sha256", "gpu", "host_boot_sha256",
                         "frames", "grasp_target", "bundletrack"):
                if row[item] != prior[item]:
                    raise ValueError(f"{key} mismatched {item}")
            path = f"{cohort}/{target}.json.gz"
            baseline = source.extractfile("results/control/" + path).read()
            digest = hashlib.sha256(baseline).hexdigest()
            if digest != row["trajectory_sha256"]["bundletrack"] or digest != prior["trajectory_sha256"]["bundletrack"]:
                raise ValueError(f"{key} native comparator changed")
            raw = source.extractfile("results/candidate/" + path).read()
            if hashlib.sha256(raw).hexdigest() != row["trajectory_sha256"]["sdk-cuda"]:
                raise ValueError(f"{key} {which} SDK digest differs")
            if json.loads(gzip.decompress(raw))["backend"] != "sdk-cuda":
                raise ValueError(f"{key} {which} is not the registered GPU tracker")
            member = tarfile.TarInfo(f"{subject}/{session}/{camera}/{target}.json.gz")
            member.size = len(raw)
            dest.addfile(member, io.BytesIO(raw))


def compare(data, before, after):
    control, candidate = index_rows(before), index_rows(after)
    if not control or control.keys() != candidate.keys():
        raise ValueError("track rosters differ or are empty")
    if (before / "observation-manifest.json").read_bytes() != (after / "observation-manifest.json").read_bytes():
        raise ValueError("registered observation plans differ")
    with TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        rows = []
        for key, row in candidate.items():
            item = {k: row[k] for k in ("subject", "session", "camera", "target")}
            item["grasped"] = row["grasp_target"]
            for name, entry in (("control", control[key]), ("candidate", row)):
                item[name] = dict(entry["sdk-cuda"], trajectory_sha256=entry["trajectory_sha256"]["sdk-cuda"])
            rows.append(item)
        (scratch / "summary.json").write_text(json.dumps({"rows": rows}))
        for name, folder, previous, current in (("control", before, candidate, control),
                                                ("candidate", after, control, candidate)):
            build_arm(folder, previous, current, name, scratch / (name + "-tracks.tar.gz"))
        result = audit(data, scratch)
    result["revisions"] = [json.loads((p / "implementations.json").read_text())["candidate_revision"]
                           for p in (before, after)]
    result["paired_tracks"] = len(candidate)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "before", "after", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = compare(args.data, args.before, args.after)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
