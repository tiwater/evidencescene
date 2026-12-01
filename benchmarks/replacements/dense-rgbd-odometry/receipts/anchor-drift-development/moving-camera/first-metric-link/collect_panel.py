"""Verify and summarize an entire moving-camera development cohort for one SDK pair."""

import argparse
import gzip
import hashlib
import json
import shutil
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "depth-intervention"))
sys.path.insert(0, str(HERE.parents[3]))
from archive_moving_pair import audit
from audit_local_sdk_identity import expected_sources
from publication_comparison import publication_comparison
from transfer_reentry import BENCH
from transfer_moving_camera import scene_group


def collect(
    source, output, repo, control_revision, candidate_revision, extension=False
):
    opened = json.loads(gzip.decompress((HERE / "links.json.gz").read_bytes()))
    targets = {(r["scene"], r["target"]) for r in opened}
    scenes = sorted({s for s, _ in targets})
    if len(scenes) != 10 or len(targets) != 61:
        raise ValueError("expected all ten original recording groups")
    split = json.loads((repo / BENCH / "receipts/ycbm-scene-split.json").read_bytes())
    development = set(split["partitions"]["development"])
    if not set(scenes) <= development or len(development) != 17:
        raise ValueError("unexpected development partition")
    if extension:
        scenes = sorted(development - set(scenes))
        batches = [(scenes, source / "moving-camera", output)]
    else:
        batches = [([s], source / s / "moving-camera", output / s) for s in scenes]
    identities = {
        arm: expected_sources(repo, rev, repo / BENCH / "replay_dex_observations.py")
        for arm, rev in (
            ("control", control_revision),
            ("candidate", candidate_revision),
        )
    }
    # The research checkout may contain an updated harness. Both workers use the pinned one.
    import subprocess

    harness = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo),
            "show",
            f"{control_revision}:{BENCH}/replay_dex_observations.py",
        ]
    )
    for identity in identities.values():
        identity["replay_dex_observations.py"] = hashlib.sha256(harness).hexdigest()
    pairs = []
    per_scene = []
    for batch, run, dest in batches:
        rows = json.loads((run / "scores.json").read_bytes())
        if not extension and {
            (r["scene"], r["object"]) for r in rows if r["first_visible"] is not None
        } != {t for t in targets if t[0] in batch}:
            raise ValueError("changed visibility")
        dest.mkdir(exist_ok=True, parents=True)
        archive = dest / "trajectories.tar.gz"
        temp = dest / "trajectories.pending"
        summary = audit(run, temp, batch)
        if (
            archive.exists()
            and hashlib.sha256(archive.read_bytes()).digest()
            != hashlib.sha256(temp.read_bytes()).digest()
        ):
            raise ValueError("archived trajectory changed")
        with tarfile.open(temp) as t:
            for row in rows:
                if row["first_visible"] is None:
                    continue
                scene = row["scene"]
                for arm, identity in identities.items():
                    f = t.extractfile(f"{arm}/{scene}/{row['object']}.json.gz")
                    raw = json.loads(gzip.decompress(f.read()))
                    if raw["implementation"]["python_sources"] != identity:
                        raise ValueError(f"different {arm} implementation")
                pairs.append(
                    (scene_group(scene), scene, row["control"], row["candidate"])
                )
        temp.replace(archive)
        shutil.copyfile(run / "scores.json", dest / "scores.json")
        (dest / "changes.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
        per_scene.extend(dict(scene=s, **summary[s]["metrics"]) for s in batch)
    aggregate = publication_comparison(pairs, {(scene_group(s), s) for s in scenes})
    counts = aggregate["frame_counts_and_rates"]
    counts["control"] = counts.pop("native")
    aggregate.pop("passes_accuracy_and_reliability_gates", None)
    return dict(
        control=control_revision,
        candidate=candidate_revision,
        comparison="opened development SDKs; no native worker in this pair",
        per_scene=per_scene,
        aggregate=aggregate,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "output", "repo"):
        p.add_argument(field, type=Path)
    for field in ("control_revision", "candidate_revision"):
        p.add_argument(field)
    p.add_argument(
        "--extension",
        action="store_true",
        help="score the seven remaining development recordings, grouping the three clutter conditions",
    )
    print(json.dumps(collect(**vars(p.parse_args())), indent=2, allow_nan=False))
