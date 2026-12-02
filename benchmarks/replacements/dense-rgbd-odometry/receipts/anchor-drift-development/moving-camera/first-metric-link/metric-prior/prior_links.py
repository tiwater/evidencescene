"""Audit published auxiliary initializations and their later measured links."""

import argparse
import gzip
import hashlib
import json
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def audit(original, extension=None):
    locations = sorted(original.glob("*/scores.json"))
    if len(locations) != 10:
        raise ValueError("incomplete original cohort")
    if extension:
        locations.append(extension / "scores.json")
    rows = []
    checked = set()
    accepted = []
    weights = json.loads((HERE / "depthpro.json").read_bytes())["model"]
    for path in locations:
        with tarfile.open(path.parent / "trajectories.tar.gz") as archive:
            for score in json.loads(path.read_bytes()):
                key = (score["scene"], score["object"])
                if key in checked:
                    raise ValueError("repeated target slot")
                checked.add(key)
                if score["first_visible"] is None:
                    continue
                pair = {}
                for arm in ("control", "candidate"):
                    packet = archive.extractfile(
                        f"{arm}/{key[0]}/{key[1]}.json.gz"
                    ).read()
                    if hashlib.sha256(packet).hexdigest() != score[arm + "_sha256"]:
                        raise ValueError("changed trajectory")
                    pair[arm] = json.loads(gzip.decompress(packet))
                trial = pair["candidate"]
                info = trial.get("initial_geometry_evidence") or {}
                rows.append(key)
                if info.get("source") != "provisional_focal_calibrated_depth_prior":
                    continue
                if (
                    info["model_artifact_sha256"] != weights
                    or not info["requires_measured_pose_link"]
                ):
                    raise ValueError("wrong prior identity or missing link requirement")
                links = []
                for check in trial.get("pose_checks", []):
                    link = check.get("metric_link") or {}
                    if "prior_range_cells" in link:
                        if link.get("source_hash") != info["source_hash"]:
                            raise ValueError("unexpected original observation")
                        links.append(dict(frame=check["frame"], evidence=link))
                resources = {
                    arm: {
                        k: run[k]
                        for k in (
                            "cold_start_to_first_output_s",
                            "peak_rss_kib",
                            "gpu_usage",
                        )
                    }
                    for arm, run in pair.items()
                }
                accepted.append(
                    dict(
                        scene=key[0],
                        target=key[1],
                        first_visible=score["first_visible"],
                        initial_evidence=info,
                        measured_links=links,
                        control=score["control"],
                        candidate=score["candidate"],
                        resources=resources,
                    )
                )
    if len(checked) != (17 if extension else 10) * 21:
        raise ValueError("incomplete target roster")
    return dict(
        slots=len(checked),
        visible=len(rows),
        accepted_auxiliary_initializations=accepted,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("extension", nargs="?", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
