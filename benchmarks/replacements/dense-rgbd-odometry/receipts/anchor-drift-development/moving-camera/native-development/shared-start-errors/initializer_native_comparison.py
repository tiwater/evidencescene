"""Update the complete opened, native-matched panel using verified first-view ownership."""

from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tarfile

from changed_dex_errors import DEV
from first_output_fallback import PC, aggregate, choice, raw, rows
from initialization_handoff import composed
from live_initialization import DEV_SOURCES, OUT, digest
from publication_comparison import publication_comparison
from score_ycbm_common_start import compare_track, read_meshes, read_references


def run(cache, models):
    dex, moving = rows()
    choices = json.loads((PC / "initialization-fallback/choices.json").read_bytes())
    native = {
        (r["scene"], r["object"]): r
        for r in json.loads((PC.parent / "ycbm-native-ten.json").read_bytes())["tracks"]
    }
    manifest = json.loads((OUT / "manifest.json").read_bytes())
    switched = {
        (r["scene"], r["object"]): r
        for r in manifest["tracks"]
        if r["condition"] == "original" and r["choice"]["selected"] == "alternate"
    }
    ds = json.loads((OUT / "handoff-decisions.json").read_bytes())
    if ds["manifest_sha256"] != digest(OUT / "manifest.json"):
        raise ValueError("different handoff collection")
    meshes = read_meshes(models, {obj for s, obj in switched})
    truth = {}
    runs = []
    cohorts = {}
    first_counts = {}
    with ExitStack() as stack:
        archives = {}
        for f in (
            "pure-sensor-170.tar.gz",
            "additional-trajectories.tar.gz",
            "transfer-three-trackers/matched-pure-trajectories.tar.gz",
        ):
            ar = stack.enter_context(tarfile.open(PC / f))
            for n in ar.getnames():
                if n in archives:
                    raise ValueError("overlap between Dex panels")
                archives[n] = ar
        extra = json.loads((PC / "transfer-three-trackers/scores.json").read_bytes())[
            "tracks"
        ]
        for label, cohort in (
            ("original", dex),
            ("extra_native", [r for r in extra if "native" in r]),
        ):
            results = []
            altpath = (
                PC.parent / "dex-trajectories.tar.gz"
                if label == "original"
                else PC / "transfer-three-trackers/expanded-trajectories.tar.gz"
            )
            expanded = stack.enter_context(tarfile.open(altpath))
            counts = {"primary_issued": 0, "both_abstained": 0}
            for r in cohort:
                sha = r.get("pure_sensor_sha256", r.get("pure_sha256"))
                d = raw(archives[r["stream"]], r["stream"], sha)
                a = raw(expanded, r["stream"], r["expanded_sha256"])
                pick = choice(d, a, 0)
                if label == "original" and pick != choices["dex"][r["stream"]]:
                    raise ValueError("different first observation decision")
                if pick["selected"] != "pure_sensor":
                    raise ValueError("Dex alternate ownership requires full replay")
                counts[
                    "primary_issued" if pick["pure_issued"] else "both_abstained"
                ] += 1
                results.append(
                    (
                        r["subject"],
                        r["session"],
                        r["native"],
                        r.get("pure_sensor", r.get("pure")),
                    )
                )
            cohorts["dex_" + label] = aggregate(results)
            first_counts[label] = counts
        returned = stack.enter_context(tarfile.open(OUT / "trajectories.tar.gz"))
        native_archives = {}
        for r in moving:
            s, o = r["scene"], r["object"]
            if "pure_vs_native" not in r:
                continue
            key = f"{s}/{o}.json.gz"
            applied = choices["moving"][key]["selected"] == "expanded"
            row = dict(scene=s, object=o, changed_first_owner=applied)
            if applied:
                source = switched[s, o]
                a, b = [
                    raw(returned, source[k]["member"], source[k]["sha256"])
                    for k in ("off", "on")
                ]
                if s not in truth:
                    (folder,) = [
                        cache / f / "data/truth" / s
                        for f in DEV_SOURCES
                        if (cache / f / "data/inputs" / s).is_dir()
                    ]
                    truth[s] = read_references(folder, b["frames"])
                if s not in native_archives:
                    native_archives[s] = stack.enter_context(
                        tarfile.open(
                            DEV
                            / "matched-t4/integrated-all-open"
                            / s
                            / "control-tracks.tar.gz"
                        )
                    )
                control = raw(
                    native_archives[s], o + ".json.gz", native[s, o]["control_sha256"]
                )
                if control["decoded_inputs_sha256"] != b["decoded_inputs_sha256"]:
                    raise ValueError("different original inputs")
                mesh, h = meshes[o]
                if h != r["model_sha256"]:
                    raise ValueError("different reference geometry")
                for name, trajectory in (
                    ("selector", b["poses"]),
                    (
                        "handoff",
                        composed(a, b, ds["decisions"]["original/" + s + "/" + o]),
                    ),
                ):
                    row[name] = compare_track(
                        dict(control=control["poses"], candidate=trajectory),
                        truth[s][o],
                        r["first_visible"],
                        mesh,
                    )
            else:
                row["handoff"] = row["selector"] = r["pure_vs_native"]
            runs.append(row)
    scenes = {(r["scene"], r["scene"]) for r in runs}
    if len(scenes) != 10 or sum(r["changed_first_owner"] for r in runs) != len(
        switched
    ):
        raise ValueError("incomplete matching")
    for name in ("selector", "handoff"):
        for gauge in ("primary", "common"):
            pairs = [
                (
                    r["scene"],
                    r["scene"],
                    r[name][gauge]["control"],
                    r[name][gauge]["candidate"],
                )
                for r in runs
                if gauge in r[name]
            ]
            cohorts["moving_" + name + "_" + gauge] = publication_comparison(
                pairs, scenes
            )
    reference = json.loads((PC / "initialization-fallback/scores.json").read_bytes())[
        "summary"
    ]
    for gauge in ("primary", "common"):
        if (
            cohorts["moving_selector_" + gauge]
            != reference["moving_" + gauge + "_vs_native"]
        ):
            raise ValueError("different original native comparison")
    (OUT / "opened-native.json").write_text(
        json.dumps(
            dict(
                summary=cohorts, dex_first_observations=first_counts, moving_tracks=runs
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:3]))
