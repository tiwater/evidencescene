"""Paired end-to-end DexYCB collection on the previously registered 30-track panel."""

from contextlib import ExitStack
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

from first_output_fallback import PC, raw
from test_descriptor_motion import enrollment
from live_initialization import ALTERNATE, BENCH, digest
from transfer_three_trackers import wait_capacity

SDK = "54a50ea106105f245ea011d3dc9f54a8ce0943a2"
OUT = PC / "combined-dex-native"
MODES = ("bundletrack", "bundletrack-online", "combined")


def expected_tracks(cache, stack, additional, grasped=False):
    panel = json.loads((PC / "transfer-three-trackers/scores.json").read_bytes())[
        "tracks"
    ]
    roster = {r["stream"]: r for r in panel if ("native" not in r) == additional}
    if len(roster) != 30:
        raise ValueError("unexpected transfer roster")
    if not additional and not grasped:
        source = PC / "live-gap-bearings"
        rows = json.loads((source / "scores.json").read_bytes())["tracks"]
        if {r["stream"] for r in rows} != roster.keys():
            raise ValueError("different matched cohort")
        ar = stack.enter_context(tarfile.open(source / "trajectories.tar.gz"))
        for r in rows:
            n = r["stream"]
            expected = raw(ar, "on/" + n, r["on"]["sha256"])
            (packet,) = (cache / "verified-range-transfer/inputs").glob(
                "*" + expected["archive_sha256"] + ".zip"
            )
            yield n, roster[n], packet, expected, r["additions"]
        return
    group = "grasped" if grasped else "transfer"
    public = PC / "flow-gap-depth/measured" / (group + "-decisions.json.gz")
    proposals = {
        r["stream"]: r
        for r in json.loads(gzip.decompress(public.read_bytes()))["tracks"]
    }
    for name, folder, filename, d, ref, _, sha in enrollment(cache, group, stack):
        if not grasped and name not in roster:
            continue
        row = proposals[name]
        if row["baseline"] != sha or row["archive_sha256"] != d["archive_sha256"]:
            raise ValueError("different archived primary or input")
        poses = list(d["poses"])
        added = []
        for e in row["events"]:
            if poses[e["frame"]] is not None:
                raise ValueError("requested overwrite of an issued pose")
            if e["result"] == "supplement":
                poses[e["frame"]] = e["pose"]
                added.append(e["frame"])
        yield (
            name,
            ref if grasped else roster[name],
            cache / folder / "inputs" / filename,
            {**d, "poses": poses},
            added,
        )


def collect(cache, repo, alternate, native_python, additional=False, grasped=False):
    out = PC / "combined-dex-native-additional" if additional else OUT
    if grasped:
        out = PC / "composed-dex-grasped"
    for root, rev in ((repo, SDK), (alternate, ALTERNATE)):
        if (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip()
            != rev
        ):
            raise ValueError("wrong checkout")
        subprocess.run(
            ["git", "diff", "--exit-code", "HEAD", "--", "benchmarks", "evidencescene"],
            cwd=root,
            check=True,
        )
    bench = repo / BENCH
    work = cache / "combined-dex-native" / SDK
    worker = Path(__file__).with_name("combined_gap_worker.py")
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            (str(repo), str(bench), str(cache / "contact-landmarks/overlay"))
        ),
        OPENBLAS_NUM_THREADS="1",
    )
    native_env = {k: v for k, v in env.items() if not k.startswith("EVIDENCESCENE_")}
    native_env["PYTHONPATH"] = str(repo)
    locks = json.loads((PC / "paired-native-handoff/manifest.json").read_bytes())[
        "native_identities"
    ]
    records = []
    files = {}
    boots = set()
    with ExitStack() as stack:
        for n, meta, packet, expected, additions in expected_tracks(
            cache, stack, additional, grasped
        ):
            order = sorted(
                MODES, key=lambda m: hashlib.sha256((n + "/" + m).encode()).digest()
            )
            tr = dict(
                stream=n,
                subject=meta["subject"],
                session=meta["session"],
                order=order,
                returns={},
            )
            records.append(tr)
            for mode in order:
                member = mode + "/" + n
                path = work / member
                if not path.exists():
                    wait_capacity()
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                        tmp = Path(tmp)
                        dest = tmp / "result.json.gz"
                        if mode == "combined":
                            cmd = [
                                sys.executable,
                                worker,
                                repo,
                                alternate,
                                packet,
                                str(expected["target"]),
                                dest,
                            ]
                        else:
                            cmd = [
                                native_python,
                                bench / "replay_dex_observations.py",
                                packet,
                                mode,
                                str(expected["target"]),
                                dest,
                            ]
                        with (tmp / "worker.log").open("w+") as log:
                            op = subprocess.run(
                                cmd,
                                cwd=repo,
                                env=env if mode == "combined" else native_env,
                                stdout=log,
                                stderr=subprocess.STDOUT,
                            )
                            if op.returncode:
                                log.seek(0)
                                raise RuntimeError(log.read()[-1600:])
                        dest.replace(path)
                d = json.loads(gzip.decompress(path.read_bytes()))
                for key in (
                    "frames",
                    "archive_sha256",
                    "decoded_inputs_sha256",
                    "target",
                    "gpu",
                    "host_boot_sha256",
                ):
                    if d[key] != expected[key]:
                        raise ValueError(f"incorrect {key} on {member}")
                boots.add((d["gpu"]["uuid"], d["host_boot_sha256"]))
                if mode == "combined":
                    comp = d["composed_sdk"]
                    if (
                        d["poses"] != expected["poses"]
                        or comp["choice"]["selected"] != "primary"
                        or sorted(v["frame"] for v in comp["gaps"]) != additions
                    ):
                        raise ValueError(f"different composed trajectory {n}")
                    if comp["alternate_loaded"] != (d["poses"][0] is None):
                        raise ValueError("incorrect initialization")
                    if any(
                        d["implementation"]["python_sources"].get(f.name) != digest(f)
                        for f in (repo / "evidencescene/tracking").glob("*.py")
                    ):
                        raise ValueError("incorrect SDK")
                elif d["implementation"]["native"] != locks[mode]:
                    raise ValueError(
                        "native binary, checkpoint or tracking configuration changed"
                    )
                if (
                    len(d["update_ms"]) != d["frames"]
                    or d["stream_elapsed_s"] <= 0
                    or d["gpu_usage"]["sampled_gpu_peak_mib"] <= 0
                ):
                    raise ValueError("incomplete timers")
                tr["returns"][mode] = dict(member=member, sha256=digest(path))
                files[member] = path
                print(len(files), member, flush=True)
    if len(boots) != 1 or len(files) != (144 if grasped else 90):
        raise ValueError("incomplete or GPU mismatch")
    out.mkdir(exist_ok=True)
    with tarfile.open(out / "trajectories.tar.gz", "w:gz") as archive:
        for name, path in files.items():
            archive.add(path, arcname=name)
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                sdk=SDK,
                alternate=ALTERNATE,
                harness_sha256=digest(bench / "replay_dex_observations.py"),
                wrapper_sha256=digest(worker),
                native_identities=locks,
                tracks=records,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    panels = {(): (False, False), ("additional",): (True, False), ("grasped",): (False, True)}
    additional, grasped = panels[tuple(sys.argv[5:])]
    collect(*map(Path, sys.argv[1:5]), additional=additional, grasped=grasped)
