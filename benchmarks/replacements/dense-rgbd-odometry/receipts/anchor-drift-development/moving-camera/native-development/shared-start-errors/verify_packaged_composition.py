"""Replay two exercised branches with only the packaged project modules on the Python path."""

import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

from combined_dex_native import OUT
from combined_moving import OUT as MOVING
from first_output_fallback import PC, raw
from live_initialization import digest

PROOF = PC / "composed-worker"


def check(cache, archive, proof=PROOF, revised_dex=None):
    root = archive.parent / "unpacked"
    runner = root / "composed_entry.py"
    lock = json.loads((root / "lock.json").read_bytes())
    with tarfile.open(archive) as ar:
        for name, h in lock["files"].items():
            if digest(root / name) != h:
                raise ValueError("extracted source differs from lock")
        if len(ar.getnames()) != len(lock["files"]) + 1:
            raise ValueError("unexpected packaged files")
    launched = []
    bootstrap = """
import json, pathlib, runpy, sys
overlay, report, tool=sys.argv[1:4]
sys.path.insert(0,overlay)
sys.argv=sys.argv[3:]
runpy.run_path(tool,run_name='__main__')
root=pathlib.Path(tool).parent.resolve()
consider={name:str(pathlib.Path(mod.__file__).resolve()) for name,mod in tuple(sys.modules.items()) if getattr(mod,'__file__',None) and (name.startswith(('evidencescene','expanded_gap_worker')) or name in ('replay_dex_observations','ycbm_validation','registered_replay_backend','combined_gap_worker','cache_dex_s0'))}
outside={n:f for n,f in consider.items() if not pathlib.Path(f).is_relative_to(root)}
if not consider or outside:raise ValueError(f'project modules from outside source bundle: {outside}')
pathlib.Path(report).write_text(json.dumps({k:str(pathlib.Path(v).relative_to(root)) for k,v in consider.items()}))
"""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("PYTHON") and not k.startswith("EVIDENCESCENE_")
    }
    env["OPENBLAS_NUM_THREADS"] = "1"
    assets = [
        x
        for k in (
            "EVIDENCESCENE_OCCLUSION_FLOW_WEIGHTS",
            "EVIDENCESCENE_GRASP_HAND_MODEL",
            "EVIDENCESCENE_BOOTSTRAP_MODEL",
        )
        for x in [os.environ[k]]
    ]
    for kind, src in (("dex", OUT), ("moving", MOVING)):
        with tarfile.open(src / "trajectories.tar.gz") as ar:
            manifest = json.loads((src / "manifest.json").read_bytes())
            for entry in manifest["tracks"]:
                meta = entry["returns"]["combined"] if kind == "dex" else entry
                expected = raw(ar, meta["member"], meta["sha256"])
                aux = expected["composed_sdk"]
                if kind == "dex" and aux["gaps"] or kind == "moving" and aux["handoff"]:
                    break
            else:
                raise ValueError("no eligible original replay for smoke")
        if kind == "dex" and revised_dex is not None:
            checked = json.loads((revised_dex / "verification.json").read_bytes())
            if checked["sdk"] != lock["sdk"]:
                raise ValueError("replay and package revisions differ")
            name = meta["member"].removeprefix("combined/")
            (record,) = (r for r in checked["tracks"] if r["stream"] == name)
            meta = dict(member=name, sha256=record["sha256"])
            with tarfile.open(revised_dex / "trajectories.tar.gz") as ar:
                expected = raw(ar, name, meta["sha256"])
            aux = expected["composed_sdk"]
        filename = archive.parent / (kind + "-portable.json.gz")
        report = archive.parent / (kind + "-modules.json")
        if kind == "dex":
            (packet,) = (cache / "verified-range-transfer/inputs").glob(
                "*" + expected["archive_sha256"] + ".zip"
            )
            args = [kind, str(packet), str(expected["target"]), str(filename)]
        else:
            args = [
                kind,
                str(cache / "ag-r200-init/ycbm-data/inputs"),
                expected["object"],
                str(filename),
                "--scene",
                expected["scene"],
            ]
        args += ["--flow", assets[0], "--hand", assets[1], "--depth-model", assets[2]]
        cmd = [
            sys.executable,
            "-I",
            "-c",
            bootstrap,
            str(cache / "contact-landmarks/overlay"),
            str(report),
            str(runner),
            *args,
        ]
        log = archive.parent / (kind + "-portable.log")
        with (
            tempfile.TemporaryDirectory(prefix="build-", dir=root) as build,
            log.open("w+") as f,
        ):
            env["XDG_CACHE_HOME"] = build
            p = subprocess.run(
                cmd, cwd=archive.parent, env=env, stdout=f, stderr=subprocess.STDOUT
            )
            if p.returncode:
                f.seek(0)
                raise RuntimeError(f.read()[-1500:])
        got = json.loads(gzip.decompress(filename.read_bytes()))
        if any(
            got[k] != expected[k]
            for k in (
                "poses",
                "composed_sdk",
                "decoded_inputs_sha256",
                "frames",
                "gpu",
                "host_boot_sha256",
            )
        ):
            raise ValueError("portable replay differs from verified worker")
        launched.append(
            dict(
                dataset=kind,
                source_member=meta["member"],
                source_sha256=meta["sha256"],
                portable_sha256=digest(filename),
                frames=got["frames"],
                gaps=[r["frame"] for r in aux["gaps"]],
                first_owner=aux["choice"]["selected"],
                handoff=bool(aux["handoff"]),
                project_modules=json.loads(report.read_bytes()),
                libraries=got["implementation"]["libraries"],
            )
        )
        print(
            kind, got["frames"], aux["choice"]["selected"], len(aux["gaps"]), flush=True
        )
    proof.mkdir(exist_ok=True)
    (proof / "verification.json").write_text(
        json.dumps(
            dict(
                archive_sha256=digest(archive),
                primary=lock["sdk"],
                alternate=lock["alternate"],
                source_files=len(lock["files"]),
                assets=lock["assets"],
                verified=launched,
            ),
            indent=2,
        )
        + "\n"
    )
    with tarfile.open(proof / "portable-returns.tar.gz", "w:gz") as ar:
        for v in launched:
            ar.add(
                archive.parent / (v["dataset"] + "-portable.json.gz"),
                arcname=v["dataset"] + ".json.gz",
            )


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
