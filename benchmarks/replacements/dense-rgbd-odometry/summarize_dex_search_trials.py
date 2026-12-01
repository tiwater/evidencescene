"""Verify repeated SDK streams for exact pose parity and compare their paired runtime boundaries."""
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
import io
import numpy as np


def summarize(records, native_records=None):
    result = {}
    payloads = {}
    device = boot = None
    for key, trials in sorted(records.items()):
        expected = {"control-1","control-2","candidate-1","candidate-2"}
        if set(trials) != expected:
            raise ValueError("incomplete trial repetitions")
        if native_records is not None:
            trials = {**trials,"native":native_records[key]}
        rows={}
        native_input = None
        reference=None
        for name in ("control-1","candidate-1","candidate-2","control-2","native"):
            if name not in trials:continue
            blob = trials[name]
            row = json.loads(gzip.decompress(blob))
            if row["backend"] != ("bundletrack" if name=="native" else "sdk-cuda"):
                raise ValueError("worker role mismatch")
            if native_input is None:
                native_input = (row["target"],row["archive_sha256"],row["decoded_inputs_sha256"])
            if native_input != (row["target"],row["archive_sha256"],row["decoded_inputs_sha256"]):
                raise ValueError("decoded input differs")
            if device is None:
                device,boot = row["gpu"],row["host_boot_sha256"]
            if row["gpu"] != device or row["host_boot_sha256"] != boot or len(row["update_ms"]) != len(row["poses"]) or len(row["poses"])!=row["frames"]:
                raise ValueError("device, boot or stream length differs")
            if reference is None:
                reference=row["poses"]
            hashed = hashlib.sha256(blob).hexdigest()
            rows[name]=dict(sha256=hashed,frames=row["frames"],published=sum(v is not None for v in row["poses"]),
                            differing_pose_entries_from_control=sum(a!=b for a,b in zip(row["poses"],reference,strict=True)),
                            stream_fps=row["frames"]/row["stream_elapsed_s"],stream_seconds=row["stream_elapsed_s"],
                            initial_update_ms=row["update_ms"][0],steady_p50_p95_ms=np.percentile(row["update_ms"][1:],[50,95]).tolist(),
                            peak_worker_rss_kib=row["peak_rss_kib"],sampled_gpu_peak_mib=row["gpu_usage"]["sampled_gpu_peak_mib"])
            payloads[f"{key}/{name}.json.gz"]=blob
        result[key]=rows
    if len(result)!=3:
        raise ValueError("incomplete selected streams")
    return dict(gpu=device,boot_sha256=boot,streams=result),payloads


def save(output,summary,blobs):
    output.mkdir(exist_ok=True,parents=True)
    mem = io.BytesIO()
    with tarfile.open(fileobj=mem,mode="w") as tf:
        for path,raw in sorted(blobs.items()):
            info=tarfile.TarInfo(path);info.size=len(raw)
            tf.addfile(info,io.BytesIO(raw))
    (output/"raw-trials.tar.gz").write_bytes(gzip.compress(mem.getvalue(),mtime=0))
    (output/"stream-results.json").write_text(json.dumps(summary,indent=2)+"\n")
