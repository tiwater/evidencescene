"""Install the three frozen SDK models and exercise the T4 hand delegate on opened data."""

import argparse
import json
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from collect_colab import Runtime
from publication_pair import checksum

INSTALL = """
def install_models(packet):
    import sys
    with tarfile.open(CACHE / packet) as archive:
        archive.extractall(BASE, filter="data")
    root = BASE / "es-dex-grasp-submap"
    with tarfile.open(root / "wheel-runtime.tgz") as wheels:
        wheels.extractall(root / "overlay", filter="data")
    dest = root / "nvidia-egl.json"
    lib = Path("/usr/lib64-nvidia/libEGL_nvidia.so.0")
    if not lib.is_file():
        raise RuntimeError("NVIDIA EGL driver is unavailable")
    dest.write_text(json.dumps({"file_format_version":"1.0.0","ICD":{"library_path":str(lib)}}))
    libs = sorted((BASE/"es31env/lib/python3.12/site-packages/nvidia").glob("*/lib"))
    env = dict(os.environ, PYTHONPATH=str(root/"overlay"), __EGL_VENDOR_LIBRARY_FILENAMES=str(dest),
               LD_LIBRARY_PATH=":".join(map(str, ["/content/native","/content/prefix/lib",*libs,"/usr/local/cuda/lib64","/usr/lib64-nvidia"])))
    python = "/content/es31env/bin/python"
    subprocess.run(["uv","pip","install","--python",python,"--constraint","/tmp/es-exact-packages.txt",
                    "transformers==5.15.0","huggingface-hub==1.27.0","safetensors==0.8.0","tokenizers==0.22.2"],
                   check=True, capture_output=True)
    run=subprocess.run([python,str(root/"preflight.py"),str(root/"development")],
                       env=env,capture_output=True,text=True)
    log=run.stderr+"\\n"+run.stdout
    (root/"preflight.log").write_text(log)
    render=[v for v in log.splitlines() if 'renderer:' in v and 'T4' in v and 'NVIDIA' in v]
    if run.returncode or not render:
        raise RuntimeError("delegate verification failed: "+log[-1000:])
    return {"renderer":render,"hand_evidence":run.stdout.splitlines()[-1]}
"""


def build(cache, output):
    base = cache / "cloud-grasp-submap"
    grasp = "es-dex-grasp-submap/"
    development = cache / "dex-sparse-origin"
    clip = json.loads((development / "plan.json").read_bytes())[0]
    models = (
        Path.home()
        / ".cache/huggingface/hub/models--depth-anything--Depth-Anything-V2-Metric-Indoor-Small-hf/snapshots"
    )
    prior = next(
        f.parent
        for f in models.glob("*/model.safetensors")
        if checksum(f)
        == "e990eb82fbf11b05b7813261196a2b841bdcf5a05f64396724a8987fa90504a3"
    )
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / output.name
        manifest = Path(tmp) / "plan.json"
        manifest.write_text(json.dumps([clip]))
        with tarfile.open(dest, "w:gz", compresslevel=1, dereference=True) as pack:
            for name in (
                "config.json",
                "model.safetensors",
                "preprocessor_config.json",
            ):
                pack.add(prior / name, "es-metric-transfer/model/" + name)
            with tarfile.open(base / "packet.tgz") as original:
                for member in original:
                    if not member.isfile():
                        continue
                    name = member.name
                    if (
                        name.startswith(("weights/", "overlay/"))
                        or name == "preflight.py"
                    ):
                        stream = original.extractfile(member)
                        member.name = (
                            "es-dex-grasp-silhouette-transfer/"
                            if "raft_small" in name
                            else grasp
                        ) + name
                        # Old PAX path records override TarInfo.name for long module names.
                        member.pax_headers.pop("path", None)
                        pack.addfile(member, stream)
            pack.add(
                base / "es31-mediapipe-wheel-runtime.tgz", grasp + "wheel-runtime.tgz"
            )
            pack.add(manifest, grasp + "development/plan.json")
            pack.add(
                development / "inputs" / clip["filename"],
                grasp + "development/inputs/" + clip["filename"],
            )
        dest.replace(output)


def provision(cache, work, vm, stage_only=False):
    out = work / "model-runtime-complete.tgz"
    if not out.exists():
        build(cache, out)
    vm.stage(out, checksum(out))
    if not stage_only:
        vm.code += INSTALL
        print(json.dumps(vm.invoke("install_models", out.name)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("session")
    parser.add_argument("--cli", default="colab")
    parser.add_argument("--stage-only", action="store_true")
    args = parser.parse_args()
    provision(args.cache, args.work, Runtime(args.cli, args.session), args.stage_only)
