"""Identify the installed distributions that actually supply the composed worker's imports."""

from hashlib import sha256
import importlib.metadata as metadata
import importlib.util
import json
from pathlib import Path
import platform
import sys

# Distribution metadata on the general import path can describe a different
# protobuf build than the one supplying the extension from the hand overlay.
MODULES = (
    ("cv2", "opencv-python-headless", "cv2*.so"),
    ("numpy", "numpy", "_core/_multiarray_umath*.so"),
    ("scipy", "scipy", "spatial/_ckdtree*.so"),
    ("PIL", "pillow", "_imaging.*so"),
    ("yaml", "PyYAML", None),
    ("cupy", "cupy-cuda12x", "_core/core.*so"),
    ("torch", "torch", "_C.*so"),
    ("torchvision", "torchvision", "_C.so"),
    ("transformers", "transformers", None),
    ("safetensors", "safetensors", "_safetensors_rust*.so"),
    ("mediapipe", "mediapipe", "python/_framework_bindings.*so"),
    ("google.protobuf", "protobuf", None),
    ("google._upb._message", "protobuf", None),
    ("flatbuffers", "flatbuffers", None),
    ("sounddevice", "sounddevice", None),
)


def describe(module, project, extension):
    spec = importlib.util.find_spec(module)
    origin = Path(spec.origin).resolve(strict=True)
    for parent in origin.parents:
        if parent.name not in ("site-packages", "dist-packages"):
            continue
        rel = origin.relative_to(parent)
        for dist in metadata.Distribution.discover(path=[str(parent)], name=project):
            if rel.as_posix() not in {str(entry) for entry in dist.files or ()}:
                continue
            files = [origin]
            if extension:
                matches = list(origin.parent.glob(extension))
                if len(matches) != 1:
                    raise ValueError((module, extension, len(matches)))
                files.extend(matches)
            return dict(
                distribution=dist.metadata["Name"],
                version=dist.version,
                files={
                    str(f.relative_to(parent)): sha256(f.read_bytes()).hexdigest()
                    for f in files
                },
            )
    raise ValueError(f"no installed wheel record owns {module} at {origin}")


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                python=sys.version.split()[0],
                architecture=platform.machine(),
                modules={m: describe(m, d, ext) for m, d, ext in MODULES},
            ),
            indent=2,
        )
    )
