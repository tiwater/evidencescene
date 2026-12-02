"""Use the registered streaming worker with the SDK's optional measured gauge handoff."""

from functools import partial
from pathlib import Path
import sys

import evidencescene.tracking as tracking
from initialization_worker import run


if __name__ == "__main__":
    repo, alternate, inputs = map(Path, sys.argv[1:4])
    scene, obj, first, condition, output, partition = sys.argv[4:]
    tracking.InitializationFallbackBackend = partial(
        tracking.InitializationFallbackBackend, measured_handoff=True
    )
    run(
        repo,
        alternate,
        inputs,
        scene,
        obj,
        int(first),
        "on",
        condition,
        Path(output),
        previously_opened=partition == "transfer",
    )
