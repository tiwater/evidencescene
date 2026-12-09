"""Make sibling test modules importable by bare name.

These research tests import each other directly (e.g. `from test_sparse_init_bridge
import ...`), which worked under `tests/` via pytest's rootdir insertion. This conftest
reproduces that for `benchmarks/tracking/tests/`.
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
