#!/usr/bin/env python3
"""Static AST architecture & DAG dependency checker for EvidenceScene (`make check-arch`).

Enforces:
  1. Acyclic static imports between top-level modules and subpackages.
  2. Layer purity:
     - `protocol` (L0): zero internal `evidencescene.*` imports and zero heavy perception deps.
     - `client`   (L1): depends ONLY on `client` and `protocol`; zero server/perception deps.
     - `primitives` (L2): depends ONLY on `primitives` and `_accel`.
  3. Installed code is independent of SIRA and checkout-only modules.
"""
from __future__ import annotations

import ast
from importlib.util import resolve_name
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "evidencescene"

EXTERNAL_PROJECT_MODULES = frozenset({"benchmarks", "examples", "sira", "tests", "tools"})
THIN_CLIENT_FORBIDDEN_DEPS = frozenset({"cv2", "scipy", "torch", "PIL", "timm"})


def _find_cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    visited: set[str] = set()
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[list[str]] = []

    def dfs(node: str) -> None:
        visited.add(node)
        stack.append(node)
        on_stack.add(node)
        for nxt in sorted(graph.get(node, ())):
            if nxt not in visited:
                dfs(nxt)
            elif nxt in on_stack:
                idx = stack.index(nxt)
                cycles.append(stack[idx:] + [nxt])
        stack.pop()
        on_stack.remove(node)

    for n in sorted(graph.keys()):
        if n not in visited:
            dfs(n)
    return cycles


def main() -> int:
    errors: list[str] = []
    edges: dict[str, set[str]] = {}

    for path in sorted(PKG_ROOT.rglob("*.py")):
        rel = path.relative_to(PKG_ROOT)
        src_pkg = rel.parts[0] if len(rel.parts) > 1 else path.stem
        package = ".".join(("evidencescene", *rel.parent.parts))
        edges.setdefault(src_pkg, set())
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            lineno = getattr(node, "lineno", 0)
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = resolve_name("." * node.level + (node.module or ""), package)
                if base == "evidencescene":
                    modules = [f"{base}.{alias.name}" for alias in node.names]
                else:
                    modules = [base]
            else:
                continue
            for mod in modules:
                top_mod = mod.split(".", 1)[0]
                if top_mod in EXTERNAL_PROJECT_MODULES:
                    errors.append(f"[runtime-dependency] {rel}:{lineno} imports `{mod}`")
                if src_pkg in ("protocol", "client") and top_mod in THIN_CLIENT_FORBIDDEN_DEPS:
                    errors.append(
                        f"[thin-layer] {rel}:{lineno} `{src_pkg}` must not import heavy dependency `{mod}`"
                    )
                if mod.startswith("evidencescene."):
                    parts = mod.split(".")
                    tgt_pkg = parts[1] if len(parts) > 1 else "_root"
                    if tgt_pkg != src_pkg:
                        edges[src_pkg].add(tgt_pkg)
                        if src_pkg == "protocol":
                            errors.append(
                                f"[layer] {rel}:{lineno} `protocol` (L0) must not import `{tgt_pkg}`"
                            )
                        elif src_pkg == "client" and tgt_pkg != "protocol":
                            errors.append(
                                f"[layer] {rel}:{lineno} `client` (L1) may only import `protocol`, not `{tgt_pkg}`"
                            )
                        elif src_pkg == "primitives" and tgt_pkg != "_accel":
                            errors.append(
                                f"[layer] {rel}:{lineno} `primitives` must not import higher layer `{tgt_pkg}`"
                            )

    for cyc in _find_cycles(edges):
        errors.append(f"[cycle] circular subpackage dependency: {' -> '.join(cyc)}")

    if errors:
        print("EvidenceScene architecture check FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    edge_summary = ", ".join(f"{k}->{sorted(v)}" for k, v in sorted(edges.items()) if v)
    print(f"EvidenceScene architecture check OK (strict DAG, zero cycles): {edge_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
