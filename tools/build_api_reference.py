#!/usr/bin/env python3
"""Generate the API reference page and the machine-readable spec from the shipped SDK.

ARCHITECTURE 4.4 requires the reference to be rendered from the spec extracted from the
same release artifact, with the machine-readable spec published alongside the page, and
the rendered entries verified against the release spec.

This script is that generator. It imports the installed package, calls
``describe_surface()``, and writes:

    docs/api/api-spec.json   the machine-readable spec (versioned by sdk/protocol version)
    docs/api/index.md        the rendered reference, at the site-relative path ``api/``

``tests/test_api_reference.py`` re-runs the extraction and asserts the checked-in artifacts
match, so the page cannot drift from the SDK.

Usage:
    python tools/build_api_reference.py [--check]

``--check`` exits non-zero when the artifacts are stale instead of rewriting them.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evidencescene import describe_surface  # noqa: E402

API_DIR = REPO_ROOT / "docs" / "api"
SPEC_PATH = API_DIR / "api-spec.json"
PAGE_PATH = API_DIR / "index.md"


def build_spec() -> dict:
    spec = describe_surface()
    spec["spec_schema_version"] = 1
    return spec



def _render_signature(name: str, m: dict[str, Any]) -> str:
    """A usable signature: types, defaults, and the keyword-only separator."""
    if m.get("member_kind") == "property":
        return f"{name}: {m.get('returns', '?')}"
    parts: list[str] = []
    seen_kwonly = False
    for p in m["params"]:
        kind = p.get("kind", "POSITIONAL_OR_KEYWORD")
        if kind == "KEYWORD_ONLY" and not seen_kwonly:
            parts.append("*")
            seen_kwonly = True
        if kind == "VAR_POSITIONAL":
            parts.append("*")
        ann = p.get("annotation", "?")
        seg = f"{p['name']}: {ann}"
        if not p["required"]:
            default = p.get("default")
            seg += f" = {default}" if default is not None else " = None"
        parts.append(seg)
    inner = ", ".join(parts)
    return f"{name}({inner}) -> {m.get('returns', '?')}"


def _render_fields(fields: list[dict[str, Any]]) -> list[str]:
    out = ["| Field | Type | Required |", "|---|---|---|"]
    for f in fields:
        req = "yes" if f.get("required") else "no"
        out.append(f"| `{f['name']}` | `{f['annotation']}` | {req} |")
    return out

def render_page(spec: dict) -> str:
    out: list[str] = []
    w = out.append

    w("# EvidenceScene API Reference")
    w("")
    w(
        f"Generated from the installed package by `tools/build_api_reference.py`. "
        f"SDK `{spec['sdk_version']}` · protocol `{spec['protocol_version']}` · "
        f"spec schema `{spec['spec_schema_version']}`."
    )
    w("")
    w(
        "This page is rendered from `docs/api/api-spec.json`, which is extracted from the "
        "same release artifact. Do not edit either by hand; `tests/test_api_reference.py` "
        "fails when they drift from the SDK."
    )
    w("")

    wc = spec.get("wire_compatibility") or {}
    w("## Wire compatibility")
    w("")
    w(f"- protocol version: `{wc.get('protocol_version', spec['protocol_version'])}`")
    w(f"- negotiation: `{wc.get('negotiation', 'unspecified')}`")
    if wc.get("note"):
        w("")
        w(wc["note"])
    w("")

    w("## Closed vocabularies")
    w("")
    w("| Vocabulary | Values |")
    w("|---|---|")
    for name in sorted(spec.get("vocabularies", {})):
        values = ", ".join(f"`{v}`" for v in spec["vocabularies"][name])
        w(f"| `{name}` | {values} |")
    w("")

    w("## Errors")
    w("")
    w("| Error | Base |")
    w("|---|---|")
    for name in sorted(spec.get("errors", {})):
        base = ", ".join(f"`{b}`" for b in spec["errors"][name].get("base", [])) or "—"
        w(f"| `{name}` | {base} |")
    w("")

    unions = spec.get("union_variants", {})
    if unions:
        w("## Union variants")
        w("")
        w("| Union | Variants |")
        w("|---|---|")
        for name in sorted(unions):
            variants = ", ".join(f"`{v}`" for v in unions[name]["variants"])
            w(f"| `{name}` | {variants} |")
        w("")

    w("## Planes")
    w("")
    for plane_name in sorted(spec.get("planes", {})):
        plane = spec["planes"][plane_name]
        w(f"### `{plane_name}` — `{plane['class']}`")
        w("")
        for mname in sorted(plane["methods"]):
            m = plane["methods"][mname]
            w(f"- `{_render_signature(mname, m)}`  _{m.get('member_kind', 'method')}_")
            doc = (m.get("doc") or "").strip()
            if doc:
                first = doc.splitlines()[0].strip()
                w(f"  - {first}")
        w("")

    for section, key in (("Specs", "specs"), ("Receipts", "receipts")):
        w(f"## {section}")
        w("")
        for name in sorted(spec.get(key, {})):
            entry = spec[key][name]
            w(f"### `{name}`")
            w("")
            doc = (entry.get("doc") or "").strip()
            if doc:
                w(doc.splitlines()[0].strip())
                w("")
            for line in _render_fields(entry["fields"]):
                w(line)
            w("")

    nested = spec.get("nested_payload_fields", {})
    if nested:
        w("## Untyped payload fields")
        w("")
        w(
            "These receipt fields are `Mapping[str, Any]` produced by internal verdict "
            "dataclasses. The typed contract stops here; the keys are not part of it."
        )
        w("")
        w("| Receipt | Fields |")
        w("|---|---|")
        for name in sorted(nested):
            fields = ", ".join(f"`{f}`" for f in nested[name]) or "—"
            w(f"| `{name}` | {fields} |")
        w("")

    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if artifacts are stale")
    args = parser.parse_args(argv)

    spec = build_spec()
    spec_text = json.dumps(spec, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    page_text = render_page(spec)

    if args.check:
        stale = []
        if not SPEC_PATH.exists() or SPEC_PATH.read_text(encoding="utf-8") != spec_text:
            stale.append(str(SPEC_PATH.relative_to(REPO_ROOT)))
        if not PAGE_PATH.exists() or PAGE_PATH.read_text(encoding="utf-8") != page_text:
            stale.append(str(PAGE_PATH.relative_to(REPO_ROOT)))
        if stale:
            print("API reference artifacts are stale:", file=sys.stderr)
            for s in stale:
                print(f"  - {s}", file=sys.stderr)
            print("Run: python tools/build_api_reference.py", file=sys.stderr)
            return 1
        print("API reference artifacts match the installed SDK.")
        return 0

    API_DIR.mkdir(parents=True, exist_ok=True)
    SPEC_PATH.write_text(spec_text, encoding="utf-8")
    PAGE_PATH.write_text(page_text, encoding="utf-8")
    print(f"wrote {SPEC_PATH.relative_to(REPO_ROOT)}")
    print(f"wrote {PAGE_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
