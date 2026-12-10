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
    python -I tools/build_api_reference.py --check  # verify the installed wheel
    python -I tools/build_api_reference.py --site-dir PATH  # stage API into a project site

``--check`` exits non-zero when the artifacts are stale instead of rewriting them.
"""

from __future__ import annotations

import argparse
import inspect
import json
import pathlib
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if not sys.flags.isolated and str(REPO_ROOT) not in sys.path:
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
        field_type = f["annotation"].replace("|", "\\|")
        out.append(f"| `{f['name']}` | `{field_type}` | {req} |")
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
        "This page is rendered from the [machine-readable API spec](api-spec.json), extracted from the "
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

    w("The API spec includes JSON Schema for the serialized results of `Snapshot.evaluate` and")
    w("`Snapshot.find` under `snapshot_result_schemas`. The find schema distinguishes the")
    w("`complete` and `partial` variants by their `kind` field.")
    w("")
    w("## Predicate roles")
    w("")
    w("Use these roles to construct closed claims for `Snapshot.evaluate` and single-projection patterns for `Snapshot.find`.")
    w("")
    w("| Predicate | Role | Type | Allowed projection | Result type |")
    w("|---|---|---|---|---|")
    for predicate, roles in sorted(spec["predicate_roles"].items()):
        for role, entry in sorted(roles.items()):
            marker = entry["projection"] or {}
            role_type = entry["annotation"].replace("|", "\\|")
            w(f"| `{predicate}` | `{role}` | `{role_type}` | `{marker.get('name', '—')}` | `{marker.get('value_type', '—')}` |")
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
            doc = inspect.cleandoc(m.get("doc") or "")
            if doc:
                w("")
                out.extend("  " + line if line else "" for line in doc.splitlines())
                w("")
        w("")

    for section, key in (("Specs", "specs"), ("Receipts", "receipts")):
        w(f"## {section}")
        w("")
        for name in sorted(spec.get(key, {})):
            entry = spec[key][name]
            w(f"### `{name}`")
            w("")
            doc = inspect.cleandoc(entry.get("doc") or "")
            if doc:
                w(doc)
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


def stage_site(directory: pathlib.Path, spec_text: str, page_text: str) -> None:
    """Add the wheel's API to a staged copy of the project page."""
    import markdown  # packaging tool only

    homepage = directory / "index.html"
    home = homepage.read_text(encoding="utf-8")
    entry = '<li><a href="api/">API</a></li>'
    anchor = '<li><a href="#architecture">Architecture</a></li>'
    if entry not in home:
        if home.count(anchor) != 1:
            raise ValueError("cannot locate the Architecture link in the project navigation")
        home = home.replace(anchor, anchor + "\n        " + entry)
    api = directory / "api"
    api.mkdir(exist_ok=True)
    article = markdown.markdown(page_text, extensions=["tables", "toc"])
    (api / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>EvidenceScene API Reference</title>'
        '<style>body{font:1rem/1.55 system-ui,sans-serif;max-width:75rem;margin:auto;padding:1rem}'
        'td,th{padding:.3rem .7rem;text-align:left;border:1px solid #bbb}'
        'table{border-collapse:collapse;display:block;overflow:auto}code{overflow-wrap:anywhere}</style>'
        '<nav><a href="../">EvidenceScene</a></nav><main>' + article + '</main></html>\n',
        encoding="utf-8",
    )
    (api / "api-spec.json").write_text(spec_text, encoding="utf-8")
    homepage.write_text(home, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--site-dir", type=pathlib.Path, help="stage into an existing site (requires Markdown)")
    mode.add_argument("--check", action="store_true", help="fail if artifacts are stale")
    args = parser.parse_args(argv)

    if sys.flags.isolated:
        import evidencescene
        if pathlib.Path(evidencescene.__file__).resolve().parent == REPO_ROOT / "evidencescene":
            parser.error("isolated verification requires a wheel installation outside the checkout")

    spec = build_spec()
    spec_text = json.dumps(spec, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    page_text = render_page(spec)

    if args.site_dir is not None:
        stage_site(args.site_dir, spec_text, page_text)
        return 0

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
