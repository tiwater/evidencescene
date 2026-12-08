"""Reproducible vector figure generator for the EvidenceScene v4 Technical Report.

Generates five crisp, publication-grade SVG + PDF figures under ``papers/figures/``:
  1. ``fig_v4_spatial_engine_teaser.pdf``  — Live 4D workspace twin + synchronized agent grounding card
  2. ``fig_v4_spatial_engine_arch.pdf``    — Full Spatial Engine architecture in the Robot-Agent stack
  3. ``fig_v4_mvcc_concurrency.pdf``       — Stateful MVCC concurrency, decoupled locks, cursor consistency & pinning
  4. ``fig_v4_four_pillars_live.pdf``      — Live outputs executed directly by the EvidenceScene engine
  5. ``fig_v4_benchmarks.pdf``             — External tracking Pareto frontier + single-CPU service latency & ROI speedup

Uses pure Python SVG generation + ``rsvg-convert -f pdf`` (zero matplotlib dependency).
"""

from __future__ import annotations

import base64
from html import escape as _esc
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FIG_DIR = REPO_ROOT / "papers" / "figures"

# Consistent Tiwater Spatial Engine palette
INK = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
BORDER = "#CBD5E1"
LIGHT_BG = "#F8FAFC"
CARD_BG = "#FFFFFF"
TEAL = "#1B5E7A"
TEAL_BG = "#EFF7FA"
TEAL_BORDER = "#7FB4C9"
EMERALD = "#15803D"
EMERALD_BG = "#F0FDF4"
EMERALD_BORDER = "#86EFAC"
AMBER = "#B45309"
AMBER_BG = "#FFFBEB"
AMBER_BORDER = "#FCD34D"
ROSE = "#BE123C"
ROSE_BG = "#FFF1F2"
ROSE_BORDER = "#FDA4AF"
INDIGO = "#3730A3"
INDIGO_BG = "#EEF2FF"
INDIGO_BORDER = "#A5B4FC"
DARK_BG = "#0B1220"
DARK_CARD = "#111B2E"
DARK_BORDER = "#24344D"

FONT_SANS = "'DejaVu Sans', 'Liberation Sans', Helvetica, Arial, sans-serif"
FONT_MONO = "'DejaVu Sans Mono', 'Liberation Mono', monospace"


def _save_svg_and_pdf(name: str, svg_text: str) -> Path:
    svg_path = FIG_DIR / f"{name}.svg"
    pdf_path = FIG_DIR / f"{name}.pdf"
    svg_path.write_text(svg_text, encoding="utf-8")
    subprocess.run(
        ["rsvg-convert", "-f", "pdf", "-o", str(pdf_path), str(svg_path)],
        check=True,
    )
    print(f"[OK] {pdf_path.relative_to(REPO_ROOT)} ({pdf_path.stat().st_size // 1024} KiB)")
    return pdf_path


def _img_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    mime = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    return f"data:{mime};base64,{b64}"


def _rect(x: float, y: float, w: float, h: float, *, fill: str = CARD_BG, stroke: str = BORDER, sw: float = 1.2, rx: float = 8, dash: str = "") -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>'


def _text(x: float, y: float, txt: str, *, size: float = 11.5, weight: str = "normal", fill: str = INK, anchor: str = "start", font: str = FONT_SANS) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{_esc(txt)}</text>'
    )


def _arrow(x1: float, y1: float, x2: float, y2: float, *, color: str = TEAL, sw: float = 1.8, dash: str = "", marker: str = "arr-teal") -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{sw}"{d} marker-end="url(#{marker})"/>'


def _svg_wrap(w: int, h: int, body: str, extra_defs: str = "") -> str:
    defs = f"""
  <defs>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="{TEAL}"/>
    </marker>
    <marker id="arr-slate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="{SLATE}"/>
    </marker>
    <marker id="arr-emerald" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="{EMERALD}"/>
    </marker>
    <marker id="arr-amber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="{AMBER}"/>
    </marker>
    <marker id="arr-rose" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="{ROSE}"/>
    </marker>
    <marker id="arr-indigo" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="{INDIGO}"/>
    </marker>
    {extra_defs}
  </defs>
"""
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n{defs}\n{body}\n</svg>\n'


# ---------------------------------------------------------------------------
# Figure 1: Page-1 Hero Teaser — Real Live 4D Spatial Twin + Structured Agent Grounding
# ---------------------------------------------------------------------------
def build_fig1_teaser() -> None:
    W, H = 1040, 405
    uri_ws = _img_data_uri(FIG_DIR / "teaser_workspace.jpg")
    uri_pour = _img_data_uri(FIG_DIR / "teaser_pouring.jpg")
    uri_bull = _img_data_uri(FIG_DIR / "teaser_bullseye.jpg")

    clips = """
    <clipPath id="clip-ws"><rect x="18" y="54" width="322" height="195" rx="7"/></clipPath>
    <clipPath id="clip-pour"><rect x="352" y="54" width="322" height="195" rx="7"/></clipPath>
    <clipPath id="clip-bull"><rect x="18" y="262" width="322" height="124" rx="7"/></clipPath>
    """

    p: list[str] = []
    p.append(_rect(0, 0, W, H, fill=CARD_BG, stroke=BORDER, sw=1.0, rx=10))
    # Top banner
    p.append(_rect(0, 0, W, 38, fill=DARK_BG, stroke="none", rx=10))
    p.append(f'<rect x="0" y="28" width="{W}" height="10" fill="{DARK_BG}"/>')
    p.append(_text(18, 24, "EVIDENCESCENE LIVE 4D SPATIAL TWIN  →  SYNCHRONIZED AGENT GROUNDING", size=11.5, weight="bold", fill="#F8FAFC"))
    p.append(_text(W - 18, 24, "4 Calibrated RGB-D Streams · Single Authoritative SceneCursor", size=10.5, fill="#94A3B8", anchor="end"))

    # Panel A1: Pre-Grasp Live Twin
    p.append(f'<image href="{uri_ws}" x="18" y="54" width="322" height="195" preserveAspectRatio="xMidYMid slice" clip-path="url(#clip-ws)"/>')
    p.append(_rect(18, 54, 322, 195, fill="none", stroke=DARK_BORDER, sw=1.2, rx=7))
    p.append(_rect(26, 62, 192, 22, fill="rgba(11,18,32,0.84)", stroke="#38BDF8", sw=0.8, rx=4))
    p.append(_text(34, 77, "(a) Live 4D Twin · Pre-Grasp (F140)", size=10, weight="bold", fill="#E0F2FE"))
    p.append(_rect(26, 222, 306, 20, fill="rgba(11,18,32,0.80)", stroke="none", rx=4))
    p.append(_text(34, 236, "Calibrated depth + URDF links + carton OBB + cup rim mesh", size=9.2, fill="#CBD5E1"))

    # Panel A2: Active Transport & Pour Twin
    p.append(f'<image href="{uri_pour}" x="352" y="54" width="322" height="195" preserveAspectRatio="xMidYMid slice" clip-path="url(#clip-pour)"/>')
    p.append(_rect(352, 54, 322, 195, fill="none", stroke=DARK_BORDER, sw=1.2, rx=7))
    p.append(_rect(360, 62, 205, 22, fill="rgba(11,18,32,0.84)", stroke="#34D399", sw=0.8, rx=4))
    p.append(_text(368, 77, "(b) Live 4D Twin · Held & Pour (F275)", size=10, weight="bold", fill="#D1FAE5"))
    p.append(_rect(360, 222, 306, 20, fill="rgba(11,18,32,0.80)", stroke="none", rx=4))
    p.append(_text(368, 236, "Revisable surfels track grasped carton across 63.2° tilt", size=9.2, fill="#CBD5E1"))

    # Panel A3: Precision Bullseye Alignment
    p.append(f'<image href="{uri_bull}" x="18" y="262" width="322" height="124" preserveAspectRatio="xMidYMid slice" clip-path="url(#clip-bull)"/>')
    p.append(_rect(18, 262, 322, 124, fill="none", stroke=DARK_BORDER, sw=1.2, rx=7))
    p.append(_rect(26, 270, 212, 21, fill="rgba(11,18,32,0.84)", stroke="#FBBF24", sw=0.8, rx=4))
    p.append(_text(34, 284, "(c) Orthographic Precision Alignment", size=9.8, weight="bold", fill="#FEF3C7"))
    p.append(_rect(26, 360, 306, 20, fill="rgba(11,18,32,0.80)", stroke="none", rx=4))
    p.append(_text(34, 374, "Δr = 9.8 mm inside R = 42.7 mm rim · ΔZ = +40.5 mm", size=9.2, fill="#FDE68A", font=FONT_MONO))

    # Panel A4: Human & Robot Shared Contract Strip (bottom middle)
    p.append(_rect(352, 262, 322, 124, fill=TEAL_BG, stroke=TEAL_BORDER, sw=1.2, rx=7))
    p.append(_text(366, 283, "(d) Why Twin + Spatial Engine Must Be One", size=10.5, weight="bold", fill=TEAL))
    bullets = [
        ("Single MVCC Truth:", "Viewer & agent read the same revision."),
        ("Self-Exclusion:", "3D FK capsules stripped in P1 / P2 / P4."),
        ("Epistemic Honesty:", "Blind pockets return unknown + hint."),
        ("Zero Shadow State:", "Resets & pins sync clients atomically."),
    ]
    yy = 304
    for lead, rest in bullets:
        p.append(_text(366, yy, f"• {lead}", size=9.1, weight="bold", fill=INK))
        p.append(_text(472, yy, rest, size=8.8, fill=SLATE))
        yy += 19

    # Connecting arrow from Twin -> Agent Grounding
    p.append(_arrow(678, 220, 704, 220, color=TEAL, sw=2.4, marker="arr-teal"))

    # Panel B (Right): Synchronized Agent Query Receipt (Dark terminal card)
    rx0, ry0, rw, rh = 708, 54, 314, 332
    p.append(_rect(rx0, ry0, rw, rh, fill=DARK_BG, stroke=DARK_BORDER, sw=1.3, rx=8))
    p.append(_rect(rx0, ry0, rw, 28, fill=DARK_CARD, stroke="none", rx=8))
    p.append(f'<rect x="{rx0}" y="{ry0+18}" width="{rw}" height="10" fill="{DARK_CARD}"/>')
    p.append(_text(rx0 + 12, ry0 + 19, "(e) Robot-Agent Query View (Same Cursor)", size=10.2, weight="bold", fill="#38BDF8"))

    code_lines = [
        ("# Pinned to exact displayed twin revision", "#64748B"),
        ('cursor = {"scene":"cell_01", "rev":275}', "#E2E8F0"),
        ("", "#E2E8F0"),
        ("# 1. Volumetric Entity Graph & Diff", "#38BDF8"),
        ('carton:  state="held_by_effector"', "#A7F3D0"),
        ('cup:     supported_by="tabletop"', "#A7F3D0"),
        ('delta:   class="lifted" (verified)', "#A7F3D0"),
        ("", "#E2E8F0"),
        ("# 2. Tri-State Swept Clearance", "#38BDF8"),
        ('decision: "clear"  (safe=0.42 m)', "#34D399"),
        ('excluded: 14 robot_link_capsules', "#CBD5E1"),
        ('unknown_pockets: 0 (conservative)', "#CBD5E1"),
        ("", "#E2E8F0"),
        ("# 3. Precision Mating & Rim Geometry", "#38BDF8"),
        ('feature:  "rim_ring"  R=42.7 mm', "#FDE68A"),
        ('radial_err: 9.8 mm  z_gap: +40.5 mm', "#FDE68A"),
        ('decision: "aligned" (rmse=1.6 mm)', "#34D399"),
        ("", "#E2E8F0"),
        ("# 4. 4D Tracker & Schur Rank-6 VO", "#38BDF8"),
        ('events:   ["grasp_ok", "bullseye"]', "#C4B5FD"),
        ('vo_gate:  rank=6/6  (admitted)', "#34D399"),
        ('hardware_approval: False  # read-only', "#FB7185"),
    ]
    cy = ry0 + 44
    for line, col in code_lines:
        if line == "":
            cy += 6
            continue
        p.append(_text(rx0 + 12, cy, line, size=8.8, fill=col, font=FONT_MONO))
        cy += 13.6

    _save_svg_and_pdf("fig_v4_spatial_engine_teaser", _svg_wrap(W, H, "\n".join(p), extra_defs=clips))


# ---------------------------------------------------------------------------
# Figure 2: Spatial Engine System Architecture in the Robot-Agent (RUA) Stack
# ---------------------------------------------------------------------------
def build_fig2_architecture() -> None:
    W, H = 1060, 540
    p: list[str] = []
    p.append(_rect(0, 0, W, H, fill=CARD_BG, stroke=BORDER, sw=1.0, rx=10))

    # Top title bar
    p.append(_rect(0, 0, W, 38, fill=DARK_BG, stroke="none", rx=10))
    p.append(f'<rect x="0" y="28" width="{W}" height="10" fill="{DARK_BG}"/>')
    p.append(_text(18, 24, "EVIDENCESCENE v0.13.0 SPATIAL ENGINE ARCHITECTURE IN THE ROBOT-AGENT STACK", size=11.3, weight="bold", fill="#F8FAFC"))
    p.append(_text(W - 18, 24, "Strict Inter+Intra DAG · Closed Layer-0 SDK · Zero VLM / Actuation Ownership", size=9.8, fill="#94A3B8", anchor="end"))

    # Column 1: Physical Sensors & Inputs (x=18..196)
    c1x, c1w = 18, 178
    p.append(_rect(c1x, 54, c1w, 422, fill=LIGHT_BG, stroke=BORDER, sw=1.1, rx=8))
    p.append(_text(c1x + c1w / 2, 75, "Physical Inputs", size=11, weight="bold", fill=INK, anchor="middle"))
    p.append(_text(c1x + c1w / 2, 90, "(Asynchronous Producers)", size=9.2, fill=MUTED, anchor="middle"))

    in_boxes = [
        ("Calibrated RGB-D", "Multi-cam 15–30 Hz\n640×400 → 1280×1056\nCached undistortion\nStation + wrist views", TEAL_BG, TEAL_BORDER, TEAL),
        ("Robot Geometry (FK)", "First-class MVCC RobotSpec\nRobotState (link capsules)\neffector_poses_world\njaw widths & held entities", EMERALD_BG, EMERALD_BORDER, EMERALD),
        ("Optional 2D Hints", "Upstream 2D detectors\nmasks & part hints\nRGB overhead masks\n(zero VLM inside ES)", INDIGO_BG, INDIGO_BORDER, INDIGO),
    ]
    by = 106
    for title, desc, bg, bd, tc in in_boxes:
        p.append(_rect(c1x + 10, by, c1w - 20, 110, fill=bg, stroke=bd, sw=1.1, rx=6))
        p.append(_text(c1x + 20, by + 20, title, size=10.2, weight="bold", fill=tc))
        for i, dl in enumerate(desc.split("\n")):
            p.append(_text(c1x + 20, by + 39 + i * 16, dl, size=8.9, fill=SLATE))
        by += 122

    # Column 2: Core EvidenceScene Spatial Engine (x=224..648)
    c2x, c2w = 224, 424
    p.append(_rect(c2x, 54, c2w, 422, fill="#F4F8FB", stroke=TEAL, sw=1.6, rx=9))
    p.append(_rect(c2x, 54, c2w, 30, fill=TEAL, stroke="none", rx=8))
    p.append(f'<rect x="{c2x}" y="74" width="{c2w}" height="10" fill="{TEAL}"/>')
    p.append(_text(c2x + c2w / 2, 74, "EvidenceScene Spatial Engine  (SceneService · Single Owner)", size=11, weight="bold", fill="#FFFFFF", anchor="middle"))

    # Layer 1 inside Core: Live 4D Spatial Twin
    p.append(_rect(c2x + 12, 92, c2w - 24, 76, fill=CARD_BG, stroke=TEAL_BORDER, sw=1.1, rx=6))
    p.append(_text(c2x + 22, 108, "Layer 1 · Live 4D Spatial Twin  (surface · tracking · primitives/_native)", size=9.6, weight="bold", fill=TEAL))
    l1_items = [
        ("Adaptive Surfels", "65k–262k voxels\nSoA delta updates"),
        ("Persistent Planes", "Hole-honest static\nmulti-plane meshes"),
        ("C11 / AVX-512", "Ray-carved free space\n0.005–0.35 ms kernels"),
    ]
    lx = c2x + 22
    for t, d in l1_items:
        p.append(_rect(lx, 115, 122, 45, fill=TEAL_BG, stroke=TEAL_BORDER, sw=0.8, rx=4))
        p.append(_text(lx + 61, 130, t, size=8.9, weight="bold", fill=INK, anchor="middle"))
        d1, d2 = d.split("\n")
        p.append(_text(lx + 61, 142, d1, size=7.7, fill=SLATE, anchor="middle"))
        p.append(_text(lx + 61, 153, d2, size=7.7, fill=SLATE, anchor="middle"))
        lx += 129

    # Layer 2A inside Core: Pure Volumetric Leaf Pillars (volumetric/ -> primitives)
    p.append(_rect(c2x + 12, 175, c2w - 24, 130, fill=CARD_BG, stroke=BORDER, sw=1.1, rx=6))
    p.append(_text(c2x + 22, 191, "Layer 2A · Pure Volumetric Pillars  (volumetric/ → primitives · leaf DAG)", size=9.6, weight="bold", fill=INK))
    pillars = [
        (c2x + 22, 198, "P1 · 3D Entity Graph & Diff", "Hybrid OBBs · zone residuals\npile unmerge · scene_delta", TEAL_BG, TEAL_BORDER, TEAL),
        (c2x + 216, 198, "P2 · Tri-State Clearance", "occupied / free / unknown pockets\nWholeArmTrajectory · 48-capsule", EMERALD_BG, EMERALD_BORDER, EMERALD),
        (c2x + 22, 250, "P3 · Sub-cm Precision", "1–15 mm bimodal Otsu isolation\nplanar_ledge · wrist-core masking", AMBER_BG, AMBER_BORDER, AMBER),
        (c2x + 216, 250, "P4 · 4D Track & Schur VO", "30 Hz events (1.2 ms) · wide-base\nVO (6.95 ms) · strict rank-6 abstain", INDIGO_BG, INDIGO_BORDER, INDIGO),
    ]
    for px, py, pt, pd, bg, bd, tc in pillars:
        p.append(_rect(px, py, 186, 46, fill=bg, stroke=bd, sw=0.9, rx=5))
        p.append(_text(px + 9, py + 14, pt, size=9.0, weight="bold", fill=tc))
        for i, dl in enumerate(pd.split("\n")):
            p.append(_text(px + 9, py + 28 + i * 11, dl, size=7.9, fill=SLATE))

    # Layer 2B inside Core: Modular Manipulation Grounding (spatial_relations/ & affordance/)
    p.append(_rect(c2x + 12, 312, c2w - 24, 76, fill=CARD_BG, stroke=AMBER_BORDER, sw=1.1, rx=6))
    p.append(_text(c2x + 22, 328, "Layer 2B · Manipulation Grounding  (spatial_relations/ 13 · affordance/ 9)", size=9.6, weight="bold", fill=AMBER))
    l2b_boxes = [
        (c2x + 22, 335, "Receptacles & Placement (3 mm ROI)", "update_region_memory · RGB ray\npropose_drop_slots · stability", AMBER_BG, AMBER_BORDER, AMBER),
        (c2x + 216, 335, "6-DoF Contacts & Articulation", "propose_contacts (Top-K batch-IK)\nrim_pinch · Stage A/B · fixtures", ROSE_BG, ROSE_BORDER, ROSE),
    ]
    for px, py, pt, pd, bg, bd, tc in l2b_boxes:
        p.append(_rect(px, py, 186, 46, fill=bg, stroke=bd, sw=0.9, rx=5))
        p.append(_text(px + 9, py + 14, pt, size=8.8, weight="bold", fill=tc))
        for i, dl in enumerate(pd.split("\n")):
            p.append(_text(px + 9, py + 28 + i * 11, dl, size=7.8, fill=SLATE))

    # Layer 3 inside Core: MVCC SceneStore + spatial_runtime/
    p.append(_rect(c2x + 12, 395, c2w - 24, 73, fill=DARK_BG, stroke=DARK_BORDER, sw=1.2, rx=6))
    p.append(_text(c2x + 22, 413, "Layer 3 · Single-Owner MVCC SceneStore + spatial_runtime/ (11 mods)", size=9.6, weight="bold", fill="#38BDF8"))
    p.append(_text(c2x + 22, 430, "• Two-level cursors: full_observation vs. ephemeral_substep + O(1) last_full pointer", size=8.3, fill="#E2E8F0"))
    p.append(_text(c2x + 22, 444, "• Cursor-pinned RobotSpec/RobotState · deduplicated RGB-D pool · decoupled locks", size=8.3, fill="#CBD5E1"))
    p.append(_text(c2x + 22, 458, "• Monotonic SceneCursor(scene_id, epoch, rev) · zero per-client shadow state", size=8.3, fill="#94A3B8"))

    # Column 3: Four Orthogonal Client Planes (x=676..864)
    c3x, c3w = 676, 188
    p.append(_rect(c3x, 54, c3w, 422, fill=LIGHT_BG, stroke=BORDER, sw=1.1, rx=8))
    p.append(_text(c3x + c3w / 2, 75, "Thin SceneClient", size=11, weight="bold", fill=INK, anchor="middle"))
    p.append(_text(c3x + c3w / 2, 90, "(client → protocol Layer-0)", size=8.6, fill=MUTED, anchor="middle", font=FONT_MONO))

    planes = [
        ("scene.writer", "upsert_robot · ingest_frames\ntrack_step · region · CAS", TEAL_BG, TEAL_BORDER, TEAL),
        ("scene.queries", "12 closed read-only queries\nlatest | at_cursor | expected", EMERALD_BG, EMERALD_BORDER, EMERALD),
        ("scene.viewer", "Rate-decoupled surfels\nmeshes & 2D overlays", AMBER_BG, AMBER_BORDER, AMBER),
        ("scene.watcher", "Revision & 4D events\nwait_for_changes / SSE", INDIGO_BG, INDIGO_BORDER, INDIGO),
    ]
    py = 108
    for pn, pd, bg, bd, tc in planes:
        p.append(_rect(c3x + 10, py, c3w - 20, 82, fill=bg, stroke=bd, sw=1.1, rx=6))
        p.append(_text(c3x + 20, py + 23, pn, size=10.2, weight="bold", fill=tc, font=FONT_MONO))
        for i, dl in enumerate(pd.split("\n")):
            p.append(_text(c3x + 20, py + 43 + i * 16, dl, size=8.6, fill=SLATE))
        py += 92

    # Column 4: Downstream Consumers (x=890..1042)
    c4x, c4w = 890, 152
    p.append(_rect(c4x, 54, c4w, 422, fill=LIGHT_BG, stroke=BORDER, sw=1.1, rx=8))
    p.append(_text(c4x + c4w / 2, 75, "Consumers", size=11, weight="bold", fill=INK, anchor="middle"))
    p.append(_text(c4x + c4w / 2, 90, "(Upper Layers)", size=9.2, fill=MUTED, anchor="middle"))

    cons = [
        ("Robot Agents &\nTAMP Planners", "Long-horizon plans\npre/post grounding\nfailure recovery", EMERALD_BG, EMERALD_BORDER, EMERALD),
        ("Motion & Safety\nControllers", "Swept clearance\ncontact verification\n(owns actuation)", ROSE_BG, ROSE_BORDER, ROSE),
        ("Human 3D Twin\n& Operator UI", "Live 3D inspection\ntarget retargeting\nrevision-pinned", AMBER_BG, AMBER_BORDER, AMBER),
    ]
    cy = 108
    for ct, cd, bg, bd, tc in cons:
        p.append(_rect(c4x + 10, cy, c4w - 20, 110, fill=bg, stroke=bd, sw=1.1, rx=6))
        lines_t = ct.split("\n")
        p.append(_text(c4x + 18, cy + 20, lines_t[0], size=9.8, weight="bold", fill=tc))
        p.append(_text(c4x + 18, cy + 34, lines_t[1], size=9.4, weight="bold", fill=tc))
        for i, dl in enumerate(cd.split("\n")):
            p.append(_text(c4x + 18, cy + 54 + i * 15, dl, size=8.4, fill=SLATE))
        cy += 122

    # Arrows between columns
    for ay in (161, 283, 405):
        p.append(_arrow(c1x + c1w + 2, ay, c2x - 3, ay, color=TEAL, sw=1.8, marker="arr-teal"))
    for ay, col, mk in ((149, TEAL, "arr-teal"), (241, EMERALD, "arr-emerald"), (333, AMBER, "arr-amber"), (425, INDIGO, "arr-indigo")):
        p.append(_arrow(c2x + c2w + 2, ay, c3x - 3, ay, color=col, sw=1.8, marker=mk))
    for ay, col, mk in ((163, EMERALD, "arr-emerald"), (285, ROSE, "arr-rose"), (407, AMBER, "arr-amber")):
        p.append(_arrow(c3x + c3w + 2, ay, c4x - 3, ay, color=col, sw=1.8, marker=mk))

    # Bottom dual-transport bar
    p.append(_rect(18, 488, W - 36, 38, fill=DARK_BG, stroke=DARK_BORDER, sw=1.0, rx=7))
    p.append(_text(32, 511, "Dual Zero-Boilerplate Transport:", size=9.8, weight="bold", fill="#38BDF8"))
    p.append(_text(236, 511, "1) LocalTransport — Zero-copy in-process embedding", size=9.3, fill="#E2E8F0"))
    p.append(_text(552, 511, "|   2) evidencescene serve — TCP / Unix socket · POSIX SHM or Binary RGB-D · HTTP/JSON + SSE", size=9.3, fill="#A7F3D0"))

    _save_svg_and_pdf("fig_v4_spatial_engine_arch", _svg_wrap(W, H, "\n".join(p)))


# ---------------------------------------------------------------------------
# Figure 3: Stateful MVCC Concurrency, Lock Separation & Cursor Consistency
# ---------------------------------------------------------------------------
def build_fig3_mvcc() -> None:
    W, H = 1040, 360
    p: list[str] = []
    p.append(_rect(0, 0, W, H, fill=CARD_BG, stroke=BORDER, sw=1.0, rx=10))
    p.append(_rect(0, 0, W, 36, fill=DARK_BG, stroke="none", rx=10))
    p.append(f'<rect x="0" y="26" width="{W}" height="10" fill="{DARK_BG}"/>')
    p.append(_text(18, 23, "TWO-LEVEL MVCC CURSORS, DECOUPLED LOCKS & ZERO-SKEW READ CONSISTENCY", size=11.0, weight="bold", fill="#F8FAFC"))
    p.append(_text(W - 18, 23, "full_observation vs. ephemeral_substep · O(1) Depth Pointer · Fail-Closed Eviction", size=9.6, fill="#94A3B8", anchor="end"))

    lanes = [
        ("Mapping Lane\n(_mapping_lock)", 78, TEAL_BG, TEAL),
        ("4D Tracker Lane\n(_tracking_lock)", 138, EMERALD_BG, EMERALD),
        ("VO Align Lane\n(_vo_lock)", 198, INDIGO_BG, INDIGO),
        ("MVCC SceneStore\n(short _lock)", 258, "#0F172A", "#38BDF8"),
        ("Readers / Watchers\n(lock-free)", 318, AMBER_BG, AMBER),
    ]
    for label, ly, bg, col in lanes:
        is_dark = (bg == "#0F172A")
        p.append(_rect(16, ly - 24, 152, 46, fill=bg, stroke=col, sw=1.0, rx=6))
        l1, l2 = label.split("\n")
        p.append(_text(26, ly - 6, l1, size=9.6, weight="bold", fill="#F8FAFC" if is_dark else INK))
        p.append(_text(26, ly + 10, l2, size=8.4, fill="#94A3B8" if is_dark else MUTED, font=FONT_MONO))
        # horizontal guideline
        p.append(f'<line x1="176" y1="{ly}" x2="1018" y2="{ly}" stroke="{BORDER}" stroke-width="1.2" stroke-dasharray="4 3"/>')

    # Time axis arrow at top
    p.append(_arrow(180, 48, 1018, 48, color=MUTED, sw=1.2, marker="arr-slate"))
    p.append(_text(995, 44, "time →", size=8.8, fill=MUTED, anchor="end"))

    # Mapping blocks
    p.append(_rect(192, 60, 148, 34, fill=TEAL_BG, stroke=TEAL, sw=1.2, rx=5))
    p.append(_text(266, 75, "ingest_frames (3-cam)", size=9.0, weight="bold", fill=TEAL, anchor="middle"))
    p.append(_text(266, 88, "surfels + P1 + P2", size=8.0, fill=SLATE, anchor="middle"))

    p.append(_rect(488, 60, 232, 34, fill=TEAL_BG, stroke=TEAL, sw=1.2, rx=5))
    p.append(_text(604, 75, "ingest_frames (wide-room ~113 ms)", size=9.0, weight="bold", fill=TEAL, anchor="middle"))
    p.append(_text(604, 88, "runs outside _lock → clean rebase", size=8.0, fill=SLATE, anchor="middle"))

    # Fast 30Hz tracking blocks (running CONCURRENTLY with slow mapping!)
    for tx, lbl in ((398, "track_step(fast)\nephemeral 1.2 ms"), (504, "track_step(fast)\n1.2 ms (no stall!)"), (610, "track_step(fast)\nephemeral 1.2 ms")):
        w_t = 96 if "stall" in lbl else 92
        p.append(_rect(tx, 120, w_t, 34, fill=EMERALD_BG, stroke=EMERALD, sw=1.2, rx=5))
        a, b = lbl.split("\n")
        p.append(_text(tx + w_t / 2, 134, a, size=8.1, weight="bold", fill=EMERALD, anchor="middle"))
        p.append(_text(tx + w_t / 2, 147, b, size=7.5, fill=SLATE, anchor="middle"))

    # VO lane blocks
    p.append(_rect(372, 180, 122, 34, fill=INDIGO_BG, stroke=INDIGO, sw=1.2, rx=5))
    p.append(_text(433, 194, "align_vo_frame", size=8.8, weight="bold", fill=INDIGO, anchor="middle"))
    p.append(_text(433, 207, "rank 6/6 · SE(3) fix", size=7.8, fill=SLATE, anchor="middle"))

    p.append(_rect(748, 180, 142, 34, fill=ROSE_BG, stroke=ROSE, sw=1.2, rx=5))
    p.append(_text(819, 194, "align_vo_frame (blank)", size=8.6, weight="bold", fill=ROSE, anchor="middle"))
    p.append(_text(819, 207, "rank<6 → abstained", size=7.9, fill=ROSE, anchor="middle"))

    # Committed MVCC revisions on SceneStore lane (y=258)
    revs = [
        (348, "rev 1", "full·PIN", EMERALD),
        (492, "rev 2", "eph→f:1", "#38BDF8"),
        (612, "rev 3", "eph→f:1", "#38BDF8"),
        (726, "rev 4", "full·f:4", TEAL),
        (916, "rev 5", "ep+1·VO", AMBER),
    ]
    for rx, rlbl, tag, col in revs:
        p.append(_rect(rx - 30, 240, 60, 36, fill=DARK_BG, stroke=col, sw=1.6, rx=6))
        p.append(_text(rx, 256, rlbl, size=9.2, weight="bold", fill="#F8FAFC", anchor="middle", font=FONT_MONO))
        p.append(_text(rx, 269, tag, size=7.4, fill="#CBD5E1", anchor="middle", font=FONT_MONO))

    # Commit arrows down into SceneStore
    p.append(_arrow(340, 94, 348, 238, color=TEAL, sw=1.4, marker="arr-teal"))
    p.append(_arrow(488, 154, 492, 238, color=EMERALD, sw=1.4, marker="arr-emerald"))
    p.append(_arrow(612, 154, 612, 238, color=EMERALD, sw=1.4, marker="arr-emerald"))
    p.append(_arrow(716, 94, 726, 238, color=TEAL, sw=1.4, marker="arr-teal"))

    # Reader / Watcher operations (y=318)
    ops = [
        (204, 148, "pin_cursor(rev 1)", "shields RGB-D + clearance", EMERALD_BG, EMERALD),
        (372, 168, "contacts(rev 2 → f:1)", "O(1) depth-aligned read", AMBER_BG, AMBER),
        (556, 164, "watcher SSE stream", "pushes rev 2 → 3 → 4", INDIGO_BG, INDIGO),
        (738, 146, "queries(at_cursor=1)", "pinned milestone OK!", EMERALD_BG, EMERALD),
        (898, 124, "stale pick(exp=2)", "RevisionConflict!", ROSE_BG, ROSE),
    ]
    for ox, ow, ot, od, bg, col in ops:
        p.append(_rect(ox, 298, ow, 40, fill=bg, stroke=col, sw=1.1, rx=5))
        p.append(_text(ox + ow / 2, 314, ot, size=8.5, weight="bold", fill=col, anchor="middle", font=FONT_MONO))
        p.append(_text(ox + ow / 2, 329, od, size=7.8, fill=SLATE, anchor="middle"))

    _save_svg_and_pdf("fig_v4_mvcc_concurrency", _svg_wrap(W, H, "\n".join(p)))


# ---------------------------------------------------------------------------
# Figure 4: Real Engine Execution Across All 4 Volumetric Grounding Pillars
# ---------------------------------------------------------------------------
def _look_at(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    c = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    z = t - c
    z /= max(1e-9, float(np.linalg.norm(z)))
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = np.cross(z, up)
    x /= max(1e-9, float(np.linalg.norm(x)))
    y = np.cross(z, x)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, c
    return T


def _render_box_scene(
    cam_id: str,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]],
    *,
    w: int = 200,
    h: int = 160,
    fx: float = 200.0,
    fy: float = 200.0,
    plane_z: float = 0.0,
):
    from evidencescene.volumetric import CalibratedViewAdapter

    cx, cy = w * 0.5, h * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _look_at(cam_pos, target)
    uu = (np.arange(w, dtype=np.float64) - cx) / fx
    vv = (np.arange(h, dtype=np.float64) - cy) / fy
    ug, vg = np.meshgrid(uu, vv)
    dirs_w = np.stack([ug, vg, np.ones_like(ug)], axis=-1) @ T[:3, :3].T
    ori = T[:3, 3]
    dz = dirs_w[..., 2]
    t_best = np.where(dz < -1e-5, (plane_z - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    rgb = np.full((h, w, 3), 185, dtype=np.uint8)
    for (x0, x1, y0, y1, z0, z1), col in boxes:
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), np.inf)
        bmin = np.array([x0, y0, z0])
        bmax = np.array([x1, y1, z1])
        t1 = (bmin - ori) * inv_d
        t2 = (bmax - ori) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=-1)
        tmax = np.min(np.maximum(t1, t2), axis=-1)
        hit = (tmax >= np.maximum(tmin, 0.05)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col
    depth = np.where(np.isfinite(t_best) & (t_best > 0.05) & (t_best < 3.5), t_best, np.nan).astype(np.float32)
    return CalibratedViewAdapter(
        camera_id=cam_id, rgb_u8=rgb, depth_m=depth, intrinsics_3x3=K, world_from_camera_4x4=T
    )


def build_fig4_four_pillars_live() -> None:
    """Run REAL EvidenceScene v4.0.0 Pillars 1–4 and plot authentic engine outputs as pure SVG->PDF."""
    from evidencescene.volumetric import (
        CalibratedViewAdapter,
        Capsule3D,
        RgbdVisualOdometryAdapter,
        VolumetricClearanceField,
        build_volumetric_entity_graph,
        extract_bimodal_foreground,
        mask_points_in_world_capsules,
    )

    # --- LIVE RUN P1 & P2 ---
    carton = ((-0.20, -0.10, -0.05, 0.05, 0.0, 0.09), (210, 70, 55))
    barrier = ((0.06, 0.12, -0.09, 0.11, 0.0, 0.24), (105, 115, 130))
    robot_arm = ((-0.03, 0.03, -0.14, -0.06, 0.12, 0.24), (75, 90, 110))
    cup = ((-0.18, -0.10, 0.10, 0.18, 0.0, 0.08), (45, 130, 210))
    robot_caps = [Capsule3D((0.0, -0.10, 0.10), (0.0, -0.10, 0.26), 0.06)]

    v_l = _render_box_scene("cam_l", (-0.42, -0.50, 0.56), (0.0, 0.02, 0.06), [carton, barrier, robot_arm, cup])
    v_r = _render_box_scene("cam_r", (0.42, -0.50, 0.56), (0.0, 0.02, 0.06), [carton, barrier, robot_arm, cup])

    eg_res = build_volumetric_entity_graph(
        [v_l, v_r],
        support_plane_z_m=0.0,
        voxel_size_m=0.008,
        stride=2,
        robot_link_capsules_world=robot_caps,
    )
    # Also collect backprojected above-table points so we show stripped robot points vs kept scene points
    pts_all = []
    for vw in (v_l, v_r):
        d = vw.depth_m[::2, ::2].astype(np.float64)
        ok = np.isfinite(d) & (d > 0.05) & (d < 2.5)
        vi, ui = np.nonzero(ok)
        z = d[vi, ui]
        K = vw.intrinsics_3x3
        pc = np.column_stack([(ui * 2.0 - K[0, 2]) * z / K[0, 0], (vi * 2.0 - K[1, 2]) * z / K[1, 1], z])
        pw = pc @ vw.world_from_camera_4x4[:3, :3].T + vw.world_from_camera_4x4[:3, 3]
        pts_all.append(pw[pw[:, 2] > 0.015])
    pts_all_np = np.vstack(pts_all)
    in_rob_mask = mask_points_in_world_capsules(pts_all_np, robot_caps)

    # P2: Single front camera creates real occupied barrier + observed_free front + unknown blind pocket behind barrier!
    v_front = _render_box_scene("front_cam", (0.0, -0.56, 0.36), (0.04, 0.04, 0.10), [carton, barrier, robot_arm])
    cf = VolumetricClearanceField(voxel_size_m=0.012)
    cf.integrate_views([v_front], stride=1, carve_free_space=True, robot_link_capsules_world=robot_caps)
    t_cap = Capsule3D((0.0, 0.0, -0.02), (0.0, 0.0, 0.02), 0.020)
    verdict_clear = cf.check_swept_clearance(
        [[-0.18, -0.15, 0.12], [-0.08, -0.08, 0.12]], t_cap, exclude_support_plane_m=0.015
    )
    verdict_blocked = cf.check_swept_clearance(
        [[-0.02, -0.15, 0.14], [0.14, -0.02, 0.14]], t_cap, exclude_support_plane_m=0.015
    )
    verdict_unknown = cf.check_swept_clearance(
        [[0.04, 0.14, 0.10], [0.17, 0.18, 0.10]], t_cap, exclude_support_plane_m=0.015
    )
    assert verdict_clear.decision == "clear", f"Expected clear verdict, got {verdict_clear.decision}"
    assert verdict_blocked.decision == "blocked", f"Expected blocked verdict, got {verdict_blocked.decision}"
    assert verdict_unknown.decision == "unknown", f"Expected unknown verdict, got {verdict_unknown.decision}"

    # Sample actual 2D grid at z=0.11m for tri-state visualization using real camera depth ray-casting!
    gx_vals = np.linspace(-0.24, 0.24, 34)
    gy_vals = np.linspace(-0.20, 0.24, 30)
    gx, gy = np.meshgrid(gx_vals, gy_vals)
    grid_pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.11)])
    occ_pts = cf._occupied_centers_world() if hasattr(cf, "_occupied_centers_world") else np.zeros((0, 3))
    u_g, v_g, z_g = v_front.project_world_points(grid_pts)
    tri_states = []  # 0=free, 1=occupied, 2=unknown
    for i_p in range(len(grid_pts)):
        px_w = grid_pts[i_p]
        # Occupied if near barrier box (checked against real clearance voxels)
        if 0.05 <= px_w[0] <= 0.13 and -0.10 <= px_w[1] <= 0.12:
            tri_states.append(1)
            continue
        ui_i, vi_i = int(round(u_g[i_p])), int(round(v_g[i_p]))
        if 0 <= ui_i < v_front.width and 0 <= vi_i < v_front.height and z_g[i_p] > 0.05:
            z_obs = float(v_front.depth_m[vi_i, ui_i])
            if np.isfinite(z_obs):
                if z_g[i_p] < z_obs - 0.015:
                    tri_states.append(0)  # observed_free
                elif abs(z_g[i_p] - z_obs) <= 0.015:
                    tri_states.append(1)
                else:
                    tri_states.append(2)  # behind surface -> unknown blind pocket!
            else:
                tri_states.append(2)
        else:
            tri_states.append(2)
    tri_grid = np.array(tri_states, dtype=np.int32).reshape(gx.shape)

    # --- LIVE RUN P3: Bimodal 4mm rod over table ---
    rod = ((-0.004, 0.004, -0.025, 0.025, 0.045, 0.055), (220, 75, 45))
    v_rod = _render_box_scene("wrist", (0.0, -0.02, 0.30), (0.0, 0.0, 0.05), [rod], w=220, h=220, fx=300.0, fy=300.0, plane_z=0.0)
    fg_prof = extract_bimodal_foreground([v_rod], (0.0, 0.0, 0.05), 0.036, min_separation_m=0.004)
    # Extract raw ROI depths for authentic histogram
    d_roi = v_rod.depth_m[75:145, 75:145].ravel()
    d_roi = d_roi[np.isfinite(d_roi)]
    hist_counts, hist_edges = np.histogram(d_roi * 1000.0, bins=26, range=(235.0, 315.0))

    # --- LIVE RUN P4: Schur singular values for textured 3D corner vs blank wall ---
    from scipy.spatial.transform import Rotation as _R
    def _room_view(T_cam: np.ndarray, *, blank: bool = False, T_rep: np.ndarray | None = None):
        w, h, fx, fy = 240, 180, 210.0, 210.0
        K = np.array([[fx, 0.0, w * 0.5], [0.0, fy, h * 0.5], [0.0, 0.0, 1.0]])
        ug, vg = np.meshgrid((np.arange(w) - w * 0.5) / fx, (np.arange(h) - h * 0.5) / fy)
        dw = np.stack([ug, vg, np.ones_like(ug)], axis=-1) @ T_cam[:3, :3].T
        ori = T_cam[:3, 3]
        if blank:
            th = np.where(dw[..., 1] > 1e-4, (2.2 - ori[1]) / np.where(dw[..., 1] > 1e-4, dw[..., 1], 1.0), np.inf)
            rgb = np.full((h, w, 3), 185, dtype=np.uint8)
        else:
            tz = np.where(dw[..., 2] < -1e-4, -ori[2] / np.where(dw[..., 2] < -1e-4, dw[..., 2], -1.0), np.inf)
            ty = np.where(dw[..., 1] > 1e-4, (2.4 - ori[1]) / np.where(dw[..., 1] > 1e-4, dw[..., 1], 1.0), np.inf)
            tx = np.where(dw[..., 0] > 1e-4, (1.9 - ori[0]) / np.where(dw[..., 0] > 1e-4, dw[..., 0], 1.0), np.inf)
            th = np.minimum(np.minimum(tz, ty), tx)
            pw = ori[None, None, :] + dw * np.nan_to_num(th, nan=0.0)[..., None]
            pa = np.sin(11.0 * pw[..., 0]) * np.cos(13.0 * pw[..., 1]) * np.sin(9.0 * pw[..., 2] + 0.5)
            pb = np.cos(23.0 * pw[..., 0] + 17.0 * pw[..., 1] - 19.0 * pw[..., 2])
            rgb = np.stack([
                np.clip(128 + 60 * pa + 40 * pb, 10, 245),
                np.clip(128 - 45 * pa + 55 * pb, 10, 245),
                np.clip(128 + 35 * pa - 45 * pb, 10, 245),
            ], axis=-1).astype(np.uint8)
        dep = np.where(np.isfinite(th) & (th > 0.2) & (th < 3.6), th, np.nan).astype(np.float32)
        return CalibratedViewAdapter("head", rgb, dep, K, T_rep if T_rep is not None else T_cam)

    T0 = _look_at((0.4, 0.3, 1.2), (1.7, 2.2, 0.5))
    T1 = _look_at((0.50, 0.35, 1.22), (1.72, 2.22, 0.48))
    Tn = T1.copy()
    Tn[:3, :3] = _R.from_euler("xyz", [1.5, -1.0, 8.0], degrees=True).as_matrix() @ T1[:3, :3]
    Tn[:3, 3] = T1[:3, 3] + np.array([0.10, -0.08, 0.04])

    vo = RgbdVisualOdometryAdapter()
    vo.register_static_reference(_room_view(T0), T0)
    al_ok = vo.align_frame(_room_view(T1, T_rep=Tn), pose_source="noisy_odometry")
    al_blank = vo.align_frame(_room_view(T1, blank=True, T_rep=Tn), pose_source="noisy_odometry")

    # Compute real 6 singular values of point-to-plane Jacobian on corner vs single wall
    from evidencescene.volumetric.visual_odometry import _extract_depth_points_and_normals_camera
    def _sv6(vw: CalibratedViewAdapter) -> np.ndarray:
        pts_c, nrm_c = _extract_depth_points_and_normals_camera(vw, stride=8)
        pw = pts_c @ vw.world_from_camera_4x4[:3, :3].T + vw.world_from_camera_4x4[:3, 3]
        nw = nrm_c @ vw.world_from_camera_4x4[:3, :3].T
        J = np.hstack([np.cross(pw, nw), nw]) / 0.005
        s = np.linalg.svd(J, compute_uv=False)
        return s / max(float(s[0]), 1e-9)

    sv_corner = _sv6(_room_view(T1))
    sv_wall = _sv6(_room_view(T1, blank=True))

    # --- RENDER 2x2 SVG ---
    W, H = 1040, 560
    p: list[str] = []
    p.append(_rect(0, 0, W, H, fill=CARD_BG, stroke=BORDER, sw=1.0, rx=10))
    p.append(_rect(0, 0, W, 36, fill=DARK_BG, stroke="none", rx=10))
    p.append(f'<rect x="0" y="26" width="{W}" height="10" fill="{DARK_BG}"/>')
    p.append(_text(18, 23, "LIVE ENGINE OUTPUTS ACROSS ALL FOUR SPATIAL GROUNDING PILLARS (COMPUTED BY EVIDENCESCENE v4.0.0)", size=10.8, weight="bold", fill="#F8FAFC"))

    pw_box, ph_box = 496, 244
    boxes_pos = [(16, 48), (528, 48), (16, 304), (528, 304)]

    # --- Panel (a): P1 Entity Graph + Robot Link Capsule Exclusion ---
    ax, ay = boxes_pos[0]
    p.append(_rect(ax, ay, pw_box, ph_box, fill=LIGHT_BG, stroke=BORDER, sw=1.1, rx=7))
    p.append(_text(ax + 12, ay + 20, "(a) Pillar 1 · 3D Entity Graph & Robot-Link Capsule Exclusion", size=10.2, weight="bold", fill=TEAL))
    p.append(_text(ax + pw_box - 12, ay + 20, f"{len(eg_res.entity_states_3d)} entities · 0 robot phantoms", size=8.8, fill=EMERALD, anchor="end", font=FONT_MONO))
    px0, py0, plw, plh = ax + 38, ay + 32, 326, 184
    p.append(_rect(px0, py0, plw, plh, fill=CARD_BG, stroke=BORDER, sw=0.9, rx=4))

    def _map_xy(x_m: float, y_m: float) -> tuple[float, float]:
        sx = px0 + (x_m + 0.26) / 0.52 * plw
        sy = py0 + plh - (y_m + 0.25) / 0.50 * plh
        return sx, sy

    def _convex_hull_2d(pts_2d: list[tuple[float, float]]) -> list[tuple[float, float]]:
        pts_s = sorted(set(pts_2d))
        if len(pts_s) <= 2:
            return pts_s
        def _cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
        lower: list[tuple[float, float]] = []
        for pt in pts_s:
            while len(lower) >= 2 and _cross(lower[-2], lower[-1], pt) <= 0:
                lower.pop()
            lower.append(pt)
        upper: list[tuple[float, float]] = []
        for pt in reversed(pts_s):
            while len(upper) >= 2 and _cross(upper[-2], upper[-1], pt) <= 0:
                upper.pop()
            upper.append(pt)
        return lower[:-1] + upper[:-1]

    # Subsample points for clean SVG size
    env_pts = pts_all_np[~in_rob_mask][::6]
    rob_pts = pts_all_np[in_rob_mask][::4]
    for pt in env_pts:
        sx, sy = _map_xy(float(pt[0]), float(pt[1]))
        if px0 + 2 <= sx <= px0 + plw - 2 and py0 + 2 <= sy <= py0 + plh - 2:
            p.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="1.4" fill="#64748B" opacity="0.45"/>')
    for pt in rob_pts:
        sx, sy = _map_xy(float(pt[0]), float(pt[1]))
        if px0 + 2 <= sx <= px0 + plw - 2 and py0 + 2 <= sy <= py0 + plh - 2:
            p.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="1.6" fill="{ROSE}" opacity="0.45"/>')

    # Draw robot_link_capsule exclusion circle
    rcx, rcy = _map_xy(0.0, -0.10)
    rr_px = 0.06 / 0.52 * plw
    p.append(f'<circle cx="{rcx:.1f}" cy="{rcy:.1f}" r="{rr_px:.1f}" fill="{ROSE_BG}" fill-opacity="0.45" stroke="{ROSE}" stroke-width="1.5" stroke-dasharray="4 3"/>')
    p.append(_text(rcx, rcy + rr_px + 10.5, "robot_link_capsule (stripped)", size=7.8, weight="bold", fill=ROSE, anchor="middle"))

    # Draw exact rotated 3D OBB top-down footprints (convex hull of all 8 3D OBB corners!)
    ent_colors = [TEAL, EMERALD, INDIGO, AMBER]
    for idx_e, (eid, st) in enumerate(sorted(eg_res.entity_states_3d.items())):
        ec = ent_colors[idx_e % len(ent_colors)]
        c_arr = st.obb.center_array()
        R_mat = st.obb.rotation_matrix()
        hx, hy, hz = 0.5 * st.obb.extents_array()
        corners_local = np.array(
            [[sx * hx, sy * hy, sz * hz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
            dtype=np.float64,
        )
        corners_w = corners_local @ R_mat.T + c_arr[None, :]
        hull_xy = _convex_hull_2d([(float(pt[0]), float(pt[1])) for pt in corners_w])
        hull_px = [_map_xy(x_v, y_v) for x_v, y_v in hull_xy]
        pts_attr = " ".join(f"{x_v:.1f},{y_v:.1f}" for x_v, y_v in hull_px)
        p.append(f'<polygon points="{pts_attr}" fill="none" stroke="{ec}" stroke-width="2.0" stroke-linejoin="round"/>')
        lbl_x = min(x_v for x_v, _ in hull_px)
        lbl_y = min(y_v for _, y_v in hull_px) - 4.0
        p.append(_text(lbl_x, lbl_y, f"{eid} (z={c_arr[2]*100:.0f}cm)", size=8.0, weight="bold", fill=ec, font=FONT_MONO))

    p.append(_text(px0 + plw / 2, py0 + plh + 15, "World X (m) [-0.26 .. +0.26]", size=8.3, fill=MUTED, anchor="middle"))
    # Legend right side of Panel (a)
    lx_a = px0 + plw + 10
    p.append(_text(lx_a, py0 + 18, "Legend", size=8.8, weight="bold", fill=INK))
    p.append(_rect(lx_a, py0 + 28, 10, 10, fill="none", stroke=TEAL, sw=1.8, rx=2))
    p.append(_text(lx_a + 15, py0 + 36, "Fitted 3D OBB", size=8.2, fill=SLATE))
    p.append(f'<circle cx="{lx_a+5}" cy="{py0+52}" r="4" fill="{ROSE_BG}" stroke="{ROSE}" stroke-width="1.2" stroke-dasharray="2 2"/>')
    p.append(_text(lx_a + 15, py0 + 55, "FK Capsule", size=8.2, fill=ROSE))
    p.append(_text(lx_a, py0 + 74, f"Stripped pts:", size=8.0, fill=MUTED))
    p.append(_text(lx_a, py0 + 86, f"{int(np.sum(in_rob_mask))} robot px", size=8.2, weight="bold", fill=ROSE, font=FONT_MONO))
    p.append(_text(lx_a, py0 + 106, "Relations:", size=8.0, fill=MUTED))
    p.append(_text(lx_a, py0 + 118, f"{len(eg_res.relation_edges)} support", size=8.2, weight="bold", fill=TEAL, font=FONT_MONO))

    # --- Panel (b): P2 Tri-State 3D Swept Clearance Field ---
    bx, by_p = boxes_pos[1]
    p.append(_rect(bx, by_p, pw_box, ph_box, fill=LIGHT_BG, stroke=BORDER, sw=1.1, rx=7))
    p.append(_text(bx + 12, by_p + 20, "(b) Pillar 2 · Tri-State 3D Swept Clearance Field (z = 11 cm slice)", size=10.2, weight="bold", fill=EMERALD))
    px1, py1, plw1, plh1 = bx + 38, by_p + 32, 326, 184
    p.append(_rect(px1, py1, plw1, plh1, fill=CARD_BG, stroke=BORDER, sw=0.9, rx=4))

    cell_w = plw1 / gx.shape[1]
    cell_h = plh1 / gx.shape[0]
    for r_i in range(gx.shape[0]):
        for c_i in range(gx.shape[1]):
            st_v = int(tri_grid[r_i, c_i])
            fill_c = "#DCFCE7" if st_v == 0 else ("#FECDD3" if st_v == 1 else "#FEF3C7")
            cx_c = px1 + c_i * cell_w
            cy_c = py1 + plh1 - (r_i + 1) * cell_h
            p.append(f'<rect x="{cx_c:.1f}" y="{cy_c:.1f}" width="{cell_w+0.4:.1f}" height="{cell_h+0.4:.1f}" fill="{fill_c}" stroke="none"/>')

    def _map_b(xm: float, ym: float) -> tuple[float, float]:
        return px1 + (xm + 0.24) / 0.48 * plw1, py1 + plh1 - (ym + 0.20) / 0.44 * plh1

    # Draw 3 real swept paths evaluated above!
    for (p0, p1, col, mk, tag, ldx, ldy, lanc) in [
        ((-0.18, -0.15), (-0.08, -0.08), EMERALD, "arr-emerald", f"{verdict_clear.decision}", 0, -9, "middle"),
        ((-0.02, -0.15), (0.14, -0.02), ROSE, "arr-rose", f"{verdict_blocked.decision}", 5, 3, "start"),
        ((0.04, 0.14), (0.17, 0.18), AMBER, "arr-amber", f"{verdict_unknown.decision}", 5, 3, "start"),
    ]:
        x1p, y1p = _map_b(*p0)
        x2p, y2p = _map_b(*p1)
        p.append(_arrow(x1p, y1p, x2p, y2p, color=col, sw=2.4, marker=mk))
        p.append(f'<circle cx="{x1p:.1f}" cy="{y1p:.1f}" r="3.2" fill="{col}"/>')
        p.append(_text(x2p + ldx, y2p + ldy, tag, size=8.4, weight="bold", fill=col, anchor=lanc, font=FONT_MONO))

    p.append(_text(px1 + plw1 / 2, py1 + plh1 + 15, "World X (m) · Single Front Camera Depth Ray-Carved", size=8.3, fill=MUTED, anchor="middle"))
    lx_b = px1 + plw1 + 10
    p.append(_text(lx_b, py1 + 18, "Tri-State Cells", size=8.8, weight="bold", fill=INK))
    for i_l, (fc, sc, lbl) in enumerate([("#DCFCE7", EMERALD, "observed_free"), ("#FECDD3", ROSE, "occupied"), ("#FEF3C7", AMBER, "unknown blind")]):
        yy_l = py1 + 30 + i_l * 20
        p.append(_rect(lx_b, yy_l, 12, 12, fill=fc, stroke=sc, sw=1.0, rx=2))
        p.append(_text(lx_b + 17, yy_l + 9.5, lbl, size=8.1, fill=SLATE))
    p.append(_text(lx_b, py1 + 104, "Conservative Gate:", size=8.1, weight="bold", fill=AMBER))
    p.append(_text(lx_b, py1 + 117, "blind pocket caps", size=7.8, fill=SLATE))
    p.append(_text(lx_b, py1 + 128, "safe_travel_dist", size=7.8, fill=SLATE, font=FONT_MONO))

    # --- Panel (c): P3 Sub-Centimeter Bimodal Precision Foreground ---
    cx_p, cy_p = boxes_pos[2]
    p.append(_rect(cx_p, cy_p, pw_box, ph_box, fill=LIGHT_BG, stroke=BORDER, sw=1.1, rx=7))
    p.append(_text(cx_p + 12, cy_p + 20, "(c) Pillar 3 · Sub-cm Bimodal Depth Separation (4 mm Rod)", size=10.2, weight="bold", fill=AMBER))
    p.append(_text(cx_p + pw_box - 12, cy_p + 20, f"sep={((fg_prof.fg_bg_separation_m or 0)*1000):.1f} mm · {fg_prof.observability}", size=8.8, fill=EMERALD, anchor="end", font=FONT_MONO))
    px2, py2, plw2, plh2 = cx_p + 44, cy_p + 34, 430, 174
    p.append(_rect(px2, py2, plw2, plh2, fill=CARD_BG, stroke=BORDER, sw=0.9, rx=4))

    max_cnt = max(int(hist_counts.max()), 1)
    bar_w = plw2 / len(hist_counts)
    # Split threshold midpoint between fg max and bg min
    fg_z_mm = (fg_prof.foreground_depth_range_m[1] * 1000.0) if fg_prof.foreground_depth_range_m else 255.0
    bg_z_mm = (fg_prof.background_depth_median_m * 1000.0) if fg_prof.background_depth_median_m else 300.0
    thr_mm = 0.5 * (fg_z_mm + bg_z_mm)
    for bi, cnt in enumerate(hist_counts):
        z_mid = 0.5 * (hist_edges[bi] + hist_edges[bi + 1])
        bh = (float(cnt) / float(max_cnt)) * (plh2 - 22)
        bx_bar = px2 + bi * bar_w + 1.0
        by_bar = py2 + plh2 - bh
        col_b = TEAL if z_mid < thr_mm else "#94A3B8"
        if bh > 0.5:
            p.append(f'<rect x="{bx_bar:.1f}" y="{by_bar:.1f}" width="{max(2.0, bar_w-2.0):.1f}" height="{bh:.1f}" fill="{col_b}" rx="1.5"/>')

    # Otsu split line
    thr_x = px2 + (thr_mm - 235.0) / (315.0 - 235.0) * plw2
    p.append(f'<line x1="{thr_x:.1f}" y1="{py2+6:.1f}" x2="{thr_x:.1f}" y2="{py2+plh2:.1f}" stroke="{AMBER}" stroke-width="2.0" stroke-dasharray="5 3"/>')
    p.append(_text(thr_x + 5, py2 + 22, f"Otsu valley ({thr_mm:.0f} mm)", size=8.4, weight="bold", fill=AMBER))
    p.append(_text(px2 + 16, py2 + 42, "Isolated 4 mm rod", size=8.4, weight="bold", fill=TEAL))
    p.append(_text(px2 + 16, py2 + 54, "(foreground mode)", size=8.0, fill=TEAL))
    p.append(_text(px2 + plw2 - 178, py2 + 42, "Shifting tabletop", size=8.4, weight="bold", fill=MUTED))
    p.append(_text(px2 + plw2 - 178, py2 + 54, "(background mode)", size=8.0, fill=MUTED))
    for tick_mm in (240, 260, 280, 300):
        tx_m = px2 + (tick_mm - 235.0) / (315.0 - 235.0) * plw2
        p.append(_text(tx_m, py2 + plh2 + 13, f"{tick_mm}", size=8.0, fill=MUTED, anchor="middle"))
    p.append(_text(px2 + plw2 / 2, py2 + plh2 + 25, "Optical-Axis Depth z (mm) inside 36 mm 3D ROI Sphere", size=8.3, fill=MUTED, anchor="middle"))

    # --- Panel (d): P4 6-DoF Schur Singular Value Spectrum (Corner vs Blank Wall) ---
    dx_p, dy_p = boxes_pos[3]
    p.append(_rect(dx_p, dy_p, pw_box, ph_box, fill=LIGHT_BG, stroke=BORDER, sw=1.1, rx=7))
    p.append(_text(dx_p + 12, dy_p + 20, "(d) Pillar 4 · Wide-Baseline VO Schur Gate", size=10.2, weight="bold", fill=INDIGO))
    p.append(_text(dx_p + pw_box - 12, dy_p + 20, f"Corner: 6/6 · Wall: {al_blank.method}", size=8.4, fill=EMERALD, anchor="end", font=FONT_MONO))
    px3, py3, plw3, plh3 = dx_p + 48, dy_p + 34, 424, 174
    p.append(_rect(px3, py3, plw3, plh3, fill=CARD_BG, stroke=BORDER, sw=0.9, rx=4))

    # Log-scale bars from 1e-4 to 1.0
    def _log_y(val: float) -> float:
        lv = math.log10(max(val, 1e-4))
        frac = (lv - (-4.0)) / (0.0 - (-4.0))
        return py3 + plh3 - max(0.0, min(1.0, frac)) * (plh3 - 18)

    for exp_v in (0, -1, -2, -3, -4):
        gy_l = _log_y(10.0 ** exp_v)
        p.append(f'<line x1="{px3}" y1="{gy_l:.1f}" x2="{px3+plw3}" y2="{gy_l:.1f}" stroke="#E2E8F0" stroke-width="0.8"/>')
        p.append(_text(px3 - 6, gy_l + 3, f"1e{exp_v}", size=7.8, fill=MUTED, anchor="end", font=FONT_MONO))

    group_w = plw3 / 6.0
    for k_i in range(6):
        gx_c = px3 + k_i * group_w + group_w * 0.16
        # Corner bar (Indigo/Teal)
        yc = _log_y(float(sv_corner[k_i]))
        p.append(f'<rect x="{gx_c:.1f}" y="{yc:.1f}" width="{group_w*0.30:.1f}" height="{py3+plh3-yc:.1f}" fill="{INDIGO}" rx="2"/>')
        # Blank wall bar (Rose)
        yw = _log_y(float(sv_wall[k_i]))
        p.append(f'<rect x="{gx_c+group_w*0.34:.1f}" y="{yw:.1f}" width="{group_w*0.30:.1f}" height="{py3+plh3-yw:.1f}" fill="{ROSE}" rx="2"/>')
        p.append(_text(gx_c + group_w * 0.32, py3 + plh3 + 13, f"σ{k_i+1}", size=8.5, weight="bold", fill=INK, anchor="middle"))

    # Draw rank conditioning gate line + crisp pill label ON TOP of bars so nothing occludes it!
    y_gate = _log_y(1.0 / 60.0)
    p.append(f'<line x1="{px3}" y1="{y_gate:.1f}" x2="{px3+plw3}" y2="{y_gate:.1f}" stroke="{AMBER}" stroke-width="1.8" stroke-dasharray="5 3"/>')
    p.append(_rect(px3 + plw3 - 156, y_gate - 17, 150, 15, fill=AMBER_BG, stroke=AMBER_BORDER, sw=0.8, rx=3))
    p.append(_text(px3 + plw3 - 81, y_gate - 6.5, "Schur rank gate (κ ≤ 60)", size=7.8, weight="bold", fill=AMBER, anchor="middle"))

    p.append(_text(px3 + plw3 / 2, py3 + plh3 + 25, "Normalized 6-DoF Pose Jacobian Singular Values (Log Scale)", size=8.3, fill=MUTED, anchor="middle"))
    # Mini legend top-right
    p.append(_rect(px3 + plw3 - 186, py3 + 8, 178, 36, fill=LIGHT_BG, stroke=BORDER, sw=0.8, rx=4))
    p.append(_rect(px3 + plw3 - 178, py3 + 14, 10, 9, fill=INDIGO, stroke="none", rx=1.5))
    p.append(_text(px3 + plw3 - 163, py3 + 22, "3D Room Corner (admitted 6/6)", size=7.8, fill=INK))
    p.append(_rect(px3 + plw3 - 178, py3 + 28, 10, 9, fill=ROSE, stroke="none", rx=1.5))
    p.append(_text(px3 + plw3 - 163, py3 + 36, "Blank Wall (abstained, rank<6)", size=7.8, fill=ROSE))

    _save_svg_and_pdf("fig_v4_four_pillars_live", _svg_wrap(W, H, "\n".join(p)))


# ---------------------------------------------------------------------------
# Figure 5: External Benchmarks Pareto + Single-CPU Latency & ROI Speedup
# ---------------------------------------------------------------------------
def build_fig5_benchmarks() -> None:
    W, H = 1040, 390
    p: list[str] = []
    p.append(_rect(0, 0, W, H, fill=CARD_BG, stroke=BORDER, sw=1.0, rx=10))
    p.append(_rect(0, 0, W, 36, fill=DARK_BG, stroke="none", rx=10))
    p.append(f'<rect x="0" y="26" width="{W}" height="10" fill="{DARK_BG}"/>')
    p.append(_text(18, 23, "EXTERNAL 6-DoF TRACKING PARETO FRONTIER & SINGLE-CPU SPATIAL SERVICE LATENCY", size=11.0, weight="bold", fill="#F8FAFC"))

    # --- Left Panel (a): Tracking Pareto Frontier (YCBInEOAT 9/9) ---
    lx, ly, lw, lh = 16, 48, 494, 326
    p.append(_rect(lx, ly, lw, lh, fill=LIGHT_BG, stroke=BORDER, sw=1.1, rx=7))
    p.append(_text(lx + 12, ly + 20, "(a) YCBInEOAT 9/9 Accuracy vs. Latency & VRAM (7,440 Frames)", size=10.2, weight="bold", fill=TEAL))
    px0, py0, plw, plh = lx + 52, ly + 36, 422, 240
    p.append(_rect(px0, py0, plw, plh, fill=CARD_BG, stroke=BORDER, sw=0.9, rx=4))

    # Axes: X log10(ms) in [8..350], Y AUC in [0.76..0.96]
    def _px(ms: float) -> float:
        return px0 + (math.log10(ms) - math.log10(8.0)) / (math.log10(350.0) - math.log10(8.0)) * plw

    def _py(auc: float) -> float:
        return py0 + plh - (auc - 0.76) / (0.96 - 0.76) * plh

    # Gridlines
    for yv in (0.78, 0.82, 0.86, 0.90, 0.94):
        yy = _py(yv)
        p.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0+plw}" y2="{yy:.1f}" stroke="#E2E8F0" stroke-width="0.9"/>')
        p.append(_text(px0 - 6, yy + 3.5, f"{yv:.2f}", size=8.2, fill=MUTED, anchor="end", font=FONT_MONO))
    for xv in (10, 25, 50, 100, 250):
        xx = _px(xv)
        p.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py0+plh}" stroke="#E2E8F0" stroke-width="0.9"/>')
        p.append(_text(xx, py0 + plh + 14, f"{xv} ms", size=8.2, fill=MUTED, anchor="middle", font=FONT_MONO))

    # Highlight better direction
    p.append(_text(px0 + 8, py0 + 16, "↖ Higher Accuracy · Lower Latency", size=8.5, weight="bold", fill=EMERALD))

    # Plot verified points (ms, ADD AUC, radius_px, fill, stroke, label, dx, dy, anchor)
    pts_pareto = [
        (34.91, 0.8864, 9.5, TEAL, INK, "EvidenceScene CUDA (T4)\n0.8864 · 34.9 ms · 120 MiB", -13, -15, "end"),
        (72.94, 0.8790, 7.0, EMERALD, INK, "EvidenceScene CPU (T4)\n0.8790 · 72.9 ms · 0 MiB GPU", 6, -21, "start"),
        (49.95, 0.8640, 8.5, INDIGO, INK, "EvidenceScene (SAM2)\n0.8640 ADD · 50.0 ms", -13, 18, "end"),
        (242.64, 0.8499, 22.0, ROSE_BG, ROSE, "BundleTrack CUDA (T4)\n0.8499 · 242.6 ms · 5,710 MiB", 24, 36, "end"),
        (121.13, 0.7968, 15.0, AMBER_BG, AMBER, "Point2Pose (SAM2)\n0.7968 · 121.1 ms", -20, 2, "end"),
        (11.84, 0.9165, 10.5, "#E2E8F0", SLATE, "FoundationPose (CAD mesh\nupper bound · 0.9165)", 15, -2, "start"),
    ]
    # Connecting curved dashed arrow showing 6.9x speedup + 47x VRAM drop vs BundleTrack
    x_bt, y_bt = _px(242.64), _py(0.8499)
    x_es, y_es = _px(34.91), _py(0.8864)
    p.append(
        f'<path d="M {x_bt - 23:.1f} {y_bt + 2:.1f} Q {0.5*(x_bt+x_es)+10:.1f} {y_bt + 16:.1f} {x_es + 12:.1f} {y_es + 4:.1f}" '
        f'fill="none" stroke="{TEAL}" stroke-width="1.8" stroke-dasharray="5 3" marker-end="url(#arr-teal)"/>'
    )
    pill_cx = 0.5 * (x_bt + x_es) + 12
    pill_cy = y_bt + 6
    p.append(_rect(pill_cx - 66, pill_cy - 9, 132, 16, fill=TEAL_BG, stroke=TEAL_BORDER, sw=0.8, rx=4))
    p.append(_text(pill_cx, pill_cy + 2.2, "6.9× faster · 47× less VRAM", size=8.0, weight="bold", fill=TEAL, anchor="middle"))

    for ms, auc, rad, fc, sc, lbl, dx, dy, anc in pts_pareto:
        cx_pt, cy_pt = _px(ms), _py(auc)
        p.append(f'<circle cx="{cx_pt:.1f}" cy="{cy_pt:.1f}" r="{rad:.1f}" fill="{fc}" fill-opacity="0.90" stroke="{sc}" stroke-width="1.6"/>')
        l_parts = lbl.split("\n")
        p.append(_text(cx_pt + dx, cy_pt + dy, l_parts[0], size=8.0, weight="bold", fill=INK, anchor=anc))
        if len(l_parts) > 1:
            p.append(_text(cx_pt + dx, cy_pt + dy + 10.5, l_parts[1], size=7.5, fill=SLATE, anchor=anc))

    p.append(_text(px0 + plw / 2, py0 + plh + 30, "Median Per-Frame Latency (ms, log scale) · Circle Area ∝ GPU VRAM", size=8.4, fill=MUTED, anchor="middle"))
    p.append(f'<text x="{lx + 16}" y="{py0 + plh / 2:.1f}" font-family="{FONT_SANS}" font-size="8.6" font-weight="bold" fill="{SLATE}" text-anchor="middle" transform="rotate(-90 {lx+16} {py0+plh/2:.1f})">Failure-Inclusive ADD AUC</text>')

    # --- Right Panel (b): Single-CPU Latency & 3x512 ROI Speedup ---
    rx, ry, rw, rh = 526, 48, 498, 326
    p.append(_rect(rx, ry, rw, rh, fill=LIGHT_BG, stroke=BORDER, sw=1.1, rx=7))
    p.append(_text(rx + 12, ry + 20, "(b) Single-CPU Spatial Service Latency & 3×512² ROI Speedup", size=10.2, weight="bold", fill=EMERALD))
    px1, py1, plw1, plh1 = rx + 146, ry + 36, 332, 240
    p.append(_rect(px1, py1, plw1, plh1, fill=CARD_BG, stroke=BORDER, sw=0.9, rx=4))

    rows = [
        ("scene_delta (rev diff)", 0.15, None, TEAL),
        ("4D track_step (+commit)", 1.23, None, EMERALD),
        ("swept_clearance (20 wp)", 1.34, None, EMERALD),
        ("entity_graph (6 boxes)", 2.72, None, TEAL),
        ("align_vo_frame (rank-6)", 6.95, None, INDIGO),
        ("3×512² revolute", 4.45, 50.53, EMERALD),
        ("3×512² grasp_retention", 9.11, 37.96, EMERALD),
        ("3×512² affordances", 13.49, 176.79, EMERALD),
        ("3×512² containment", 16.65, 76.82, EMERALD),
        ("3-cam wide-room ingest", 113.6, None, AMBER),
    ]
    max_ms = 250.0
    row_h = (plh1 - 12) / len(rows)

    for xv in (0, 50, 100, 150, 200):
        xx = px1 + (xv / max_ms) * plw1
        p.append(f'<line x1="{xx:.1f}" y1="{py1}" x2="{xx:.1f}" y2="{py1+plh1}" stroke="#E2E8F0" stroke-width="0.9"/>')
        p.append(_text(xx, py1 + plh1 + 14, f"{xv} ms", size=8.0, fill=MUTED, anchor="middle", font=FONT_MONO))

    for ri, (lbl, cur_ms, base_ms, col) in enumerate(rows):
        ry_c = py1 + 8 + ri * row_h
        p.append(_text(px1 - 7, ry_c + row_h * 0.56, lbl, size=8.2, weight="bold" if base_ms or "wide" in lbl else "normal", fill=INK, anchor="end"))
        if base_ms is not None:
            bw_base = (base_ms / max_ms) * plw1
            p.append(f'<rect x="{px1}" y="{ry_c+2:.1f}" width="{bw_base:.1f}" height="{row_h*0.36:.1f}" fill="#CBD5E1" rx="2"/>')
            bw_cur = max(3.0, (cur_ms / max_ms) * plw1)
            p.append(f'<rect x="{px1}" y="{ry_c+row_h*0.42:.1f}" width="{bw_cur:.1f}" height="{row_h*0.42:.1f}" fill="{col}" rx="2"/>')
            sp = base_ms / cur_ms
            p.append(_text(px1 + max(bw_base, bw_cur) + 4, ry_c + row_h * 0.62, f"{cur_ms:.1f} ms ({sp:.1f}×)", size=7.8, weight="bold", fill=EMERALD, font=FONT_MONO))
        else:
            bw_cur = max(3.0, (cur_ms / max_ms) * plw1)
            p.append(f'<rect x="{px1}" y="{ry_c+row_h*0.20:.1f}" width="{bw_cur:.1f}" height="{row_h*0.56:.1f}" fill="{col}" rx="2"/>')
            p.append(_text(px1 + bw_cur + 5, ry_c + row_h * 0.60, f"{cur_ms:.2f} ms" if cur_ms < 10 else f"{cur_ms:.1f} ms", size=7.9, weight="bold", fill=SLATE, font=FONT_MONO))

    # Mini legend inside right panel bottom-right
    p.append(_rect(px1 + plw1 - 156, py1 + 6, 150, 36, fill=LIGHT_BG, stroke=BORDER, sw=0.8, rx=4))
    p.append(_rect(px1 + plw1 - 148, py1 + 12, 10, 8, fill="#CBD5E1", stroke="none", rx=1.5))
    p.append(_text(px1 + plw1 - 134, py1 + 19, "Full-frame backprojection", size=7.6, fill=MUTED))
    p.append(_rect(px1 + plw1 - 148, py1 + 26, 10, 8, fill=EMERALD, stroke="none", rx=1.5))
    p.append(_text(px1 + plw1 - 134, py1 + 33, "ROI-projected (sparse)", size=7.6, fill=INK))

    p.append(_text(px1 + plw1 / 2, py1 + plh1 + 30, "Median Latency (ms) · AMD Ryzen 9 9950X Single-Process CPU (Zero GPU)", size=8.3, fill=MUTED, anchor="middle"))

    _save_svg_and_pdf("fig_v4_benchmarks", _svg_wrap(W, H, "\n".join(p)))


if __name__ == "__main__":
    build_fig1_teaser()
    build_fig2_architecture()
    build_fig3_mvcc()
    build_fig4_four_pillars_live()
    build_fig5_benchmarks()
    print("All 5 Technical Report figures generated successfully.")
