from pathlib import Path
import subprocess, json, re

root = Path('/home/hugh/tc/evidencescene')
def write(name, text):
    p=root/name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding='utf-8')

p=root/'pyproject.toml'
s=p.read_text().replace('dev = [\n', 'dev = [\n    "setuptools>=68",\n')
p.write_text(s)
p=root/'README.md'
s=p.read_text()
marker='## v3.0 development direction'
intro='''## v3.0 development direction

EvidenceScene is being developed toward an **Evidence-Aware Spatial State
Runtime**: **One Spatial State, Two Interfaces**. Human reconstruction views and
machine spatial queries will consume the same evidence-aware, versioned state.
The released library remains **v2.8.0**; the unified scene API is proposed and is
not yet implemented. EvidenceScene owns spatial evidence, Skill Runtime owns
robot capabilities, and TRAX owns planning and orchestration.

- [Discussion and complete handoff](EvidenceScene-v3.0.md)
- [Repository-grounded architecture and migration](docs/architecture/evidencescene-v3.md)
- [Documentation audit](docs/documentation-audit-v3.md)
- [Phase 0 baseline](docs/benchmarks/v3-baseline.md)

Local development tasks are tracked in `.beads/` on the RTX 5090 machine. Start
with `bd ready`; do not treat future API examples as shipped functionality.

'''
if marker not in s:
    s=s.replace('## Measured & persistent static surface topology',intro+'## Measured & persistent static surface topology',1)
s=s.replace('NumPy $\\ge 1.24$', 'NumPy $\\ge 1.26$')
p.write_text(s)

write('docs/architecture/evidencescene-v3.md','''# EvidenceScene v3.0 architecture and migration

Status: proposed implementation design, grounded in repository e9dc396bd6352a40ca80e845708a0bc13e7c1143. Package version remains 2.8.0.
The full recovered rationale, research hypotheses, APIs, roadmap and Epic are in [the handoff](../../EvidenceScene-v3.0.md).

## Current implementation

| Existing module | Reuse in v3 | Remaining gap |
| --- | --- | --- |
| `observability/factor_graph_observability.py` | Schur marginalization and admission decisions | Scene-wide publication semantics and task-conditioned assessment |
| `surface/object_surface_fusion.py` | Existing observation lineage and revisable fusion | Canonical entity/scene integration |
| `surface/persistent_static_surface.py` | Bounded immutable versioned snapshots, epoch, observation freshness, reversible recent corrections | Cross-entity snapshot and revision coordination |
| `surface/persistent_multi_plane.py` | Plane coordination and bounded static geometry | Scene-level representation shared with object entities |
| `primitives/task_profile.py` | Existing task evidence and relation declarations | Standalone dependency/ownership audit and task-space observability semantics |
| `cli.py`, `teleop/`, `docs/assets/js/` | Synthetic pipeline demo, geometric checks and visualization assets | Both interfaces consuming the same runtime snapshot |

These mechanisms are reusable building blocks; their presence does not establish a unified runtime. The current architecture checker enforces subpackage DAG constraints and forbids benchmark imports in runtime code.

## Target ownership and state contract

EvidenceScene maintains spatial state and reports evidence sufficiency. Skill Runtime executes robot capabilities. TRAX selects actions and observation acquisition. No planner, controller or robot safety authorization belongs in the scene store.

Proposed `SpatialSnapshot`: schema version, scene ID, epoch, monotonic scene revision, publication time, explicit clock domain, entities and static geometry references. Each entity carries persistent ID, lifecycle, SE(3) pose and named frame, metres/radians, evidence refs, observation timestamps, geometry revision, uncertainty/observability and validity. Pose and geometry must reference a compatible committed revision. Inferred geometry must remain distinguishable from measured geometry.

Observation time and revision time are separate. A historical correction does not make an old observation fresh. Sensor timestamps and monotonic wall-clock age cannot be subtracted without clock metadata. Unknown, stale, unavailable and observed-free have distinct meanings.

## Incremental P0 implementation plan

1. Add transport-independent state records and validation without replacing existing owners. No mandatory TRAX dependency.
2. Build a bounded scene store with atomic publication, immutable reader snapshots, explicit epoch/reset and removal tombstones. Reject incompatible frames and inconsistent geometry/pose references.
3. Adapt an existing surface owner using its snapshot/lineage metadata; distinguish physical movement from historical correction. Keep rollback and provenance limits explicit.
4. Add read queries for entities, poses, geometry, observability and evidence. Add bounded revision changes; a cursor outside retained history must require resnapshot, never silently miss changes.
5. Connect one human-view adapter and one machine client to the same snapshot. Rendering and callbacks run outside the writer lock; slow consumers cannot stall perception.
6. Demonstrate revision propagation and cross-interface consistency on deterministic synthetic data before recorded replay or robot integration.

Keep source algorithms and v2 APIs compatible during migration. Choose exact module boundaries after inspecting imports; do not introduce cycles or promote shadow estimates to authoritative poses.

## Verification gates

Zero mismatched entity/frame/revision references in deterministic dual-consumer tests; explicit unknown for missing evidence; immutable snapshots under concurrent publication; detectable cursor gaps and resets; bounded entity/history memory with an explicit overflow result. Existing regression suite and architecture checker must pass. Compare output digests and latency against the retained kernel baseline; set numerical latency budgets after representative end-to-end measurements, not from a single microbenchmark run.

Task-conditioned observability and perception–action consistency remain P1 research. Active perception is P2. Neither is an initial P0 release requirement.
''')

write('docs/documentation-audit-v3.md','''# Documentation audit for the v3 direction

Reviewed 2026-11-26 on RTX 5090 at baseline e9dc396.

| Material | Finding | Disposition |
| --- | --- | --- |
| `README.md` | Correctly describes v2.8 capabilities, but lacks target runtime/dual interfaces; NumPy minimum disagrees with package metadata | Add explicit proposed v3 direction and links; correct minimum; retain current implementation claims as historical evidence |
| `docs/measured-surfaces.md` | Title says 2.1 although content includes later persistent/multi-plane APIs | Remove narrow title version, explain scope; retain measured-geometry/provenance limits |
| `benchmarks/performance/README.md` | Historical unpinned “Current” and “current tree” claims; 1.68x conflicts with recorded result summary | Label historical results and verify ratio from recorded JSON; add dated Phase 0 entry |
| `RELEASE_NOTES_2.1.0.md` through `2.8.0` | Historical release provenance | Keep; do not rewrite history into v3 claims |
| `papers/evidencescene/README.md`, `main.tex`, checked-in PDFs | Existing paper/evaluation scope, not the new runtime specification | Retain as v2 evidence; add pointer to proposed v3 work, defer manuscript rewrite until validation |
| `detailed-evidence.*`, unused table fragments | Already explicitly marked older evidence in paper README | Keep as provenance; no deletion justified |
| Dated competitor and kernel result snapshots | Reproducibility artifacts, not current system guarantees | Retain; never substitute kernel gains for end-to-end or physical success |
| `docs/index.html`, videos and demos | Existing published demonstration | Keep as v2 demonstration; do not advertise unimplemented v3 APIs |

No historical evidence was deleted. Cleanup consists of correcting stale scope labels, removing ambiguous “current” language, and providing a single target architecture entry point. New proposed contracts are separate from shipped API documentation.
''')

p=root/'docs/measured-surfaces.md'
s=p.read_text().replace('# Measured surface meshes (2.1)', '# Measured and persistent surface meshes',1)
s=s.replace('EvidenceScene now reconstructs', 'This guide documents existing v2.x surface APIs. The proposed v3 runtime and its shared-state integration are described in [the architecture plan](architecture/evidencescene-v3.md). These library contracts remain valid during migration.\n\nEvidenceScene reconstructs',1)
p.write_text(s)
p=root/'papers/evidencescene/README.md'
s=p.read_text()
if 'v3 runtime direction' not in s:
    s=s.replace('## Scope and evidence status','## v3 runtime direction\n\nThe proposed evidence-aware spatial runtime, dual interfaces and research roadmap are tracked in [the v3 architecture](../../docs/architecture/evidencescene-v3.md). This manuscript remains the existing perception/reconstruction evidence record; it does not establish that proposed v3 APIs or research results are implemented.\n\n## Scope and evidence status',1)
p.write_text(s)

p=root/'benchmarks/performance/README.md'
s=p.read_text().replace('## Recorded development results', '## Historical development results (unversioned candidate)')
s=s.replace('**1.68x geometric-mean', '**1.65x geometric-mean')
s=s.replace('the current tree achieves', 'the historical unversioned candidate was reported to achieve')
s=s.replace('| Current |', '| Historical candidate (SHA not recorded here) |')
s=s.replace('Same host, Python 3.10.12, NumPy 1.21.5, warm process.', 'Historical measurements on the same host, Python 3.10.12, NumPy 1.21.5, warm process. The candidate SHA is not recorded in this table, so these values must not be attributed to HEAD. For dated v3 baseline measurements, see [Phase 0](../../docs/benchmarks/v3-baseline.md).')
p.write_text(s)

# bd init added broad global patterns; local-only beads already has info/exclude.
p=root/'.gitignore'
s=p.read_text().replace('\n# Beads / Dolt files (added by bd init)\n.dolt/\n*.db\n.beads-credential-key\n.beads/proxieddb/\n','')
p.write_text(s)

bd='/home/hugh/.local/bin/bd'
def run(*args):
    return subprocess.check_output([bd,*args],cwd=root,text=True).strip()
existing=json.loads(run('list','--json'))
epics=[x for x in existing if 'EvidenceScene v3.0' in x.get('title','')]
if epics:
    epic=epics[0]['id']
else:
    epic=run('create','EvidenceScene v3.0 — Unified Evidence-Aware Spatial State Runtime','--type','epic','--priority','0','--body-file','EvidenceScene-v3.0.md','--acceptance','Canonical shared snapshots; dual consumers; queryable evidence and observability; revision notifications; regressions pass; explicit unknown/stale state; reproducible baseline and demo.','--silent')
tasks=[
 ('Phase 0: repository audit, documentation migration and reproducible baseline','0','docs/architecture/evidencescene-v3.md'),
 ('Phase 1: canonical spatial state and bounded atomic snapshots','0','docs/architecture/evidencescene-v3.md'),
 ('Phase 2: dual interfaces, spatial queries and revision notifications','0','EvidenceScene-v3.0.md'),
 ('Phase 3: task-conditioned observability and spatial requirements','1','EvidenceScene-v3.0.md'),
 ('Phase 4: human provenance and revision-aware planning','1','EvidenceScene-v3.0.md'),
 ('Phase 5: active perception and information gain','2','EvidenceScene-v3.0.md'),
]
ids=[]
for title,priority,body in tasks:
    matches=[x for x in existing if x.get('title')==title]
    if matches: bid=matches[0]['id']
    else: bid=run('create',title,'--parent',epic,'--priority',priority,'--body-file',body,'--silent')
    ids.append(bid)
for after,before in zip(ids[1:],ids):
    subprocess.run([bd,'dep','add',after,before],cwd=root,check=True)
run('update',ids[0],'--status','in_progress')
write('.beads/artifacts/v3-phase0/task-ids.json',json.dumps({'epic':epic,'phases':ids},indent=2)+'\n')
print(json.dumps({'epic':epic,'phases':ids}))
