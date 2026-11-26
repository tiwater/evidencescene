# Documentation audit for the v3 direction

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
