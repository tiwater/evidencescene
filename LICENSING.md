# Licensing

**EvidenceScene** is copyright © 2026 **Tiwater** and is offered under a **dual-licensing model**:

1. **GNU Affero General Public License v3.0 (AGPL-3.0)** — Open Source / Academic & Research License
2. **Tiwater Commercial License** — Commercial & Enterprise License

---

## 1. Open Source License — GNU AGPL-3.0

The full license text is provided verbatim in [`LICENSE`](LICENSE).

Under **GNU AGPL-3.0**, universities, research institutions, individual developers, and open-source projects may freely use, study, modify, and redistribute EvidenceScene, subject to the copyleft and network-disclosure terms of AGPL-3.0 (including Section 13: if you modify the software and make it available over a network or as part of a robot/cloud service, you must make the corresponding source code available under AGPL-3.0).

This license is ideal for:
- Academic research, benchmark evaluation, and scientific publication;
- Open-source robotics projects released under AGPL-3.0-compatible terms;
- Personal learning and non-commercial prototyping.

---

## 2. Tiwater Commercial License

A **Tiwater Commercial License** is required if you wish to use EvidenceScene without the copyleft and source-disclosure obligations of GNU AGPL-3.0 — including:

- Integrating EvidenceScene into **closed-source / proprietary commercial robots**, hardware products, or OEM/ODM offerings;
- Deploying EvidenceScene in **commercial production environments** (factories, warehouses, retail, hospitality, or paid field operations) without releasing your integrated stack under AGPL-3.0;
- Offering EvidenceScene (or a derivative spatial engine) as a **commercial hosted API, cloud service, or proprietary SDK**;
- Enterprise support, SLA, custom sensor/hardware bring-up, or indemnification.

To request a **Tiwater Commercial License**, contact **[sales@tiwater.com](mailto:sales@tiwater.com)**.

---

## 3. Prior Releases & Third-Party Components

- **Prior Releases**: Historical commits and release tags published prior to the dual-licensing transition under Apache-2.0 remain available under Apache-2.0 for those specific historical snapshots. All subsequent development and releases are governed by this dual-licensing model (`AGPL-3.0-only` / Tiwater Commercial License).
- The SDK ships a generated affordance catalog. Its 41 base specifications and their dataset references are in `tools/build_affordance_catalog.py`. Running that script without optional inputs reproduces `evidencescene/data/default_affordance_catalog.json`. The packaged catalog contains zero empirical-dimension updates and zero imported LVIS synonyms.
- The separately hosted project replay uses camera recordings and robot meshes. Their source versions, attribution and redistribution records are tracked in `es-4q9`. The Python distribution includes neither the replay nor the meshes.
- **Contributions**: By submitting a pull request or contribution to this repository, you grant Tiwater permission to distribute your contribution under both GNU AGPL-3.0 and the Tiwater Commercial License.
