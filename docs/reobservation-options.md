# Alternative views for missing contact evidence

Proposed contract for es-djz, question 2. This is an additive SDK operation. Existing contact statuses, certification rules and single-view hints keep their v0.13 meanings.

## Entry point and request

Add `SceneQueries.reobservation_options(request: ReobservationOptionsRequest) -> ReobservationOptionsReceipt`. The request carries the issuing scene cursor, a reference to the original hint, and zero or more host attempts. A hint reference must identify one candidate and one evidence request unambiguously within the issuing scene and revision. If the existing candidate identifier is insufficient, add an opaque reference to the issued hint. Resolve the entity, effector, missing evidence and focus region from the issued record. Reject mismatched scene, candidate or hint references as invalid requests.

Each attempt identifies a camera and a calibrated camera pose with an explicit frame. Optional TCP poses identify their own frame and effector. Preserve separate results for workspace, IK, path clearance and ROI, including residuals with units and whether each check ran. An omitted check is unassessed. Treat these as host reports about the individual attempted pose. Avoid suggesting that same failed pose again. A failed wrist pose leaves other poses and cameras eligible.

## Version and evidence resolution

Resolve all geometry, observations and calibration at the supplied cursor. A newer head alone does not invalidate a readable historical snapshot. If epoch reset, revision eviction or expiry of the original issued hint makes that reference unusable, raise `RevisionConflict`. The host obtains a new snapshot and reruns the originating contact query. Never substitute head. Missing depth at a readable revision is an evidence limitation and can yield an empty result.

Search retained calibrated depth first, across cameras including the opposite wrist. For each required region, check that depth is attributable to this instance and version. Distinguish a measured opposing contact face from observed free space outside the finger pad. Use the original query's geometry and evidence criteria. A pixel inside an ROI or a ray ending before an occluded face cannot establish both. Reuse from multiple views is eligible only when their time, calibration and instance association support the same candidate geometry.

## Receipt

Every successful response, including an empty one, has one canonical `cursor` equal to the request cursor. Return a typed receipt with `to_dict()` and one status:

| Status | Contents and host action |
| --- | --- |
| `covered` | Return observation references identifying camera, exposure and measured regions, with image-bound ROIs where available. Their combined coverage satisfies the requested missing evidence. Return no movement candidates. The host can reuse the cited evidence for certification. |
| `options_available` | Return any reusable partial coverage and the remaining missing evidence. Return ranked, distinct camera/view options for at least one remaining region. Each gives the camera ID, frame and calibrated optical pose or origin and viewing direction, expected evidence coverage and geometric basis. Prefer an existing camera pose when a new exposure there could suffice. |
| `no_options` | Return an empty view list, a machine-readable reason (for example `no_supported_view` or `insufficient_calibration`), the remaining missing evidence, and any reusable partial coverage. This outcome applies to the evaluated views at this revision. |

For example, if retained right-wrist depth already covers both contact faces and the required outward finger space, return `covered` with those right-wrist observations directly. If it covers only one face, report that coverage and seek the remainder. Predicted visibility is never measured coverage. No result grants contact certification, IK feasibility or motion clearance. The host compares the receipt cursor with the live scene before acting, refreshes on mismatch, and validates executable poses with its driver. After a new observation, certify at the newly published cursor.

## Acceptance

Use independent fixtures with their own observations, calibrated transforms and cursor. The deployment observations below are reported inputs. Expected alternative views depend on the retained evidence in each fixture.

1. **Post-grasp left wrist.** Preserve the original full-precision camera target (approximately [0.45, 0.48, 1.06] m) separately from TCP poses. Preserve the 2 cm workspace failure with IK unrun, then three distinct blocked paths with IK residuals 35.2, 24.5 and 20.8 mm. These attempts alone cannot establish an empty result. Evaluate other supported views for opposing handle faces and outward finger space.
2. **Right wrist at home, epoch 0 revision 2.** The cup lacks both jaw faces. Replay its original right-wrist target near [0.8476, -0.2156, 0.9609] m. Preserve the workspace rejection with IK unrun and five blocked paths with residuals 54.1, 39.8, 83.9, 94.1 and 104.7 mm, including their individual ROI outcomes. In the same snapshot the certified handle query with no missing evidence produces no reobservation request.
3. **Controlled coverage cases.** With retained right-wrist depth meeting all requested criteria, require exact observation references and zero motion options. Remove one face and verify partial credit and the correct remaining region. With no supported remaining view, require an empty list, reason, remaining evidence and original cursor.
4. **Version and transport.** Advance head while retaining the original evidence and verify the original cursor and results. Evict the referenced revision or reset the epoch and require conflict. Reject cross-scene references. Verify equivalent receipts and errors through embedded and daemon SDK entry points.
