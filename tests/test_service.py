"""End-to-end tests for the EvidenceScene v3 Spatial State Runtime HTTP Service & Human Viewer."""

from __future__ import annotations

import base64
import json
import threading
import urllib.request

import numpy as np

from evidencescene.service import (
    EvidenceSceneHTTPApp,
    EvidenceSceneRuntime,
    create_evidencescene_server,
)
from evidencescene.surface.mesh_codec import decode_surface_mesh_binary


def _make_synthetic_rgbd_bundle(*, include_cylinder: bool = True, obs_ns: int = 1_000_000_000) -> dict:
    """Build a synthetic 2-camera calibrated RGB-D bundle observing a tabletop, cylinder, and box."""
    h, w = 64, 80
    fx = fy = 80.0
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    table_z = 1.0
    cyl_xy = (0.33, -0.02)
    box_xy = (0.24, 0.20)

    def render_cam(cam_id: str, mount: str, eye: np.ndarray, target: np.ndarray) -> dict:
        z_axis = target - eye
        z_axis /= np.linalg.norm(z_axis)
        up = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(z_axis, up)) > 0.98:
            up = np.array([1.0, 0.0, 0.0])
        x_axis = np.cross(z_axis, up)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)  # OpenCV +Y down
        T = np.eye(4, dtype=np.float64)
        T[:3, 0] = x_axis
        T[:3, 1] = y_axis
        T[:3, 2] = z_axis
        T[:3, 3] = eye

        rgb = np.full((h, w, 3), 120, dtype=np.uint8)
        depth = np.full((h, w), np.nan, dtype=np.float32)

        for v in range(h):
            for u in range(w):
                d_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
                d_w = T[:3, :3] @ d_cam
                best_t = None
                best_rgb = None
                # 1. Tabletop plane z = table_z
                if abs(d_w[2]) > 1e-6:
                    t_pl = (table_z - eye[2]) / d_w[2]
                    if 0.08 < t_pl < 2.0:
                        p = eye + t_pl * d_w
                        if 0.05 <= p[0] <= 0.65 and -0.30 <= p[1] <= 0.30:
                            best_t = t_pl
                            best_rgb = (165, 130, 95)
                # 2. Red vertical cylinder
                if include_cylinder:
                    dx, dy = d_w[0], d_w[1]
                    ox, oy = eye[0] - cyl_xy[0], eye[1] - cyl_xy[1]
                    a = dx * dx + dy * dy
                    b = 2.0 * (ox * dx + oy * dy)
                    c = ox * ox + oy * oy - 0.026 ** 2
                    disc = b * b - 4.0 * a * c
                    if a > 1e-9 and disc >= 0.0:
                        t_c = (-b - np.sqrt(disc)) / (2.0 * a)
                        if t_c > 0.08:
                            p = eye + t_c * d_w
                            if table_z <= p[2] <= table_z + 0.072 and (best_t is None or t_c < best_t):
                                best_t = t_c
                                best_rgb = (220, 45, 50)
                    if abs(d_w[2]) > 1e-6:
                        t_top = (table_z + 0.072 - eye[2]) / d_w[2]
                        if t_top > 0.08:
                            p = eye + t_top * d_w
                            if (p[0] - cyl_xy[0]) ** 2 + (p[1] - cyl_xy[1]) ** 2 <= 0.026 ** 2 and (best_t is None or t_top < best_t):
                                best_t = t_top
                                best_rgb = (230, 60, 65)
                # 3. Brown box
                bmin = np.array([box_xy[0] - 0.04, box_xy[1] - 0.03, table_z])
                bmax = np.array([box_xy[0] + 0.04, box_xy[1] + 0.03, table_z + 0.05])
                tmin, tmax = 0.08, 2.0
                hit = True
                for k in range(3):
                    if abs(d_w[k]) < 1e-9:
                        if eye[k] < bmin[k] or eye[k] > bmax[k]:
                            hit = False
                            break
                    else:
                        t1 = (bmin[k] - eye[k]) / d_w[k]
                        t2 = (bmax[k] - eye[k]) / d_w[k]
                        tmin = max(tmin, min(t1, t2))
                        tmax = min(tmax, max(t1, t2))
                if hit and tmin <= tmax and (best_t is None or tmin < best_t):
                    best_t = tmin
                    best_rgb = (155, 118, 82)

                if best_t is not None:
                    # OpenCV Z depth = projection along optical axis (d_cam[2] == 1.0 -> Z == best_t)
                    depth[v, u] = float(best_t)
                    rgb[v, u] = best_rgb

        return {
            "camera_id": cam_id,
            "mount": mount,
            "width": w,
            "height": h,
            "rgb_u8_b64": base64.b64encode(rgb.tobytes()).decode("ascii"),
            "depth_f32_b64": base64.b64encode(depth.tobytes()).decode("ascii"),
            "K": K.tolist(),
            "world_from_camera": T.tolist(),
            "fovy_deg": 60.0,
            "aspect": round(w / h, 4),
        }

    f1 = render_cam("front_top", "fixed_world", np.array([0.44, -0.05, 1.44]), np.array([0.30, 0.03, 1.02]))
    f2 = render_cam("wrist", "eye_in_hand", np.array([0.20, 0.12, 1.24]), np.array([0.32, 0.02, 1.03]))

    T_cyl = np.eye(4); T_cyl[:3, 3] = [cyl_xy[0], cyl_xy[1], table_z + 0.036]
    T_box = np.eye(4); T_box[:3, 3] = [box_xy[0], box_xy[1], table_z + 0.025]
    return {
        "clock_id": "test-sim-clock",
        "observation_ns": obs_ns,
        "evidence_source": "synthetic_test",
        "stride": 1,
        "roi_bounds_m": [[0.02, 0.70], [-0.34, 0.34], [0.99, 1.35]],
        "plane_hint": {"owner_id": "tabletop", "normal": [0.0, 0.0, 1.0], "offset_m": -table_z, "rmse_m": 0.002},
        "entity_hints": [
            {"entity_id": "red_cylinder", "scene_from_entity": T_cyl.tolist(), "shape_class": "cylinder", "crop_radius_xy_m": 0.045, "crop_half_z_m": 0.06},
            {"entity_id": "brown_block", "scene_from_entity": T_box.tolist(), "shape_class": "box", "crop_radius_xy_m": 0.065, "crop_half_z_m": 0.045},
        ],
        "frames": [f1, f2],
    }


def _http_json(opener, url: str, payload: dict | None = None) -> dict:
    if payload is None:
        with opener.open(url, timeout=8) as r:
            return json.loads(r.read().decode("utf-8"))
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with opener.open(req, timeout=8) as r:
        return json.loads(r.read().decode("utf-8"))


def test_evidencescene_service_unified_state_estm_viewer_and_epistemic_lifecycle() -> None:
    runtime = EvidenceSceneRuntime("sim_world", planar_cell_size_m=0.03)
    app = EvidenceSceneHTTPApp(runtime)
    server = create_evidencescene_server(app, host="127.0.0.1", port=0)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        # 1. Health + Human Visual Interface static assets
        health = _http_json(opener, f"{base}/v1/health")
        assert health["status"] == "ok"
        assert health["service"] == "evidencescene-v3"
        with opener.open(f"{base}/viewer", timeout=5) as r:
            assert r.status == 200
            html = r.read().decode("utf-8")
            assert "estm_decoder.js" in html and "viewer.js" in html

        # 2. Ingest calibrated 2-camera RGB-D bundle -> commits MeasuredSurface + gated entities
        snap = _http_json(opener, f"{base}/v1/ingest/rgbd", _make_synthetic_rgbd_bundle(include_cylinder=True, obs_ns=1_000_000_000))
        assert snap["schema_version"] == 1
        assert snap["cameras_used"] == ["front_top", "wrist"]
        assert snap["surfaces"]["tabletop"]["ready"] is True
        assert snap["surfaces"]["tabletop"]["triangle_count"] > 10
        assert "red_cylinder" in snap["entities"]
        assert "brown_block" in snap["entities"]
        assert snap["entities"]["red_cylinder"]["observability"]["rank"] == 5

        # 3. ESTM binary wire mesh matches the EXACT same SceneCursor
        with opener.open(f"{base}/v1/surfaces/tabletop.estm", timeout=5) as r:
            estm_blob = r.read()
        decoded = decode_surface_mesh_binary(estm_blob)
        assert decoded["ready"] is True
        assert decoded["cursor"] == snap["cursor"]
        assert len(decoded["triangles"]) == snap["surfaces"]["tabletop"]["triangle_count"]

        # 4. Task-conditioned observability: body_grasp satisfied vs handle_grasp unsatisfied + active perception
        body = _http_json(opener, f"{base}/v1/assess", {"entity_id": "red_cylinder", "task_mode": "body_grasp", "refresh": False})
        assert body["status"] == "satisfied"
        assert body["observability"]["rank"] == 5

        handle = _http_json(opener, f"{base}/v1/assess", {"entity_id": "red_cylinder", "task_mode": "handle_grasp", "refresh": False})
        assert handle["status"] == "unsatisfied"
        assert "unobservable" in handle["observability"]["status_by_row"]

        ap = _http_json(opener, f"{base}/v1/evaluate_viewpoints", {"assessment_id": handle["assessment_id"]})
        assert ap["selected_candidate"] is not None
        assert ap["reason"] == "least_motion_wrist_viewpoint_meeting_requirements"

        # 5. Operator surface target selection & revision-aware revalidation
        sel1 = _http_json(opener, f"{base}/v1/select_surface", {"entity_id": "fixed_tabletop", "target_xyz_m": [0.30, -0.08, 1.0]})
        assert sel1["ok"] is True
        plan1 = _http_json(opener, f"{base}/v1/assess", {"task_mode": "selected_point", "refresh": False})
        assert plan1["status"] == "satisfied"
        assert _http_json(opener, f"{base}/v1/revalidate", {"assessment_id": plan1["assessment_id"]})["decision"] == "target_available"

        sel2 = _http_json(opener, f"{base}/v1/select_surface", {"entity_id": "fixed_tabletop", "target_xyz_m": [0.30, 0.08, 1.0]})
        assert sel2["ok"] is True
        reval = _http_json(opener, f"{base}/v1/revalidate", {"assessment_id": plan1["assessment_id"]})
        assert reval["decision"] == "invalidate_plan"
        assert reval["reason"] == "surface_selection_changed"

        # 6. Occlusion / missing surfels explicitly marks pose unavailable (never fabricates pose)
        snap_occ = _http_json(opener, f"{base}/v1/ingest/rgbd", _make_synthetic_rgbd_bundle(include_cylinder=False, obs_ns=2_000_000_000))
        assert "red_cylinder" not in snap_occ["entities"]
        assert "red_cylinder" in snap_occ["unavailable_poses"]
        assert snap_occ["unavailable_poses"]["red_cylinder"]["reason"] == "insufficient_visible_surfels"

        # 7. Reset increments epoch and triggers resnapshot_required on changes_since and revalidate
        old_cur = snap_occ["cursor"]
        rst = _http_json(opener, f"{base}/v1/reset", {"reason": "test_epoch_reset"})
        assert rst["cursor"]["epoch"] == old_cur["epoch"] + 1
        ch = _http_json(
            opener,
            f"{base}/v1/changes?scene_id={old_cur['scene_id']}&epoch={old_cur['epoch']}&revision={old_cur['revision']}",
        )
        assert ch["resnapshot_required"] is True
        reval_rst = _http_json(opener, f"{base}/v1/revalidate", {"assessment_id": plan1["assessment_id"]})
        assert reval_rst["resnapshot_required"] is True
    finally:
        server.shutdown()
        server.server_close()
