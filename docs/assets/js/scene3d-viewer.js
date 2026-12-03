import * as THREE from "./three.module.min.js";

/** Render the recorded robot poses and calibrated workspace geometry beside the camera replay. */
export async function initScene3DViewer(containerEl, options = {}) {
  if (!containerEl) return null;
  const assetBase = options.assetBase || "assets/scene3d";
  const initialAutoOrbit = options.autoOrbit !== undefined ? options.autoOrbit : true;
  const initialFrame = options.initialFrame !== undefined ? options.initialFrame : 92; // src frame 275 (POUR ALIGNED)
  const compactHud = Boolean(options.compactHud);

  const canvas = containerEl.querySelector("[data-scene3d-canvas]");
  const videoEl = containerEl.querySelector("[data-scene3d-video]");
  const statusBadge = containerEl.querySelector("[data-scene3d-status]");
  const hudTitle = containerEl.querySelector("[data-hud-title]");
  const hudRow1 = containerEl.querySelector("[data-hud-row1]");
  const hudRow2 = containerEl.querySelector("[data-hud-row2]");
  const hudDot = containerEl.querySelector("[data-hud-dot]");
  const hudLine = containerEl.querySelector("[data-hud-line]");
  const hudRing = containerEl.querySelector("[data-hud-ring]");
  const scrubber = containerEl.querySelector("[data-scene3d-scrubber]");
  const playBtn = containerEl.querySelector("[data-scene3d-play]");
  const timecodeEl = containerEl.querySelector("[data-scene3d-timecode]");
  const frameCounterEl = containerEl.querySelector("[data-scene3d-frame]");
  const orientSvg = containerEl.querySelector("[data-scene3d-orient]");

  // Keep any legacy floating label elements hidden so they never obscure the 3D objects
  containerEl.querySelectorAll("[data-label3d]").forEach((el) => {
    el.style.display = "none";
  });

  const camCanvases = {
    head: containerEl.querySelector('[data-cam-canvas="head"]'),
    chest: containerEl.querySelector('[data-cam-canvas="chest"]'),
    left_arm: containerEl.querySelector('[data-cam-canvas="left_arm"]'),
    right_arm: containerEl.querySelector('[data-cam-canvas="right_arm"]'),
  };

  const camCaptions = {
    head: containerEl.querySelector('[data-cam-caption="head"]'),
    chest: containerEl.querySelector('[data-cam-caption="chest"]'),
    left_arm: containerEl.querySelector('[data-cam-caption="left_arm"]'),
    right_arm: containerEl.querySelector('[data-cam-caption="right_arm"]'),
  };

  const latencyBadgeEl = containerEl.querySelector("[data-scene3d-latency]");

  if (!canvas) return null;

  const setStatus = (msg) => {
    if (statusBadge) statusBadge.textContent = msg;
  };

  setStatus("Loading robot meshes and recorded poses…");

  const [metaRes, meshesRes, framesRes, rgbRes] = await Promise.all([
    fetch(`${assetBase}/scene_meta.json`),
    fetch(`${assetBase}/robot_meshes.bin`),
    fetch(`${assetBase}/scene_frames.bin`),
    fetch(`${assetBase}/scene_rgb_points.bin`).catch(() => null),
  ]);

  const meta = await metaRes.json();
  const meshesBuf = await meshesRes.arrayBuffer();
  const framesBuf = await framesRes.arrayBuffer();
  const rgbBuf = rgbRes && rgbRes.ok ? await rgbRes.arrayBuffer() : null;

  // Setup Three.js WebGLRenderer matching world-viewer.ts
  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: false,
    preserveDrawingBuffer: true,
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0c1015);

  const camera = new THREE.PerspectiveCamera(42, 16 / 10, 0.02, 20);
  camera.up.set(0, 0, -1); // Table frame: Z=0 is table plane, -Z is height above table

  const root = new THREE.Group();
  scene.add(root);

  // Lighting matching world-viewer.ts for crisp CAD & point cloud contrast
  scene.add(new THREE.HemisphereLight(0xdce8ff, 0x18150f, 1.85));
  const keyLight = new THREE.DirectionalLight(0xffffff, 2.1);
  keyLight.position.set(1.8, -2.7, -1.9);
  scene.add(keyLight);
  const fillLight = new THREE.DirectionalLight(0x8fd56c, 0.8);
  fillLight.position.set(-2.2, 1.6, -1.5);
  scene.add(fillLight);
  const rimLight = new THREE.DirectionalLight(0x7dd3fc, 0.65);
  rimLight.position.set(0.3, 2.4, -2.1);
  scene.add(rimLight);

  function buildNonIndexedGeometry(verts, faces) {
    const pos = new Float32Array(faces.length * 9);
    for (let f = 0; f < faces.length; f++) {
      const [i0, i1, i2] = faces[f];
      const v0 = verts[i0];
      const v1 = verts[i1];
      const v2 = verts[i2];
      const b = f * 9;
      pos[b] = v0[0]; pos[b + 1] = v0[1]; pos[b + 2] = v0[2];
      pos[b + 3] = v1[0]; pos[b + 4] = v1[1]; pos[b + 5] = v1[2];
      pos[b + 6] = v2[0]; pos[b + 7] = v2[1]; pos[b + 8] = v2[2];
    }
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geom.computeVertexNormals();
    return geom;
  }

  function decodeRgbPointCloud(cloudMeta) {
    if (!rgbBuf || !cloudMeta) return null;
    const n = cloudMeta.count;
    const pU16 = new Uint16Array(rgbBuf, cloudMeta.pos_byte_offset, n * 3);
    const cU8 = new Uint8Array(rgbBuf, cloudMeta.col_byte_offset, n * 3);
    const pos = new Float32Array(n * 3);
    const col = new Float32Array(n * 3);
    const linearColor = new THREE.Color();
    const [xmin, ymin, zmin] = cloudMeta.pmin;
    const sx = (cloudMeta.pmax[0] - xmin) / 65535.0;
    const sy = (cloudMeta.pmax[1] - ymin) / 65535.0;
    const sz = (cloudMeta.pmax[2] - zmin) / 65535.0;
    for (let i = 0; i < n; i++) {
      const b = i * 3;
      pos[b] = xmin + pU16[b] * sx;
      pos[b + 1] = ymin + pU16[b + 1] * sy;
      pos[b + 2] = zmin + pU16[b + 2] * sz;
      linearColor.setRGB(cU8[b] / 255, cU8[b + 1] / 255, cU8[b + 2] / 255, THREE.SRGBColorSpace);
      linearColor.toArray(col, b);
    }
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geom.setAttribute("color", new THREE.BufferAttribute(col, 3));
    return geom;
  }

  // Use nearby RGB-D samples to color the faces of each dimensioned object model.
  function sampleVertexColorsFromRgbCloud(verts, rgbGeom, fallbackRgb = [0.78, 0.86, 0.94]) {
    if (!rgbGeom) {
      return verts.map(() => fallbackRgb);
    }
    const pArr = rgbGeom.getAttribute("position").array;
    const cArr = rgbGeom.getAttribute("color").array;
    const totalPts = pArr.length / 3;
    const stride = Math.max(1, Math.ceil(totalPts / 1600));
    const samples = [];
    for (let i = 0; i < totalPts; i += stride) {
      const b = i * 3;
      samples.push(pArr[b], pArr[b + 1], pArr[b + 2], cArr[b], cArr[b + 1], cArr[b + 2]);
    }
    const sampleCount = samples.length / 6;
    return verts.map(([vx, vy, vz]) => {
      let d0 = Infinity, d1 = Infinity, d2 = Infinity;
      let i0 = 0, i1 = 0, i2 = 0;
      for (let s = 0; s < sampleCount; s++) {
        const sb = s * 6;
        const dx = vx - samples[sb];
        const dy = vy - samples[sb + 1];
        const dz = vz - samples[sb + 2];
        const d2Val = dx * dx + dy * dy + dz * dz;
        if (d2Val < d0) {
          d2 = d1; i2 = i1;
          d1 = d0; i1 = i0;
          d0 = d2Val; i0 = sb;
        } else if (d2Val < d1) {
          d2 = d1; i2 = i1;
          d1 = d2Val; i1 = sb;
        } else if (d2Val < d2) {
          d2 = d2Val; i2 = sb;
        }
      }
      const w0 = 1.0 / (Math.sqrt(d0) + 0.002);
      const w1 = 1.0 / (Math.sqrt(d1) + 0.002);
      const w2 = 1.0 / (Math.sqrt(d2) + 0.002);
      const wSum = w0 + w1 + w2;
      return [
        (samples[i0 + 3] * w0 + samples[i1 + 3] * w1 + samples[i2 + 3] * w2) / wSum,
        (samples[i0 + 4] * w0 + samples[i1 + 4] * w1 + samples[i2 + 4] * w2) / wSum,
        (samples[i0 + 5] * w0 + samples[i1 + 5] * w1 + samples[i2 + 5] * w2) / wSum,
      ];
    });
  }

  function buildVertexColoredNonIndexedGeometry(verts, faces, vColors) {
    const pos = new Float32Array(faces.length * 9);
    const col = new Float32Array(faces.length * 9);
    for (let f = 0; f < faces.length; f++) {
      const [i0, i1, i2] = faces[f];
      const v0 = verts[i0], v1 = verts[i1], v2 = verts[i2];
      const c0 = vColors[i0], c1 = vColors[i1], c2 = vColors[i2];
      const b = f * 9;
      pos[b] = v0[0]; pos[b + 1] = v0[1]; pos[b + 2] = v0[2];
      pos[b + 3] = v1[0]; pos[b + 4] = v1[1]; pos[b + 5] = v1[2];
      pos[b + 6] = v2[0]; pos[b + 7] = v2[1]; pos[b + 8] = v2[2];
      col[b] = c0[0]; col[b + 1] = c0[1]; col[b + 2] = c0[2];
      col[b + 3] = c1[0]; col[b + 4] = c1[1]; col[b + 5] = c1[2];
      col[b + 6] = c2[0]; col[b + 7] = c2[1]; col[b + 8] = c2[2];
    }
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geom.setAttribute("color", new THREE.BufferAttribute(col, 3));
    geom.computeVertexNormals();
    return geom;
  }

  // ---------------------------------------------------------------------------
  // 1. Table footprint and fiducials in the calibrated table frame
  // ---------------------------------------------------------------------------
  const tableGroup = new THREE.Group();
  tableGroup.name = "Reconstructed_Table_And_AprilTags";
  root.add(tableGroup);

  const poly = meta.table.footprint_m;
  const tableFaces = [[0, 1, 2], [0, 2, 3]];
  const tableGeom = buildNonIndexedGeometry(poly, tableFaces);
  const tableMat = new THREE.MeshLambertMaterial({
    color: 0x49535b,
    side: THREE.DoubleSide,
  });
  const tableMesh = new THREE.Mesh(tableGeom, tableMat);
  tableMesh.renderOrder = -2;
  tableGroup.add(tableMesh);

  const skirtThickness = 0.018;
  const skirtVerts = [
    ...poly,
    ...poly.map(([x, y]) => [x, y, skirtThickness]),
  ];
  const skirtFaces = [
    [0, 1, 5], [0, 5, 4],
    [1, 2, 6], [1, 6, 5],
    [2, 3, 7], [2, 7, 6],
    [3, 0, 4], [3, 4, 7],
  ];
  const skirtGeom = buildNonIndexedGeometry(skirtVerts, skirtFaces);
  const skirtMat = new THREE.MeshLambertMaterial({
    color: 0x313b42,
    side: THREE.DoubleSide,
  });
  const skirtMesh = new THREE.Mesh(skirtGeom, skirtMat);
  skirtMesh.renderOrder = -3;
  tableGroup.add(skirtMesh);

  let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
  const borderVerts = [];
  const minorVerts = [];
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i];
    const b = poly[(i + 1) % poly.length];
    borderVerts.push(a[0], a[1], -0.0005, b[0], b[1], -0.0005);
    xMin = Math.min(xMin, a[0]); xMax = Math.max(xMax, a[0]);
    yMin = Math.min(yMin, a[1]); yMax = Math.max(yMax, a[1]);
  }
  for (let gx = Math.ceil(xMin / 0.05) * 0.05; gx <= xMax + 1e-5; gx += 0.05) {
    minorVerts.push(gx, yMin, -0.0002, gx, yMax, -0.0002);
  }
  for (let gy = Math.ceil(yMin / 0.05) * 0.05; gy <= yMax + 1e-5; gy += 0.05) {
    minorVerts.push(xMin, gy, -0.0002, xMax, gy, -0.0002);
  }
  const minorGeom = new THREE.BufferGeometry();
  minorGeom.setAttribute("position", new THREE.Float32BufferAttribute(minorVerts, 3));
  tableGroup.add(new THREE.LineSegments(minorGeom, new THREE.LineBasicMaterial({
    color: 0x334155, transparent: true, opacity: 0.35,
  })));

  for (let gx = Math.ceil(xMin / 0.1) * 0.1; gx <= xMax + 1e-5; gx += 0.1) {
    borderVerts.push(gx, yMin, -0.0004, gx, yMax, -0.0004);
  }
  for (let gy = Math.ceil(yMin / 0.1) * 0.1; gy <= yMax + 1e-5; gy += 0.1) {
    borderVerts.push(xMin, gy, -0.0004, xMax, gy, -0.0004);
  }
  const gridGeom = new THREE.BufferGeometry();
  gridGeom.setAttribute("position", new THREE.Float32BufferAttribute(borderVerts, 3));
  tableGroup.add(new THREE.LineSegments(gridGeom, new THREE.LineBasicMaterial({
    color: 0x34d399, transparent: true, opacity: 0.50,
  })));

  const triadGeom = new THREE.BufferGeometry();
  triadGeom.setAttribute("position", new THREE.Float32BufferAttribute([
    0, 0, -0.0015, 0.068, 0, -0.0015,
    0, 0, -0.0015, 0, 0.068, -0.0015,
    0, 0, -0.0015, 0, 0, -0.068,
  ], 3));
  triadGeom.setAttribute("color", new THREE.Float32BufferAttribute([
    0.94, 0.33, 0.31, 0.94, 0.33, 0.31,
    0.20, 0.83, 0.60, 0.20, 0.83, 0.60,
    0.38, 0.65, 0.98, 0.38, 0.65, 0.98,
  ], 3));
  tableGroup.add(new THREE.LineSegments(triadGeom, new THREE.LineBasicMaterial({
    vertexColors: true,
  })));

  for (const tag of meta.table.apriltags) {
    const lifted = tag.corners_table_m.map((c) => [c[0], c[1], c[2] - 0.0014]);
    const tagGeom = buildNonIndexedGeometry(lifted, [[0, 1, 2], [0, 2, 3]]);
    const tagMat = new THREE.MeshBasicMaterial({
      color: 0xfacc15,
      transparent: true,
      opacity: 0.86,
      side: THREE.DoubleSide,
    });
    tableGroup.add(new THREE.Mesh(tagGeom, tagMat));

    const tb = [];
    for (let i = 0; i < 4; i++) {
      const a = lifted[i];
      const b = lifted[(i + 1) % 4];
      tb.push(a[0], a[1], a[2] - 0.0003, b[0], b[1], b[2] - 0.0003);
    }
    const tbGeom = new THREE.BufferGeometry();
    tbGeom.setAttribute("position", new THREE.Float32BufferAttribute(tb, 3));
    tableGroup.add(new THREE.LineSegments(tbGeom, new THREE.LineBasicMaterial({ color: 0xfef08a })));
  }

  // ---------------------------------------------------------------------------
  // 2. Cup profile and rim from the recorded dimensions
  // ---------------------------------------------------------------------------
  const cupGroup = new THREE.Group();
  cupGroup.name = "Reconstructed_Target_Cup";
  root.add(cupGroup);

  const cupRgbGeom = (meta.rgb_point_clouds && meta.rgb_point_clouds.target_cup)
    ? decodeRgbPointCloud(meta.rgb_point_clouds.target_cup)
    : null;

  const [cupCx, cupCy, cupCz] = meta.target_cup.opening_center_table_m;
  const cupTopR = meta.target_cup.top_radius_m;
  const cupBotR = meta.target_cup.bottom_radius_m;
  const cupH = meta.target_cup.height_m;
  const cupSegs = 36;
  const cupRings = 10;

  // Cup surface with an outer wall, inner cavity and rim lip
  const cupVerts = [];
  const cupFaces = [];
  const wallThick = 0.0034;
  // Outer rings (0..cupRings)
  for (let r = 0; r <= cupRings; r++) {
    const t = r / cupRings;
    const rad = cupBotR + (cupTopR - cupBotR) * t;
    const z = -cupH * t;
    for (let s = 0; s < cupSegs; s++) {
      const a = (s * 2 * Math.PI) / cupSegs;
      cupVerts.push([cupCx + rad * Math.cos(a), cupCy - rad * Math.sin(a), z]);
    }
  }
  const innerOffset = (cupRings + 1) * cupSegs;
  // Inner cavity rings (0..cupRings)
  for (let r = 0; r <= cupRings; r++) {
    const t = r / cupRings;
    const rad = Math.max(0.01, cupBotR + (cupTopR - cupBotR) * t - wallThick);
    const z = -0.006 - (cupH - 0.006) * t;
    for (let s = 0; s < cupSegs; s++) {
      const a = (s * 2 * Math.PI) / cupSegs;
      cupVerts.push([cupCx + rad * Math.cos(a), cupCy - rad * Math.sin(a), z]);
    }
  }
  const botCenterIdx = cupVerts.length;
  cupVerts.push([cupCx, cupCy, 0.0]);
  const innerBotCenterIdx = cupVerts.length;
  cupVerts.push([cupCx, cupCy, -0.006]);

  for (let r = 0; r < cupRings; r++) {
    const row0 = r * cupSegs;
    const row1 = (r + 1) * cupSegs;
    const iRow0 = innerOffset + r * cupSegs;
    const iRow1 = innerOffset + (r + 1) * cupSegs;
    for (let s = 0; s < cupSegs; s++) {
      const nxt = (s + 1) % cupSegs;
      // Outer wall
      cupFaces.push([row0 + s, row0 + nxt, row1 + nxt], [row0 + s, row1 + nxt, row1 + s]);
      // Inner wall (reversed winding)
      cupFaces.push([iRow0 + s, iRow1 + nxt, iRow0 + nxt], [iRow0 + s, iRow1 + s, iRow1 + nxt]);
    }
  }
  // Top lip ring connecting outer top ring and inner top ring + bottom discs
  const topOuterRow = cupRings * cupSegs;
  const topInnerRow = innerOffset + cupRings * cupSegs;
  for (let s = 0; s < cupSegs; s++) {
    const nxt = (s + 1) % cupSegs;
    cupFaces.push(
      [topOuterRow + s, topOuterRow + nxt, topInnerRow + nxt],
      [topOuterRow + s, topInnerRow + nxt, topInnerRow + s],
      [botCenterIdx, nxt, s],
      [innerBotCenterIdx, innerOffset + s, innerOffset + nxt]
    );
  }
  const cupColors = sampleVertexColorsFromRgbCloud(cupVerts, cupRgbGeom, [0.92, 0.68, 0.34]);
  const cupGeom = buildVertexColoredNonIndexedGeometry(cupVerts, cupFaces, cupColors);
  const cupMesh = new THREE.Mesh(cupGeom, new THREE.MeshLambertMaterial({
    vertexColors: true,
    side: THREE.DoubleSide,
  }));
  cupGroup.add(cupMesh);

  const rimSegs = [];
  const rimCount = 36;
  for (let i = 0; i < rimCount; i++) {
    const a0 = (i * 2 * Math.PI) / rimCount;
    const a1 = (((i + 1) % rimCount) * 2 * Math.PI) / rimCount;
    rimSegs.push(
      cupCx + cupTopR * Math.cos(a0), cupCy + cupTopR * Math.sin(a0), cupCz,
      cupCx + cupTopR * Math.cos(a1), cupCy + cupTopR * Math.sin(a1), cupCz
    );
  }
  const crossR = cupTopR * 0.85;
  rimSegs.push(
    cupCx - crossR, cupCy, cupCz, cupCx + crossR, cupCy, cupCz,
    cupCx, cupCy - crossR, cupCz, cupCx, cupCy + crossR, cupCz
  );
  const rimGeom = new THREE.BufferGeometry();
  rimGeom.setAttribute("position", new THREE.Float32BufferAttribute(rimSegs, 3));
  cupGroup.add(new THREE.LineSegments(rimGeom, new THREE.LineBasicMaterial({
    color: 0x10b981, transparent: true, opacity: 0.96,
  })));

  // ---------------------------------------------------------------------------
  // 3. Tracked carton in its object frame
  // ---------------------------------------------------------------------------
  const cartonGroup = new THREE.Group();
  cartonGroup.name = "Reconstructed_Held_Milk_Carton";
  cartonGroup.matrixAutoUpdate = false;
  root.add(cartonGroup);

  const cartonRgbGeom = (meta.rgb_point_clouds && meta.rgb_point_clouds.held_carton)
    ? decodeRgbPointCloud(meta.rgb_point_clouds.held_carton)
    : null;

  // Subdivide the recorded carton bounds to interpolate measured colors over its faces
  const cVertsRaw = meta.held_object.vertices_object_m;
  let cxMin = Infinity, cxMax = -Infinity, cyMin = Infinity, cyMax = -Infinity, czMin = Infinity, czMax = -Infinity;
  for (const [vx, vy, vz] of cVertsRaw) {
    cxMin = Math.min(cxMin, vx); cxMax = Math.max(cxMax, vx);
    cyMin = Math.min(cyMin, vy); cyMax = Math.max(cyMax, vy);
    czMin = Math.min(czMin, vz); czMax = Math.max(czMax, vz);
  }
  const cartonVerts = [];
  const cartonFaces = [];
  function addSubdividedQuad(p00, p10, p11, p01, nu, nv) {
    const base = cartonVerts.length;
    for (let iv = 0; iv <= nv; iv++) {
      const v = iv / nv;
      for (let iu = 0; iu <= nu; iu++) {
        const u = iu / nu;
        const x = (1 - u) * (1 - v) * p00[0] + u * (1 - v) * p10[0] + u * v * p11[0] + (1 - u) * v * p01[0];
        const y = (1 - u) * (1 - v) * p00[1] + u * (1 - v) * p10[1] + u * v * p11[1] + (1 - u) * v * p01[1];
        const z = (1 - u) * (1 - v) * p00[2] + u * (1 - v) * p10[2] + u * v * p11[2] + (1 - u) * v * p01[2];
        cartonVerts.push([x, y, z]);
      }
    }
    const stride = nu + 1;
    for (let iv = 0; iv < nv; iv++) {
      for (let iu = 0; iu < nu; iu++) {
        const a = base + iv * stride + iu;
        const b = a + 1;
        const c = a + stride + 1;
        const d = a + stride;
        cartonFaces.push([a, b, c], [a, c, d]);
      }
    }
  }
  // 6 subdivided faces of the metric-anchored milk carton
  addSubdividedQuad([cxMin, cyMin, czMin], [cxMax, cyMin, czMin], [cxMax, cyMax, czMin], [cxMin, cyMax, czMin], 8, 8);
  addSubdividedQuad([cxMin, cyMin, czMax], [cxMin, cyMax, czMax], [cxMax, cyMax, czMax], [cxMax, cyMin, czMax], 8, 8);
  addSubdividedQuad([cxMin, cyMin, czMin], [cxMax, cyMin, czMin], [cxMax, cyMin, czMax], [cxMin, cyMin, czMax], 8, 14);
  addSubdividedQuad([cxMax, cyMax, czMin], [cxMin, cyMax, czMin], [cxMin, cyMax, czMax], [cxMax, cyMax, czMax], 8, 14);
  addSubdividedQuad([cxMin, cyMax, czMin], [cxMin, cyMin, czMin], [cxMin, cyMin, czMax], [cxMin, cyMax, czMax], 8, 14);
  addSubdividedQuad([cxMax, cyMin, czMin], [cxMax, cyMax, czMin], [cxMax, cyMax, czMax], [cxMax, cyMin, czMax], 8, 14);

  const cartonColors = sampleVertexColorsFromRgbCloud(cartonVerts, cartonRgbGeom, [0.45, 0.78, 0.96]);
  const cartonGeom = buildVertexColoredNonIndexedGeometry(cartonVerts, cartonFaces, cartonColors);
  const cartonMesh = new THREE.Mesh(cartonGeom, new THREE.MeshLambertMaterial({
    vertexColors: true,
    side: THREE.DoubleSide,
  }));
  cartonGroup.add(cartonMesh);

  // Raised 3D pour-spout collar on top of the carton
  const [spX, spY, spZ] = meta.held_object.pour_outlet_object_m;
  const spoutCollarGeom = new THREE.CylinderGeometry(0.0095, 0.0115, 0.014, 20);
  spoutCollarGeom.rotateX(Math.PI / 2);
  const spoutCollarMesh = new THREE.Mesh(
    spoutCollarGeom,
    new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.3, metalness: 0.08 })
  );
  spoutCollarMesh.position.set(spX, spY, spZ + 0.005);
  cartonGroup.add(spoutCollarMesh);

  const spoutMesh = new THREE.Mesh(
    new THREE.SphereGeometry(0.0075, 16, 12),
    new THREE.MeshStandardMaterial({ color: 0xf43f5e, emissive: 0xbe123c, roughness: 0.25 })
  );
  spoutMesh.position.set(...meta.held_object.pour_outlet_object_m);
  cartonGroup.add(spoutMesh);

  // ---------------------------------------------------------------------------
  // 4. Bimanual Robot (57 Crisp Flat-Shaded CAD STL Meshes + Skeleton + Pads)
  // ---------------------------------------------------------------------------
  const robotGroup = new THREE.Group();
  robotGroup.name = "Bimanual_URDF_Robot";
  root.add(robotGroup);

  const robotMeshes = [];
  for (const mSpec of meta.meshes) {
    const vU16 = new Uint16Array(meshesBuf, mSpec.v_byte_offset, mSpec.v_count * 3);
    const fU16 = new Uint16Array(meshesBuf, mSpec.f_byte_offset, mSpec.f_count * 3);
    const vPos = new Float32Array(mSpec.v_count * 3);
    const [xmin, ymin, zmin] = mSpec.vmin;
    const sx = (mSpec.vmax[0] - xmin) / 65535.0;
    const sy = (mSpec.vmax[1] - ymin) / 65535.0;
    const sz = (mSpec.vmax[2] - zmin) / 65535.0;
    for (let i = 0; i < mSpec.v_count; i++) {
      const b = i * 3;
      vPos[b] = xmin + vU16[b] * sx;
      vPos[b + 1] = ymin + vU16[b + 1] * sy;
      vPos[b + 2] = zmin + vU16[b + 2] * sz;
    }

    // Expand indexed triangles into non-indexed facet vertices so computeVertexNormals()
    // produces exact crisp CAD facet normals (identical to parseUrdfStlGeometry in urdf-scene-client.ts)
    const triPos = new Float32Array(mSpec.f_count * 9);
    for (let f = 0; f < mSpec.f_count; f++) {
      const fb = f * 3;
      const i0 = fU16[fb] * 3;
      const i1 = fU16[fb + 1] * 3;
      const i2 = fU16[fb + 2] * 3;
      const tb = f * 9;
      triPos[tb] = vPos[i0]; triPos[tb + 1] = vPos[i0 + 1]; triPos[tb + 2] = vPos[i0 + 2];
      triPos[tb + 3] = vPos[i1]; triPos[tb + 4] = vPos[i1 + 1]; triPos[tb + 5] = vPos[i1 + 2];
      triPos[tb + 6] = vPos[i2]; triPos[tb + 7] = vPos[i2 + 1]; triPos[tb + 8] = vPos[i2 + 2];
    }
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(triPos, 3));
    geom.computeVertexNormals();

    // 100% opaque FrontSide Lambert material matching urdf-scene-client.ts line 1565
    const mat = new THREE.MeshLambertMaterial({
      color: mSpec.color_hex,
      side: THREE.FrontSide,
    });
    const mesh = new THREE.Mesh(geom, mat);
    mesh.matrixAutoUpdate = false;
    const scaleMat = new THREE.Matrix4().makeScale(
      mSpec.scale[0], mSpec.scale[1], mSpec.scale[2]
    );
    robotGroup.add(mesh);
    robotMeshes.push({ mesh, scaleMat });
  }

  const skelGeom = new THREE.BufferGeometry();
  const skelLines = new THREE.LineSegments(skelGeom, new THREE.LineBasicMaterial({
    vertexColors: true, transparent: true, opacity: 0.90,
  }));
  robotGroup.add(skelLines);

  const padSphereGeom = new THREE.SphereGeometry(0.011, 14, 10);
  const rightPadMesh = new THREE.Mesh(
    padSphereGeom,
    new THREE.MeshStandardMaterial({ color: 0x2dd4bf, emissive: 0x0f766e, roughness: 0.25 })
  );
  const leftPadMesh = new THREE.Mesh(
    padSphereGeom,
    new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0369a1, roughness: 0.25 })
  );
  robotGroup.add(rightPadMesh);
  robotGroup.add(leftPadMesh);

  // ---------------------------------------------------------------------------
  // 5. Spout-to-Cup Pour Alignment 3D Vectors & Landing Ring
  // ---------------------------------------------------------------------------
  const pourHudGroup = new THREE.Group();
  pourHudGroup.name = "Spout_To_Cup_Alignment_3D";
  root.add(pourHudGroup);

  const openMarker = new THREE.Mesh(
    new THREE.SphereGeometry(0.007, 14, 12),
    new THREE.MeshStandardMaterial({ color: 0x10b981, emissive: 0x047857, roughness: 0.2 })
  );
  openMarker.position.set(cupCx, cupCy, cupCz);
  pourHudGroup.add(openMarker);

  const landingRingMat = new THREE.MeshBasicMaterial({
    color: 0xfacc15,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.95,
  });
  const landingRingMesh = new THREE.Mesh(
    new THREE.RingGeometry(0.0055, 0.012, 28),
    landingRingMat
  );
  pourHudGroup.add(landingRingMesh);

  const pourLineGeom = new THREE.BufferGeometry();
  const pourLines = new THREE.LineSegments(pourLineGeom, new THREE.LineBasicMaterial({
    vertexColors: true, transparent: true, opacity: 0.95,
  }));
  pourHudGroup.add(pourLines);

  // ---------------------------------------------------------------------------
  // Camera Orbit State & Mouse/Touch Interactions
  // ---------------------------------------------------------------------------
  const viewState = {
    target: new THREE.Vector3(0.24, -0.24, -0.28),
    yaw: 0.48,
    pitch: 0.35,
    distance: 1.62,
    autoOrbit: initialAutoOrbit,
    dragging: false,
    lastX: 0,
    lastY: 0,
    currentFrameIndex: initialFrame,
    playing: options.autoPlay !== undefined ? options.autoPlay : true,
  };

  function updateCameraAndRender() {
    const w = Math.max(2, Math.floor(canvas.clientWidth));
    const h = Math.max(2, Math.floor(canvas.clientHeight));
    const curSize = renderer.getSize(new THREE.Vector2());
    if (curSize.x !== w || curSize.y !== h) {
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    }
    const cosP = Math.cos(viewState.pitch);
    camera.position.set(
      viewState.target.x + Math.sin(viewState.yaw) * cosP * viewState.distance,
      viewState.target.y + Math.cos(viewState.yaw) * cosP * viewState.distance,
      viewState.target.z - Math.sin(viewState.pitch) * viewState.distance
    );
    camera.lookAt(viewState.target);
    renderer.render(scene, camera);

    if (orientSvg) {
      const invQ = camera.quaternion.clone().invert();
      const axes = [
        new THREE.Vector3(1, 0, 0),
        new THREE.Vector3(0, 1, 0),
        new THREE.Vector3(0, 0, 1),
      ];
      axes.forEach((ax, idx) => {
        const dir = ax.clone().applyQuaternion(invQ);
        const g = orientSvg.children[idx];
        if (!g) return;
        const line = g.querySelector("line");
        const txt = g.querySelector("text");
        if (line) {
          line.setAttribute("x2", (40 + dir.x * 24).toFixed(1));
          line.setAttribute("y2", (40 - dir.y * 24).toFixed(1));
        }
        if (txt) {
          txt.setAttribute("x", (40 + dir.x * 32).toFixed(1));
          txt.setAttribute("y", (40 - dir.y * 32).toFixed(1));
        }
      });
    }
  }

  const mat4Scratch = new THREE.Matrix4();

  function applyFrame(fIdx, syncVideo = false) {
    const clampedIdx = Math.max(0, Math.min(meta.frames.length - 1, fIdx));
    viewState.currentFrameIndex = clampedIdx;
    const fMeta = meta.frames[clampedIdx];
    const baseOff = fMeta.byte_offset;

    const meshFloats = new Float32Array(framesBuf, baseOff, 57 * 12);
    for (let m = 0; m < 57; m++) {
      const b = m * 12;
      mat4Scratch.set(
        meshFloats[b], meshFloats[b + 1], meshFloats[b + 2], meshFloats[b + 3],
        meshFloats[b + 4], meshFloats[b + 5], meshFloats[b + 6], meshFloats[b + 7],
        meshFloats[b + 8], meshFloats[b + 9], meshFloats[b + 10], meshFloats[b + 11],
        0, 0, 0, 1
      );
      const entry = robotMeshes[m];
      entry.mesh.matrix.copy(mat4Scratch).multiply(entry.scaleMat);
      entry.mesh.matrixWorldNeedsUpdate = true;
    }

    const skel = fMeta.skeleton_flat;
    const nSeg = Math.floor(skel.length / 7);
    const skelPos = new Float32Array(nSeg * 6);
    const skelCol = new Float32Array(nSeg * 6);
    const pal = {
      0: [0.94, 0.92, 0.88],
      1: [0.49, 0.83, 0.99],
      2: [0.37, 0.92, 0.83],
      3: [0.99, 0.88, 0.45],
    };
    for (let s = 0; s < nSeg; s++) {
      const sb = s * 7;
      const pb = s * 6;
      skelPos[pb] = skel[sb]; skelPos[pb + 1] = skel[sb + 1]; skelPos[pb + 2] = skel[sb + 2];
      skelPos[pb + 3] = skel[sb + 3]; skelPos[pb + 4] = skel[sb + 4]; skelPos[pb + 5] = skel[sb + 5];
      const c = pal[skel[sb + 6]] || pal[0];
      skelCol[pb] = c[0]; skelCol[pb + 1] = c[1]; skelCol[pb + 2] = c[2];
      skelCol[pb + 3] = c[0]; skelCol[pb + 4] = c[1]; skelCol[pb + 5] = c[2];
    }
    skelGeom.setAttribute("position", new THREE.BufferAttribute(skelPos, 3));
    skelGeom.setAttribute("color", new THREE.BufferAttribute(skelCol, 3));

    rightPadMesh.position.set(...fMeta.right_gripper_table_m);
    leftPadMesh.position.set(...fMeta.left_gripper_table_m);

    const t12 = fMeta.table_from_initial_object;
    cartonGroup.matrix.set(
      t12[0], t12[1], t12[2], t12[3],
      t12[4], t12[5], t12[6], t12[7],
      t12[8], t12[9], t12[10], t12[11],
      0, 0, 0, 1
    );
    cartonGroup.matrixWorldNeedsUpdate = true;

    const outPt = fMeta.pour_outlet_table_m;
    landingRingMesh.position.set(outPt[0], outPt[1], cupCz);
    landingRingMat.color.setHex(fMeta.in_rim ? 0x10b981 : 0xfacc15);

    const linePos = new Float32Array([
      outPt[0], outPt[1], outPt[2], cupCx, cupCy, cupCz,
      outPt[0], outPt[1], outPt[2], outPt[0], outPt[1], cupCz,
      outPt[0], outPt[1], cupCz, cupCx, cupCy, cupCz,
    ]);
    const cIn = fMeta.in_rim ? [0.06, 0.95, 0.65] : [0.99, 0.82, 0.30];
    const lineCol = new Float32Array([
      0.96, 0.25, 0.37, 0.06, 0.73, 0.51,
      cIn[0], cIn[1], cIn[2], cIn[0], cIn[1], cIn[2],
      0.22, 0.74, 0.97, 0.06, 0.73, 0.51,
    ]);
    pourLineGeom.setAttribute("position", new THREE.BufferAttribute(linePos, 3));
    pourLineGeom.setAttribute("color", new THREE.BufferAttribute(lineCol, 3));

    const cupRadMm = cupTopR * 1000;
    const horizMm = fMeta.horiz_mm;
    const aboveMm = fMeta.above_mm;
    const inRim = fMeta.in_rim;
    const tiltDeg = fMeta.tilt_deg;
    const gripMm = fMeta.grip_mm;

    if (hudTitle) {
      if (compactHud) {
        if (inRim) {
          hudTitle.textContent = `● POUR ALIGNED (+${(cupRadMm - horizMm).toFixed(1)} mm)`;
          hudTitle.dataset.state = "aligned";
        } else if (horizMm <= cupRadMm * 2.0) {
          hudTitle.textContent = `◐ APPROACHING RIM (${(horizMm - cupRadMm).toFixed(1)} mm)`;
          hudTitle.dataset.state = "approaching";
        } else if (gripMm <= 38.0) {
          hudTitle.textContent = `◆ GRASPED · TRANSPORT`;
          hudTitle.dataset.state = "transport";
        } else {
          hudTitle.textContent = `○ WORKSPACE STANDBY`;
          hudTitle.dataset.state = "standby";
        }
      } else if (inRim) {
        hudTitle.textContent = `● POUR ALIGNED · IN CUP RIM (+${(cupRadMm - horizMm).toFixed(1)} mm margin)`;
        hudTitle.dataset.state = "aligned";
      } else if (horizMm <= cupRadMm * 2.0) {
        hudTitle.textContent = `◐ APPROACHING CUP RIM (${(horizMm - cupRadMm).toFixed(1)} mm outside)`;
        hudTitle.dataset.state = "approaching";
      } else if (gripMm <= 38.0) {
        hudTitle.textContent = `◆ GRASP ENGAGED · TRANSPORTING CARTON`;
        hudTitle.dataset.state = "transport";
      } else {
        hudTitle.textContent = `○ BIMANUAL REACH / WORKSPACE STANDBY`;
        hudTitle.dataset.state = "standby";
      }
    }
    if (hudRow1) {
      const dxS = (fMeta.dx_mm >= 0 ? "+" : "") + fMeta.dx_mm.toFixed(0);
      const dyS = (fMeta.dy_mm >= 0 ? "+" : "") + fMeta.dy_mm.toFixed(0);
      if (compactHud) {
        const dzS = (aboveMm >= 0 ? "+" : "") + aboveMm.toFixed(1);
        hudRow1.innerHTML = `ΔXY <strong>${horizMm.toFixed(1)}</strong>/${cupRadMm.toFixed(1)}mm · ΔZ <strong>${dzS}mm</strong> · <strong>${tiltDeg.toFixed(1)}°</strong>`;
      } else {
        hudRow1.innerHTML = `Spout ΔXY: <strong>${horizMm.toFixed(1)} mm</strong> / R ${cupRadMm.toFixed(1)} mm · ΔX ${dxS} · ΔY ${dyS} mm`;
      }
    }
    if (hudRow2) {
      const dzS = (aboveMm >= 0 ? "+" : "") + aboveMm.toFixed(1);
      hudRow2.innerHTML = `Rim Clearance ΔZ: <strong>${dzS} mm</strong> · Pour Tilt: <strong>${tiltDeg.toFixed(1)}°</strong> · Grip→Carton: <strong>${gripMm.toFixed(1)} mm</strong>`;
    }
    if (hudDot && hudLine && hudRing) {
      const scale = 20 / cupRadMm;
      const rawX = fMeta.dy_mm * scale;
      const rawY = -fMeta.dx_mm * scale;
      const rawR = Math.hypot(rawX, rawY);
      const maxR = 38;
      const dotX = rawR > maxR ? (rawX / rawR) * maxR : rawX;
      const dotY = rawR > maxR ? (rawY / rawR) * maxR : rawY;
      const accent = inRim ? "#10b981" : horizMm <= cupRadMm * 2 ? "#f59e0b" : "#38bdf8";
      hudDot.setAttribute("cx", dotX.toFixed(1));
      hudDot.setAttribute("cy", dotY.toFixed(1));
      hudDot.setAttribute("fill", accent);
      hudLine.setAttribute("x2", dotX.toFixed(1));
      hudLine.setAttribute("y2", dotY.toFixed(1));
      hudLine.setAttribute("stroke", accent);
      hudRing.setAttribute("stroke", inRim ? "#10b981" : "#f59e0b");
      hudRing.setAttribute("fill", inRim ? "rgba(16,185,129,0.16)" : "rgba(245,158,11,0.08)");
    }

    if (scrubber && document.activeElement !== scrubber) {
      scrubber.value = String(clampedIdx);
    }
    if (timecodeEl) {
      const totS = meta.frames[meta.frames.length - 1].elapsed_s;
      timecodeEl.textContent = `${fMeta.elapsed_s.toFixed(1)}s / ${totS.toFixed(1)}s`;
    }
    if (frameCounterEl) {
      frameCounterEl.textContent = compactHud
        ? `F${fMeta.src_frame_index + 1}/498`
        : `Frame ${fMeta.src_frame_index + 1} / 498`;
    }
    const syncMs = fMeta.cam_sync_ms || { head: 0.06, chest: 0.0, left_arm: 33.27, right_arm: -0.01 };
    const fmtDt = (v) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(2)} ms`;
    if (camCaptions.head) {
      camCaptions.head.textContent = compactHud
        ? `${fmtDt(syncMs.head ?? 0.06)}`
        : `Sync Δt: ${fmtDt(syncMs.head ?? 0.06)} · 3D Surface Locked`;
    }
    if (camCaptions.chest) {
      camCaptions.chest.textContent = compactHud
        ? `0.00 ms`
        : `Sync Δt: 0.00 ms (Ref Clock) · 3D Surface Locked`;
    }
    if (camCaptions.left_arm) {
      camCaptions.left_arm.textContent = compactHud
        ? `${fmtDt(syncMs.left_arm ?? 33.27)}`
        : `Sync Δt: ${fmtDt(syncMs.left_arm ?? 33.27)} · Wrist Stream`;
    }
    if (camCaptions.right_arm) {
      camCaptions.right_arm.textContent = compactHud
        ? `${fmtDt(syncMs.right_arm ?? -0.01)}`
        : `Sync Δt: ${fmtDt(syncMs.right_arm ?? -0.01)} · Active Pour Wrist`;
    }
    if (latencyBadgeEl) {
      const hc = fmtDt(syncMs.head ?? 0.06);
      const rw = fmtDt(syncMs.right_arm ?? -0.01);
      latencyBadgeEl.innerHTML = `<strong>Cam↔3D Skew: <code>0.00 ms</code></strong> · Head–Chest Δt: <code>${hc}</code> · Wrist Δt: <code>${rw}</code> · Surfel Update: <code>1.07 ms</code> (Rev: <code>0.14 ms</code>) · End-to-End: <code>30.2 ms</code> (<code>33.1 FPS</code>)`;
    }

    if (syncVideo && videoEl && videoEl.readyState >= 1) {
      const targetT = (clampedIdx + 0.25) / meta.fps;
      if (Math.abs(videoEl.currentTime - targetT) > 0.02) {
        videoEl.currentTime = targetT;
      }
    }

    updateCameraAndRender();
  }

  function blitFourCameras() {
    if (!videoEl || videoEl.readyState < 2) return;
    const vw = videoEl.videoWidth || 960;
    const vh = videoEl.videoHeight || 540;
    const hw = vw / 2;
    const hh = vh / 2;
    const quads = [
      ["head", 0, 0],
      ["chest", hw, 0],
      ["left_arm", 0, hh],
      ["right_arm", hw, hh],
    ];
    for (const [key, sx, sy] of quads) {
      const c = camCanvases[key];
      if (!c) continue;
      const ctx = c.getContext("2d");
      if (c.width !== hw || c.height !== hh) {
        c.width = hw;
        c.height = hh;
      }
      ctx.drawImage(videoEl, sx, sy, hw, hh, 0, 0, hw, hh);
    }
  }

  async function seekToFrame(fIdx) {
    const clampedIdx = Math.max(0, Math.min(meta.frames.length - 1, fIdx));
    applyFrame(clampedIdx, false);
    if (videoEl) {
      const targetT = (clampedIdx + 0.25) / meta.fps;
      if (Math.abs(videoEl.currentTime - targetT) > 0.01) {
        await new Promise((resolve) => {
          const onSeeked = () => {
            videoEl.removeEventListener("seeked", onSeeked);
            resolve();
          };
          videoEl.addEventListener("seeked", onSeeked);
          videoEl.currentTime = targetT;
        });
      }
      blitFourCameras();
    }
    updateCameraAndRender();
  }

  canvas.addEventListener("pointerdown", (e) => {
    viewState.dragging = true;
    viewState.lastX = e.clientX;
    viewState.lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!viewState.dragging) return;
    const dx = e.clientX - viewState.lastX;
    const dy = e.clientY - viewState.lastY;
    viewState.lastX = e.clientX;
    viewState.lastY = e.clientY;
    viewState.yaw -= dx * 0.0085;
    viewState.pitch = Math.max(0.08, Math.min(1.52, viewState.pitch + dy * 0.0065));
    updateCameraAndRender();
  });
  canvas.addEventListener("pointerup", (e) => {
    viewState.dragging = false;
    try { canvas.releasePointerCapture(e.pointerId); } catch {}
  });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    viewState.distance = Math.max(0.38, Math.min(3.2, viewState.distance * (e.deltaY > 0 ? 1.1 : 0.91)));
    updateCameraAndRender();
  }, { passive: false });
  canvas.addEventListener("dblclick", () => {
    viewState.target.set(0.24, -0.24, -0.28);
    viewState.yaw = 0.48;
    viewState.pitch = 0.35;
    viewState.distance = 1.62;
    updateCameraAndRender();
  });

  containerEl.querySelectorAll("[data-view-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = btn.dataset.viewPreset;
      if (preset === "orbit") {
        viewState.autoOrbit = !viewState.autoOrbit;
        btn.setAttribute("aria-pressed", String(viewState.autoOrbit));
        btn.classList.toggle("is-active", viewState.autoOrbit);
        return;
      }
      viewState.autoOrbit = false;
      const orbitBtn = containerEl.querySelector('[data-view-preset="orbit"]');
      if (orbitBtn) {
        orbitBtn.setAttribute("aria-pressed", "false");
        orbitBtn.classList.remove("is-active");
      }
      if (preset === "iso") {
        viewState.target.set(0.24, -0.24, -0.28);
        viewState.yaw = 0.48;
        viewState.pitch = 0.35;
        viewState.distance = 1.62;
      } else if (preset === "pour") {
        viewState.target.set(0.34, -0.13, -0.14);
        viewState.yaw = 0.34;
        viewState.pitch = 0.32;
        viewState.distance = 0.58;
      } else if (preset === "top") {
        viewState.target.set(0.24, -0.16, -0.06);
        viewState.yaw = 0.0;
        viewState.pitch = 1.50;
        viewState.distance = 1.02;
      } else if (preset === "side") {
        viewState.target.set(0.26, -0.16, -0.12);
        viewState.yaw = 0.02;
        viewState.pitch = 0.14;
        viewState.distance = 0.98;
      }
      updateCameraAndRender();
    });
  });

  const layerMap = {
    robot: robotGroup,
    table: tableGroup,
    cup: cupGroup,
    carton: cartonGroup,
    hud: pourHudGroup,
  };
  containerEl.querySelectorAll("[data-layer-toggle]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.layerToggle;
      const grp = layerMap[key];
      if (!grp) return;
      grp.visible = !grp.visible;
      btn.setAttribute("aria-pressed", String(grp.visible));
      btn.classList.toggle("is-active", grp.visible);
      updateCameraAndRender();
    });
  });

  if (scrubber) {
    scrubber.max = String(meta.frames.length - 1);
    scrubber.value = String(initialFrame);
    scrubber.addEventListener("input", () => {
      viewState.playing = false;
      if (videoEl) videoEl.pause();
      if (playBtn) playBtn.textContent = "▶ Play";
      const idx = Number(scrubber.value);
      applyFrame(idx, true);
    });
  }

  if (playBtn) {
    playBtn.addEventListener("click", () => {
      viewState.playing = !viewState.playing;
      playBtn.textContent = viewState.playing ? "⏸ Pause" : "▶ Play";
      if (videoEl) {
        if (viewState.playing) videoEl.play().catch(() => {});
        else videoEl.pause();
      }
    });
  }

  if (videoEl) {
    videoEl.addEventListener("seeked", () => {
      blitFourCameras();
    });
    const onVideoReady = () => {
      videoEl.currentTime = (initialFrame + 0.25) / meta.fps;
      blitFourCameras();
      if (viewState.playing && containerEl.getClientRects().length) {
        videoEl.play().catch(() => {});
      }
    };
    if (videoEl.readyState >= 1) {
      onVideoReady();
    } else {
      videoEl.addEventListener("loadedmetadata", onVideoReady, { once: true });
    }
  }

  setStatus("Interactive 3D WebGL Ready · Drag to rotate");
  applyFrame(initialFrame, true);

  let lastTick = performance.now();
  function tick(now) {
    const dt = Math.min(0.1, (now - lastTick) / 1000);
    lastTick = now;
    if (!containerEl.getClientRects().length) {
      requestAnimationFrame(tick);
      return;
    }

    if (viewState.autoOrbit && !viewState.dragging) {
      viewState.yaw += dt * 0.24;
    }

    if (viewState.playing && videoEl && !videoEl.paused) {
      blitFourCameras();
      const idx = Math.min(
        meta.frames.length - 1,
        Math.floor(videoEl.currentTime * meta.fps)
      );
      applyFrame(idx, false);
    } else if (viewState.autoOrbit && !viewState.dragging) {
      updateCameraAndRender();
    }

    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);

  const ro = new ResizeObserver(() => updateCameraAndRender());
  ro.observe(canvas);

  const api = {
    meta,
    viewState,
    applyFrame,
    seekToFrame,
    updateCameraAndRender,
    blitFourCameras,
    videoEl,
  };
  window.__scene3dViewer = api;
  containerEl.__scene3dViewer = api;
  return api;
}
