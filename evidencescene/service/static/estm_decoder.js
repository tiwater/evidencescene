/* EvidenceScene v3 Binary Wire Decoder (`ESTM` 4-byte-aligned measured mesh format).
 * Matches `evidencescene/surface/mesh_codec.py` byte-for-byte.
 */
(function (global) {
  'use strict';

  function decodeESTM(arrayBuffer) {
    if (!arrayBuffer || arrayBuffer.byteLength < 8) {
      throw new Error('Invalid ESTM buffer (too short)');
    }
    const u8 = new Uint8Array(arrayBuffer);
    if (u8[0] !== 0x45 || u8[1] !== 0x53 || u8[2] !== 0x54 || u8[3] !== 0x4d) {
      throw new Error('Invalid ESTM magic header');
    }
    const dv = new DataView(arrayBuffer);
    const hdrLen = dv.getUint32(4, true);
    if (8 + hdrLen > arrayBuffer.byteLength) {
      throw new Error('Truncated ESTM JSON header');
    }
    const header = JSON.parse(new TextDecoder('utf-8').decode(u8.subarray(8, 8 + hdrLen)));
    const nV = Number(header.vertex_count || 0);
    const nF = Number(header.triangle_count || 0);
    if (!header.ready || nV === 0 || nF === 0) {
      return {
        header,
        positions: new Float32Array(0),
        colors: new Float32Array(0),
        normals: new Float32Array(0),
        vertexCount: 0,
        triangleCount: 0,
      };
    }

    let offset = 8 + hdrLen + ((-(8 + hdrLen)) & 3);
    const vBytes = nV * 6;
    const cBytes = nV * 3;
    if (offset + vBytes + cBytes > arrayBuffer.byteLength) {
      throw new Error('Truncated ESTM vertex/color section');
    }
    const qVerts = new Uint16Array(arrayBuffer, offset, nV * 3);
    offset += vBytes;
    const cU8 = new Uint8Array(arrayBuffer, offset, nV * 3);
    offset += cBytes;
    offset += (-(vBytes + cBytes)) & 3;

    const idxType = header.index_dtype || 'uint16';
    const idxElemBytes = idxType === 'uint16' ? 2 : 4;
    const tBytes = nF * 3 * idxElemBytes;
    if (offset + tBytes > arrayBuffer.byteLength) {
      throw new Error('Truncated ESTM triangle index section');
    }
    const tris = idxType === 'uint16'
      ? new Uint16Array(arrayBuffer, offset, nF * 3)
      : new Uint32Array(arrayBuffer, offset, nF * 3);

    const bmin = header.bbox_min_m || [0, 0, 0];
    const scale = Number(header.quantization_scale_m || 0.0001);

    // Dequantize vertices
    const vPos = new Float32Array(nV * 3);
    const vCol = new Float32Array(nV * 3);
    for (let i = 0; i < nV; i++) {
      const k = i * 3;
      vPos[k]     = bmin[0] + qVerts[k]     * scale;
      vPos[k + 1] = bmin[1] + qVerts[k + 1] * scale;
      vPos[k + 2] = bmin[2] + qVerts[k + 2] * scale;
      // Lift dark measured albedo slightly for studio readability while preserving measured hue
      vCol[k]     = Math.min(1.0, (cU8[k]     / 255.0) * 1.18 + 0.06);
      vCol[k + 1] = Math.min(1.0, (cU8[k + 1] / 255.0) * 1.18 + 0.06);
      vCol[k + 2] = Math.min(1.0, (cU8[k + 2] / 255.0) * 1.18 + 0.06);
    }

    // Expand triangles with flat/face normals for crisp WebGL1+2 compatibility (works even when nV > 65535)
    const outPos = new Float32Array(nF * 9);
    const outCol = new Float32Array(nF * 9);
    const outNrm = new Float32Array(nF * 9);
    let w = 0;
    for (let f = 0; f < nF; f++) {
      const i0 = tris[f * 3], i1 = tris[f * 3 + 1], i2 = tris[f * 3 + 2];
      if (i0 >= nV || i1 >= nV || i2 >= nV) continue;
      const ax = vPos[i0 * 3], ay = vPos[i0 * 3 + 1], az = vPos[i0 * 3 + 2];
      const bx = vPos[i1 * 3], by = vPos[i1 * 3 + 1], bz = vPos[i1 * 3 + 2];
      const cx = vPos[i2 * 3], cy = vPos[i2 * 3 + 1], cz = vPos[i2 * 3 + 2];
      const ux = bx - ax, uy = by - ay, uz = bz - az;
      const vx = cx - ax, vy = cy - ay, vz = cz - az;
      let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      if (nz < 0) { nx = -nx; ny = -ny; nz = -nz; }
      const idx = [i0, i1, i2];
      for (let k = 0; k < 3; k++) {
        const vi = idx[k] * 3;
        outPos[w] = vPos[vi]; outPos[w + 1] = vPos[vi + 1]; outPos[w + 2] = vPos[vi + 2];
        outCol[w] = vCol[vi]; outCol[w + 1] = vCol[vi + 1]; outCol[w + 2] = vCol[vi + 2];
        outNrm[w] = nx;       outNrm[w + 1] = ny;           outNrm[w + 2] = nz;
        w += 3;
      }
    }

    return {
      header,
      positions: outPos.subarray(0, w),
      colors: outCol.subarray(0, w),
      normals: outNrm.subarray(0, w),
      vertexCount: w / 3,
      triangleCount: w / 9,
    };
  }

  global.EvidenceSceneESTM = { decode: decodeESTM };
})(window);
