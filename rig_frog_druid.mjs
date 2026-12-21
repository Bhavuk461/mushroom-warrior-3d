/**
 * Frog Druid / Shaman Warrior — glTF 2.0 Skeletal Rigging, Smooth Skin-Weighting & Animation Pipeline
 *
 * Input:  frog_druid_sculta.glb  (watertight Sculta-generated 3D character mesh)
 * Output: frog_druid_rigged.glb  (production glTF 2.0 character with 28-bone Armature,
 *         smooth blended skinning, living amphibian throat-sac pulse bone, hand-locked gnarled staff,
 *         physics-ready flowing cloth ribbons, orbiting amber magic motes, and 4 Animation Clips)
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const INPUT_GLB = path.join(__dirname, "frog_druid_sculta.glb");
const OUTPUT_GLB = path.join(__dirname, "frog_druid_rigged.glb");

const DEG2RAD = Math.PI / 180;

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function smoothstep(edge0, edge1, x) {
  if (edge0 === edge1) return x < edge0 ? 0 : 1;
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function quatIdentity() {
  return [0, 0, 0, 1];
}

function quatNormalize(q) {
  const len = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0] / len, q[1] / len, q[2] / len, q[3] / len];
}

function quatFromEulerXYZ(rxDeg, ryDeg, rzDeg) {
  const hx = (rxDeg * DEG2RAD) / 2;
  const hy = (ryDeg * DEG2RAD) / 2;
  const hz = (rzDeg * DEG2RAD) / 2;
  const cx = Math.cos(hx), sx = Math.sin(hx);
  const cy = Math.cos(hy), sy = Math.sin(hy);
  const cz = Math.cos(hz), sz = Math.sin(hz);
  return quatNormalize([
    sx * cy * cz + cx * sy * sz,
    cx * sy * cz - sx * cy * sz,
    cx * cy * sz + sx * sy * cz,
    cx * cy * cz - sx * sy * sz,
  ]);
}

function quatMul(a, b) {
  const [ax, ay, az, aw] = a;
  const [bx, by, bz, bw] = b;
  return [
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  ];
}

function quatConj(q) {
  return [-q[0], -q[1], -q[2], q[3]];
}

function quatRotateVec(q, v) {
  const [qx, qy, qz, qw] = q;
  const [vx, vy, vz] = v;
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx + qw * tx + (qy * tz - qz * ty),
    vy + qw * ty + (qz * tx - qx * tz),
    vz + qw * tz + (qx * ty - qy * tx),
  ];
}

function mat4Identity() {
  return [
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ];
}

function mat4FromTRS(t = [0, 0, 0], r = [0, 0, 0, 1], s = [1, 1, 1]) {
  const [x, y, z, w] = r;
  const x2 = x + x, y2 = y + y, z2 = z + z;
  const xx = x * x2, xy = x * y2, xz = x * z2;
  const yy = y * y2, yz = y * z2, zz = z * z2;
  const wx = w * x2, wy = w * y2, wz = w * z2;
  const [sx, sy, sz] = s;
  return [
    (1 - (yy + zz)) * sx, (xy + wz) * sx, (xz - wy) * sx, 0,
    (xy - wz) * sy, (1 - (xx + zz)) * sy, (yz + wx) * sy, 0,
    (xz + wy) * sz, (yz - wx) * sz, (1 - (xx + yy)) * sz, 0,
    t[0], t[1], t[2], 1,
  ];
}

function mat4Mul(a, b) {
  const out = new Array(16).fill(0);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

function mat4InvertRigid(m) {
  const r00 = m[0], r01 = m[1], r02 = m[2];
  const r10 = m[4], r11 = m[5], r12 = m[6];
  const r20 = m[8], r21 = m[9], r22 = m[10];
  const tx = m[12], ty = m[13], tz = m[14];
  return [
    r00, r10, r20, 0,
    r01, r11, r21, 0,
    r02, r12, r22, 0,
    -(r00 * tx + r01 * ty + r02 * tz),
    -(r10 * tx + r11 * ty + r12 * tz),
    -(r20 * tx + r21 * ty + r22 * tz),
    1,
  ];
}

function transformPoint(m, x, y, z) {
  return [
    m[0] * x + m[4] * y + m[8] * z + m[12],
    m[1] * x + m[5] * y + m[9] * z + m[13],
    m[2] * x + m[6] * y + m[10] * z + m[14],
  ];
}

function transformNormal(m, nx, ny, nz) {
  const x = m[0] * nx + m[4] * ny + m[8] * nz;
  const y = m[1] * nx + m[5] * ny + m[9] * nz;
  const z = m[2] * nx + m[6] * ny + m[10] * nz;
  const len = Math.hypot(x, y, z) || 1;
  return [x / len, y / len, z / len];
}

// Distance from 3D point p to line segment a-b
function distToSegment3(px, py, pz, ax, ay, az, bx, by, bz) {
  const abx = bx - ax, aby = by - ay, abz = bz - az;
  const apx = px - ax, apy = py - ay, apz = pz - az;
  const abLen2 = abx * abx + aby * aby + abz * abz || 1e-8;
  const t = clamp((apx * abx + apy * aby + apz * abz) / abLen2, 0, 1);
  const cx = ax + abx * t, cy = ay + aby * t, cz = az + abz * t;
  return { dist: Math.hypot(px - cx, py - cy, pz - cz), t };
}

// ============================================================================
// GLB Reader
// ============================================================================

function readGLB(filePath) {
  const buf = fs.readFileSync(filePath);
  if (buf.readUInt32LE(0) !== 0x46546c67) throw new Error("Not a valid GLB file");
  const jsonLen = buf.readUInt32LE(12);
  const gltf = JSON.parse(buf.subarray(20, 20 + jsonLen).toString("utf8"));
  const binOff = 20 + jsonLen;
  const binLen = buf.readUInt32LE(binOff);
  const bin = buf.subarray(binOff + 8, binOff + 8 + binLen);
  return { gltf, bin };
}

function readAccessor(gltf, bin, accIdx) {
  const acc = gltf.accessors[accIdx];
  const bv = gltf.bufferViews[acc.bufferView];
  const baseOffset = (bv.byteOffset || 0) + (acc.byteOffset || 0);
  const compCount = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 }[acc.type];
  const stride = bv.byteStride || 0;
  let TypedArr, bytesPerComp;
  switch (acc.componentType) {
    case 5126: TypedArr = Float32Array; bytesPerComp = 4; break;
    case 5123: TypedArr = Uint16Array; bytesPerComp = 2; break;
    case 5125: TypedArr = Uint32Array; bytesPerComp = 4; break;
    case 5121: TypedArr = Uint8Array; bytesPerComp = 1; break;
    default: throw new Error(`Unsupported componentType ${acc.componentType}`);
  }
  const out = new TypedArr(acc.count * compCount);
  const step = stride || compCount * bytesPerComp;
  for (let i = 0; i < acc.count; i++) {
    const off = baseOffset + i * step;
    for (let k = 0; k < compCount; k++) {
      const bytePos = off + k * bytesPerComp;
      if (acc.componentType === 5126) out[i * compCount + k] = bin.readFloatLE(bytePos);
      else if (acc.componentType === 5123) out[i * compCount + k] = bin.readUInt16LE(bytePos);
      else if (acc.componentType === 5125) out[i * compCount + k] = bin.readUInt32LE(bytePos);
      else out[i * compCount + k] = bin.readUInt8(bytePos);
    }
  }
  return out;
}

// ============================================================================
// 28-Bone Anatomical Skeleton Definition (glTF Y-Up, +Z = Front, +X = Left)
// ============================================================================

const JOINT_DEFS = [
  { name: "root",           parent: null,          pos: [ 0.000, 0.000, 0.000], rot: quatIdentity() },
  { name: "hips",           parent: "root",        pos: [ 0.000, 0.895, 0.000], rot: quatIdentity() },
  { name: "spine",          parent: "hips",        pos: [ 0.000, 1.000, 0.000], rot: quatIdentity() },
  { name: "acorns_R",       parent: "spine",       pos: [-0.115, 0.960, 0.095], rot: quatIdentity() },
  { name: "herb_bag_L",     parent: "spine",       pos: [ 0.135, 1.040, 0.025], rot: quatIdentity() },
  { name: "chest",          parent: "spine",       pos: [ 0.000, 1.185, 0.000], rot: quatIdentity() },
  { name: "neck",           parent: "chest",       pos: [ 0.000, 1.385, 0.004], rot: quatIdentity() },
  { name: "head",           parent: "neck",        pos: [ 0.000, 1.495, 0.015], rot: quatIdentity() },
  { name: "throat_sac",     parent: "head",        pos: [ 0.000, 1.475, 0.052], rot: quatIdentity() },
  { name: "shoulder_R",     parent: "chest",       pos: [-0.128, 1.320, 0.000], rot: quatIdentity() },
  { name: "upper_arm_R",    parent: "shoulder_R",  pos: [-0.168, 1.290, 0.000], rot: quatIdentity() },
  { name: "forearm_R",      parent: "upper_arm_R", pos: [-0.228, 1.095, 0.002], rot: quatIdentity() },
  { name: "hand_R",         parent: "forearm_R",   pos: [-0.285, 0.895, 0.010], rot: quatIdentity() },
  { name: "fingers_R",      parent: "hand_R",      pos: [-0.302, 0.768, 0.018], rot: quatIdentity() },
  { name: "shoulder_L",     parent: "chest",       pos: [ 0.128, 1.320, 0.000], rot: quatIdentity() },
  { name: "upper_arm_L",    parent: "shoulder_L",  pos: [ 0.168, 1.305, 0.002], rot: quatIdentity() },
  { name: "forearm_L",      parent: "upper_arm_L", pos: [ 0.318, 1.244, 0.024], rot: quatIdentity() },
  { name: "hand_L",         parent: "forearm_L",   pos: [ 0.380, 1.488, 0.044], rot: quatIdentity() },
  { name: "staff",          parent: "hand_L",      pos: [ 0.336, 1.540, 0.048], rot: quatIdentity() },
  { name: "staff_ribbon_1", parent: "staff",       pos: [ 0.336, 0.995, 0.052], rot: quatIdentity() },
  { name: "staff_ribbon_2", parent: "staff",       pos: [ 0.342, 0.985, 0.046], rot: quatIdentity() },
  { name: "crystal_motes",  parent: "staff",       pos: [ 0.326, 1.745, 0.048], rot: quatIdentity() },
  { name: "thigh_R",        parent: "hips",        pos: [-0.072, 0.860, 0.000], rot: quatIdentity() },
  { name: "shin_R",         parent: "thigh_R",     pos: [-0.092, 0.480, 0.005], rot: quatIdentity() },
  { name: "foot_R",         parent: "shin_R",      pos: [-0.098, 0.085, 0.000], rot: quatIdentity() },
  { name: "thigh_L",        parent: "hips",        pos: [ 0.072, 0.860, 0.000], rot: quatIdentity() },
  { name: "shin_L",         parent: "thigh_L",     pos: [ 0.092, 0.480, 0.005], rot: quatIdentity() },
  { name: "foot_L",         parent: "shin_L",      pos: [ 0.102, 0.085, 0.000], rot: quatIdentity() },
];

const J = Object.fromEntries(JOINT_DEFS.map((j, idx) => [j.name, idx]));

const jointWorldMats = [];
const jointLocalTRS = [];
const inverseBindMatrices = new Float32Array(JOINT_DEFS.length * 16);

for (let i = 0; i < JOINT_DEFS.length; i++) {
  const def = JOINT_DEFS[i];
  const worldMat = mat4FromTRS(def.pos, def.rot, [1, 1, 1]);
  jointWorldMats.push(worldMat);
  const ibm = mat4InvertRigid(worldMat);
  for (let k = 0; k < 16; k++) inverseBindMatrices[i * 16 + k] = ibm[k];

  if (def.parent === null) {
    jointLocalTRS.push({ t: [...def.pos], r: [...def.rot] });
  } else {
    const pDef = JOINT_DEFS[J[def.parent]];
    const invParentRot = quatConj(pDef.rot);
    const dPos = [def.pos[0] - pDef.pos[0], def.pos[1] - pDef.pos[1], def.pos[2] - pDef.pos[2]];
    jointLocalTRS.push({
      t: quatRotateVec(invParentRot, dPos),
      r: quatNormalize(quatMul(invParentRot, def.rot)),
    });
  }
}

// ============================================================================
// Part-Aware Smooth Skin Weight Calculator
// ============================================================================

function packWeights(pairs) {
  const map = new Map();
  for (const [jIdx, w] of pairs) {
    if (w > 1e-6) map.set(jIdx, (map.get(jIdx) || 0) + w);
  }
  const sorted = [...map.entries()].sort((a, b) => b[1] - a[1]).slice(0, 4);
  const sum = sorted.reduce((acc, [, w]) => acc + w, 0);
  if (sum <= 1e-8) return { joints: [J.hips, 0, 0, 0], weights: [1, 0, 0, 0] };
  const joints = [0, 0, 0, 0];
  const weights = [0, 0, 0, 0];
  for (let i = 0; i < sorted.length; i++) {
    joints[i] = sorted[i][0];
    weights[i] = sorted[i][1] / sum;
  }
  weights[0] = 1 - (weights[1] + weights[2] + weights[3]);
  return { joints, weights };
}

function classifyMeshBucket(partName) {
  if (partName.startsWith("head_") || partName.startsWith("eye_") || partName.startsWith("mouth_") || partName.startsWith("nostril_")) {
    return "Frog_Head";
  }
  if (partName.startsWith("torso_") || partName.startsWith("neck_chest_") || partName.startsWith("tattoo_")) {
    return "Body_Tattoos";
  }
  if (partName.startsWith("chest_wrap_") || partName.startsWith("baldric_") || partName.startsWith("sash_stitch") || partName.startsWith("waist_") || partName.startsWith("buckle_") || partName === "loin_guard") {
    return "Wraps_Sash_Belt";
  }
  if (partName.startsWith("acorn_")) return "Hip_Acorns";
  if (partName.startsWith("herb_bag_")) return "Herb_Bag";
  if (partName.startsWith("skirt_") || partName.startsWith("leaf_")) return "Leaf_Leather_Skirt";
  if (partName.startsWith("arm_") || partName.startsWith("armR_") || partName.startsWith("armL_")) return "Arms_Bandages";
  if (partName.startsWith("hand_")) return "Hands_GoldenPads";
  if (partName.startsWith("leg_") || partName.startsWith("ankleR_") || partName.startsWith("foot_")) return "Legs_WebbedFeet";
  if (partName.startsWith("staff_ribbon_")) return "Staff_Ribbons";
  if (partName.startsWith("magic_mote")) return "Crystal_Motes";
  if (partName.startsWith("staff_") || partName.startsWith("st_wrap_")) return "Druid_Staff";
  return "Body_Tattoos";
}

function computeSkinWeights(partName, x, y, z) {
  // 1. Frog Head, Eyes, Mouth, & Living Vocal Throat Sac
  if (partName === "head_jaw_throat") {
    if (y < 1.46) {
      const t = smoothstep(1.42, 1.46, y);
      return packWeights([[J.neck, 1 - t], [J.head, t]]);
    }
    // Front lower throat bulges subtly with throat_sac bone!
    const sacMask = smoothstep(1.525, 1.485, y) * smoothstep(1.445, 1.475, y) * smoothstep(0.035, 0.085, z);
    if (sacMask > 0.02) {
      return packWeights([[J.head, 1 - 0.85 * sacMask], [J.throat_sac, 0.85 * sacMask]]);
    }
    return packWeights([[J.head, 1.0]]);
  }
  if (partName === "head_nape_teal") {
    const t = smoothstep(1.40, 1.48, y);
    return packWeights([[J.neck, 1 - t], [J.head, t]]);
  }
  if (partName.startsWith("head_") || partName.startsWith("eye_") || partName.startsWith("mouth_") || partName.startsWith("nostril_")) {
    return packWeights([[J.head, 1.0]]);
  }

  // 2. Neck & Chest Tattoos
  if (partName === "tattoo_neck") return packWeights([[J.neck, 0.65], [J.head, 0.35]]);
  if (partName.startsWith("tattoo_chest")) return packWeights([[J.chest, 1.0]]);
  if (partName === "tattoo_shoulder_L") return packWeights([[J.shoulder_L, 0.6], [J.upper_arm_L, 0.4]]);
  if (partName === "tattoo_bicep_R") return packWeights([[J.upper_arm_R, 1.0]]);

  // 3. Torso, Cream Chest, Wraps, Baldric Sash, Stitches
  if (partName === "neck_chest_cream" || partName === "torso_teal" || partName.startsWith("chest_wrap_") || partName.startsWith("baldric_") || partName.startsWith("sash_stitch")) {
    if (y < 0.94) return packWeights([[J.hips, 1.0]]);
    if (y < 1.07) {
      const t = smoothstep(0.94, 1.07, y);
      return packWeights([[J.hips, 1 - t], [J.spine, t]]);
    }
    if (y < 1.22) {
      const t = smoothstep(1.07, 1.22, y);
      return packWeights([[J.spine, 1 - t], [J.chest, t]]);
    }
    if (y > 1.365) {
      const t = smoothstep(1.365, 1.43, y);
      return packWeights([[J.chest, 1 - t], [J.neck, t]]);
    }
    return packWeights([[J.chest, 1.0]]);
  }

  // 4. Belt, Buckle, Loin Guard, Acorns & Herb Bag
  if (partName.startsWith("waist_") || partName.startsWith("buckle_")) return packWeights([[J.spine, 1.0]]);
  if (partName === "loin_guard") return packWeights([[J.hips, 0.72], [J.spine, 0.28]]);
  if (partName.startsWith("acorn_")) return packWeights([[J.acorns_R, 1.0]]);
  if (partName.startsWith("herb_bag_")) return packWeights([[J.herb_bag_L, 1.0]]);

  // 5. Layered Leaf & Leather Druidic Skirt (front flaps track thighs cleanly up to 96% so deep frog crouch NEVER clips knees!)
  if (partName.startsWith("skirt_") || partName.startsWith("leaf_")) {
    if (y >= 0.90) {
      const t = smoothstep(0.90, 0.95, y);
      return packWeights([[J.hips, 1 - t], [J.spine, t]]);
    }
    const isBackPanel = partName === "skirt_hide_back" || z < -0.05;
    if (isBackPanel) {
      const tHem = smoothstep(0.90, 0.55, y);
      const wR = 0.45 * tHem * smoothstep(0.03, -0.06, x);
      const wL = 0.45 * tHem * smoothstep(-0.03, 0.06, x);
      return packWeights([[J.hips, Math.max(0.25, 1 - wR - wL)], [J.thigh_R, wR], [J.thigh_L, wL]]);
    }
    const tHem = smoothstep(0.90, 0.74, y);
    const wSideR = smoothstep(0.025, -0.035, x);
    const wSideL = smoothstep(-0.025, 0.035, x);
    const sideNorm = (wSideR + wSideL) || 1;
    const thighShare = 0.96 * tHem;
    const wR = thighShare * (wSideR / sideNorm);
    const wL = thighShare * (wSideL / sideNorm);
    const wHips = Math.max(0.04, 1.0 - wR - wL);
    return packWeights([[J.hips, wHips], [J.thigh_R, wR], [J.thigh_L, wL]]);
  }

  // 6. Right Arm (-X, Vertical Hanging) & Right Bandages
  if (partName === "arm_R" || partName.startsWith("armR_")) {
    if (y > 1.26) {
      const t = smoothstep(1.32, 1.26, y);
      return packWeights([[J.shoulder_R, 1 - t], [J.upper_arm_R, t]]);
    }
    if (y > 1.14) return packWeights([[J.upper_arm_R, 1.0]]);
    if (y >= 1.05) {
      const t = smoothstep(1.14, 1.05, y);
      return packWeights([[J.upper_arm_R, 1 - t], [J.forearm_R, t]]);
    }
    if (y > 0.92) return packWeights([[J.forearm_R, 1.0]]);
    const t = smoothstep(0.92, 0.89, y);
    return packWeights([[J.forearm_R, 1 - t], [J.hand_R, t]]);
  }

  // 7. Right Hand & Curling Golden-Padded Frog Fingers
  if (partName.startsWith("hand_R")) {
    if (y > 0.875) {
      const t = smoothstep(0.875, 0.90, y);
      return packWeights([[J.hand_R, 1 - 0.35 * t], [J.forearm_R, 0.35 * t]]);
    }
    if (y >= 0.745) return packWeights([[J.hand_R, 1.0]]);
    const t = smoothstep(0.765, 0.725, y);
    return packWeights([[J.hand_R, 1 - t], [J.fingers_R, t]]);
  }

  // 8. Left Arm (+X, Bent 90° Holding Staff!) — 3D Segment Distance Blending!
  if (partName === "arm_L" || partName.startsWith("armL_")) {
    // Upper arm segment: (0.145, 1.315, 0.002) -> (0.318, 1.244, 0.024)
    // Forearm segment:   (0.318, 1.244, 0.024) -> (0.380, 1.488, 0.044)
    if (x < 0.17) {
      const t = smoothstep(0.125, 0.17, x);
      return packWeights([[J.chest, 0.4 * (1 - t)], [J.shoulder_L, 0.6 * (1 - t) + 0.3 * t], [J.upper_arm_L, 0.7 * t]]);
    }
    const dUp = distToSegment3(x, y, z, 0.168, 1.305, 0.002, 0.318, 1.244, 0.024);
    const dFo = distToSegment3(x, y, z, 0.318, 1.244, 0.024, 0.380, 1.488, 0.044);
    const dElbow = Math.hypot(x - 0.318, y - 1.244, z - 0.024);

    if (dElbow < 0.055) {
      // Smooth blend right around the bent left elbow!
      const t = smoothstep(1.244, 1.295, y);
      return packWeights([[J.upper_arm_L, 1 - t], [J.forearm_L, t]]);
    }
    if (dUp.dist < dFo.dist) {
      return packWeights([[J.upper_arm_L, 1.0]]);
    }
    if (y > 1.455) {
      const t = smoothstep(1.455, 1.490, y);
      return packWeights([[J.forearm_L, 1 - t], [J.hand_L, t]]);
    }
    return packWeights([[J.forearm_L, 1.0]]);
  }

  // 9. Left Hand Gripping Staff
  if (partName.startsWith("hand_L")) {
    if (y < 1.495) {
      const t = smoothstep(1.495, 1.472, y);
      return packWeights([[J.hand_L, 1 - 0.35 * t], [J.forearm_L, 0.35 * t]]);
    }
    return packWeights([[J.hand_L, 1.0]]);
  }

  // 10. Legs, Asymmetric Right Ankle Bandage, & Large Webbed Frog Feet
  if (partName.startsWith("leg_") || partName.startsWith("ankleR_")) {
    const isL = partName.includes("_L");
    const jTh = isL ? J.thigh_L : J.thigh_R;
    const jSh = isL ? J.shin_L : J.shin_R;
    const jFt = isL ? J.foot_L : J.foot_R;

    if (y > 0.80) {
      const t = smoothstep(0.88, 0.80, y);
      return packWeights([[J.hips, 1 - t], [jTh, t]]);
    }
    if (y > 0.54) return packWeights([[jTh, 1.0]]);
    if (y >= 0.42) {
      const t = smoothstep(0.54, 0.42, y);
      return packWeights([[jTh, 1 - t], [jSh, t]]);
    }
    if (y > 0.12) return packWeights([[jSh, 1.0]]);
    const t = smoothstep(0.12, 0.06, y);
    return packWeights([[jSh, 1 - t], [jFt, t]]);
  }

  if (partName.startsWith("foot_")) {
    const isL = partName.includes("_L");
    return packWeights([[isL ? J.foot_L : J.foot_R, 1.0]]);
  }

  // 11. Gnarled Druidic Staff, Flowing Ribbons, & Orbiting Glowing Crystal Motes
  if (partName === "staff_ribbon_1") {
    const t = smoothstep(0.99, 0.86, y);
    return packWeights([[J.staff, 1 - t], [J.staff_ribbon_1, t]]);
  }
  if (partName === "staff_ribbon_2" || partName === "staff_ribbon_3") {
    const t = smoothstep(0.98, 0.84, y);
    return packWeights([[J.staff, 1 - t], [J.staff_ribbon_2, t]]);
  }
  if (partName.startsWith("magic_mote")) return packWeights([[J.crystal_motes, 1.0]]);
  if (partName.startsWith("staff_") || partName.startsWith("st_wrap_")) return packWeights([[J.staff, 1.0]]);

  return packWeights([[J.hips, 1.0]]);
}

// ============================================================================
// 4 Built-In Frog Druid Animation Clips!
// ============================================================================

function buildAnimationClips(jointNodeIndices) {
  const clips = [];

  function sampleClip(name, duration, fps, evalPose) {
    const steps = Math.round(duration * fps);
    const times = new Float32Array(steps + 1);
    for (let i = 0; i <= steps; i++) times[i] = (i / steps) * duration;

    const rotTracks = new Map();
    const transTracks = new Map();
    const scaleTracks = new Map();
    const frames = [];

    for (let i = 0; i <= steps; i++) {
      const pose = evalPose(i / steps, times[i]);
      frames.push(pose);
      for (const k of Object.keys(pose.rot || {})) rotTracks.set(k, new Float32Array((steps + 1) * 4));
      for (const k of Object.keys(pose.trans || {})) transTracks.set(k, new Float32Array((steps + 1) * 3));
      for (const k of Object.keys(pose.scale || {})) scaleTracks.set(k, new Float32Array((steps + 1) * 3));
    }

    for (let i = 0; i <= steps; i++) {
      const pose = frames[i];
      for (const [jName, arr] of rotTracks.entries()) {
        const jIdx = J[jName];
        const baseR = jointLocalTRS[jIdx].r;
        const e = (pose.rot && pose.rot[jName]) || [0, 0, 0];
        let q = quatNormalize(quatMul(baseR, quatFromEulerXYZ(e[0], e[1], e[2])));
        if (i > 0) {
          const dot =
            arr[(i - 1) * 4 + 0] * q[0] +
            arr[(i - 1) * 4 + 1] * q[1] +
            arr[(i - 1) * 4 + 2] * q[2] +
            arr[(i - 1) * 4 + 3] * q[3];
          if (dot < 0) q = [-q[0], -q[1], -q[2], -q[3]];
        }
        arr[i * 4 + 0] = q[0]; arr[i * 4 + 1] = q[1]; arr[i * 4 + 2] = q[2]; arr[i * 4 + 3] = q[3];
      }
      for (const [jName, arr] of transTracks.entries()) {
        const baseT = jointLocalTRS[J[jName]].t;
        const dt = (pose.trans && pose.trans[jName]) || [0, 0, 0];
        arr[i * 3 + 0] = baseT[0] + dt[0];
        arr[i * 3 + 1] = baseT[1] + dt[1];
        arr[i * 3 + 2] = baseT[2] + dt[2];
      }
      for (const [jName, arr] of scaleTracks.entries()) {
        const s = (pose.scale && pose.scale[jName]) || [1, 1, 1];
        arr[i * 3 + 0] = s[0]; arr[i * 3 + 1] = s[1]; arr[i * 3 + 2] = s[2];
      }
    }

    clips.push({ name, times, rotTracks, transTracks, scaleTracks, jointNodeIndices });
  }

  // --- CLIP 1: Idle_Shaman (3.2s mystical breathing, pulsing frog throat sac, fluttering ribbons, orbiting amber motes!) ---
  sampleClip("Idle_Shaman", 3.2, 24, (u) => {
    const p = u * Math.PI * 2;
    const breath = Math.sin(p);
    const throatPulse = Math.max(0, Math.sin(p * 2.0));
    const breeze = Math.sin(p * 2.0 - 0.6);
    return {
      trans: {
        hips: [0, 0.008 * breath, 0],
        crystal_motes: [0, 0.015 * Math.sin(p * 2.0), 0],
      },
      scale: {
        throat_sac: [1.0 + 0.06 * throatPulse, 1.0 + 0.08 * throatPulse, 1.0 + 0.14 * throatPulse],
      },
      rot: {
        spine:          [2.0 * breath, 2.0 * Math.sin(p), 0],
        chest:          [2.5 * breath, 2.5 * Math.sin(p - 0.3), 0],
        neck:           [-2.0 * breath, 5.0 * Math.sin(p), 2.0 * Math.cos(p)],
        head:           [-2.0 * breath, 8.0 * Math.sin(p - 0.2), 2.5 * Math.cos(p)],
        upper_arm_R:    [3.0 * breath, 0, -3.5 - 2.0 * breath],
        forearm_R:      [-6.0 - 3.0 * breath, 0, 0],
        fingers_R:      [10.0 + 8.0 * breath, 0, 0],
        upper_arm_L:    [2.0 * breath, 0, 2.5 * breath],
        forearm_L:      [-2.0 * breath, 0, -2.5 * breath],
        staff:          [1.5 * breath, 0, -2.0 * breath],
        staff_ribbon_1: [5.0 * breeze, 6.0 * Math.cos(p), 9.0 * breeze],
        staff_ribbon_2: [-4.0 * breeze, -5.0 * Math.cos(p), 7.0 * Math.sin(p * 2.0 - 1.1)],
        crystal_motes:  [0, u * 360.0, 0], // Full smooth 360° magic ember orbit!
        acorns_R:       [-4.0 * breath, 0, 3.5 * Math.cos(p)],
        herb_bag_L:     [-3.5 * breath, 0, -3.5 * Math.cos(p)],
      },
    };
  });

  // --- CLIP 2: Walk_Stalk (1.1s agile amphibian druid stride with planting staff & flowing leaf skirt!) ---
  sampleClip("Walk_Stalk", 1.1, 30, (u) => {
    const p = u * Math.PI * 2;
    const s = Math.sin(p);
    const c = Math.cos(p);
    const bob = Math.abs(s);
    return {
      trans: {
        hips: [0.015 * c, 0.028 * bob - 0.016, 0],
      },
      rot: {
        hips:           [4.0, 8.0 * s, 3.5 * c],
        spine:          [5.0, -6.0 * s, -2.0 * c],
        chest:          [3.0, -9.0 * s, -2.0 * c],
        neck:           [-4.0, 5.0 * s, 0],
        head:           [-3.0, 5.0 * s, 2.0 * c],
        thigh_R:        [-28.0 * s, 0, 0],
        shin_R:         [Math.max(0, 34.0 * c) + 8.0, 0, 0],
        foot_R:         [14.0 * s - 6.0, 0, 0],
        thigh_L:        [ 28.0 * s, 0, 0],
        shin_L:         [Math.max(0, -34.0 * c) + 8.0, 0, 0],
        foot_L:         [-14.0 * s - 6.0, 0, 0],
        upper_arm_R:    [ 26.0 * s, 0, -6.0],
        forearm_R:      [-18.0 - 14.0 * Math.max(0, -s), 0, 0],
        fingers_R:      [14.0, 0, 0],
        upper_arm_L:    [-14.0 * s, -8.0 * s, 6.0 * c],
        forearm_L:      [8.0 * s, 0, -4.0 * c],
        staff:          [12.0 * s, 0, -4.0 * c],
        staff_ribbon_1: [16.0 * bob + 6.0 * s, 0, 14.0 * c],
        staff_ribbon_2: [14.0 * bob - 5.0 * s, 0, 12.0 * Math.sin(p - 0.7)],
        crystal_motes:  [0, u * 360.0, 0],
        acorns_R:       [-16.0 * bob, 0, 10.0 * s],
        herb_bag_L:     [-14.0 * bob, 0, -10.0 * s],
      },
    };
  });

  // --- CLIP 3: Cast_Spell (2.4s shamanic incantation — raises glowing amber staff skyward with swirling embers!) ---
  sampleClip("Cast_Spell", 2.4, 30, (u) => {
    const lift = Math.sin(smoothstep(0.08, 0.88, u) * Math.PI);
    const pulse = Math.sin(u * Math.PI * 8.0) * lift;
    return {
      trans: {
        hips: [0, 0.025 * lift, 0],
        crystal_motes: [0, 0.035 * lift, 0],
      },
      scale: {
        throat_sac: [1.0 + 0.09 * Math.abs(pulse), 1.0 + 0.12 * Math.abs(pulse), 1.0 + 0.22 * Math.abs(pulse)],
        crystal_motes: [1.0 + 0.25 * lift, 1.0 + 0.25 * lift, 1.0 + 0.25 * lift],
      },
      rot: {
        spine:          [-8.0 * lift, -10.0 * lift, -4.0 * lift],
        chest:          [-10.0 * lift, -14.0 * lift, -6.0 * lift],
        neck:           [-8.0 * lift, 10.0 * lift, 0],
        head:           [-14.0 * lift, 10.0 * lift, 4.0 * pulse],
        shoulder_L:     [0, 0, 18.0 * lift],
        upper_arm_L:    [-18.0 * lift, -14.0 * lift, 28.0 * lift],
        forearm_L:      [-12.0 * lift, 0, -14.0 * lift],
        hand_L:         [0, 0, -14.0 * lift],
        staff:          [14.0 * lift, 0, -16.0 * lift + 4.0 * pulse],
        upper_arm_R:    [-32.0 * lift, 16.0 * lift, -28.0 * lift],
        forearm_R:      [-52.0 * lift, 0, 12.0 * lift],
        fingers_R:      [22.0 * lift + 12.0 * pulse, 0, 0],
        staff_ribbon_1: [24.0 * lift, 12.0 * pulse, 28.0 * lift + 10.0 * pulse],
        staff_ribbon_2: [20.0 * lift, -12.0 * pulse, 24.0 * lift - 10.0 * pulse],
        crystal_motes:  [15.0 * lift, u * 720.0, 0], // Fast double-speed magic vortex!
        acorns_R:       [-14.0 * lift, 0, 8.0 * pulse],
        herb_bag_L:     [-12.0 * lift, 0, -8.0 * pulse],
      },
    };
  });

  // --- CLIP 4: Frog_Leap (1.5s deep springy amphibian crouch -> explosive hop -> agile landing!) ---
  sampleClip("Frog_Leap", 1.5, 30, (u) => {
    let crouch = 0, air = 0, land = 0;
    if (u < 0.26) {
      crouch = Math.sin((u / 0.26) * Math.PI * 0.5);
    } else if (u < 0.72) {
      const t = (u - 0.26) / 0.46;
      air = Math.sin(t * Math.PI);
      crouch = Math.max(0, 1 - t * 4.5);
    } else {
      const t = (u - 0.72) / 0.28;
      land = Math.sin(t * Math.PI) * (1 - 0.35 * t);
    }
    const squat = crouch + 0.85 * land;
    return {
      trans: {
        hips: [0, -0.22 * squat + 0.36 * air, 0],
      },
      rot: {
        hips:           [16.0 * squat - 10.0 * air, 0, 0],
        spine:          [18.0 * squat - 12.0 * air, 0, 0],
        chest:          [14.0 * squat - 10.0 * air, 0, 0],
        head:           [-22.0 * squat + 8.0 * air, 0, 0],
        thigh_R:        [-58.0 * squat - 22.0 * air, 0, -10.0 * squat],
        shin_R:         [ 84.0 * squat + 46.0 * air, 0, 0],
        foot_R:         [-28.0 * squat + 26.0 * air, 0, 0],
        thigh_L:        [-58.0 * squat - 22.0 * air, 0,  10.0 * squat],
        shin_L:         [ 84.0 * squat + 46.0 * air, 0, 0],
        foot_L:         [-28.0 * squat + 26.0 * air, 0, 0],
        upper_arm_R:    [ 38.0 * squat - 55.0 * air, 0, -18.0 * squat - 35.0 * air],
        forearm_R:      [-42.0 * squat - 24.0 * air, 0, 0],
        upper_arm_L:    [ 18.0 * squat - 24.0 * air, 0,  18.0 * air],
        staff:          [-18.0 * squat + 22.0 * air, 0, -12.0 * air],
        staff_ribbon_1: [-24.0 * air + 28.0 * land, 0, 26.0 * air],
        staff_ribbon_2: [-20.0 * air + 24.0 * land, 0, 22.0 * air],
        crystal_motes:  [0, u * 360.0, 0],
        acorns_R:       [-28.0 * air + 24.0 * land, 0, 0],
        herb_bag_L:     [-26.0 * air + 22.0 * land, 0, 0],
      },
    };
  });

  return clips;
}

// ============================================================================
// Main Rigging Pipeline
// ============================================================================

console.log(`Reading Sculta GLB: ${INPUT_GLB}`);
const { gltf: srcGltf, bin: srcBin } = readGLB(INPUT_GLB);

const buckets = new Map();

function traverseNode(nodeIdx, parentWorldMat) {
  const node = srcGltf.nodes[nodeIdx];
  const localMat = node.matrix
    ? node.matrix
    : mat4FromTRS(node.translation || [0, 0, 0], node.rotation || [0, 0, 0, 1], node.scale || [1, 1, 1]);
  const worldMat = mat4Mul(parentWorldMat, localMat);

  if (node.mesh !== undefined) {
    const partName = node.name || srcGltf.meshes[node.mesh].name || `part_${nodeIdx}`;
    const bucketName = classifyMeshBucket(partName);
    if (!buckets.has(bucketName)) buckets.set(bucketName, new Map());
    const matMap = buckets.get(bucketName);

    const mesh = srcGltf.meshes[node.mesh];
    for (const prim of mesh.primitives) {
      const matIdx = prim.material ?? 0;
      if (!matMap.has(matIdx)) {
        matMap.set(matIdx, { pos: [], norm: [], joints: [], weights: [], idx: [] });
      }
      const dst = matMap.get(matIdx);
      const baseVert = dst.pos.length / 3;

      const posArr = readAccessor(srcGltf, srcBin, prim.attributes.POSITION);
      const normArr = prim.attributes.NORMAL !== undefined
        ? readAccessor(srcGltf, srcBin, prim.attributes.NORMAL)
        : null;
      const vCount = posArr.length / 3;

      for (let v = 0; v < vCount; v++) {
        const [wx, wy, wz] = transformPoint(worldMat, posArr[v * 3], posArr[v * 3 + 1], posArr[v * 3 + 2]);
        dst.pos.push(wx, wy, wz);
        if (normArr) {
          const [nx, ny, nz] = transformNormal(worldMat, normArr[v * 3], normArr[v * 3 + 1], normArr[v * 3 + 2]);
          dst.norm.push(nx, ny, nz);
        } else {
          dst.norm.push(0, 1, 0);
        }
        const sw = computeSkinWeights(partName, wx, wy, wz);
        dst.joints.push(...sw.joints);
        dst.weights.push(...sw.weights);
      }

      if (prim.indices !== undefined) {
        const idxArr = readAccessor(srcGltf, srcBin, prim.indices);
        for (let k = 0; k < idxArr.length; k++) dst.idx.push(baseVert + idxArr[k]);
      } else {
        for (let v = 0; v < vCount; v++) dst.idx.push(baseVert + v);
      }
    }
  }

  for (const childIdx of node.children || []) traverseNode(childIdx, worldMat);
}

const srcScene = srcGltf.scenes[srcGltf.scene || 0];
for (const rootIdx of srcScene.nodes) traverseNode(rootIdx, mat4Identity());

let minX = Infinity, minY = Infinity, minZ = Infinity;
let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
let totalVerts = 0, totalTris = 0;
for (const matMap of buckets.values()) {
  for (const d of matMap.values()) {
    totalVerts += d.pos.length / 3;
    totalTris += d.idx.length / 3;
    for (let i = 0; i < d.pos.length; i += 3) {
      if (d.pos[i] < minX) minX = d.pos[i];
      if (d.pos[i] > maxX) maxX = d.pos[i];
      if (d.pos[i + 1] < minY) minY = d.pos[i + 1];
      if (d.pos[i + 1] > maxY) maxY = d.pos[i + 1];
      if (d.pos[i + 2] < minZ) minZ = d.pos[i + 2];
      if (d.pos[i + 2] > maxZ) maxZ = d.pos[i + 2];
    }
  }
}
console.log(
  `Merged ${buckets.size} SkinnedMeshes | V=${totalVerts} T=${totalTris} | ` +
  `glTF Y-up bbox=[${minX.toFixed(3)}, ${minY.toFixed(3)}, ${minZ.toFixed(3)}]..[${maxX.toFixed(3)}, ${maxY.toFixed(3)}, ${maxZ.toFixed(3)}]`
);

// Pack GLB
const binChunks = [];
let binByteLength = 0;
const bufferViews = [];
const accessors = [];

function appendBuffer(typedArray, target) {
  const pad = (4 - (binByteLength % 4)) % 4;
  if (pad > 0) { binChunks.push(Buffer.alloc(pad)); binByteLength += pad; }
  const byteOffset = binByteLength;
  const rawBuf = Buffer.from(typedArray.buffer, typedArray.byteOffset, typedArray.byteLength);
  binChunks.push(rawBuf);
  binByteLength += rawBuf.length;
  const bv = { buffer: 0, byteOffset, byteLength: rawBuf.length };
  if (target !== undefined) bv.target = target;
  const bvIdx = bufferViews.length;
  bufferViews.push(bv);
  return bvIdx;
}

function addAccessor(typedArray, componentType, type, count, target, computeMinMax = false) {
  const bvIdx = appendBuffer(typedArray, target);
  const acc = { bufferView: bvIdx, componentType, count, type };
  if (computeMinMax) {
    const comps = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 }[type];
    const min = new Array(comps).fill(Infinity);
    const max = new Array(comps).fill(-Infinity);
    for (let i = 0; i < count; i++) {
      for (let c = 0; c < comps; c++) {
        const val = typedArray[i * comps + c];
        if (val < min[c]) min[c] = val;
        if (val > max[c]) max[c] = val;
      }
    }
    acc.min = min;
    acc.max = max;
  }
  const idx = accessors.length;
  accessors.push(acc);
  return idx;
}

const outNodes = [{ name: "FrogDruid_Armature", children: [] }];
const jointNodeIndices = [];

for (let i = 0; i < JOINT_DEFS.length; i++) {
  const def = JOINT_DEFS[i];
  const nodeIdx = outNodes.length;
  jointNodeIndices.push(nodeIdx);
  const trs = jointLocalTRS[i];
  const jNode = { name: def.name };
  if (Math.hypot(trs.t[0], trs.t[1], trs.t[2]) > 1e-7) {
    jNode.translation = trs.t.map((v) => Number(v.toFixed(6)));
  }
  if (Math.abs(trs.r[3] - 1) > 1e-6 || Math.hypot(trs.r[0], trs.r[1], trs.r[2]) > 1e-6) {
    jNode.rotation = trs.r.map((v) => Number(v.toFixed(6)));
  }
  outNodes.push(jNode);
}

for (let i = 0; i < JOINT_DEFS.length; i++) {
  const def = JOINT_DEFS[i];
  const childNodeIdx = jointNodeIndices[i];
  if (def.parent === null) {
    outNodes[0].children.push(childNodeIdx);
  } else {
    const parentNodeIdx = jointNodeIndices[J[def.parent]];
    if (!outNodes[parentNodeIdx].children) outNodes[parentNodeIdx].children = [];
    outNodes[parentNodeIdx].children.push(childNodeIdx);
  }
}

const ibmAccIdx = addAccessor(inverseBindMatrices, 5126, "MAT4", JOINT_DEFS.length, undefined, false);
const skins = [{ name: "FrogDruid_Rig", inverseBindMatrices: ibmAccIdx, skeleton: jointNodeIndices[0], joints: jointNodeIndices }];

const outMeshes = [];
for (const [bucketName, matMap] of buckets.entries()) {
  const primitives = [];
  for (const [matIdx, d] of matMap.entries()) {
    const vCount = d.pos.length / 3;
    const posAcc = addAccessor(new Float32Array(d.pos), 5126, "VEC3", vCount, 34962, true);
    const normAcc = addAccessor(new Float32Array(d.norm), 5126, "VEC3", vCount, 34962, false);
    const jntAcc = addAccessor(new Uint16Array(d.joints), 5123, "VEC4", vCount, 34962, false);
    const wgtAcc = addAccessor(new Float32Array(d.weights), 5126, "VEC4", vCount, 34962, false);
    const idxAcc = vCount <= 65535
      ? addAccessor(new Uint16Array(d.idx), 5123, "SCALAR", d.idx.length, 34963, false)
      : addAccessor(new Uint32Array(d.idx), 5125, "SCALAR", d.idx.length, 34963, false);

    primitives.push({
      attributes: { POSITION: posAcc, NORMAL: normAcc, JOINTS_0: jntAcc, WEIGHTS_0: wgtAcc },
      indices: idxAcc,
      material: matIdx,
      mode: 4,
    });
  }
  const meshIdx = outMeshes.length;
  outMeshes.push({ name: bucketName, primitives });
  const meshNodeIdx = outNodes.length;
  outNodes.push({ name: bucketName, mesh: meshIdx, skin: 0 });
  outNodes[0].children.push(meshNodeIdx);
}

const rawClips = buildAnimationClips(jointNodeIndices);
const outAnimations = [];
for (const clip of rawClips) {
  const timeAcc = addAccessor(clip.times, 5126, "SCALAR", clip.times.length, undefined, true);
  const samplers = [];
  const channels = [];
  for (const [jName, arr] of clip.rotTracks.entries()) {
    const valAcc = addAccessor(arr, 5126, "VEC4", clip.times.length, undefined, false);
    const sIdx = samplers.length;
    samplers.push({ input: timeAcc, interpolation: "LINEAR", output: valAcc });
    channels.push({ sampler: sIdx, target: { node: jointNodeIndices[J[jName]], path: "rotation" } });
  }
  for (const [jName, arr] of clip.transTracks.entries()) {
    const valAcc = addAccessor(arr, 5126, "VEC3", clip.times.length, undefined, false);
    const sIdx = samplers.length;
    samplers.push({ input: timeAcc, interpolation: "LINEAR", output: valAcc });
    channels.push({ sampler: sIdx, target: { node: jointNodeIndices[J[jName]], path: "translation" } });
  }
  for (const [jName, arr] of clip.scaleTracks.entries()) {
    const valAcc = addAccessor(arr, 5126, "VEC3", clip.times.length, undefined, false);
    const sIdx = samplers.length;
    samplers.push({ input: timeAcc, interpolation: "LINEAR", output: valAcc });
    channels.push({ sampler: sIdx, target: { node: jointNodeIndices[J[jName]], path: "scale" } });
  }
  outAnimations.push({ name: clip.name, channels, samplers });
}

const finalBinPad = (4 - (binByteLength % 4)) % 4;
if (finalBinPad > 0) { binChunks.push(Buffer.alloc(finalBinPad)); binByteLength += finalBinPad; }
const finalBinBuf = Buffer.concat(binChunks);

const outGltf = {
  asset: { version: "2.0", generator: "Sculta 0.4.6 + FrogDruid Skeletal Rig Pipeline" },
  scene: 0,
  scenes: [{ name: "FrogDruid_Scene", nodes: [0] }],
  nodes: outNodes,
  skins,
  meshes: outMeshes,
  materials: srcGltf.materials,
  animations: outAnimations,
  accessors,
  bufferViews,
  buffers: [{ byteLength: finalBinBuf.length }],
};
if (srcGltf.extensionsUsed) outGltf.extensionsUsed = srcGltf.extensionsUsed;

let jsonBuf = Buffer.from(JSON.stringify(outGltf), "utf8");
const jsonPad = (4 - (jsonBuf.length % 4)) % 4;
if (jsonPad > 0) jsonBuf = Buffer.concat([jsonBuf, Buffer.alloc(jsonPad, 0x20)]);

const totalLen = 12 + 8 + jsonBuf.length + 8 + finalBinBuf.length;
const header = Buffer.alloc(12);
header.writeUInt32LE(0x46546c67, 0);
header.writeUInt32LE(2, 4);
header.writeUInt32LE(totalLen, 8);

const jsonChunkHeader = Buffer.alloc(8);
jsonChunkHeader.writeUInt32LE(jsonBuf.length, 0);
jsonChunkHeader.writeUInt32LE(0x4e4f534a, 4);

const binChunkHeader = Buffer.alloc(8);
binChunkHeader.writeUInt32LE(finalBinBuf.length, 0);
binChunkHeader.writeUInt32LE(0x004e4942, 4);

const outBuf = Buffer.concat([header, jsonChunkHeader, jsonBuf, binChunkHeader, finalBinBuf]);
fs.writeFileSync(OUTPUT_GLB, outBuf);

console.log(`SUCCESS! Wrote rigged GLB: ${OUTPUT_GLB} (${(outBuf.length / 1024).toFixed(1)} KB)`);
console.log(`- Skeleton: ${JOINT_DEFS.length} named articulated joints`);
console.log(`- SkinnedMeshes: ${outMeshes.length} (${outMeshes.map((m) => m.name).join(", ")})`);
console.log(`- Animations: ${outAnimations.map((a) => a.name).join(", ")}`);
