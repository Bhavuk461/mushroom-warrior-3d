/**
 * Mushroom Warrior — glTF 2.0 Skeletal Rigging, Smooth Skin-Weighting & Animation Pipeline
 *
 * Input:  mushroom_knight_sculta.glb  (watertight Sculta-generated 3D character mesh)
 * Output: mushroom_knight_rigged.glb  (production glTF 2.0 character with 25-bone Armature,
 *         smooth blended skinning JOINTS_0/WEIGHTS_0, rigid prop sockets, drawable sword joint,
 *         and 4 ready-to-play Animation Clips — opens directly in Blender, Godot, Unity, Unreal & Three.js)
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const INPUT_GLB = path.join(__dirname, "mushroom_knight_sculta.glb");
const OUTPUT_GLB = path.join(__dirname, "mushroom_knight_rigged.glb");

// ============================================================================
// Math utilities (column-major 4x4 matrices, quaternions [x, y, z, w])
// ============================================================================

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

function quatNormalize(q) {
  const len = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0] / len, q[1] / len, q[2] / len, q[3] / len];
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

// Rigid-transform inverse (valid for any TRS with unit scale)
function mat4InvertRigid(m) {
  // R^T
  const r00 = m[0], r01 = m[1], r02 = m[2];
  const r10 = m[4], r11 = m[5], r12 = m[6];
  const r20 = m[8], r21 = m[9], r22 = m[10];
  const tx = m[12], ty = m[13], tz = m[14];
  const itx = -(r00 * tx + r01 * ty + r02 * tz);
  const ity = -(r10 * tx + r11 * ty + r12 * tz);
  const itz = -(r20 * tx + r21 * ty + r22 * tz);
  return [
    r00, r10, r20, 0,
    r01, r11, r21, 0,
    r02, r12, r22, 0,
    itx, ity, itz, 1,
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

// ============================================================================
// GLB Reader
// ============================================================================

function readGLB(filePath) {
  const buf = fs.readFileSync(filePath);
  const magic = buf.readUInt32LE(0);
  if (magic !== 0x46546c67) throw new Error("Not a valid GLB file");
  const jsonLen = buf.readUInt32LE(12);
  const gltf = JSON.parse(buf.subarray(20, 20 + jsonLen).toString("utf8"));
  const binHeaderOffset = 20 + jsonLen;
  const binLen = buf.readUInt32LE(binHeaderOffset);
  const bin = buf.subarray(binHeaderOffset + 8, binHeaderOffset + 8 + binLen);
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
  const elemBytes = compCount * bytesPerComp;
  const step = stride || elemBytes;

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
// 25-Bone Anatomical Skeleton Definition (glTF Y-Up, +Z = Front, +X = Left)
// ============================================================================

const SWORD_ROT = quatFromEulerXYZ(0, 0, 13.0);

const JOINT_DEFS = [
  { name: "root",        parent: null,          pos: [ 0.000, 0.000,  0.000], rot: quatIdentity() },
  { name: "hips",        parent: "root",        pos: [ 0.000, 0.235,  0.000], rot: quatIdentity() },
  { name: "spine",       parent: "hips",        pos: [ 0.000, 0.365,  0.000], rot: quatIdentity() },
  { name: "pouch_R",     parent: "spine",       pos: [-0.098, 0.338,  0.170], rot: quatIdentity() },
  { name: "vials_L",     parent: "spine",       pos: [ 0.110, 0.338,  0.155], rot: quatIdentity() },
  { name: "chest",       parent: "spine",       pos: [ 0.000, 0.545,  0.000], rot: quatIdentity() },
  { name: "neck",        parent: "chest",       pos: [ 0.000, 0.720,  0.000], rot: quatIdentity() },
  { name: "head",        parent: "neck",        pos: [ 0.000, 0.855,  0.000], rot: quatIdentity() },
  { name: "cap",         parent: "head",        pos: [ 0.000, 0.945, -0.015], rot: quatIdentity() },
  { name: "shoulder_R",  parent: "chest",       pos: [-0.145, 0.675,  0.000], rot: quatIdentity() },
  { name: "upper_arm_R", parent: "shoulder_R",  pos: [-0.195, 0.625,  0.000], rot: quatIdentity() },
  { name: "forearm_R",   parent: "upper_arm_R", pos: [-0.266, 0.425,  0.000], rot: quatIdentity() },
  { name: "hand_R",      parent: "forearm_R",   pos: [-0.265, 0.210,  0.008], rot: quatIdentity() },
  { name: "shoulder_L",  parent: "chest",       pos: [ 0.145, 0.675,  0.000], rot: quatIdentity() },
  { name: "upper_arm_L", parent: "shoulder_L",  pos: [ 0.195, 0.625,  0.000], rot: quatIdentity() },
  { name: "forearm_L",   parent: "upper_arm_L", pos: [ 0.266, 0.425,  0.000], rot: quatIdentity() },
  { name: "hand_L",      parent: "forearm_L",   pos: [ 0.265, 0.210,  0.008], rot: quatIdentity() },
  { name: "scabbard",    parent: "chest",       pos: [ 0.000, 0.612, -0.192], rot: SWORD_ROT },
  { name: "sword",       parent: "scabbard",    pos: [ 0.285, 0.678, -0.192], rot: SWORD_ROT },
  { name: "thigh_R",     parent: "hips",        pos: [-0.095, 0.220,  0.000], rot: quatIdentity() },
  { name: "shin_R",      parent: "thigh_R",     pos: [-0.108, 0.115,  0.002], rot: quatIdentity() },
  { name: "foot_R",      parent: "shin_R",      pos: [-0.106, 0.025,  0.004], rot: quatIdentity() },
  { name: "thigh_L",     parent: "hips",        pos: [ 0.095, 0.220,  0.000], rot: quatIdentity() },
  { name: "shin_L",      parent: "thigh_L",     pos: [ 0.108, 0.115,  0.002], rot: quatIdentity() },
  { name: "foot_L",      parent: "shin_L",      pos: [ 0.106, 0.025,  0.004], rot: quatIdentity() },
];

const J = Object.fromEntries(JOINT_DEFS.map((j, idx) => [j.name, idx]));

// Precompute world matrices, local TRS, and inverse bind matrices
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
    const dPos = [
      def.pos[0] - pDef.pos[0],
      def.pos[1] - pDef.pos[1],
      def.pos[2] - pDef.pos[2],
    ];
    const localT = quatRotateVec(invParentRot, dPos);
    const localR = quatNormalize(quatMul(invParentRot, def.rot));
    jointLocalTRS.push({ t: localT, r: localR });
  }
}

// ============================================================================
// Part-Aware Smooth Skin Weight Calculator
// ============================================================================

function packWeights(pairs) {
  // Merge duplicate joint indices
  const map = new Map();
  for (const [jIdx, w] of pairs) {
    if (w > 1e-6) map.set(jIdx, (map.get(jIdx) || 0) + w);
  }
  const sorted = [...map.entries()].sort((a, b) => b[1] - a[1]).slice(0, 4);
  let sum = sorted.reduce((acc, [, w]) => acc + w, 0);
  if (sum <= 1e-8) return { joints: [J.hips, 0, 0, 0], weights: [1, 0, 0, 0] };

  const joints = [0, 0, 0, 0];
  const weights = [0, 0, 0, 0];
  for (let i = 0; i < sorted.length; i++) {
    joints[i] = sorted[i][0];
    weights[i] = sorted[i][1] / sum;
  }
  // Eliminate float drift on weight sum
  weights[0] = 1 - (weights[1] + weights[2] + weights[3]);
  return { joints, weights };
}

function classifyMeshBucket(partName) {
  if (partName.startsWith("cap_") || partName.startsWith("gills_")) return "Mushroom_Cap";
  if (partName === "head_stem" || partName.startsWith("eye_") || partName === "mouth") return "Head_Face";
  if (partName.startsWith("tunic_") || partName.startsWith("sleeve_")) return "Tunic_Clothes";
  if (partName === "body_core" || partName.startsWith("leg_")) return "Body_Legs";
  if (partName.startsWith("arm_") || partName.startsWith("wrap_")) return "Arms_Bandages";
  if (partName.startsWith("hand_")) return "Hands";
  if (partName.startsWith("belt_") || partName.startsWith("harness_")) return "Belt_Harness";
  if (partName.startsWith("pouch_")) return "Hip_Pouch";
  if (partName.startsWith("vial_")) return "Belt_Vials";
  if (partName.startsWith("scabbard_") || partName.startsWith("scab_wrap_")) return "Back_Scabbard";
  if (partName.startsWith("sword_") || partName.startsWith("grip_rib")) return "Greatsword";
  return "Body_Legs";
}

function computeSkinWeights(partName, x, y, z) {
  // 1. Mushroom Cap & Radial Gills
  if (partName.startsWith("cap_") || partName.startsWith("gills_")) {
    return packWeights([[J.cap, 1.0]]);
  }

  // 2. Rigid Facial Features
  if (partName.startsWith("eye_") || partName === "mouth") {
    return packWeights([[J.head, 1.0]]);
  }

  // 3. Head Stem (smooth collar -> neck -> head -> cap blend)
  if (partName === "head_stem") {
    if (y < 0.74) {
      const t = smoothstep(0.66, 0.74, y);
      return packWeights([[J.chest, 1 - t], [J.neck, t]]);
    }
    if (y < 0.83) {
      const t = smoothstep(0.74, 0.83, y);
      return packWeights([[J.neck, 1 - t], [J.head, t]]);
    }
    if (y < 0.945) {
      return packWeights([[J.head, 1.0]]);
    }
    const t = smoothstep(0.945, 0.995, y);
    return packWeights([[J.head, 1 - t], [J.cap, t]]);
  }

  // 4. Torso Core & Upper Tunic (hips -> spine -> chest)
  if (partName === "body_core" || partName === "tunic_upper") {
    if (y < 0.29) return packWeights([[J.hips, 1.0]]);
    if (y < 0.44) {
      const t = smoothstep(0.29, 0.44, y);
      return packWeights([[J.hips, 1 - t], [J.spine, t]]);
    }
    if (y < 0.61) {
      const t = smoothstep(0.44, 0.61, y);
      return packWeights([[J.spine, 1 - t], [J.chest, t]]);
    }
    return packWeights([[J.chest, 1.0]]);
  }

  // 5. Upturned Warrior Collar (follows chest + soft subtle neck follow-through)
  if (partName.startsWith("tunic_collar")) {
    const tNeck = 0.22 * smoothstep(0.72, 0.81, y);
    return packWeights([[J.chest, 1 - tNeck], [J.neck, tNeck]]);
  }

  // 6. Inverted-V Split Tunic Skirt (follows spine at belt, hips + legs at hem!)
  if (partName === "tunic_skirt") {
    if (y >= 0.315) {
      const t = smoothstep(0.315, 0.375, y);
      return packWeights([[J.hips, 1 - t], [J.spine, t]]);
    }
    const tHem = smoothstep(0.315, 0.115, y);
    const wR = 0.46 * tHem * smoothstep(0.03, -0.09, x);
    const wL = 0.46 * tHem * smoothstep(-0.03, 0.09, x);
    const wHips = Math.max(0.1, 1.0 - wR - wL);
    return packWeights([[J.hips, wHips], [J.thigh_R, wR], [J.thigh_L, wL]]);
  }

  // 7. Short Flared Bell Sleeves (seamless shoulder anchor + smooth upper-arm drape!)
  if (partName.startsWith("sleeve_")) {
    const isL = partName.endsWith("_L");
    const jSh = isL ? J.shoulder_L : J.shoulder_R;
    const jUp = isL ? J.upper_arm_L : J.upper_arm_R;
    const tCuff = smoothstep(0.70, 0.53, y);
    const wChest = 0.55 * (1 - tCuff);
    const wSh = 0.40 * (1 - tCuff) + 0.18 * tCuff;
    const wUp = 0.05 * (1 - tCuff) + 0.82 * tCuff;
    return packWeights([[J.chest, wChest], [jSh, wSh], [jUp, wUp]]);
  }

  // 8. Arms & Layered Forearm Bandages (smooth shoulder -> elbow -> wrist!)
  if (partName.startsWith("arm_") || partName.startsWith("wrap_")) {
    const isL = partName.includes("_L");
    const jSh = isL ? J.shoulder_L : J.shoulder_R;
    const jUp = isL ? J.upper_arm_L : J.upper_arm_R;
    const jFo = isL ? J.forearm_L : J.forearm_R;
    const jHa = isL ? J.hand_L : J.hand_R;

    if (y > 0.58) {
      const t = smoothstep(0.655, 0.58, y);
      return packWeights([[jSh, 1 - t], [jUp, t]]);
    }
    if (y > 0.47) {
      return packWeights([[jUp, 1.0]]);
    }
    if (y >= 0.38) {
      const t = smoothstep(0.47, 0.38, y);
      return packWeights([[jUp, 1 - t], [jFo, t]]);
    }
    if (y > 0.235) {
      return packWeights([[jFo, 1.0]]);
    }
    const t = smoothstep(0.235, 0.200, y);
    return packWeights([[jFo, 1 - t], [jHa, t]]);
  }

  // 9. Stylized Hands
  if (partName.startsWith("hand_")) {
    const isL = partName.endsWith("_L");
    const jFo = isL ? J.forearm_L : J.forearm_R;
    const jHa = isL ? J.hand_L : J.hand_R;
    if (y <= 0.192) return packWeights([[jHa, 1.0]]);
    const t = 0.25 * smoothstep(0.192, 0.210, y);
    return packWeights([[jHa, 1 - t], [jFo, t]]);
  }

  // 10. Stubby Chubby Legs (hips -> thigh -> knee/shin -> ankle/foot!)
  if (partName.startsWith("leg_")) {
    const isL = partName.endsWith("_L");
    const jTh = isL ? J.thigh_L : J.thigh_R;
    const jSh = isL ? J.shin_L : J.shin_R;
    const jFt = isL ? J.foot_L : J.foot_R;

    if (y > 0.19) {
      const t = smoothstep(0.235, 0.19, y);
      return packWeights([[J.hips, 1 - t], [jTh, t]]);
    }
    if (y > 0.145) {
      return packWeights([[jTh, 1.0]]);
    }
    if (y >= 0.082) {
      const t = smoothstep(0.145, 0.082, y);
      return packWeights([[jTh, 1 - t], [jSh, t]]);
    }
    if (y > 0.045) {
      return packWeights([[jSh, 1.0]]);
    }
    const t = smoothstep(0.045, 0.015, y);
    return packWeights([[jSh, 1 - t], [jFt, t]]);
  }

  // 11. Waist Belt & Buckle (rigid on spine)
  if (partName.startsWith("belt_")) {
    return packWeights([[J.spine, 1.0]]);
  }

  // 12. Cross-Chest Harness Straps & Buckles
  if (partName === "harness_center_ring" || partName === "harness_buckle_R") {
    return packWeights([[J.chest, 1.0]]);
  }
  if (partName.startsWith("harness_")) {
    const t = smoothstep(0.45, 0.60, y);
    return packWeights([[J.spine, 1 - t], [J.chest, t]]);
  }

  // 13. Secondary Physics Props & Drawable Weapon
  if (partName.startsWith("pouch_")) return packWeights([[J.pouch_R, 1.0]]);
  if (partName.startsWith("vial_")) return packWeights([[J.vials_L, 1.0]]);
  if (partName.startsWith("scabbard_") || partName.startsWith("scab_wrap_")) return packWeights([[J.scabbard, 1.0]]);
  if (partName.startsWith("sword_") || partName.startsWith("grip_rib")) return packWeights([[J.sword, 1.0]]);

  return packWeights([[J.hips, 1.0]]);
}

// ============================================================================
// Built-in glTF 2.0 Animation Clips (4 Production Showcase Cycles!)
// All joint rotations are expressed as deltas relative to bind local rotation
// ============================================================================

function buildAnimationClips(jointNodeIndices) {
  const clips = [];

  function sampleClip(name, duration, fps, evalPose) {
    const steps = Math.round(duration * fps);
    const times = new Float32Array(steps + 1);
    for (let i = 0; i <= steps; i++) times[i] = (i / steps) * duration;

    // Collect tracks for joints touched across frames
    const rotTracks = new Map();
    const transTracks = new Map();
    const scaleTracks = new Map();

    // First pass: evaluate all frames to discover active tracks
    const frames = [];
    for (let i = 0; i <= steps; i++) {
      const u = i / steps; // normalized [0, 1]
      const pose = evalPose(u, times[i]);
      frames.push(pose);
      for (const jName of Object.keys(pose.rot || {})) rotTracks.set(jName, new Float32Array((steps + 1) * 4));
      for (const jName of Object.keys(pose.trans || {})) transTracks.set(jName, new Float32Array((steps + 1) * 3));
      for (const jName of Object.keys(pose.scale || {})) scaleTracks.set(jName, new Float32Array((steps + 1) * 3));
    }

    // Second pass: populate with exact bind-relative quaternions & translations
    for (let i = 0; i <= steps; i++) {
      const pose = frames[i];
      for (const [jName, arr] of rotTracks.entries()) {
        const jIdx = J[jName];
        const baseR = jointLocalTRS[jIdx].r;
        const deltaEuler = (pose.rot && pose.rot[jName]) || [0, 0, 0];
        const qDelta = quatFromEulerXYZ(deltaEuler[0], deltaEuler[1], deltaEuler[2]);
        let q = quatNormalize(quatMul(baseR, qDelta));
        // Ensure shortest-path quaternion continuity with previous frame
        if (i > 0) {
          const prevDot =
            arr[(i - 1) * 4 + 0] * q[0] +
            arr[(i - 1) * 4 + 1] * q[1] +
            arr[(i - 1) * 4 + 2] * q[2] +
            arr[(i - 1) * 4 + 3] * q[3];
          if (prevDot < 0) q = [-q[0], -q[1], -q[2], -q[3]];
        }
        arr[i * 4 + 0] = q[0];
        arr[i * 4 + 1] = q[1];
        arr[i * 4 + 2] = q[2];
        arr[i * 4 + 3] = q[3];
      }
      for (const [jName, arr] of transTracks.entries()) {
        const jIdx = J[jName];
        const baseT = jointLocalTRS[jIdx].t;
        const deltaT = (pose.trans && pose.trans[jName]) || [0, 0, 0];
        arr[i * 3 + 0] = baseT[0] + deltaT[0];
        arr[i * 3 + 1] = baseT[1] + deltaT[1];
        arr[i * 3 + 2] = baseT[2] + deltaT[2];
      }
      for (const [jName, arr] of scaleTracks.entries()) {
        const s = (pose.scale && pose.scale[jName]) || [1, 1, 1];
        arr[i * 3 + 0] = s[0];
        arr[i * 3 + 1] = s[1];
        arr[i * 3 + 2] = s[2];
      }
    }

    clips.push({ name, times, rotTracks, transTracks, scaleTracks, jointNodeIndices });
  }

  // --- CLIP 1: Idle (3.0s gentle breathing, cute head look, buoyant mushroom cap!) ---
  sampleClip("Idle", 3.0, 24, (u) => {
    const p = u * Math.PI * 2;
    const breath = Math.sin(p);
    const sway = Math.sin(p * 0.5 * 2);
    const capLag = Math.sin(p - 0.65);
    return {
      trans: {
        hips: [0, 0.006 * breath, 0],
      },
      rot: {
        spine:       [2.0 * breath, 1.5 * sway, 0],
        chest:       [2.5 * breath, 2.0 * Math.sin(p - 0.3), 0],
        neck:        [-1.5 * breath, 4.0 * Math.sin(p), 1.5 * Math.cos(p)],
        head:        [-2.0 * breath, 6.0 * Math.sin(p - 0.25), 2.0 * Math.cos(p)],
        cap:         [3.5 * capLag, 0, 3.0 * Math.cos(p - 0.4)],
        upper_arm_R: [4.0 * breath, 0, -4.0 - 2.5 * breath],
        forearm_R:   [-8.0 - 4.0 * breath, 0, 0],
        upper_arm_L: [4.0 * breath, 0,  4.0 + 2.5 * breath],
        forearm_L:   [-8.0 - 4.0 * breath, 0, 0],
        pouch_R:     [3.5 * capLag, 0, 2.0 * Math.cos(p)],
        vials_L:     [3.0 * capLag, 0, -2.0 * Math.cos(p)],
        scabbard:    [1.5 * capLag, 0, 0],
      },
    };
  });

  // --- CLIP 2: Walk (1.0s energetic warrior waddle-stride!) ---
  sampleClip("Walk", 1.0, 30, (u) => {
    const p = u * Math.PI * 2;
    const s = Math.sin(p);
    const c = Math.cos(p);
    const bounce = Math.abs(Math.sin(p));
    const capBounce = Math.sin(2 * p - 0.9);
    return {
      trans: {
        hips: [0.012 * c, 0.022 * bounce - 0.008, 0],
      },
      rot: {
        hips:        [3.0, 7.0 * s, 4.5 * c],
        spine:       [4.0, -5.0 * s, -2.5 * c],
        chest:       [3.0, -8.0 * s, -2.5 * c],
        neck:        [-3.0, 4.0 * s, 0],
        head:        [-2.0, 4.0 * s, 2.5 * c],
        cap:         [6.0 * capBounce, 0, -6.5 * c],
        thigh_R:     [-26.0 * s, 0, 0],
        shin_R:      [Math.max(0, 24.0 * c), 0, 0],
        foot_R:      [10.0 * s, 0, 0],
        thigh_L:     [ 26.0 * s, 0, 0],
        shin_L:      [Math.max(0, -24.0 * c), 0, 0],
        foot_L:      [-10.0 * s, 0, 0],
        upper_arm_R: [ 24.0 * s, 0, -6.0],
        forearm_R:   [-18.0 - 12.0 * Math.max(0, -s), 0, 0],
        upper_arm_L: [-24.0 * s, 0,  6.0],
        forearm_L:   [-18.0 - 12.0 * Math.max(0,  s), 0, 0],
        pouch_R:     [-14.0 * bounce, 0,  8.0 * s],
        vials_L:     [-14.0 * bounce, 0, -8.0 * s],
        scabbard:    [3.5 * capBounce, 0, 3.0 * c],
      },
    };
  });

  // --- CLIP 3: Sword_Draw (2.6s hero draw — left hand reaches back to grip hilt & draws blade gleaming out of scabbard!) ---
  sampleClip("Sword_Draw", 2.6, 30, (u) => {
    let reach = 0, draw = 0, hold = 0;
    if (u < 0.25) {
      reach = smoothstep(0.0, 0.25, u);
    } else if (u < 0.55) {
      reach = 1.0;
      draw = smoothstep(0.25, 0.55, u);
    } else if (u < 0.72) {
      reach = 1.0;
      draw = 1.0;
      hold = Math.sin(smoothstep(0.55, 0.72, u) * Math.PI);
    } else {
      const back = smoothstep(0.72, 0.94, u);
      draw = 1.0 - back;
      reach = 1.0 - smoothstep(0.84, 1.0, u);
    }
    return {
      trans: {
        hips: [0, -0.014 * reach + 0.008 * hold, 0],
        sword: [0.44 * draw, 0, 0], // Slides 44cm smoothly out along the exact 13-deg scabbard bore, gripped by hand_L!
      },
      rot: {
        hips:        [0, -8.0 * reach + 10.0 * draw, 0],
        spine:       [4.0 * reach, -6.0 * reach + 10.0 * draw, 0],
        chest:       [3.0 * reach, -8.0 * reach + 14.0 * draw, -4.0 * reach],
        head:        [-4.0 * reach, 12.0 * reach - 14.0 * draw, 4.0 * reach],
        cap:         [5.0 * reach - 8.0 * draw, 0, -4.0 * reach + 6.0 * draw],
        shoulder_L:  [0, -14.0 * reach, 16.0 * reach + 6.0 * draw],
        upper_arm_L: [26.0 * reach - 8.0 * draw, -18.0 * reach, 68.0 * reach + 24.0 * draw],
        forearm_L:   [18.0 * reach - 22.0 * draw, 24.0 * reach, 10.0 * reach],
        hand_L:      [0, 0, 15.0 * reach],
        upper_arm_R: [16.0 * reach, 0, -16.0 * reach - 6.0 * draw],
        forearm_R:   [-26.0 * reach, 0, 0],
        sword:       [0, 0, 0],
        pouch_R:     [-10.0 * draw, 0, -8.0 * reach],
        vials_L:     [-10.0 * draw, 0,  8.0 * reach],
      },
    };
  });

  // --- CLIP 4: Jump_CapBounce (1.4s bouncy mushroom hop with squash & secondary cap wobble!) ---
  sampleClip("Jump_CapBounce", 1.4, 30, (u) => {
    let crouch = 0, air = 0, land = 0;
    if (u < 0.22) {
      crouch = Math.sin((u / 0.22) * Math.PI * 0.5);
    } else if (u < 0.68) {
      const t = (u - 0.22) / 0.46;
      air = Math.sin(t * Math.PI);
      crouch = Math.max(0, 1 - t * 4);
    } else {
      const t = (u - 0.68) / 0.32;
      land = Math.sin(t * Math.PI) * (1 - 0.4 * t);
    }
    const yOff = -0.045 * crouch + 0.24 * air - 0.040 * land;
    const capSquashY = 1.0 - 0.14 * crouch + 0.10 * air - 0.16 * land;
    const capSquashXZ = 1.0 + 0.08 * crouch - 0.05 * air + 0.09 * land;
    return {
      trans: {
        hips: [0, yOff, 0],
      },
      scale: {
        cap: [capSquashXZ, capSquashY, capSquashXZ],
      },
      rot: {
        spine:       [12.0 * crouch - 10.0 * air + 14.0 * land, 0, 0],
        chest:       [10.0 * crouch - 8.0 * air + 10.0 * land, 0, 0],
        cap:         [14.0 * crouch - 12.0 * air + 18.0 * land, 0, 0],
        upper_arm_R: [25.0 * crouch - 40.0 * air, 0, -15.0 * crouch - 48.0 * air],
        forearm_R:   [-35.0 * crouch - 22.0 * air, 0, 0],
        upper_arm_L: [25.0 * crouch - 40.0 * air, 0,  15.0 * crouch + 48.0 * air],
        forearm_L:   [-35.0 * crouch - 22.0 * air, 0, 0],
        thigh_R:     [-28.0 * crouch - 16.0 * air - 22.0 * land, 0, 0],
        shin_R:      [ 36.0 * crouch + 24.0 * air + 28.0 * land, 0, 0],
        thigh_L:     [-28.0 * crouch - 16.0 * air - 22.0 * land, 0, 0],
        shin_L:      [ 36.0 * crouch + 24.0 * air + 28.0 * land, 0, 0],
        pouch_R:     [-25.0 * air + 22.0 * land, 0, 0],
        vials_L:     [-22.0 * air + 20.0 * land, 0, 0],
        scabbard:    [-10.0 * air + 12.0 * land, 0, 0],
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

// Traverse source scene to extract every mesh node with baked world transforms
const buckets = new Map(); // bucketName -> Map<materialIdx, { pos[], norm[], joints[], weights[], idx[] }>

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

  for (const childIdx of node.children || []) {
    traverseNode(childIdx, worldMat);
  }
}

const srcScene = srcGltf.scenes[srcGltf.scene || 0];
for (const rootIdx of srcScene.nodes) {
  traverseNode(rootIdx, mat4Identity());
}

// Sanity check overall bounding box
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

// ============================================================================
// Pack New glTF 2.0 Binary Buffer & JSON
// ============================================================================

const binChunks = [];
let binByteLength = 0;
const bufferViews = [];
const accessors = [];

function appendBuffer(typedArray, target) {
  // Align to 4-byte boundary
  const pad = (4 - (binByteLength % 4)) % 4;
  if (pad > 0) {
    binChunks.push(Buffer.alloc(pad));
    binByteLength += pad;
  }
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

// Build Nodes:
// Node 0: "MushroomKnight_Armature" (character root container)
// Nodes 1..25: 25 Skeleton Joints
// Nodes 26..N: SkinnedMesh nodes (siblings of skeleton root under Armature, per glTF 2.0 best practices!)
const outNodes = [];
outNodes.push({ name: "MushroomKnight_Armature", children: [] });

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

// Wire parent -> child hierarchy for joints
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

// Inverse Bind Matrices Accessor & Skin
const ibmAccIdx = addAccessor(inverseBindMatrices, 5126, "MAT4", JOINT_DEFS.length, undefined, false);
const skins = [
  {
    name: "MushroomKnight_Rig",
    inverseBindMatrices: ibmAccIdx,
    skeleton: jointNodeIndices[0],
    joints: jointNodeIndices,
  },
];

// Build SkinnedMeshes
const outMeshes = [];
for (const [bucketName, matMap] of buckets.entries()) {
  const primitives = [];
  for (const [matIdx, d] of matMap.entries()) {
    const vCount = d.pos.length / 3;
    const posArr = new Float32Array(d.pos);
    const normArr = new Float32Array(d.norm);
    const jntArr = new Uint16Array(d.joints);
    const wgtArr = new Float32Array(d.weights);

    const posAcc = addAccessor(posArr, 5126, "VEC3", vCount, 34962, true);
    const normAcc = addAccessor(normArr, 5126, "VEC3", vCount, 34962, false);
    const jntAcc = addAccessor(jntArr, 5123, "VEC4", vCount, 34962, false);
    const wgtAcc = addAccessor(wgtArr, 5126, "VEC4", vCount, 34962, false);

    let idxAcc;
    if (vCount <= 65535) {
      idxAcc = addAccessor(new Uint16Array(d.idx), 5123, "SCALAR", d.idx.length, 34963, false);
    } else {
      idxAcc = addAccessor(new Uint32Array(d.idx), 5125, "SCALAR", d.idx.length, 34963, false);
    }

    primitives.push({
      attributes: {
        POSITION: posAcc,
        NORMAL: normAcc,
        JOINTS_0: jntAcc,
        WEIGHTS_0: wgtAcc,
      },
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

// Build Animations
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

// Final bin padding to 4-byte boundary
const finalBinPad = (4 - (binByteLength % 4)) % 4;
if (finalBinPad > 0) {
  binChunks.push(Buffer.alloc(finalBinPad));
  binByteLength += finalBinPad;
}
const finalBinBuf = Buffer.concat(binChunks);

// Construct final glTF JSON
const outGltf = {
  asset: {
    version: "2.0",
    generator: "Sculta 0.4.6 + MushroomKnight Skeletal Rig Pipeline",
  },
  scene: 0,
  scenes: [{ name: "MushroomKnight_Scene", nodes: [0] }],
  nodes: outNodes,
  skins,
  meshes: outMeshes,
  materials: srcGltf.materials,
  animations: outAnimations,
  accessors,
  bufferViews,
  buffers: [{ byteLength: finalBinBuf.length }],
};

let jsonBuf = Buffer.from(JSON.stringify(outGltf), "utf8");
const jsonPad = (4 - (jsonBuf.length % 4)) % 4;
if (jsonPad > 0) jsonBuf = Buffer.concat([jsonBuf, Buffer.alloc(jsonPad, 0x20)]);

const totalLen = 12 + 8 + jsonBuf.length + 8 + finalBinBuf.length;
const header = Buffer.alloc(12);
header.writeUInt32LE(0x46546c67, 0); // "glTF"
header.writeUInt32LE(2, 4);
header.writeUInt32LE(totalLen, 8);

const jsonChunkHeader = Buffer.alloc(8);
jsonChunkHeader.writeUInt32LE(jsonBuf.length, 0);
jsonChunkHeader.writeUInt32LE(0x4e4f534a, 4); // "JSON"

const binChunkHeader = Buffer.alloc(8);
binChunkHeader.writeUInt32LE(finalBinBuf.length, 0);
binChunkHeader.writeUInt32LE(0x004e4942, 4); // "BIN\0"

const outBuf = Buffer.concat([header, jsonChunkHeader, jsonBuf, binChunkHeader, finalBinBuf]);
fs.writeFileSync(OUTPUT_GLB, outBuf);

console.log(`SUCCESS! Wrote rigged GLB: ${OUTPUT_GLB} (${(outBuf.length / 1024).toFixed(1)} KB)`);
console.log(`- Skeleton: ${JOINT_DEFS.length} named articulated joints`);
console.log(`- SkinnedMeshes: ${outMeshes.length} (${outMeshes.map((m) => m.name).join(", ")})`);
console.log(`- Animations: ${outAnimations.map((a) => a.name).join(", ")}`);
