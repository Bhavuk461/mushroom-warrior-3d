"""
PART 7: Full Production Assembly, 28-Bone Anatomical Skeletal Rigging, Smooth Skin Weighting,
and 4 Shamanic Animation Clips for the High-Detail Sculpted & PBR-Textured Frog Druid!

Output: E:/antigravity/game/frog_druid_rigged.glb
"""

import math
from pathlib import Path
import numpy as np

from core import clamp, smoothstep, write_textured_glb
from part_head_eyes import build_frog_head_and_eyes
from part_body_limbs import build_body_and_limbs
from part_clothes_wraps import build_clothes_and_gear
from part_skirt_leaves import build_skirt_and_leaves
from part_staff_crystal import build_staff_and_crystal


DEG2RAD = math.pi / 180.0


# ============================================================================
# Quaternion & Rigid Matrix Utilities
# ============================================================================

def quat_from_euler_xyz(rx_deg, ry_deg, rz_deg):
    hx = (rx_deg * DEG2RAD) * 0.5
    hy = (ry_deg * DEG2RAD) * 0.5
    hz = (rz_deg * DEG2RAD) * 0.5
    cx, sx = math.cos(hx), math.sin(hx)
    cy, sy = math.cos(hy), math.sin(hy)
    cz, sz = math.cos(hz), math.sin(hz)
    q = np.array([
        sx * cy * cz + cx * sy * sz,
        cx * sy * cz - sx * cy * sz,
        cx * cy * sz + sx * sy * cz,
        cx * cy * cz - sx * sy * sz,
    ], dtype=np.float64)
    n = np.linalg.norm(q)
    return q / (n if n > 1e-12 else 1.0)


def dist_to_segment3_vec(px, py, pz, a, b):
    abx, aby, abz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    apx, apy, apz = px - a[0], py - a[1], pz - a[2]
    ab2 = abx * abx + aby * aby + abz * abz + 1e-12
    t = np.clip((apx * abx + apy * aby + apz * abz) / ab2, 0.0, 1.0)
    dx = px - (a[0] + abx * t)
    dy = py - (a[1] + aby * t)
    dz = pz - (a[2] + abz * t)
    return np.sqrt(dx * dx + dy * dy + dz * dz), t


# ============================================================================
# 28-Bone Anatomical Skeleton Definition (Aligned to Sculpted Frog Druid!)
# ============================================================================

JOINT_SPECS = [
    ("root",           None,          ( 0.000, 0.000,  0.000)),
    ("hips",           "root",        ( 0.000, 0.895,  0.000)),
    ("spine",          "hips",        ( 0.000, 1.000,  0.000)),
    ("acorns_R",       "spine",       (-0.145, 0.910,  0.065)),
    ("herb_bag_L",     "spine",       ( 0.135, 1.005,  0.044)),
    ("chest",          "spine",       ( 0.000, 1.185,  0.000)),
    ("neck",           "chest",       ( 0.000, 1.380, -0.004)),
    ("head",           "neck",        ( 0.000, 1.495,  0.015)),
    ("throat_sac",     "head",        ( 0.000, 1.468,  0.056)),
    ("shoulder_R",     "chest",       (-0.128, 1.312,  0.000)),
    ("upper_arm_R",    "shoulder_R",  (-0.168, 1.280,  0.000)),
    ("forearm_R",      "upper_arm_R", (-0.232, 1.088,  0.004)),
    ("hand_R",         "forearm_R",   (-0.285, 0.892,  0.012)),
    ("fingers_R",      "hand_R",      (-0.298, 0.778,  0.018)),
    ("shoulder_L",     "chest",       ( 0.128, 1.312,  0.002)),
    ("upper_arm_L",    "shoulder_L",  ( 0.172, 1.300,  0.004)),
    ("forearm_L",      "upper_arm_L", ( 0.318, 1.242,  0.024)),
    ("hand_L",         "forearm_L",   ( 0.382, 1.490,  0.044)),
    ("staff",          "hand_L",      ( 0.336, 1.540,  0.048)),
    ("staff_ribbon_1", "staff",       ( 0.352, 1.015,  0.056)),
    ("staff_ribbon_2", "staff",       ( 0.354, 0.990,  0.050)),
    ("crystal_motes",  "staff",       ( 0.334, 1.745,  0.052)),
    ("thigh_R",        "hips",        (-0.086, 0.880,  0.000)),
    ("shin_R",         "thigh_R",     (-0.106, 0.485,  0.006)),
    ("foot_R",         "shin_R",      (-0.114, 0.082, -0.002)),
    ("thigh_L",        "hips",        ( 0.086, 0.880,  0.000)),
    ("shin_L",         "thigh_L",     ( 0.106, 0.485,  0.006)),
    ("foot_L",         "shin_L",      ( 0.114, 0.082, -0.002)),
]

J = {name: i for i, (name, _, _) in enumerate(JOINT_SPECS)}


def build_skeleton():
    joints_out = []
    ibms = np.zeros((len(JOINT_SPECS), 16), dtype=np.float32)
    world_pos = [np.array(pos, dtype=np.float64) for _, _, pos in JOINT_SPECS]

    for i, (name, parent_name, pos) in enumerate(JOINT_SPECS):
        p_idx = None if parent_name is None else J[parent_name]
        if p_idx is None:
            local_t = world_pos[i]
        else:
            local_t = world_pos[i] - world_pos[p_idx]
        joints_out.append({
            "name": name,
            "parent": p_idx,
            "translation": local_t.tolist(),
            "rotation": [0.0, 0.0, 0.0, 1.0],
        })
        # Column-major glTF 2.0 rigid Inverse Bind Matrix (identity rotation -> -pos in col 3!)
        px, py, pz = world_pos[i]
        ibms[i] = [
            1, 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 1, 0,
            -px, -py, -pz, 1,
        ]
    return joints_out, ibms, joints_out


# ============================================================================
# Vectorized Smooth Skin-Weight Solver (Zero Tearing, Anti-Clipping Skirt!)
# ============================================================================

def pack_skin_arrays(n, weight_dict):
    """
    weight_dict: {joint_idx: float32 array of shape (n,)}
    Returns strictly normalized (JOINTS_0 uint16 (n,4), WEIGHTS_0 float32 (n,4)) with sum == 1.0!
    """
    keys = list(weight_dict.keys())
    k = len(keys)
    j_ids = np.array(keys, dtype=np.uint16)
    W = np.stack([np.maximum(np.asarray(weight_dict[idx], dtype=np.float32), 0.0) for idx in keys], axis=1)

    if k <= 4:
        joints = np.zeros((n, 4), dtype=np.uint16)
        weights = np.zeros((n, 4), dtype=np.float32)
        joints[:, :k] = j_ids[None, :]
        weights[:, :k] = W
    else:
        # Take top 4 joint influences per vertex
        order = np.argsort(-W, axis=1)[:, :4]
        rows = np.arange(n)[:, None]
        joints = j_ids[order]
        weights = W[rows, order]

    wsum = np.sum(weights, axis=1, keepdims=True)
    bad = (wsum[:, 0] <= 1e-7)
    if np.any(bad):
        joints[bad] = [J["hips"], 0, 0, 0]
        weights[bad] = [1.0, 0.0, 0.0, 0.0]
        wsum = np.sum(weights, axis=1, keepdims=True)

    weights = weights / wsum
    # Guarantee exact sum == 1.0 on dominant slot (zero glTF validator drift)
    weights[:, 0] = np.clip(1.0 - (weights[:, 1] + weights[:, 2] + weights[:, 3]), 0.0, 1.0)
    # Zero out joint index whenever weight == 0 for super clean glTF
    joints = np.where(weights > 1e-6, joints, np.uint16(0))
    return joints, weights


def skin_right_arm_verts(vx, vy, vz):
    n = len(vx)
    w_sh = np.zeros(n, dtype=np.float32)
    w_up = np.zeros(n, dtype=np.float32)
    w_fo = np.zeros(n, dtype=np.float32)
    w_ha = np.zeros(n, dtype=np.float32)
    w_fi = np.zeros(n, dtype=np.float32)

    # Smooth monotonic transition down the right arm: shoulder -> upper -> elbow -> wrist -> fingers!
    t_sh = smoothstep(1.31, 1.24, vy)
    t_el = smoothstep(1.135, 1.045, vy)
    t_wr = smoothstep(0.920, 0.875, vy)
    t_fi = smoothstep(0.775, 0.720, vy)

    w_sh = 1.0 - t_sh
    w_up = t_sh * (1.0 - t_el)
    w_fo = t_el * (1.0 - t_wr)
    w_ha = t_wr * (1.0 - t_fi)
    w_fi = t_fi
    return pack_skin_arrays(n, {
        J["shoulder_R"]: w_sh,
        J["upper_arm_R"]: w_up,
        J["forearm_R"]: w_fo,
        J["hand_R"]: w_ha,
        J["fingers_R"]: w_fi,
    })


def skin_left_arm_verts(vx, vy, vz):
    n = len(vx)
    d_up, _ = dist_to_segment3_vec(vx, vy, vz, (0.172, 1.300, 0.004), (0.318, 1.242, 0.024))
    d_fo, _ = dist_to_segment3_vec(vx, vy, vz, (0.318, 1.242, 0.024), (0.382, 1.490, 0.044))
    d_elb = np.sqrt((vx - 0.318) ** 2 + (vy - 1.242) ** 2 + (vz - 0.024) ** 2)

    # Upper vs forearm smooth blend around the 90-deg bent left elbow!
    is_fore = (d_fo < d_up).astype(np.float32)
    t_elb = smoothstep(1.235, 1.295, vy)
    in_elb = 1.0 - smoothstep(0.035, 0.068, d_elb)
    fore_share = is_fore * (1.0 - in_elb) + t_elb * in_elb

    # Shoulder blend at inner upper arm (vx < 0.19)
    t_sh = smoothstep(0.145, 0.195, vx)
    # Wrist blend at top of forearm (vy > 1.455)
    t_wr = smoothstep(1.455, 1.495, vy)

    w_sh = (1.0 - fore_share) * (1.0 - t_sh)
    w_up = (1.0 - fore_share) * t_sh
    w_fo = fore_share * (1.0 - t_wr)
    w_ha = fore_share * t_wr
    return pack_skin_arrays(n, {
        J["shoulder_L"]: w_sh,
        J["upper_arm_L"]: w_up,
        J["forearm_L"]: w_fo,
        J["hand_L"]: w_ha,
    })


def skin_leg_verts(vx, vy, vz, is_left):
    n = len(vx)
    j_th = J["thigh_L"] if is_left else J["thigh_R"]
    j_sh = J["shin_L"] if is_left else J["shin_R"]
    j_ft = J["foot_L"] if is_left else J["foot_R"]

    t_hip = smoothstep(0.885, 0.805, vy)
    t_kn  = smoothstep(0.535, 0.435, vy)
    t_an  = smoothstep(0.125, 0.062, vy)

    w_hi = 1.0 - t_hip
    w_th = t_hip * (1.0 - t_kn)
    w_sh = t_kn * (1.0 - t_an)
    w_ft = t_an
    return pack_skin_arrays(n, {
        J["hips"]: w_hi,
        j_th: w_th,
        j_sh: w_sh,
        j_ft: w_ft,
    })


def skin_torso_envelope(vx, vy, vz, include_arms=True):
    """Smooth spine-to-neck-to-shoulder skinning shared by Torso, Chest Linen, & Leather Baldric!"""
    n = len(vx)
    t_sp = smoothstep(0.935, 1.070, vy)
    t_ch = smoothstep(1.070, 1.225, vy)
    t_nk = smoothstep(1.360, 1.430, vy)

    w_hi = 1.0 - t_sp
    w_sp = t_sp * (1.0 - t_ch)
    w_ch = t_ch * (1.0 - t_nk)
    w_nk = t_nk

    if not include_arms:
        return pack_skin_arrays(n, {
            J["hips"]: w_hi, J["spine"]: w_sp, J["chest"]: w_ch, J["neck"]: w_nk,
        })

    # Smooth deltoid & upper-arm stub blending on torso shoulders (entire right/left arm stubs move 100% with arms!)
    r_arm_m = smoothstep(-0.118, -0.158, vx) * smoothstep(1.06, 1.15, vy)
    r_ua_frac = smoothstep(-0.140, -0.178, vx)
    l_arm_m = smoothstep(0.118, 0.158, vx) * smoothstep(1.16, 1.24, vy)
    l_ua_frac = smoothstep(0.145, 0.188, vx)

    arm_tot = np.clip(r_arm_m + l_arm_m, 0.0, 1.0)
    core_scale = 1.0 - arm_tot

    w_r_sh = r_arm_m * (1.0 - r_ua_frac)
    w_r_ua = r_arm_m * r_ua_frac
    w_l_sh = l_arm_m * (1.0 - l_ua_frac)
    w_l_ua = l_arm_m * l_ua_frac

    return pack_skin_arrays(n, {
        J["hips"]: w_hi * core_scale,
        J["spine"]: w_sp * core_scale,
        J["chest"]: w_ch * core_scale,
        J["neck"]: w_nk * core_scale,
        J["shoulder_R"]: w_r_sh,
        J["upper_arm_R"]: w_r_ua,
        J["shoulder_L"]: w_l_sh,
        J["upper_arm_L"]: w_l_ua,
    })


def compute_part_skin(part):
    name = part["name"]
    v = part["verts"]
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    n = len(v)

    # 1. Head & Living Throat Sac
    if name == "Frog_Head_Sculpted":
        t_head = smoothstep(1.385, 1.465, vy)
        # Front-lower vocal throat sac bulges organically on throat_sac bone!
        sac = smoothstep(1.525, 1.482, vy) * smoothstep(1.430, 1.468, vy) * smoothstep(0.025, 0.078, vz)
        w_nk = 1.0 - t_head
        w_sac = t_head * (0.82 * sac)
        w_hd = t_head * (1.0 - 0.82 * sac)
        return pack_skin_arrays(n, {J["neck"]: w_nk, J["head"]: w_hd, J["throat_sac"]: w_sac})

    if name == "Frog_Wet_Eyes":
        return pack_skin_arrays(n, {J["head"]: np.ones(n, dtype=np.float32)})

    # 2. Torso, Chest Linen, Baldric Sash
    if name in ("Frog_Torso_Tattoos", "Frog_Chest_Linen", "Frog_Leather_Baldric"):
        return skin_torso_envelope(vx, vy, vz, include_arms=(name != "Frog_Leather_Baldric"))

    # 3. Belt, Buckle, Silver Fur Tab, Gourds, Herb Pouch
    if name in ("Frog_Waist_Belt", "Frog_Belt_Buckle"):
        return pack_skin_arrays(n, {J["spine"]: np.ones(n, dtype=np.float32)})

    if name == "Frog_Fur_Tab":
        return pack_skin_arrays(n, {
            J["hips"]: np.full(n, 0.72, dtype=np.float32),
            J["spine"]: np.full(n, 0.28, dtype=np.float32),
        })

    if name == "Frog_Hip_Gourds":
        is_r = (vx < 0.0).astype(np.float32)
        return pack_skin_arrays(n, {J["acorns_R"]: is_r, J["herb_bag_L"]: 1.0 - is_r})

    if name == "Frog_Herb_Pouch":
        return pack_skin_arrays(n, {J["herb_bag_L"]: np.ones(n, dtype=np.float32)})

    # 4. Suede Skirt, Shadow Liner & Botanical Leaves
    # Upper belt tuck (>0.91) tracks belt/spine; front skirt (0.91->0.81) matches thigh weight 1:1 -> ZERO hip/knee poke-through!
    if name in ("Frog_Skirt_ShadowLiner", "Frog_Suede_Skirt", "Frog_Skirt_Leaves"):
        t_waist = smoothstep(0.912, 0.942, vy)
        is_back = smoothstep(-0.02, -0.07, vz)

        t_hem_f = smoothstep(0.915, 0.815, vy)
        t_hem_b = smoothstep(0.900, 0.560, vy)
        thigh_share = (1.0 - is_back) * (0.98 * t_hem_f) + is_back * (0.45 * t_hem_b)
        thigh_share *= (1.0 - t_waist)

        w_side_r = smoothstep(0.025, -0.035, vx)
        w_side_l = smoothstep(-0.025, 0.035, vx)
        snorm = np.maximum(w_side_r + w_side_l, 1e-6)
        w_tr = thigh_share * (w_side_r / snorm)
        w_tl = thigh_share * (w_side_l / snorm)
        w_sp = t_waist
        w_hi = np.maximum(0.0, 1.0 - w_sp - w_tr - w_tl)
        return pack_skin_arrays(n, {
            J["hips"]: w_hi, J["spine"]: w_sp, J["thigh_R"]: w_tr, J["thigh_L"]: w_tl,
        })

    # 5. Arms, Hands, Flush Limb Bandages, Legs & Webbed Feet
    if name == "Frog_Arm_Hand_R":
        return skin_right_arm_verts(vx, vy, vz)
    if name == "Frog_Arm_Hand_L":
        return skin_left_arm_verts(vx, vy, vz)
    if name == "Frog_Leg_Foot_R":
        return skin_leg_verts(vx, vy, vz, is_left=False)
    if name == "Frog_Leg_Foot_L":
        return skin_leg_verts(vx, vy, vz, is_left=True)

    if name == "Frog_Limb_Bandages":
        joints = np.zeros((n, 4), dtype=np.uint16)
        weights = np.zeros((n, 4), dtype=np.float32)
        m_ra = (vx < -0.15) & (vy > 0.60)
        m_la = (vx >  0.15) & (vy > 0.60)
        m_sh = (vy <= 0.60)
        if np.any(m_ra):
            joints[m_ra], weights[m_ra] = skin_right_arm_verts(vx[m_ra], vy[m_ra], vz[m_ra])
        if np.any(m_la):
            joints[m_la], weights[m_la] = skin_left_arm_verts(vx[m_la], vy[m_la], vz[m_la])
        if np.any(m_sh):
            joints[m_sh], weights[m_sh] = skin_leg_verts(vx[m_sh], vy[m_sh], vz[m_sh], is_left=False)
        return joints, weights

    # 6. Braided Staff, Cloth Wrap, Tattered Ribbons, Amber Crystal & Orbiting Motes!
    if name in ("Frog_Staff_Wood", "Frog_Staff_Wrap", "Frog_Staff_Crystal"):
        return pack_skin_arrays(n, {J["staff"]: np.ones(n, dtype=np.float32)})

    if name == "Frog_Staff_Ribbons":
        # Anchor top of ribbons solidly onto staff; smoothly bend into ribbon_1 (outer) & ribbon_2 (inner)!
        t_flow = smoothstep(0.995, 0.855, vy)
        outer_m = smoothstep(0.315, 0.275, vx)
        w_st = 1.0 - t_flow
        w_r1 = t_flow * outer_m
        w_r2 = t_flow * (1.0 - outer_m)
        return pack_skin_arrays(n, {J["staff"]: w_st, J["staff_ribbon_1"]: w_r1, J["staff_ribbon_2"]: w_r2})

    if name == "Frog_Crystal_Motes":
        return pack_skin_arrays(n, {J["crystal_motes"]: np.ones(n, dtype=np.float32)})

    return pack_skin_arrays(n, {J["hips"]: np.ones(n, dtype=np.float32)})


# ============================================================================
# 4 Built-In Frog Druid Animation Clips (Idle_Shaman, Walk_Stalk, Cast_Spell, Frog_Leap)
# ============================================================================

def build_animations(joints_meta):
    clips = []

    def sample_clip(name, duration, fps, eval_pose):
        steps = int(round(duration * fps))
        times = np.linspace(0.0, duration, steps + 1, dtype=np.float32)

        rot_keys = set()
        trans_keys = set()
        scale_keys = set()
        frames = []
        for i in range(steps + 1):
            pose = eval_pose(i / steps, float(times[i]))
            frames.append(pose)
            rot_keys.update(pose.get("rot", {}).keys())
            trans_keys.update(pose.get("trans", {}).keys())
            scale_keys.update(pose.get("scale", {}).keys())

        rot_tracks = {}
        for jname in sorted(rot_keys):
            j_idx = J[jname]
            arr = np.zeros((steps + 1, 4), dtype=np.float32)
            for i, pose in enumerate(frames):
                e = pose.get("rot", {}).get(jname, (0.0, 0.0, 0.0))
                q = quat_from_euler_xyz(e[0], e[1], e[2])
                if i > 0 and float(np.dot(arr[i - 1], q)) < 0.0:
                    q = -q
                arr[i] = q.astype(np.float32)
            rot_tracks[j_idx] = arr

        trans_tracks = {}
        for jname in sorted(trans_keys):
            j_idx = J[jname]
            base_t = np.array(joints_meta[j_idx]["translation"], dtype=np.float32)
            arr = np.zeros((steps + 1, 3), dtype=np.float32)
            for i, pose in enumerate(frames):
                dt = np.array(pose.get("trans", {}).get(jname, (0.0, 0.0, 0.0)), dtype=np.float32)
                arr[i] = base_t + dt
            trans_tracks[j_idx] = arr

        scale_tracks = {}
        for jname in sorted(scale_keys):
            j_idx = J[jname]
            arr = np.ones((steps + 1, 3), dtype=np.float32)
            for i, pose in enumerate(frames):
                s = pose.get("scale", {}).get(jname, (1.0, 1.0, 1.0))
                arr[i] = np.array(s, dtype=np.float32)
            scale_tracks[j_idx] = arr

        clips.append({
            "name": name,
            "times": times,
            "rot": rot_tracks,
            "trans": trans_tracks,
            "scale": scale_tracks,
        })

    # 1. Idle_Shaman (3.2s mystical breathing, vocal throat-sac pulse, fluttering ribbons, 360-deg ember orbit!)
    def idle_pose(u, _t):
        p = u * math.pi * 2.0
        breath = math.sin(p)
        throat_pulse = max(0.0, math.sin(p * 2.0))
        breeze = math.sin(p * 2.0 - 0.6)
        return {
            "trans": {
                "hips": (0.0, 0.008 * breath, 0.0),
                "crystal_motes": (0.0, 0.014 * math.sin(p * 2.0), 0.0),
            },
            "scale": {
                "throat_sac": (1.0 + 0.06 * throat_pulse, 1.0 + 0.08 * throat_pulse, 1.0 + 0.15 * throat_pulse),
            },
            "rot": {
                "spine":          (2.0 * breath, 2.0 * math.sin(p), 0.0),
                "chest":          (2.5 * breath, 2.5 * math.sin(p - 0.3), 0.0),
                "neck":           (-2.0 * breath, 5.0 * math.sin(p), 2.0 * math.cos(p)),
                "head":           (-2.0 * breath, 8.0 * math.sin(p - 0.2), 2.5 * math.cos(p)),
                "upper_arm_R":    (3.0 * breath, 0.0, -3.5 - 2.0 * breath),
                "forearm_R":      (-6.0 - 3.0 * breath, 0.0, 0.0),
                "fingers_R":      (10.0 + 8.0 * breath, 0.0, 0.0),
                "upper_arm_L":    (2.0 * breath, 0.0, 2.5 * breath),
                "forearm_L":      (-2.0 * breath, 0.0, -2.5 * breath),
                "staff":          (1.5 * breath, 0.0, -2.0 * breath),
                "staff_ribbon_1": (5.0 * breeze, 6.0 * math.cos(p), 10.0 * breeze),
                "staff_ribbon_2": (-4.0 * breeze, -5.0 * math.cos(p), 7.5 * math.sin(p * 2.0 - 1.1)),
                "crystal_motes":  (0.0, u * 360.0, 0.0),
                "acorns_R":       (-4.0 * breath, 0.0, 3.5 * math.cos(p)),
                "herb_bag_L":     (-3.5 * breath, 0.0, -3.5 * math.cos(p)),
            },
        }
    sample_clip("Idle_Shaman", 3.2, 24, idle_pose)

    # 2. Walk_Stalk (1.1s agile druid stride with planting staff & swaying suede/leaf skirt!)
    def walk_pose(u, _t):
        p = u * math.pi * 2.0
        s = math.sin(p)
        c = math.cos(p)
        bob = abs(s)
        return {
            "trans": {"hips": (0.015 * c, 0.028 * bob - 0.016, 0.0)},
            "rot": {
                "hips":           (4.0, 8.0 * s, 3.5 * c),
                "spine":          (5.0, -6.0 * s, -2.0 * c),
                "chest":          (3.0, -9.0 * s, -2.0 * c),
                "neck":           (-4.0, 5.0 * s, 0.0),
                "head":           (-3.0, 5.0 * s, 2.0 * c),
                "thigh_R":        (-28.0 * s, 0.0, 0.0),
                "shin_R":         (max(0.0, 34.0 * c) + 8.0, 0.0, 0.0),
                "foot_R":         (14.0 * s - 6.0, 0.0, 0.0),
                "thigh_L":        ( 28.0 * s, 0.0, 0.0),
                "shin_L":         (max(0.0, -34.0 * c) + 8.0, 0.0, 0.0),
                "foot_L":         (-14.0 * s - 6.0, 0.0, 0.0),
                "upper_arm_R":    (26.0 * s, 0.0, -6.0),
                "forearm_R":      (-18.0 - 14.0 * max(0.0, -s), 0.0, 0.0),
                "fingers_R":      (14.0, 0.0, 0.0),
                "upper_arm_L":    (-14.0 * s, -8.0 * s, 6.0 * c),
                "forearm_L":      (8.0 * s, 0.0, -4.0 * c),
                "staff":          (12.0 * s, 0.0, -4.0 * c),
                "staff_ribbon_1": (16.0 * bob + 6.0 * s, 0.0, 14.0 * c),
                "staff_ribbon_2": (14.0 * bob - 5.0 * s, 0.0, 12.0 * math.sin(p - 0.7)),
                "crystal_motes":  (0.0, u * 360.0, 0.0),
                "acorns_R":       (-16.0 * bob, 0.0, 10.0 * s),
                "herb_bag_L":     (-14.0 * bob, 0.0, -10.0 * s),
            },
        }
    sample_clip("Walk_Stalk", 1.1, 30, walk_pose)

    # 3. Cast_Spell (2.4s shamanic incantation — raises glowing amber staff skyward with swirling embers!)
    def cast_pose(u, _t):
        t_s = float(smoothstep(0.08, 0.88, np.array(u)))
        lift = math.sin(t_s * math.pi)
        pulse = math.sin(u * math.pi * 8.0) * lift
        return {
            "trans": {
                "hips": (0.0, 0.025 * lift, 0.0),
                "crystal_motes": (0.0, 0.032 * lift, 0.0),
            },
            "scale": {
                "throat_sac": (1.0 + 0.09 * abs(pulse), 1.0 + 0.12 * abs(pulse), 1.0 + 0.22 * abs(pulse)),
                "crystal_motes": (1.0 + 0.22 * lift, 1.0 + 0.22 * lift, 1.0 + 0.22 * lift),
            },
            "rot": {
                "spine":          (-8.0 * lift, -10.0 * lift, -4.0 * lift),
                "chest":          (-10.0 * lift, -14.0 * lift, -6.0 * lift),
                "neck":           (-8.0 * lift, 10.0 * lift, 0.0),
                "head":           (-14.0 * lift, 10.0 * lift, 4.0 * pulse),
                "shoulder_L":     (0.0, 0.0, 14.0 * lift),
                "upper_arm_L":    (-14.0 * lift, -10.0 * lift, 22.0 * lift),
                "forearm_L":      (-10.0 * lift, 0.0, -8.0 * lift),
                "hand_L":         (0.0, 0.0, -6.0 * lift),
                "staff":          (8.0 * lift, 0.0, 6.0 * lift + 3.5 * pulse),
                "upper_arm_R":    (-28.0 * lift, 14.0 * lift, -24.0 * lift),
                "forearm_R":      (-42.0 * lift, 0.0, 10.0 * lift),
                "fingers_R":      (22.0 * lift + 12.0 * pulse, 0.0, 0.0),
                "staff_ribbon_1": (24.0 * lift, 12.0 * pulse, 28.0 * lift + 10.0 * pulse),
                "staff_ribbon_2": (20.0 * lift, -12.0 * pulse, 24.0 * lift - 10.0 * pulse),
                "crystal_motes":  (15.0 * lift, u * 720.0, 0.0),
                "acorns_R":       (-14.0 * lift, 0.0, 8.0 * pulse),
                "herb_bag_L":     (-12.0 * lift, 0.0, -8.0 * pulse),
            },
        }
    sample_clip("Cast_Spell", 2.4, 30, cast_pose)

    # 4. Frog_Leap (1.5s deep springy amphibian crouch -> explosive hop -> agile landing!)
    def leap_pose(u, _t):
        crouch, air, land = 0.0, 0.0, 0.0
        if u < 0.26:
            crouch = math.sin((u / 0.26) * math.pi * 0.5)
        elif u < 0.72:
            t = (u - 0.26) / 0.46
            air = math.sin(t * math.pi)
            crouch = max(0.0, 1.0 - t * 4.5)
        else:
            t = (u - 0.72) / 0.28
            land = math.sin(t * math.pi) * (1.0 - 0.35 * t)
        squat = crouch + 0.85 * land
        return {
            "trans": {"hips": (0.0, -0.22 * squat + 0.36 * air, 0.0)},
            "rot": {
                "hips":           (16.0 * squat - 10.0 * air, 0.0, 0.0),
                "spine":          (18.0 * squat - 12.0 * air, 0.0, 0.0),
                "chest":          (14.0 * squat - 10.0 * air, 0.0, 0.0),
                "head":           (-22.0 * squat + 8.0 * air, 0.0, 0.0),
                "thigh_R":        (-58.0 * squat - 22.0 * air, 0.0, -10.0 * squat),
                "shin_R":         ( 84.0 * squat + 46.0 * air, 0.0, 0.0),
                "foot_R":         (-28.0 * squat + 26.0 * air, 0.0, 0.0),
                "thigh_L":        (-58.0 * squat - 22.0 * air, 0.0,  10.0 * squat),
                "shin_L":         ( 84.0 * squat + 46.0 * air, 0.0, 0.0),
                "foot_L":         (-28.0 * squat + 26.0 * air, 0.0, 0.0),
                "upper_arm_R":    ( 38.0 * squat - 55.0 * air, 0.0, -18.0 * squat - 35.0 * air),
                "forearm_R":      (-42.0 * squat - 24.0 * air, 0.0, 0.0),
                "upper_arm_L":    ( 18.0 * squat - 24.0 * air, 0.0,  18.0 * air),
                "staff":          (-18.0 * squat + 22.0 * air, 0.0, -12.0 * air),
                "staff_ribbon_1": (-24.0 * air + 28.0 * land, 0.0, 26.0 * air),
                "staff_ribbon_2": (-20.0 * air + 24.0 * land, 0.0, 22.0 * air),
                "crystal_motes":  (0.0, u * 360.0, 0.0),
                "acorns_R":       (-28.0 * air + 24.0 * land, 0.0, 0.0),
                "herb_bag_L":     (-26.0 * air + 22.0 * land, 0.0, 0.0),
            },
        }
    sample_clip("Frog_Leap", 1.5, 30, leap_pose)

    return clips


def main():
    print("Building all sculpted & PBR-textured Frog Druid parts...")
    parts = []
    parts.extend(build_frog_head_and_eyes())
    parts.extend(build_body_and_limbs())
    parts.extend(build_clothes_and_gear())
    parts.extend(build_skirt_and_leaves())
    parts.extend(build_staff_and_crystal())

    joints_def, ibms, joints_meta = build_skeleton()
    animations = build_animations(joints_meta)

    total_v = 0
    total_t = 0
    bad_weights = 0
    bad_joints = 0
    nan_count = 0

    for p in parts:
        j_arr, w_arr = compute_part_skin(p)
        p["joints"] = j_arr
        p["weights"] = w_arr

        # Strict glTF 2.0 vertex integrity verification!
        v = p["verts"]
        nan_count += int(np.isnan(v).sum() + np.isnan(p["normals"]).sum() + np.isnan(w_arr).sum())
        wsum = np.sum(w_arr, axis=1)
        bad_weights += int(np.sum(np.abs(wsum - 1.0) > 1e-3))
        bad_joints += int(np.sum(j_arr >= len(JOINT_SPECS)))

        total_v += len(v)
        total_t += len(p["faces"])
        print(f"  Skinned {p['name']:24s} | V={len(v):6d} | T={len(p['faces']):6d}")

    out_path = Path(__file__).resolve().parent.parent / "frog_druid_rigged.glb"
    n_bytes = write_textured_glb(
        out_path,
        parts,
        joints=joints_def,
        inverse_bind_matrices=ibms,
        animations=animations,
    )
    print(f"\nWrote {out_path}")
    print(
        f"  Size: {n_bytes / (1024 * 1024):.2f} MB | Meshes: {len(parts)} | "
        f"Bones: {len(JOINT_SPECS)} | Clips: {len(animations)} | V={total_v} | T={total_t}"
    )
    print(f"  Integrity: nanCount={nan_count}, badWeights={bad_weights}, badJoints={bad_joints}")
    assert nan_count == 0 and bad_weights == 0 and bad_joints == 0, "glTF integrity check failed!"


if __name__ == "__main__":
    main()
