"""
PARTS 2 & 3: Sculpted Amphibian Torso with Seamless Painted Druidic Spiral Tattoos,
Slender Arms, Detailed 3-Fingered Right Hand (knuckles, webbing, tapered golden pads),
Staff-Gripping Left Hand, Slender Legs, and Large Splayed Webbed Frog Feet with
Bony Inner Ankle Spurs & Flat-Bottomed Golden Suction Toe Pads.
"""

import math
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates

from core import (
    clamp,
    smoothstep,
    smin,
    smax,
    sd_sphere,
    sd_ellipsoid,
    sd_capsule,
    extract_sdf_mesh,
    fbm_2d,
    height_to_normal_png,
    write_textured_glb,
)
from pixel_art import (
    PALETTE_SKIN_BODY,
    make_pixel_normal_png,
    split_uv_seam,
    bake_srgb_verts_to_pixel_texture,
    build_split_atlas_uv,
    bake_dual_island_pixel_texture,
)


def make_body_skin_normal(size=512, tw=128, th=128):
    n1 = fbm_2d(size, size, octaves=5, seed=91, tileable=True)
    n2 = fbm_2d(size, size, octaves=4, seed=241, tileable=True)
    return make_pixel_normal_png(0.65 * n1 + 0.35 * n2, tw, th, strength=0.40)


def sample_sdf_tri(d_grid, pts, bmin, bmax):
    nx, ny, nz = d_grid.shape
    gx = (pts[:, 0] - bmin[0]) / (bmax[0] - bmin[0]) * (nx - 1)
    gy = (pts[:, 1] - bmin[1]) / (bmax[1] - bmin[1]) * (ny - 1)
    gz = (pts[:, 2] - bmin[2]) / (bmax[2] - bmin[2]) * (nz - 1)
    return map_coordinates(d_grid, [gx, gy, gz], order=1, mode="nearest")


def paint_curve_2d(verts, srgb, roi_mask, curve_pts, radius_inner, radius_outer, ink_col, strength=0.88):
    if not np.any(roi_mask):
        return
    p2 = verts[roi_mask][:, [0, 1]]
    c = np.asarray(curve_pts, dtype=np.float32)
    diff = p2[:, None, :] - c[None, :, :]
    min_d = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))
    alpha = (1.0 - smoothstep(radius_inner, radius_outer, min_d)) * strength
    srgb[roi_mask] = srgb[roi_mask] * (1.0 - alpha[:, None]) + ink_col * alpha[:, None]


def spiral_pts(cx, cy, r_max, turns, start_ang, ccw=True, n=90):
    pts = []
    sgn = 1.0 if ccw else -1.0
    for k in range(n):
        t = k / (n - 1)
        th = start_ang + sgn * turns * 2.0 * math.pi * t
        r = r_max * (1.0 - 0.85 * t)
        pts.append((cx + r * math.cos(th), cy + r * math.sin(th)))
    return pts


# ============================================================================
# A. TORSO + SHOULDERS + SEAMLESS PAINTED DRUIDIC TATTOOS (ref_chest_wraps.png)
# ============================================================================

def eval_torso_sdf(X, Y, Z):
    """Exact SDF of the Frog Druid's torso/neck/shoulders so cloth & leather wraps conform with 0mm error!"""
    aX = np.abs(X)
    d_chest = sd_ellipsoid(X, Y, Z, 0.0, 1.245, 0.002, 0.128, 0.145, 0.088)
    d_waist = sd_capsule(X, Y, Z, (0.0, 0.940, 0.0), (0.0, 1.180, 0.0), 0.095, 0.108)
    d_body = smin(d_chest, d_waist, k=0.048)

    d_hips = sd_ellipsoid(X, Y, Z, 0.0, 0.905, 0.000, 0.088, 0.068, 0.066)
    d_body = smin(d_body, d_hips, k=0.030)

    d_neck = sd_capsule(X, Y, Z, (0.0, 1.320, -0.004), (0.0, 1.435, -0.004), 0.068, 0.056)
    d_body = smin(d_body, d_neck, k=0.038)

    d_clav = sd_capsule(aX, Y, Z, (0.015, 1.356, 0.052), (0.140, 1.338, 0.016), 0.013, 0.011)
    d_body = smin(d_body, d_clav, k=0.024)

    d_sh_r = sd_ellipsoid(X, Y, Z, -0.146, 1.304, 0.000, 0.048, 0.040, 0.044)
    d_sh_l = sd_ellipsoid(X, Y, Z,  0.152, 1.310, 0.002, 0.052, 0.040, 0.044)
    d_body = smin(d_body, d_sh_r, k=0.045)
    d_body = smin(d_body, d_sh_l, k=0.045)

    d_ub_r = sd_capsule(X, Y, Z, (-0.148, 1.298, 0.000), (-0.215, 1.155, 0.002), 0.036, 0.033)
    d_ub_l = sd_capsule(X, Y, Z, ( 0.150, 1.306, 0.002), ( 0.235, 1.275, 0.012), 0.038, 0.034)
    d_body = smin(d_body, d_ub_r, k=0.035)
    d_body = smin(d_body, d_ub_l, k=0.035)

    d_spine_groove = sd_capsule(X, Y, Z, (0.0, 0.96, -0.095), (0.0, 1.34, -0.095), 0.018, 0.016)
    d_body = smax(d_body, -d_spine_groove, k=0.015)
    return d_body


def build_torso_and_tattoos():
    bmin = np.array([-0.245, 0.820, -0.115], dtype=np.float32)
    bmax = np.array([ 0.245, 1.430,  0.115], dtype=np.float32)
    nx, ny, nz = 104, 128, 60
    xs = np.linspace(bmin[0], bmax[0], nx, dtype=np.float32)
    ys = np.linspace(bmin[1], bmax[1], ny, dtype=np.float32)
    zs = np.linspace(bmin[2], bmax[2], nz, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    d_body = eval_torso_sdf(X, Y, Z)

    verts, normals, faces = extract_sdf_mesh(d_body, bmin, bmax, smooth_iters=10, taubin_lam=0.45, taubin_mu=-0.465)
    vx, vy, vz = verts[:, 0], verts[:, 1], verts[:, 2]

    ao1 = np.clip(sample_sdf_tri(d_body, verts + normals * 0.007, bmin, bmax) / 0.007, 0.0, 1.0)
    ao2 = np.clip(sample_sdf_tri(d_body, verts + normals * 0.018, bmin, bmax) / 0.018, 0.0, 1.0)
    ao = 0.58 + 0.42 * (0.55 * ao1 + 0.45 * ao2)

    mottle = 0.5 + 0.25 * np.sin(vx * 48 + vy * 38 + vz * 42) + 0.15 * np.cos(vx * 96 - vy * 76 + vz * 72)

    teal = np.array([0.35, 0.64, 0.52], dtype=np.float32)
    teal_dk = np.array([0.23, 0.48, 0.39], dtype=np.float32)
    cream = np.array([0.86, 0.79, 0.57], dtype=np.float32)
    gold_warm = np.array([0.88, 0.80, 0.52], dtype=np.float32)
    ink = np.array([0.10, 0.13, 0.11], dtype=np.float32)

    srgb = teal * (1.0 - 0.25 * mottle[:, None]) + teal_dk * (0.25 * mottle[:, None])

    # Seamless painterly cream front throat/chest blending out onto left collarbone & top of left shoulder (ref_chest_wraps.png!)
    front_mask = smoothstep(-0.015, 0.045, vz)
    chest_cream = front_mask * smoothstep(0.145, 0.055, np.abs(vx - 0.02)) * smoothstep(1.02, 1.24, vy)
    # Warm golden-cream highlight sweeping onto left upper shoulder where spiral tattoo sits!
    sh_cream = front_mask * smoothstep(1.295, 1.345, vy) * smoothstep(0.06, 0.15, vx) * smoothstep(0.22, 0.16, vx)
    cream_mix = clamp(np.maximum(chest_cream, sh_cream * 0.88) + (mottle - 0.5) * 0.12, 0.0, 1.0)
    srgb = srgb * (1.0 - cream_mix[:, None]) + cream * cream_mix[:, None]
    srgb = srgb * (1.0 - (sh_cream * 0.35)[:, None]) + gold_warm * (sh_cream * 0.35)[:, None]

    # --- PAINT CRISP, BOLD, CLEANLY SPACED DRUIDIC SPIRAL TATTOOS FROM ref_chest_wraps.png! ---
    front_roi = vz > 0.015

    # Smooth flowing calligraphic vine curving across upper left pectoral + 3 connected swirls (ref_chest_wraps.png!)
    vine_main = [
        (0.022 + 0.102 * (k / 79.0), 1.312 + 0.044 * math.sin((k / 79.0) * math.pi * 0.65) + 0.012 * (k / 79.0))
        for k in range(80)
    ]
    sp_top   = spiral_pts(0.056, 1.366, 0.021, 1.45, start_ang=-1.35, ccw=True)
    sp_twin1 = spiral_pts(0.036, 1.298, 0.022, 1.55, start_ang=1.35, ccw=False)
    sp_twin2 = spiral_pts(0.088, 1.294, 0.021, 1.50, start_ang=1.85, ccw=False)
    # Large Left Shoulder / Deltoid Double-Spiral
    sp_sh_L  = spiral_pts(0.158, 1.318, 0.032, 1.95, start_ang=1.2, ccw=True)
    # Right Bicep Spiral Tattoo
    sp_bic_R = spiral_pts(-0.184, 1.198, 0.024, 1.65, start_ang=0.5, ccw=False)

    for pts, r0, r1 in [
        (vine_main, 0.0034, 0.0056),
        (sp_top,    0.0030, 0.0050),
        (sp_twin1,  0.0030, 0.0052),
        (sp_twin2,  0.0030, 0.0050),
        (sp_sh_L,   0.0034, 0.0056),
        (sp_bic_R,  0.0032, 0.0054),
    ]:
        paint_curve_2d(verts, srgb, front_roi, pts, r0, r1, ink, strength=0.96)

    # Hand-inked 2D collar/sternum/armpit sketch hatching lines from ref_chest_wraps.png!
    sternum_line = [(-0.004, 1.245 + 0.052 * (k / 19.0)) for k in range(20)]
    clav_l = [(0.082 + 0.058 * (k / 15.0), 1.356 - 0.010 * (k / 15.0)) for k in range(16)]
    armpit_l = [(0.118 + 0.072 * (k / 19.0), 1.248 + 0.024 * (k / 19.0)) for k in range(20)]
    sh_hatch1 = [(0.192 + 0.022 * (k / 9.0), 1.300 - 0.020 * (k / 9.0)) for k in range(10)]
    sh_hatch2 = [(0.198 + 0.020 * (k / 9.0), 1.290 - 0.018 * (k / 9.0)) for k in range(10)]
    for h_pts, stg in [(sternum_line, 0.86), (clav_l, 0.72), (armpit_l, 0.84), (sh_hatch1, 0.75), (sh_hatch2, 0.70)]:
        paint_curve_2d(verts, srgb, front_roi, h_pts, 0.0020, 0.0038, ink, strength=stg)

    srgb = np.clip(srgb * ao[:, None], 0.0, 1.0)

    # Dual-Island Front/Back Arc-Expanded Planar UV so chest tattoos AND horizontal deltoids/shoulders
    # render with 100% crisp, uniform square pixels and ZERO cylindrical shoulder smearing!
    def torso_island_uv(p, u0, u_span):
        flank = np.clip(1.0 - np.abs(p[:, 2]) / 0.085, 0.0, 1.0) * smoothstep(0.18, 0.08, np.abs(p[:, 0]))
        x_unroll = p[:, 0] + np.sign(p[:, 0]) * 0.020 * flank
        u = u0 + u_span * np.clip((x_unroll - (bmin[0] - 0.008)) / ((bmax[0] - bmin[0]) + 0.016), 0.0, 1.0)
        v = 0.02 + 0.96 * (1.0 - np.clip((p[:, 1] - bmin[1]) / (bmax[1] - bmin[1]), 0.0, 1.0))
        return np.stack([u, v], axis=1)

    verts, normals, uvs, faces, srgb = build_split_atlas_uv(
        verts, normals, faces, srgb,
        island_mask_fn=lambda _c, tn: tn[:, 2] < 0.0,
        uv_island0_fn=lambda p: torso_island_uv(p, 0.02, 0.46),
        uv_island1_fn=lambda p: torso_island_uv(p, 0.52, 0.46),
    )
    torso_png = bake_dual_island_pixel_texture(
        uvs, srgb, tex_w=224, tex_h=128, palette_rgb=PALETTE_SKIN_BODY,
        dither_strength=0.11, ink_preserve=0.86, ink_thresh=0.22,
    )
    return {
        "name": "Frog_Torso_Tattoos",
        "verts": verts,
        "normals": normals,
        "uvs": uvs,
        "faces": faces,
        "material": {
            "name": "frog_body_skin",
            "pixelArt": True,
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.85,
            "baseColorPng": torso_png,
            "normalPng": make_body_skin_normal(512, 224, 128),
            "normalScale": 0.25,
        },
    }


# ============================================================================
# B. RIGHT ARM & ARTICULATED 3-FINGERED FROG HAND WITH TAPERED GOLDEN PADS
#    (Matches ref_hands_arms.png: 1 inward thumb + 2 graceful curved fingers!)
# ============================================================================

def build_right_arm_and_hand():
    bmin = np.array([-0.355, 0.600, -0.055], dtype=np.float32)
    bmax = np.array([-0.150, 1.240,  0.075], dtype=np.float32)
    nx, ny, nz = 78, 172, 56
    xs = np.linspace(bmin[0], bmax[0], nx, dtype=np.float32)
    ys = np.linspace(bmin[1], bmax[1], ny, dtype=np.float32)
    zs = np.linspace(bmin[2], bmax[2], nz, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    # Clean sleek tapering sinewy arm (small k so elbow never bloats!)
    d_up = sd_capsule(X, Y, Z, (-0.188, 1.225, 0.000), (-0.232, 1.088, 0.004), 0.032, 0.026)
    d_fo = sd_capsule(X, Y, Z, (-0.232, 1.088, 0.004), (-0.285, 0.892, 0.012), 0.026, 0.019)
    d = smin(d_up, d_fo, k=0.014)

    # Flat sleek organic amphibian palm (NO puffy dome on back of wrist/hand!)
    d_palm = sd_ellipsoid(X, Y, Z, -0.296, 0.818, 0.015, 0.028, 0.044, 0.0115)
    d_wrist_bridge = sd_capsule(X, Y, Z, (-0.285, 0.892, 0.012), (-0.295, 0.828, 0.015), 0.0185, 0.019)
    d = smin(d, d_wrist_bridge, k=0.012)
    d = smin(d, d_palm, k=0.014)

    # --- EXACT 3 ARTICULATED FINGERS WITH SLEEK TAPERED GOLDEN TIPS (ref_hands_arms.png!) ---
    # 1. Inner Thumb (hooks gracefully inward-downward toward thigh!)
    t0 = (-0.274, 0.818, 0.018)
    t1 = (-0.254, 0.778, 0.025)
    t_tip = (-0.252, 0.724, 0.028)
    d_th = smin(sd_capsule(X, Y, Z, t0, t1, 0.0110, 0.0096), sd_capsule(X, Y, Z, t1, t_tip, 0.0096, 0.0074), k=0.006)
    d_th = smin(d_th, sd_ellipsoid(X, Y, Z, t_tip[0], t_tip[1] - 0.006, t_tip[2], 0.0082, 0.0135, 0.0074), k=0.006)
    d = smin(d, d_th, k=0.010)

    # 2. Front-Outer Long Finger (Index — continuous sleek finger tapering into pointed golden tip!)
    f1_0 = (-0.292, 0.784, 0.016)
    f1_1 = (-0.304, 0.724, 0.021)
    f1_tip = (-0.286, 0.654, 0.024)
    d_f1 = smin(sd_capsule(X, Y, Z, f1_0, f1_1, 0.0112, 0.0098), sd_capsule(X, Y, Z, f1_1, f1_tip, 0.0098, 0.0076), k=0.007)
    d_f1 = smin(d_f1, sd_ellipsoid(X, Y, Z, f1_tip[0] + 0.002, f1_tip[1] - 0.007, f1_tip[2], 0.0088, 0.0155, 0.0078), k=0.007)
    d = smin(d, d_f1, k=0.010)

    # 3. Rear-Outer Long Finger (Middle — curving gracefully inward beside index, sleek tapered golden tip!)
    f2_0 = (-0.310, 0.788, 0.009)
    f2_1 = (-0.324, 0.722, 0.011)
    f2_tip = (-0.308, 0.646, 0.014)
    d_f2 = smin(sd_capsule(X, Y, Z, f2_0, f2_1, 0.0112, 0.0098), sd_capsule(X, Y, Z, f2_1, f2_tip, 0.0098, 0.0076), k=0.007)
    d_f2 = smin(d_f2, sd_ellipsoid(X, Y, Z, f2_tip[0] + 0.002, f2_tip[1] - 0.007, f2_tip[2], 0.0090, 0.0160, 0.0080), k=0.007)
    d = smin(d, d_f2, k=0.010)

    # Delicate interdigital palm-base webbing between thumb/index and index/middle
    d_web1 = sd_ellipsoid(X, Y, Z, -0.278, 0.780, 0.024, 0.022, 0.020, 0.006)
    d_web2 = sd_ellipsoid(X, Y, Z, -0.308, 0.764, 0.014, 0.018, 0.022, 0.006)
    d = smin(d, d_web1, k=0.010)
    d = smin(d, d_web2, k=0.010)

    verts, normals, faces = extract_sdf_mesh(d, bmin, bmax, smooth_iters=10, taubin_lam=0.45, taubin_mu=-0.465)
    vx, vy, vz = verts[:, 0], verts[:, 1], verts[:, 2]
    uvs = np.stack([(np.arctan2(vx + 0.28, vz) / (2.0 * np.pi) + 0.5) * 2.0, (vy - bmin[1]) / (bmax[1] - bmin[1]) * 3.0], axis=1).astype(np.float32)

    ao1 = np.clip(sample_sdf_tri(d, verts + normals * 0.004, bmin, bmax) / 0.004, 0.0, 1.0)
    ao2 = np.clip(sample_sdf_tri(d, verts + normals * 0.012, bmin, bmax) / 0.012, 0.0, 1.0)
    ao = 0.55 + 0.45 * (0.55 * ao1 + 0.45 * ao2)

    teal = np.array([0.35, 0.64, 0.53], dtype=np.float32)
    teal_dk = np.array([0.23, 0.47, 0.39], dtype=np.float32)
    gold_pad = np.array([0.92, 0.79, 0.33], dtype=np.float32)

    mottle = 0.5 + 0.25 * np.sin(vx * 70 + vy * 55 + vz * 65) + 0.15 * np.cos(vx * 130 - vy * 110)
    srgb = teal * (1.0 - 0.22 * mottle[:, None]) + teal_dk * (0.22 * mottle[:, None])

    # Seamless organic teal-to-golden fingertip pad shading + crisp 2D comic ink hairline border (ref_hands_arms.png!)
    d_tip1 = np.sqrt((vx - t_tip[0]) ** 2 + ((vy - t_tip[1]) * 0.72) ** 2 + (vz - t_tip[2]) ** 2)
    d_tip2 = np.sqrt((vx - f1_tip[0]) ** 2 + ((vy - f1_tip[1]) * 0.68) ** 2 + (vz - f1_tip[2]) ** 2)
    d_tip3 = np.sqrt((vx - f2_tip[0]) ** 2 + ((vy - f2_tip[1]) * 0.65) ** 2 + (vz - f2_tip[2]) ** 2)
    d_tip_min = np.minimum(d_tip1, np.minimum(d_tip2, d_tip3))
    pad_mask = 1.0 - smoothstep(0.015, 0.023, d_tip_min)
    pad_ink = smoothstep(0.016, 0.0195, d_tip_min) * (1.0 - smoothstep(0.0195, 0.024, d_tip_min))
    ink_col = np.array([0.07, 0.09, 0.08], dtype=np.float32)
    srgb = srgb * (1.0 - pad_mask[:, None]) + gold_pad * pad_mask[:, None]
    srgb = srgb * (1.0 - pad_ink[:, None] * 0.78) + ink_col * (pad_ink[:, None] * 0.78)

    # Subtle knuckle & palm crease darkening + crisp dual-planar Front/Back 112x128 pixel-art sprite atlas!
    srgb = np.clip(srgb * ao[:, None], 0.0, 1.0)

    def arm_r_front_uv(p):
        u = 0.03 + 0.44 * np.clip((p[:, 0] - bmin[0]) / (bmax[0] - bmin[0]), 0.0, 1.0)
        v = 0.02 + 0.96 * (1.0 - np.clip((p[:, 1] - bmin[1]) / (bmax[1] - bmin[1]), 0.0, 1.0))
        return np.stack([u, v], axis=1)

    def arm_r_back_uv(p):
        u = 0.53 + 0.44 * np.clip((p[:, 0] - bmin[0]) / (bmax[0] - bmin[0]), 0.0, 1.0)
        v = 0.02 + 0.96 * (1.0 - np.clip((p[:, 1] - bmin[1]) / (bmax[1] - bmin[1]), 0.0, 1.0))
        return np.stack([u, v], axis=1)

    verts, normals, uvs, faces, srgb = build_split_atlas_uv(
        verts, normals, faces, srgb,
        island_mask_fn=lambda _c, tn: tn[:, 2] < 0.0,
        uv_island0_fn=arm_r_front_uv,
        uv_island1_fn=arm_r_back_uv,
    )
    arm_r_png = bake_dual_island_pixel_texture(
        uvs, srgb, tex_w=112, tex_h=128, palette_rgb=PALETTE_SKIN_BODY,
        dither_strength=0.11, ink_preserve=0.80, ink_thresh=0.22,
    )

    return {
        "name": "Frog_Arm_Hand_R",
        "verts": verts,
        "normals": normals,
        "uvs": uvs,
        "faces": faces,
        "material": {
            "name": "frog_limb_skin_r",
            "pixelArt": True,
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.84,
            "baseColorPng": arm_r_png,
            "normalPng": make_body_skin_normal(512, 112, 128),
            "normalScale": 0.24,
        },
    }


# ============================================================================
# C. LEFT RAISED ARM & STAFF-GRIPPING AMPHIBIAN HAND (ref_staff_top.png!)
# ============================================================================

def build_left_arm_and_hand():
    bmin = np.array([0.165, 1.185, -0.025], dtype=np.float32)
    bmax = np.array([0.435, 1.635,  0.115], dtype=np.float32)
    nx, ny, nz = 92, 148, 56
    xs = np.linspace(bmin[0], bmax[0], nx, dtype=np.float32)
    ys = np.linspace(bmin[1], bmax[1], ny, dtype=np.float32)
    zs = np.linspace(bmin[2], bmax[2], nz, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    # Upper arm extending out to elbow (0.318, 1.242, 0.024) -> forearm rising to wrist (0.382, 1.488, 0.044)
    d_up = sd_capsule(X, Y, Z, (0.180, 1.300, 0.005), (0.318, 1.242, 0.024), 0.036, 0.031)
    d_el = sd_sphere(X, Y, Z, 0.318, 1.240, 0.022, 0.032)
    d_fo = sd_capsule(X, Y, Z, (0.318, 1.242, 0.024), (0.382, 1.490, 0.044), 0.031, 0.022)
    d = smin(smin(d_up, d_el, k=0.018), d_fo, k=0.018)

    # Expressive long slender palm wrapping right behind/outside the gnarled staff neck (x=0.336, y=1.540, z=0.048)!
    d_palm = sd_capsule(X, Y, Z, (0.382, 1.490, 0.044), (0.362, 1.568, 0.052), 0.024, 0.027)
    d_palm_flat = sd_ellipsoid(X, Y, Z, 0.372, 1.535, 0.048, 0.022, 0.048, 0.026)
    d = smin(d, smin(d_palm, d_palm_flat, k=0.014), k=0.016)

    # 3 Slender Articulated Frog Fingers + Thumb curling snugly AROUND the staff wood (x=0.336, z=0.048)!
    # Thumb hooks up-front along upper wood curve (matching ref_staff_top.png!)
    lt_pts = [(0.354, 1.555, 0.024), (0.326, 1.584, 0.028), (0.314, 1.594, 0.048)]
    d_th = smin(sd_capsule(X, Y, Z, lt_pts[0], lt_pts[1], 0.010, 0.009), sd_capsule(X, Y, Z, lt_pts[1], lt_pts[2], 0.009, 0.0085), k=0.004)
    d_th = smin(d_th, sd_sphere(X, Y, Z, *lt_pts[2], 0.0105), k=0.005)
    d = smin(d, d_th, k=0.009)

    # Index, Middle, & Ring fingers wrapping cleanly across FRONT of staff!
    lf_tips = []
    for y_off, z_bulge, r_f in [(0.028, 0.080, 0.0098), (0.002, 0.082, 0.0102), (-0.022, 0.078, 0.0092)]:
        p0 = (0.364, 1.542 + y_off, 0.066)
        p1 = (0.336, 1.546 + y_off, z_bulge)
        p2 = (0.312, 1.532 + y_off, 0.064)
        df = smin(sd_capsule(X, Y, Z, p0, p1, r_f, r_f * 0.9), sd_capsule(X, Y, Z, p1, p2, r_f * 0.9, r_f * 0.8), k=0.004)
        df = smin(df, sd_sphere(X, Y, Z, *p2, r_f * 1.1), k=0.004)
        d = smin(d, df, k=0.008)
        lf_tips.append(p2)
    lf_tips.append(lt_pts[2])

    verts, normals, faces = extract_sdf_mesh(d, bmin, bmax, smooth_iters=10, taubin_lam=0.45, taubin_mu=-0.465)
    vx, vy, vz = verts[:, 0], verts[:, 1], verts[:, 2]
    uvs = np.stack([(np.arctan2(vx - 0.34, vz) / (2.0 * np.pi) + 0.5) * 2.0, (vy - bmin[1]) / (bmax[1] - bmin[1]) * 3.0], axis=1).astype(np.float32)

    ao1 = np.clip(sample_sdf_tri(d, verts + normals * 0.004, bmin, bmax) / 0.004, 0.0, 1.0)
    ao2 = np.clip(sample_sdf_tri(d, verts + normals * 0.012, bmin, bmax) / 0.012, 0.0, 1.0)
    ao = 0.55 + 0.45 * (0.55 * ao1 + 0.45 * ao2)

    teal = np.array([0.36, 0.64, 0.52], dtype=np.float32)
    hand_warm = np.array([0.70, 0.78, 0.52], dtype=np.float32)  # Sunlit chartreuse-yellow glow near amber crystal (ref_staff_top.png!)
    gold_pad = np.array([0.92, 0.79, 0.33], dtype=np.float32)

    warm_mix = smoothstep(1.46, 1.56, vy)
    srgb = teal * (1.0 - warm_mix[:, None]) + hand_warm * warm_mix[:, None]

    # Golden fingertip pads
    d_min = np.full(len(verts), 1.0, dtype=np.float32)
    for tx, ty, tz in lf_tips:
        dt = np.sqrt((vx - tx) ** 2 + (vy - ty) ** 2 + (vz - tz) ** 2)
        d_min = np.minimum(d_min, dt)
    pad_m = 1.0 - smoothstep(0.011, 0.020, d_min)
    srgb = srgb * (1.0 - pad_m[:, None]) + gold_pad * pad_m[:, None]
    srgb = np.clip(srgb * ao[:, None], 0.0, 1.0)

    def arm_l_front_uv(p):
        u = 0.03 + 0.44 * np.clip((p[:, 0] - bmin[0]) / (bmax[0] - bmin[0]), 0.0, 1.0)
        v = 0.02 + 0.96 * (1.0 - np.clip((p[:, 1] - bmin[1]) / (bmax[1] - bmin[1]), 0.0, 1.0))
        return np.stack([u, v], axis=1)

    def arm_l_back_uv(p):
        u = 0.53 + 0.44 * np.clip((p[:, 0] - bmin[0]) / (bmax[0] - bmin[0]), 0.0, 1.0)
        v = 0.02 + 0.96 * (1.0 - np.clip((p[:, 1] - bmin[1]) / (bmax[1] - bmin[1]), 0.0, 1.0))
        return np.stack([u, v], axis=1)

    verts, normals, uvs, faces, srgb = build_split_atlas_uv(
        verts, normals, faces, srgb,
        island_mask_fn=lambda _c, tn: tn[:, 2] < 0.0,
        uv_island0_fn=arm_l_front_uv,
        uv_island1_fn=arm_l_back_uv,
    )
    arm_l_png = bake_dual_island_pixel_texture(
        uvs, srgb, tex_w=112, tex_h=112, palette_rgb=PALETTE_SKIN_BODY,
        dither_strength=0.11, ink_preserve=0.78, ink_thresh=0.22,
    )

    return {
        "name": "Frog_Arm_Hand_L",
        "verts": verts,
        "normals": normals,
        "uvs": uvs,
        "faces": faces,
        "material": {
            "name": "frog_limb_skin_l",
            "pixelArt": True,
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.84,
            "baseColorPng": arm_l_png,
            "normalPng": make_body_skin_normal(512, 112, 112),
            "normalScale": 0.24,
        },
    }


# ============================================================================
# D. SLENDER LEGS & LARGE SPLAYED WEBBED FROG FEET WITH GOLDEN SUCTION PADS
#    (Matches ref_feet_staff.png: bony inner ankle spurs, scalloped webs, flat pads!)
# ============================================================================

def build_leg_and_foot(side=-1):
    """side = -1 for Right (-X), +1 for Left (+X)."""
    cx = side * 0.114
    if side < 0:
        bmin = np.array([-0.315, -0.005, -0.065], dtype=np.float32)
        bmax = np.array([ 0.005,  0.895,  0.235], dtype=np.float32)
    else:
        bmin = np.array([-0.005, -0.005, -0.065], dtype=np.float32)
        bmax = np.array([ 0.315,  0.895,  0.235], dtype=np.float32)

    nx, ny, nz = 84, 180, 84
    xs = np.linspace(bmin[0], bmax[0], nx, dtype=np.float32)
    ys = np.linspace(bmin[1], bmax[1], ny, dtype=np.float32)
    zs = np.linspace(bmin[2], bmax[2], nz, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    # Clean, continuous slender amphibian leg (NO beaded double-lump mid-shin!)
    hip_p   = (side * 0.086, 0.880,  0.000)
    knee_p  = (side * 0.106, 0.485,  0.006)
    ankle_p = (cx,           0.082, -0.002)

    d_thigh = sd_capsule(X, Y, Z, hip_p, knee_p, 0.048, 0.036)
    d_shin  = sd_capsule(X, Y, Z, knee_p, ankle_p, 0.036, 0.025)
    d = smin(d_thigh, d_shin, k=0.016)

    # Organic sculpted foot arch & low downward-sloping triangular bony inner ankle spur (ref_feet_staff.png!)
    d_arch = sd_ellipsoid(X, Y, Z, cx + side * 0.012, 0.032, 0.028, 0.048, 0.030, 0.056)
    d_spur = sd_capsule(X, Y, Z, (cx - side * 0.006, 0.068, 0.000), (cx - side * 0.042, 0.028, -0.010), 0.024, 0.013)
    d = smin(d, smin(d_arch, d_spur, k=0.022), k=0.026)

    # 3 Long Splayed Amphibian Toes flaring smoothly into flat-bottomed round-oval golden suction pads!
    toe_specs = [
        ((cx + side * 0.022, 0.028, 0.042), (cx + side * 0.090, 0.021, 0.095), (cx + side * 0.142, 0.015, 0.126), (0.025, 0.015, 0.022)),
        ((cx + side * 0.010, 0.030, 0.052), (cx + side * 0.045, 0.022, 0.126), (cx + side * 0.072, 0.015, 0.184), (0.028, 0.015, 0.024)),
        ((cx - side * 0.010, 0.028, 0.046), (cx - side * 0.018, 0.021, 0.116), (cx - side * 0.026, 0.015, 0.172), (0.027, 0.015, 0.023)),
    ]

    pad_centers = []
    for p_base, p_mid, p_tip, (prx, pry, prz) in toe_specs:
        dt1 = sd_capsule(X, Y, Z, p_base, p_mid, 0.0165, 0.0142)
        dt2 = sd_capsule(X, Y, Z, p_mid, p_tip, 0.0142, 0.0132)
        d_toe = smin(dt1, dt2, k=0.012)
        d_pad = sd_ellipsoid(X, Y, Z, p_tip[0], 0.015, p_tip[2], prx, pry, prz)
        d_toe = smin(d_toe, d_pad, k=0.012)
        d = smin(d, d_toe, k=0.014)
        pad_centers.append((p_tip[0], 0.015, p_tip[2], prx, prz))

    # Delicate thin scalloped interdigital frog webbing between toes 1-2 and 2-3!
    # Built as thin gently arched sheet SDF between toe base & mid-toe
    w1_p0 = (cx + side * 0.068, 0.015, 0.088)
    w1_p1 = (cx + side * 0.038, 0.015, 0.106)
    d_w1 = sd_ellipsoid(X, Y, Z, 0.5*(w1_p0[0]+w1_p1[0]), 0.014, 0.5*(w1_p0[2]+w1_p1[2]), 0.038, 0.0075, 0.036)
    # Carve concave scallop arc out of front edge of web 1!
    d_sc1 = sd_sphere(X, Y, Z, cx + side * 0.112, 0.016, 0.168, 0.052)
    d_w1 = smax(d_w1, -d_sc1, k=0.008)

    w2_p0 = (cx + side * 0.022, 0.015, 0.106)
    w2_p1 = (cx - side * 0.012, 0.015, 0.100)
    d_w2 = sd_ellipsoid(X, Y, Z, 0.5*(w2_p0[0]+w2_p1[0]), 0.014, 0.5*(w2_p0[2]+w2_p1[2]), 0.032, 0.0075, 0.038)
    d_sc2 = sd_sphere(X, Y, Z, cx + side * 0.020, 0.016, 0.186, 0.052)
    d_w2 = smax(d_w2, -d_sc2, k=0.008)

    d = smin(d, d_w1, k=0.008)
    d = smin(d, d_w2, k=0.008)

    # Flatten sole cleanly onto floor plane Y = 0.000 so all 3 golden toe pads & heel rest DEAD FLAT!
    d = smax(d, 0.000 - Y, k=0.004)

    verts, normals, faces = extract_sdf_mesh(d, bmin, bmax, smooth_iters=10, taubin_lam=0.45, taubin_mu=-0.465)
    vx, vy, vz = verts[:, 0], verts[:, 1], verts[:, 2]
    uvs = np.stack([(np.arctan2(vx - cx, vz) / (2.0 * np.pi) + 0.5) * 2.0, (vy - bmin[1]) / (bmax[1] - bmin[1]) * 3.5], axis=1).astype(np.float32)

    ao1 = np.clip(sample_sdf_tri(d, verts + normals * 0.005, bmin, bmax) / 0.005, 0.0, 1.0)
    ao2 = np.clip(sample_sdf_tri(d, verts + normals * 0.014, bmin, bmax) / 0.014, 0.0, 1.0)
    ao = 0.56 + 0.44 * (0.55 * ao1 + 0.45 * ao2)

    teal = np.array([0.36, 0.63, 0.53], dtype=np.float32)
    teal_dk = np.array([0.24, 0.48, 0.40], dtype=np.float32)
    gold_pad = np.array([0.92, 0.79, 0.34], dtype=np.float32)

    mottle = 0.5 + 0.25 * np.sin(vx * 60 + vy * 45 + vz * 58) + 0.15 * np.cos(vx * 115 - vy * 92)
    srgb = teal * (1.0 - 0.24 * mottle[:, None]) + teal_dk * (0.24 * mottle[:, None])

    # Crisp organic transition onto the 3 large golden oval toe pads + 2D ink border line (ref_feet_staff.png!)
    pad_m = np.zeros(len(verts), dtype=np.float32)
    pad_ring = np.zeros(len(verts), dtype=np.float32)
    for px, py, pz, prx, prz in pad_centers:
        dp = np.sqrt(((vx - px) / (prx * 1.02)) ** 2 + ((vy - py) / 0.022) ** 2 + ((vz - pz) / (prz * 1.02)) ** 2)
        pad_m = np.maximum(pad_m, 1.0 - smoothstep(0.88, 1.06, dp))
        pad_ring = np.maximum(pad_ring, smoothstep(0.86, 0.97, dp) * (1.0 - smoothstep(0.97, 1.12, dp)))

    ink_f = np.array([0.07, 0.09, 0.08], dtype=np.float32)
    srgb = srgb * (1.0 - pad_m[:, None]) + gold_pad * pad_m[:, None]
    srgb = srgb * (1.0 - pad_ring[:, None] * 0.80) + ink_f * (pad_ring[:, None] * 0.80)
    # Subtle comic tendon & ankle-spur ink strokes on front of foot/shin (ref_feet_staff.png!)
    shin_front = (vz > 0.012) & (vy > 0.025) & (vy < 0.24)
    tendon_pts = [(cx + side * 0.008 * (k / 15.0), 0.042 + 0.095 * (k / 15.0)) for k in range(16)]
    spur_ink = [(cx - side * (0.016 + 0.020 * (k / 9.0)), 0.062 - 0.026 * (k / 9.0)) for k in range(10)]
    paint_curve_2d(verts, srgb, shin_front, tendon_pts, 0.0018, 0.0036, ink_f, strength=0.65)
    paint_curve_2d(verts, srgb, shin_front, spur_ink, 0.0018, 0.0038, ink_f, strength=0.72)
    srgb = np.clip(srgb * ao[:, None], 0.0, 1.0)

    # Dual-Island Pixel Atlas (128x128):
    #   Island 0 (Y > 0.068): Front/Back leg shaft in top half v in [0.02, 0.54]
    #   Island 1 (Y <= 0.068): Dedicated TOP-DOWN planar splayed webbed frog foot in bottom half v in [0.58, 0.98]!
    def leg_shaft_uv(p):
        is_back = p[:, 2] < 0.0
        xn = np.clip((p[:, 0] - (cx - 0.085)) / 0.170, 0.0, 1.0)
        u = np.where(is_back, 0.53 + 0.44 * xn, 0.03 + 0.44 * xn)
        v = 0.02 + 0.52 * (1.0 - np.clip((p[:, 1] - 0.065) / (0.895 - 0.065), 0.0, 1.0))
        return np.stack([u, v], axis=1)

    def foot_topdown_uv(p):
        u = 0.04 + 0.92 * np.clip((p[:, 0] - bmin[0]) / (bmax[0] - bmin[0]), 0.0, 1.0)
        v = 0.58 + 0.40 * np.clip((p[:, 2] - bmin[2]) / (bmax[2] - bmin[2]), 0.0, 1.0)
        return np.stack([u, v], axis=1)

    verts, normals, uvs, faces, srgb = build_split_atlas_uv(
        verts, normals, faces, srgb,
        island_mask_fn=lambda tc, _tn: tc[:, 1] <= 0.068,
        uv_island0_fn=leg_shaft_uv,
        uv_island1_fn=foot_topdown_uv,
    )
    leg_png = bake_dual_island_pixel_texture(
        uvs, srgb, tex_w=128, tex_h=128, palette_rgb=PALETTE_SKIN_BODY,
        dither_strength=0.11, ink_preserve=0.82, ink_thresh=0.22,
    )

    tag = "L" if side > 0 else "R"
    return {
        "name": f"Frog_Leg_Foot_{tag}",
        "verts": verts,
        "normals": normals,
        "uvs": uvs,
        "faces": faces,
        "material": {
            "name": f"frog_leg_skin_{tag}",
            "pixelArt": True,
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.84,
            "baseColorPng": leg_png,
            "normalPng": make_body_skin_normal(512, 128, 128),
            "normalScale": 0.24,
        },
    }


def build_body_and_limbs():
    return [
        build_torso_and_tattoos(),
        build_right_arm_and_hand(),
        build_left_arm_and_hand(),
        build_leg_and_foot(-1),
        build_leg_and_foot( 1),
    ]


if __name__ == "__main__":
    torso = build_torso_and_tattoos()
    arm_r = build_right_arm_and_hand()
    arm_l = build_left_arm_and_hand()
    leg_r = build_leg_and_foot(-1)
    leg_l = build_leg_and_foot(1)

    base_dir = Path(__file__).parent
    write_textured_glb(base_dir / "preview_torso.glb", [torso])
    write_textured_glb(base_dir / "preview_hand_r.glb", [arm_r])
    write_textured_glb(base_dir / "preview_feet.glb", [leg_r, leg_l])
    for p in [torso, arm_r, arm_l, leg_r, leg_l]:
        print(f"  {p['name']}: V={len(p['verts'])} T={len(p['faces'])}")
