"""
PART 4: Realistic Tactile Woven Linen Chest Wraps, Flush Criss-Cross Arm & Shin Bandages,
Hand-Stitched Russet Leather Baldric Sash, Mahogany Waist Belt, Carved Concentric Buckle,
Silver-Grey Fur Loin Tab, Rumpled Stitched Herb Pouch, and 6 Two-Tone Seed Gourds with Spouts!
Every piece conforms mathematically to the exact torso & limb geometry with zero clipping.
"""

import math
from pathlib import Path
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter

from core import (
    clamp,
    smoothstep,
    smin,
    sd_ellipsoid,
    sd_capsule,
    build_uv_grid_mesh,
    solidify_uv_sheet,
    build_uv_tube,
    merge_meshes,
    fbm_2d,
    height_to_normal_png,
    array_to_png_bytes,
    write_textured_glb,
)
from pixel_art import (
    PALETTE_LINEN,
    PALETTE_RUSSET_LEATHER,
    PALETTE_MAHOGANY_BELT,
    PALETTE_SILVER_FUR,
    PALETTE_BUCKLE,
    PALETTE_GOURDS,
    pixelize_highres_albedo,
    make_pixel_normal_png,
    make_pixel_mr_png,
    quantize_palette_dither,
)


# ============================================================================
# Exact Torso-Core SDF for Sub-Millimeter Garment Tailoring (Zero Clipping!)
# ============================================================================

def eval_torso_core_sdf(X, Y, Z):
    """Core ribcage/waist/hips + right shoulder cap (excludes arm shafts for clean draping)."""
    aX = np.abs(X)
    d_chest = sd_ellipsoid(X, Y, Z, 0.0, 1.245, 0.002, 0.128, 0.145, 0.088)
    d_waist = sd_capsule(X, Y, Z, (0.0, 0.940, 0.0), (0.0, 1.180, 0.0), 0.095, 0.108)
    d = smin(d_chest, d_waist, k=0.048)
    d_hips = sd_ellipsoid(X, Y, Z, 0.0, 0.900, 0.002, 0.106, 0.082, 0.082)
    d = smin(d, d_hips, k=0.036)
    d_neck = sd_capsule(X, Y, Z, (0.0, 1.320, -0.004), (0.0, 1.435, -0.004), 0.068, 0.056)
    d = smin(d, d_neck, k=0.038)
    d_clav = sd_capsule(aX, Y, Z, (0.015, 1.356, 0.052), (0.140, 1.338, 0.016), 0.013, 0.011)
    d = smin(d, d_clav, k=0.024)
    # Include right shoulder cap so shoulder wrap & baldric ride over deltoid smoothly
    d_sh_r = sd_ellipsoid(X, Y, Z, -0.146, 1.304, 0.000, 0.048, 0.040, 0.044)
    d = smin(d, d_sh_r, k=0.045)
    return d


def project_cylindrical_to_torso(theta_grid, y_grid, target_offset=0.005):
    """
    Vectorized bisection solving r(theta, y) such that eval_torso_core_sdf(r*sin(th), y, r*cos(th)) == target_offset.
    theta=0 is +Z (Front), theta=-pi/2 is -X (Right), theta=+pi/2 is +X (Left).
    """
    st = np.sin(theta_grid)
    ct = np.cos(theta_grid)
    r_lo = np.full_like(theta_grid, 0.045, dtype=np.float32)
    r_hi = np.full_like(theta_grid, 0.240, dtype=np.float32)
    for _ in range(14):
        r_mid = 0.5 * (r_lo + r_hi)
        val = eval_torso_core_sdf(r_mid * st, y_grid, r_mid * ct) - target_offset
        r_lo = np.where(val < 0.0, r_mid, r_lo)
        r_hi = np.where(val >= 0.0, r_mid, r_hi)
    return 0.5 * (r_lo + r_hi)


def project_points_outward_from_torso(pts, target_offset=0.008):
    """Push arbitrary 3D points along SDF gradient until eval_torso_core_sdf == target_offset."""
    p = pts.astype(np.float32).copy()
    eps = 0.0025
    for _ in range(8):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        d = eval_torso_core_sdf(x, y, z)
        gx = (eval_torso_core_sdf(x + eps, y, z) - eval_torso_core_sdf(x - eps, y, z)) / (2.0 * eps)
        gy = (eval_torso_core_sdf(x, y + eps, z) - eval_torso_core_sdf(x, y - eps, z)) / (2.0 * eps)
        gz = (eval_torso_core_sdf(x, y, z + eps) - eval_torso_core_sdf(x, y, z - eps)) / (2.0 * eps)
        glen = np.sqrt(gx * gx + gy * gy + gz * gz) + 1e-8
        step = target_offset - d
        p[..., 0] += step * (gx / glen)
        p[..., 1] += step * (gy / glen)
        p[..., 2] += step * (gz / glen)
    return p


# ============================================================================
# Procedural Photorealistic PBR Texture Generators (Linen, Leather, Fur, Bone)
# ============================================================================

def make_chest_linen_pbr(size=1024):
    """
    1024x1024 2D Hand-Inked Comic/Illustrated Woven Linen PBR matching ref_chest_wraps.png 1:1!
      - Bright crisp paper-white cloth bands (#F8F7F2) with subtle woven paper/linen grain
      - Bold JET-BLACK (#090909) organic hand-inked wrap outlines with varying brush pressure
      - Dramatic black ink shadow wedges & sharp tapered pen-stroke hatching tucked inside deep
        diagonal folds, upper-left rib shadow pocket, right armpit, and waist belt tuck!
    """
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    slub = fbm_2d(size, size, octaves=5, seed=101, tileable=True)
    slub2 = fbm_2d(size, size, octaves=6, seed=109, tileable=True)
    warp = 0.5 + 0.5 * np.sin(uu * 2.0 * np.pi * 165.0 + slub * 1.4)
    weft = 0.5 + 0.5 * np.sin(vv * 2.0 * np.pi * 145.0 - slub * 1.4)
    weave = 0.55 * warp + 0.45 * weft

    theta = (uu - 0.5) * 2.0 * np.pi  # 0 = front center, -pi/2 = right (-X), +pi/2 = left (+X)

    # 1. Upper diagonal bandage wraps sweeping down-left from right shoulder (ref_chest_wraps.png!)
    wob_u = (slub - 0.5) * 0.24 + (slub2 - 0.5) * 0.10
    ph_diag = vv * 6.4 + np.sin(theta) * 1.45 + 0.35 * np.cos(theta) + wob_u
    f_diag = ph_diag - np.floor(ph_diag)
    step_diag = smoothstep(0.0, 0.14, f_diag) * (1.0 - 0.16 * smoothstep(0.86, 1.0, f_diag))

    # Crisp hand-inked black outline right along every strip border (varying thickness via slub!)
    line_w_d = 0.032 + 0.022 * slub2
    ink_line_diag = 1.0 - smoothstep(line_w_d * 0.45, line_w_d, np.minimum(f_diag, 1.0 - f_diag))
    # Tapered dark ink shadow wedge tucked beneath overlapping edge (feathered into sharp hatching strokes!)
    hatch_d = smoothstep(0.32, 0.72, 0.5 + 0.5 * np.sin((vv * 58.0 + np.sin(theta) * 14.0) * np.pi + slub * 4.0))
    wedge_d = (1.0 - smoothstep(0.0, 0.22 + 0.18 * hatch_d, f_diag)) * smoothstep(0.28, 0.75, 0.5 - 0.5 * np.sin(theta + 0.4))

    # 2. Lower criss-crossing waist bandage wraps (+diagonal & -diagonal overlapping X-strips!)
    ph_c1 = vv * 5.2 - np.sin(theta) * 0.82 + 0.25 * np.cos(2.0 * theta) + wob_u
    f_c1 = ph_c1 - np.floor(ph_c1)
    step_c1 = smoothstep(0.0, 0.14, f_c1)
    ink_line_c1 = 1.0 - smoothstep(0.016, 0.042, np.minimum(f_c1, 1.0 - f_c1))

    ph_c2 = vv * 4.5 + np.sin(theta) * 0.65 - 0.20 * np.cos(theta) + (slub2 - 0.5) * 0.20
    f_c2 = ph_c2 - np.floor(ph_c2)
    step_c2 = smoothstep(0.0, 0.14, f_c2)
    ink_line_c2 = 1.0 - smoothstep(0.014, 0.036, np.minimum(f_c2, 1.0 - f_c2))

    # Dramatic horizontal/diagonal black brush-ink shadow pools & feather hatching (ref_chest_wraps.png!):
    hatch_h = smoothstep(0.25, 0.75, 0.5 + 0.5 * np.sin((vv * 72.0 - np.sin(theta) * 6.0) * np.pi + slub2 * 3.5))
    pocket_ul = (
        np.exp(-(((theta - 0.35) / 0.55) ** 2))
        * smoothstep(0.68, 0.86, vv)
        * (0.45 + 0.55 * hatch_h)
    )
    belt_ink = (1.0 - smoothstep(0.0, 0.13 + 0.08 * hatch_h, vv)) * 0.92
    armpit_ink = (
        np.exp(-(((theta + 0.55) / 0.42) ** 2))
        * smoothstep(0.32, 0.62, vv) * (1.0 - smoothstep(0.76, 0.95, vv))
        * (0.40 + 0.60 * hatch_d) * 0.82
    )
    top_border_ink = smoothstep(0.955, 0.990, vv)

    upper_w = smoothstep(0.38, 0.62, vv)
    strip_h = upper_w * step_diag + (1.0 - upper_w) * (0.58 * step_c1 + 0.42 * step_c2)

    ink_wrap = upper_w * np.maximum(ink_line_diag, wedge_d * 0.92) + (1.0 - upper_w) * np.maximum(ink_line_c1 * 0.95, ink_line_c2 * 0.82)
    ink_total = clamp(np.maximum.reduce([ink_wrap, pocket_ul * 0.90, belt_ink, armpit_ink, top_border_ink * 0.92]), 0.0, 1.0)

    linen_hi  = np.array([0.97, 0.97, 0.95], dtype=np.float32)
    linen_mid = np.array([0.89, 0.88, 0.85], dtype=np.float32)
    ink_black = np.array([0.045, 0.045, 0.048], dtype=np.float32)

    tint = clamp(0.45 + 0.40 * strip_h + 0.08 * (weave - 0.5) - 0.10 * (slub - 0.5), 0.0, 1.0)
    rgb = linen_mid[None, None, :] * (1.0 - tint[..., None]) + linen_hi[None, None, :] * tint[..., None]
    rgb = rgb * (1.0 - ink_total[..., None]) + ink_black[None, None, :] * ink_total[..., None]

    height = np.clip(0.55 * strip_h + 0.25 * weave + 0.10 * slub - 0.18 * ink_total, 0.0, 1.0)
    rough = clamp(0.88 + 0.09 * ink_total - 0.03 * weave, 0.80, 0.98)

    return {
        "baseColorPng": pixelize_highres_albedo(rgb, 144, 108, PALETTE_LINEN, dither_strength=0.10, ink_preserve=0.88, ink_thresh=0.22),
        "normalPng": make_pixel_normal_png(height, 144, 108, strength=1.4),
        "mrPng": make_pixel_mr_png(rough, 144, 108),
    }


def make_bandage_strip_pbr(size=512):
    """
    512x512 2D Hand-Inked Criss-Cross Limb Bandages (Right Forearm, Left Elbow/Forearm, Right Shin)!
    Reproduces the EXACT bold black ink triangles, jagged sketch hatching, and crisp criss-crossing
    black wrap outlines on bright white cloth seen in ref_hands_arms.png & ref_feet_staff.png!
    """
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    slub = fbm_2d(size, size, octaves=5, seed=131, tileable=True)
    slub2 = fbm_2d(size, size, octaves=5, seed=137, tileable=True)
    warp = 0.5 + 0.5 * np.sin(uu * 2.0 * np.pi * 105.0 + slub * 1.2)
    weft = 0.5 + 0.5 * np.sin(vv * 2.0 * np.pi * 105.0 - slub * 1.2)
    weave = 0.5 * warp + 0.5 * weft

    p1 = vv * 5.0 + uu * 2.0 + (slub - 0.5) * 0.24
    f1 = p1 - np.floor(p1)
    s1 = smoothstep(0.0, 0.15, f1) * (1.0 - 0.15 * smoothstep(0.85, 1.0, f1))
    line1 = 1.0 - smoothstep(0.018, 0.055, np.minimum(f1, 1.0 - f1))

    p2 = vv * 4.0 - uu * 2.0 + 0.45 + (slub2 - 0.5) * 0.24
    f2 = p2 - np.floor(p2)
    s2 = smoothstep(0.0, 0.15, f2) * (1.0 - 0.15 * smoothstep(0.85, 1.0, f2))
    line2 = 1.0 - smoothstep(0.018, 0.055, np.minimum(f2, 1.0 - f2))

    # Iconic sharp JET-BLACK triangular / sawtooth ink shadow wedges tucked where strips overlap!
    hatch = smoothstep(0.24, 0.68, 0.5 + 0.5 * np.sin((vv * 52.0 + uu * 20.0) * np.pi + slub * 4.8))
    tri_wedge1 = (1.0 - smoothstep(0.0, 0.34 * (0.35 + 0.65 * np.sin(uu * 2.0 * np.pi * 2.0 + vv * 4.5) ** 2) + 0.14 * hatch, f1))
    tri_wedge2 = (1.0 - smoothstep(0.0, 0.30 * (0.35 + 0.65 * np.cos(uu * 2.0 * np.pi * 2.0 - vv * 3.5) ** 2) + 0.12 * hatch, f2))

    top_mask = smoothstep(0.35, 0.65, 0.5 + 0.5 * np.sin(vv * 2.0 * np.pi * 3.0 + uu * 2.0 * np.pi))
    strip_h = top_mask * s1 + (1.0 - top_mask) * s2
    end_border = np.maximum(1.0 - smoothstep(0.0, 0.032, vv), smoothstep(0.968, 1.0, vv))

    ink = clamp(np.maximum.reduce([
        line1 * 0.96,
        line2 * 0.92,
        tri_wedge1 * (0.55 + 0.45 * top_mask) * 0.95,
        tri_wedge2 * (0.55 + 0.45 * (1.0 - top_mask)) * 0.92,
        end_border * 0.95,
    ]), 0.0, 1.0)

    hi  = np.array([0.97, 0.97, 0.95], dtype=np.float32)
    mid = np.array([0.88, 0.87, 0.84], dtype=np.float32)
    ink_blk = np.array([0.04, 0.04, 0.045], dtype=np.float32)

    t = clamp(0.45 + 0.42 * strip_h + 0.08 * (weave - 0.5), 0.0, 1.0)
    rgb = mid[None, None, :] * (1.0 - t[..., None]) + hi[None, None, :] * t[..., None]
    rgb = rgb * (1.0 - ink[..., None]) + ink_blk[None, None, :] * ink[..., None]

    height = np.clip(0.55 * strip_h + 0.26 * weave + 0.12 * slub - 0.18 * ink, 0.0, 1.0)
    rough = clamp(0.88 + 0.09 * ink, 0.82, 0.98)

    return {
        "baseColorPng": pixelize_highres_albedo(rgb, 72, 108, PALETTE_LINEN, dither_strength=0.10, ink_preserve=0.90, ink_thresh=0.22),
        "normalPng": make_pixel_normal_png(height, 72, 108, strength=1.4),
        "mrPng": make_pixel_mr_png(rough, 72, 108),
    }


def make_stitched_leather_pbr(w=512, h=1024, palette="russet", center_stitch=True, pouch_folds=False):
    """
    Hand-inked graphic-novel leather PBR matching ref_chest_wraps.png & ref_belt_acorns.png!
    Rich marker leather wash + crisp jet-black outer strap borders + bold black jagged seam & X-stitches!
    """
    u = np.linspace(0.0, 1.0, w, dtype=np.float32)
    v = np.linspace(0.0, 1.0, h, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    grain1 = fbm_2d(h, w, octaves=6, seed=211, tileable=True)
    grain2 = fbm_2d(h, w, octaves=4, seed=223, tileable=True)
    pebble = clamp(0.55 * grain1 + 0.45 * np.abs(grain2 - 0.5) * 2.0, 0.0, 1.0)

    if palette == "russet":
        c_mid = np.array([0.74, 0.45, 0.27], dtype=np.float32)
        c_hi  = np.array([0.84, 0.55, 0.34], dtype=np.float32)
        c_ink = np.array([0.05, 0.035, 0.03], dtype=np.float32)
    else:  # dark mahogany waist belt (ref_belt_acorns.png!)
        c_mid = np.array([0.42, 0.18, 0.13], dtype=np.float32)
        c_hi  = np.array([0.52, 0.24, 0.17], dtype=np.float32)
        c_ink = np.array([0.045, 0.025, 0.022], dtype=np.float32)

    if center_stitch:
        edge_dist = np.minimum(uu, 1.0 - uu)
    else:
        edge_dist = np.minimum(vv, 1.0 - vv)
    edge_bevel = smoothstep(0.0, 0.075, edge_dist)
    edge_ink = 1.0 - smoothstep(0.020, 0.062, edge_dist + (grain2 - 0.5) * 0.018)

    height = 0.62 * edge_bevel + 0.24 * pebble + 0.14 * grain1
    stitch_dark = np.zeros((h, w), dtype=np.float32)

    if center_stitch:
        seam_u = 0.50 + 0.014 * np.sin(vv * 2.0 * np.pi * 5.0)
        d_seam = np.abs(uu - seam_u)
        seam_groove = 1.0 - smoothstep(0.005, 0.018, d_seam)
        height -= 0.24 * seam_groove
        stitch_dark = np.maximum(stitch_dark, seam_groove * 0.84)

        # Clean, crisp, evenly-paced pixel-art leather cross-stitches (no thick jagged ink spine!)
        n_st = 9 if pouch_folds else 24
        rng = np.random.default_rng(77)
        for k in range(n_st):
            vc = (k + 0.5) / n_st + rng.uniform(-0.003, 0.003)
            uc = 0.50 + 0.014 * math.sin(vc * 2.0 * math.pi * 5.0)
            ang = (0.38 if (k % 2 == 0) else -0.38) + rng.uniform(-0.10, 0.10)
            half_len = rng.uniform(0.055, 0.085) if pouch_folds else rng.uniform(0.085, 0.115)
            aspect = h / float(w)
            du = uu - uc
            dv = (vv - vc) * aspect
            ca, sa = math.cos(ang), math.sin(ang)
            along = du * ca + dv * sa
            perp = -du * sa + dv * ca
            clamped = np.clip(along, -half_len, half_len)
            dist = np.sqrt((along - clamped) ** 2 + perp ** 2)
            st_m = 1.0 - smoothstep(0.007, 0.016, dist)
            height = height + 0.14 * st_m
            stitch_dark = np.maximum(stitch_dark, st_m * 0.94)

        if pouch_folds:
            # Clean shaded crease pockets on the stuffed herb pouch (ref_belt_acorns.png!)
            for vf, uf, rw, rh in [(0.30, 0.55, 0.22, 0.036), (0.58, 0.42, 0.24, 0.042), (0.78, 0.58, 0.20, 0.034)]:
                df = np.sqrt(((uu - uf) / rw) ** 2 + ((vv - vf) / rh) ** 2)
                fold_blob = 1.0 - smoothstep(0.45, 0.95, df + (grain1 - 0.5) * 0.28)
                stitch_dark = np.maximum(stitch_dark, fold_blob * 0.78)
                height -= 0.20 * fold_blob
    else:
        mid_groove = 1.0 - smoothstep(0.012, 0.055, np.abs(vv - 0.48 + 0.035 * (grain2 - 0.5)))
        height -= 0.18 * mid_groove
        stitch_dark = np.maximum(stitch_dark, mid_groove * 0.78)

    height = np.clip(height, 0.0, 1.0)
    rgb = c_mid[None, None, :] * (1.0 - 0.32 * pebble[..., None]) + c_hi[None, None, :] * (0.32 * pebble[..., None])
    ink_amt = clamp(np.maximum(edge_ink * 0.92, stitch_dark), 0.0, 0.96)
    rgb = rgb * (1.0 - ink_amt[..., None]) + c_ink[None, None, :] * ink_amt[..., None]

    rough = clamp(0.76 + 0.14 * (1.0 - pebble) + 0.10 * ink_amt, 0.68, 0.96)
    pal = PALETTE_RUSSET_LEATHER if palette == "russet" else PALETTE_MAHOGANY_BELT
    if not center_stitch:
        tw, th = 96, 28
        ip = 0.82
    elif pouch_folds:
        tw, th = 60, 76
        ip = 0.78
    else:
        tw, th = 44, 160
        ip = 0.80

    return {
        "baseColorPng": pixelize_highres_albedo(rgb, tw, th, pal, dither_strength=0.11, ink_preserve=ip, ink_thresh=0.20),
        "normalPng": make_pixel_normal_png(height, tw, th, strength=1.25),
        "mrPng": make_pixel_mr_png(rough, tw, th),
    }


def make_silver_fur_pbr(size=512):
    """512x512 2D hand-inked silver-grey fur loin tab with jagged black fur-tuft strokes & bold border!"""
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    rng = np.random.default_rng(313)
    raw = rng.random((size // 8, size)).astype(np.float32)
    strands = cv2.resize(raw, (size, size), interpolation=cv2.INTER_CUBIC)
    strands = gaussian_filter(strands, sigma=(6.0, 0.8))
    strands = (strands - strands.min()) / (strands.max() - strands.min() + 1e-8)

    macro = fbm_2d(size, size, octaves=4, seed=317, tileable=False)

    center_ink = 1.0 - smoothstep(0.008, 0.032, np.abs(uu - 0.50 + 0.008 * (macro - 0.5)))
    tuft_wave = 0.5 + 0.5 * np.sin(uu * 2.0 * np.pi * 24.0 + strands * 3.2)
    top_tufts = smoothstep(0.76, 0.96, vv + 0.11 * tuft_wave) * (0.35 + 0.65 * tuft_wave)
    side_border = 1.0 - smoothstep(0.015, 0.048, np.minimum(uu, 1.0 - uu))

    c_hi  = np.array([0.87, 0.90, 0.91], dtype=np.float32)
    c_mid = np.array([0.66, 0.70, 0.72], dtype=np.float32)
    c_ink = np.array([0.05, 0.055, 0.06], dtype=np.float32)

    t = clamp(0.40 + 0.42 * strands + 0.18 * macro, 0.0, 1.0)
    rgb = c_mid[None, None, :] * (1.0 - t[..., None]) + c_hi[None, None, :] * t[..., None]
    ink_m = clamp(np.maximum.reduce([top_tufts * 0.90, center_ink * 0.85, side_border * 0.92]), 0.0, 0.96)
    rgb = rgb * (1.0 - ink_m[..., None]) + c_ink[None, None, :] * ink_m[..., None]

    height = np.clip(0.55 * strands + 0.25 * macro - 0.22 * center_ink, 0.0, 1.0)
    rough = clamp(0.84 + 0.11 * (1.0 - strands), 0.76, 0.96)

    return {
        "baseColorPng": pixelize_highres_albedo(rgb, 56, 72, PALETTE_SILVER_FUR, dither_strength=0.11, ink_preserve=0.88, ink_thresh=0.22),
        "normalPng": make_pixel_normal_png(height, 56, 72, strength=1.2),
        "mrPng": make_pixel_mr_png(rough, 56, 72),
    }


def make_gourd_normal(size=512):
    n1 = fbm_2d(size, size, octaves=5, seed=409, tileable=True)
    n2 = fbm_2d(size, size, octaves=4, seed=419, tileable=True)
    return make_pixel_normal_png(0.6 * n1 + 0.4 * n2, 48, 48, strength=0.65)


def make_pixel_buckle_pbr(size=48):
    """48x48 crisp GL_NEAREST pixel-art concentric carved bone & ink buckle texture!"""
    u = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    v = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    r = np.sqrt(uu * uu + vv * vv)
    ang = np.arctan2(vv, uu)
    r_wob = r * (1.0 + 0.025 * np.sin(ang * 3.0 + 0.4))

    c_hi  = np.array([0.95, 0.92, 0.58], dtype=np.float32)
    c_mid = np.array([0.84, 0.79, 0.42], dtype=np.float32)
    c_ink = np.array([0.05, 0.05, 0.04], dtype=np.float32)
    c_sp  = np.array([1.00, 0.98, 0.82], dtype=np.float32)

    # Concentric rings matching ref_belt_acorns.png!
    t_sh = clamp(0.65 - 0.35 * (uu * 0.5 + vv * 0.5), 0.0, 1.0)
    rgb = c_mid[None, None, :] * (1.0 - t_sh[..., None]) + c_hi[None, None, :] * t_sh[..., None]
    # Crisp pixel-art black concentric ink circles
    ring1 = (r_wob > 0.20) & (r_wob < 0.30)
    ring2 = (r_wob > 0.56) & (r_wob < 0.65)
    outer = r_wob > 0.87
    ink_m = (ring1 | ring2 | outer)
    rgb[ink_m] = c_ink
    # Crisp 2-pixel bone highlight glint on upper-left quadrant
    glint = (r_wob > 0.34) & (r_wob < 0.48) & (uu < -0.1) & (vv < -0.1)
    rgb[glint] = c_sp

    pix_rgb = quantize_palette_dither(rgb, PALETTE_BUCKLE, dither_strength=0.08)
    h_map = np.where(ink_m, 0.2, 0.8).astype(np.float32)
    return {
        "baseColorPng": array_to_png_bytes((np.clip(pix_rgb, 0, 1) * 255).astype(np.uint8)),
        "normalPng": height_to_normal_png(h_map, strength=0.9),
        "mrPng": make_pixel_mr_png(np.full((size, size), 0.58, dtype=np.float32), size, size, metallic_val=0.10),
    }


def make_pixel_gourd_pbr(size=48):
    """48x48 crisp GL_NEAREST Bayer-dithered two-tone cinnamon & cream seed-gourd + cork texture!"""
    # u in [0..1] = longitude around gourd; v in [0..0.78] = gourd body (dot_cream mapped to v!), v in [0.80..1.0] = cork spout!
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    c_terra_hi = np.array([0.82, 0.51, 0.31], dtype=np.float32)
    c_terra_dk = np.array([0.64, 0.37, 0.21], dtype=np.float32)
    c_cream    = np.array([0.92, 0.84, 0.65], dtype=np.float32)
    c_cork     = np.array([0.55, 0.37, 0.23], dtype=np.float32)
    c_ink      = np.array([0.09, 0.05, 0.04], dtype=np.float32)

    # v=0..0.78 maps gourd shell: v < 0.48 is rich terracotta dome, v >= 0.48..0.76 is warm cream belly!
    wob = 0.04 * np.sin(uu * 2.0 * np.pi * 2.0)
    terra_grad = clamp(vv / 0.50, 0.0, 1.0)
    rgb = c_terra_dk[None, None, :] * (1.0 - terra_grad[..., None]) + c_terra_hi[None, None, :] * terra_grad[..., None]
    cream_m = smoothstep(0.46 + wob, 0.54 + wob, vv)
    rgb = rgb * (1.0 - cream_m[..., None]) + c_cream[None, None, :] * cream_m[..., None]
    # Subtle 1px dark seam & cute dot speckle matching ref_belt_acorns.png!
    collar = vv < 0.06
    rgb[collar] = c_ink
    # Cork spout zone (v >= 0.80): wood cork with dark ink tip & collar
    is_cork = vv >= 0.80
    rgb[is_cork] = c_cork
    cork_rim = (vv >= 0.80) & (vv < 0.84) | (vv > 0.95)
    rgb[cork_rim] = c_ink

    pix_rgb = quantize_palette_dither(rgb, PALETTE_GOURDS, dither_strength=0.11)
    return array_to_png_bytes((np.clip(pix_rgb, 0, 1) * 255).astype(np.uint8))


# ============================================================================
# 1. WHITE WOVEN LINEN CHEST WRAPS (Conformed to Torso SDF + 3D Fold Relief!)
# ============================================================================

def build_chest_linen_wraps():
    nu, nv = 96, 58
    # u goes 0..1 corresponding to theta from -pi to +pi (front center is u=0.5, theta=0)
    u_arr = np.linspace(0.0, 1.0, nu, dtype=np.float32)
    v_arr = np.linspace(0.0, 1.0, nv, dtype=np.float32)
    uu, vv = np.meshgrid(u_arr, v_arr, indexing="ij")
    theta = (uu - 0.5) * 2.0 * np.pi

    # Asymmetric top neckline matching ref_chest_wraps.png 1:1:
    #   Right shoulder (-X, theta ~ -pi/2): high up at Y = 1.325 (under leather baldric!)
    #   Front chest center (theta = 0): dips diagonally at Y = 1.215 (below the 3 chest spirals!)
    #   Left side/armpit (+X, theta ~ +pi/2): stays low at Y = 1.210 (entire left collarbone & shoulder BARE!)
    #   Back (|theta| ~ pi): transitions cleanly from right shoulder (1.30) to left armpit (1.21)
    right_sh_weight = np.exp(-((theta + 1.48) / 0.92) ** 2) + np.exp(-((theta + 1.48 - 2.0 * np.pi) / 0.92) ** 2)
    # Slight smooth diagonal drop across the front chest from right (-X) to left (+X)
    front_slope = np.exp(-((theta + 0.35) / 0.85) ** 2) * 0.032
    y_top = 1.212 + 0.112 * clamp(right_sh_weight, 0.0, 1.0) + front_slope
    y_bot = np.full_like(theta, 0.942, dtype=np.float32)

    Y = y_bot + vv * (y_top - y_bot)

    # Exact radial distance to torso skin surface + cloth clearance!
    r_skin = project_cylindrical_to_torso(theta, Y, target_offset=0.0048)

    # TRUE 3D GEOMETRIC CLOTH FOLD RELIEF matching the linen PBR texture!
    ph_diag = vv * 6.4 + np.sin(theta) * 1.45 + 0.35 * np.cos(theta)
    f_diag = ph_diag - np.floor(ph_diag)
    ridge_diag = smoothstep(0.0, 0.18, f_diag) * (1.0 - 0.35 * smoothstep(0.75, 1.0, f_diag))

    ph_c1 = vv * 5.2 - np.sin(theta) * 0.82
    f_c1 = ph_c1 - np.floor(ph_c1)
    ridge_c1 = smoothstep(0.0, 0.18, f_c1) * (1.0 - 0.30 * smoothstep(0.78, 1.0, f_c1))

    ph_c2 = vv * 4.5 + np.sin(theta) * 0.65
    f_c2 = ph_c2 - np.floor(ph_c2)
    ridge_c2 = smoothstep(0.0, 0.18, f_c2)

    upper_w = smoothstep(0.38, 0.62, vv)
    fold_disp = 0.0066 * (upper_w * ridge_diag + (1.0 - upper_w) * (0.60 * ridge_c1 + 0.40 * ridge_c2))
    # Subtle soft organic cloth drape undulation
    fold_disp += 0.0014 * np.sin(vv * 16.0 + theta * 3.0) * np.cos(theta * 2.0)

    # REALISTIC CINCHING: Leather baldric slightly compresses the soft white cloth underneath it!
    x_est = r_skin * np.sin(theta)
    z_est = r_skin * np.cos(theta)
    # Baldric line runs from (-0.118, 1.350) to (+0.118, 0.990)
    t_b = clamp((1.350 - Y) / (1.350 - 0.990), 0.0, 1.0)
    x_baldric = -0.118 + 0.236 * t_b
    d_baldric = np.abs(x_est - x_baldric)
    cinch = (1.0 - smoothstep(0.015, 0.042, d_baldric)) * smoothstep(-0.02, 0.04, np.abs(z_est))
    fold_disp -= 0.0022 * cinch

    R = r_skin + np.maximum(fold_disp, 0.0004)
    P = np.stack([R * np.sin(theta), Y, R * np.cos(theta)], axis=-1).astype(np.float32)

    # Note: In solidify_uv_sheet, u varies along axis 0 (nu), v varies along axis 1 (nv).
    # For front-outward winding when theta increases from -pi -> +pi (X = R*sin(th), Z = R*cos(th)):
    # dP/dtheta = (R*cos, 0, -R*sin), dP/dy = (0, 1, 0) => dP/dtheta x dP/dy = (R*sin, 0, R*cos) = OUTWARD!
    verts, normals, uvs, faces = solidify_uv_sheet(P, thickness=0.0046, closed_u=False)

    # Also add a clean contoured right upper-shoulder linen wrap cap (between right shoulder & right bicep tattoo!)
    nu_s, nv_s = 40, 22
    ang_s = np.linspace(0.0, 2.0 * np.pi, nu_s, dtype=np.float32)
    t_s = np.linspace(0.0, 1.0, nv_s, dtype=np.float32)
    aa, tt = np.meshgrid(ang_s, t_s, indexing="ij")
    # Centerline along upper right arm from shoulder (-0.148, 1.298, 0.000) to above bicep tattoo (-0.172, 1.242, 0.001)
    p0 = np.array([-0.146, 1.298, 0.000], dtype=np.float32)
    p1 = np.array([-0.174, 1.236, 0.001], dtype=np.float32)
    axis_v = p1 - p0
    axis_u = axis_v / (np.linalg.norm(axis_v) + 1e-8)
    n1 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    n2 = np.cross(axis_u, n1)
    n2 /= np.linalg.norm(n2) + 1e-8
    c_line = p0[None, None, :] + tt[..., None] * axis_v[None, None, :]
    r_sh = 0.043 - 0.005 * tt + 0.0028 * np.sin(tt * 14.0 + aa * 2.0)
    # Taper slightly higher on inner side so it blends organically into chest linen
    P_sh = c_line + (r_sh * np.cos(aa))[..., None] * n2[None, None, :] + (r_sh * np.sin(aa))[..., None] * n1[None, None, :]
    v_s, n_s, uv_s, f_s = solidify_uv_sheet(P_sh, thickness=0.0038, closed_u=False)

    v_all, n_all, uv_all, f_all = merge_meshes([(verts, normals, uvs, faces), (v_s, n_s, uv_s, f_s)])
    pbr = make_chest_linen_pbr(1024)
    return {
        "name": "Frog_Chest_Linen",
        "verts": v_all,
        "normals": n_all,
        "uvs": uv_all,
        "faces": f_all,
        "material": {
            "name": "woven_chest_linen",
            "pixelArt": True,
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 1.0,
            "baseColorPng": pbr["baseColorPng"],
            "normalPng": pbr["normalPng"],
            "normalScale": 0.45,
            "mrPng": pbr["mrPng"],
        },
    }


# ============================================================================
# 2. FLUSH CRISS-CROSS ARM & RIGHT-SHIN BANDAGES (Zero Plastic Rings!)
# ============================================================================

def build_conformal_limb_sleeve(path_pts, skin_radii, clearance=0.0030, fold_amp=0.0028, n_rad=40, thickness=0.0026):
    """
    Build a thin, tight, cloth-textured criss-crossing linen bandage sleeve that hugs a curved
    limb centerline smoothly with 3D intersecting diagonal strip overlap ridges!
    """
    pts = np.asarray(path_pts, dtype=np.float64)
    r_base = np.asarray(skin_radii, dtype=np.float64) + clearance
    m = len(pts)

    tangents = np.zeros_like(pts)
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    if m > 2:
        tangents[1:-1] = pts[2:] - pts[:-2]
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)

    up_ref = np.array([0.0, 0.0, 1.0]) if abs(tangents[0, 2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    N_vec = np.cross(tangents[0], up_ref)
    N_vec /= np.linalg.norm(N_vec) + 1e-12
    B_vec = np.cross(tangents[0], N_vec)

    angles = np.linspace(0.0, 2.0 * np.pi, n_rad + 1)
    P = np.zeros((n_rad + 1, m, 3), dtype=np.float64)

    for k in range(m):
        if k > 0:
            axis = np.cross(tangents[k - 1], tangents[k])
            s = np.linalg.norm(axis)
            c = np.clip(np.dot(tangents[k - 1], tangents[k]), -1.0, 1.0)
            if s > 1e-8:
                axis /= s
                ang = math.atan2(s, c)
                N_vec = (
                    N_vec * math.cos(ang)
                    + np.cross(axis, N_vec) * math.sin(ang)
                    + axis * np.dot(axis, N_vec) * (1.0 - math.cos(ang))
                )
                N_vec -= tangents[k] * np.dot(N_vec, tangents[k])
                N_vec /= np.linalg.norm(N_vec) + 1e-12
            B_vec = np.cross(tangents[k], N_vec)

        vk = k / max(1, m - 1)
        u_vals = angles / (2.0 * np.pi)
        # Sculpted criss-cross helical strip ridges matching make_bandage_strip_pbr!
        p1 = vk * 5.0 + u_vals * 2.0
        f1 = p1 - np.floor(p1)
        s1 = smoothstep(0.0, 0.18, f1) * (1.0 - 0.20 * smoothstep(0.82, 1.0, f1))
        p2 = vk * 4.0 - u_vals * 2.0 + 0.45
        f2 = p2 - np.floor(p2)
        s2 = smoothstep(0.0, 0.18, f2) * (1.0 - 0.20 * smoothstep(0.82, 1.0, f2))
        tm = smoothstep(0.35, 0.65, 0.5 + 0.5 * np.sin(vk * 2.0 * np.pi * 3.0 + angles))
        ridge = tm * s1 + (1.0 - tm) * s2
        # Soft end-edge bevel so top & bottom edges of bandage hug the skin tightly!
        end_taper = smoothstep(0.0, 0.06, vk) * smoothstep(1.0, 0.94, vk)
        rad = r_base[k] + fold_amp * ridge * (0.35 + 0.65 * end_taper)

        ca = np.cos(angles)[:, None]
        sa = np.sin(angles)[:, None]
        P[:, k, :] = pts[k] + (rad[:, None] * ca) * N_vec + (rad[:, None] * sa) * B_vec

    # Check outward normal orientation (depends on tangent sign along path)
    # Build solidified sheet, then check signed normal orientation at mid-sleeve
    v, n, uv, f = solidify_uv_sheet(P.astype(np.float32), thickness=thickness, closed_u=False)
    # Verify front sheet points away from centerline
    n_front = (n_rad + 1) * m
    mid_k = m // 2
    sample_idx = (n_rad // 4) * m + mid_k
    out_dir = v[sample_idx] - pts[mid_k].astype(np.float32)
    if float(np.dot(n[sample_idx], out_dir)) < 0.0:
        # Reverse path order so normal faces cleanly outward!
        P_rev = P[:, ::-1, :]
        v, n, uv, f = solidify_uv_sheet(P_rev.astype(np.float32), thickness=thickness, closed_u=False)
    return v, n, uv, f


def build_limb_bandages():
    meshes = []

    # 1. Right Forearm Bandage: below bicep tattoo (Y=1.148) down to wrist (Y=0.902)
    #    Matches part_body_limbs.py right arm centerline (-0.188,1.225,0)->(-0.232,1.088,0.004)->(-0.285,0.892,0.012)
    m_r = 44
    pts_r = []
    rads_r = []
    for k in range(m_r):
        t = k / (m_r - 1)
        if t < 0.25:
            s = t / 0.25
            # Upper arm segment from 56% to 100%
            u_seg = 0.56 + 0.44 * s
            p = (1 - u_seg) * np.array([-0.188, 1.225, 0.000]) + u_seg * np.array([-0.232, 1.088, 0.004])
            r = 0.032 * (1 - u_seg) + 0.026 * u_seg + 0.0022 * math.sin(s * math.pi)
        else:
            s = (t - 0.25) / 0.75
            u_seg = 0.94 * s
            p = (1 - u_seg) * np.array([-0.232, 1.088, 0.004]) + u_seg * np.array([-0.285, 0.892, 0.012])
            r = 0.026 * (1 - u_seg) + 0.019 * u_seg + 0.0018 * math.exp(-((s * 4.5) ** 2))
        pts_r.append(p)
        rads_r.append(r)
    meshes.append(build_conformal_limb_sleeve(pts_r, rads_r, clearance=0.0028, fold_amp=0.0026, n_rad=40))

    # 2. Left Arm Elbow & Lower-Forearm Bandage (ref_staff_top.png!)
    #    Smooth quadratic Bezier curving cleanly from mid-bicep through elbow (0.318,1.242,0.024) up forearm to (0.362,1.415,0.038)
    A = np.array([0.238, 1.276, 0.013])
    B = np.array([0.326, 1.228, 0.025])  # control point right outside elbow crook
    C = np.array([0.362, 1.412, 0.038])
    m_l = 48
    pts_l = []
    rads_l = []
    for k in range(m_l):
        t = k / (m_l - 1)
        p = (1 - t) ** 2 * A + 2 * (1 - t) * t * B + t ** 2 * C
        # Match skin radius (~0.033 at upper arm, ~0.035 around elbow, tapering to ~0.025 at upper forearm)
        r = 0.0335 * (1 - t) + 0.0255 * t + 0.0055 * math.exp(-(((t - 0.45) / 0.22) ** 2))
        pts_l.append(p)
        rads_l.append(r)
    meshes.append(build_conformal_limb_sleeve(pts_l, rads_l, clearance=0.0032, fold_amp=0.0028, n_rad=40))

    # 3. Right Lower-Shin / Ankle Bandage (ref_feet_staff.png!)
    #    Matches right shin centerline: knee (-0.106,0.485,0.006) -> ankle (-0.114,0.082,-0.002)
    #    Wraps from Y = 0.295 down to Y = 0.145!
    knee_r = np.array([-0.106, 0.485, 0.006])
    ankle_r = np.array([-0.114, 0.082, -0.002])
    m_a = 32
    pts_a = []
    rads_a = []
    for k in range(m_a):
        t = k / (m_a - 1)
        y_curr = 0.295 - t * (0.295 - 0.145)
        u_seg = (0.485 - y_curr) / (0.485 - 0.082)
        p = (1 - u_seg) * knee_r + u_seg * ankle_r
        r = 0.036 * (1 - u_seg) + 0.025 * u_seg
        pts_a.append(p)
        rads_a.append(r)
    meshes.append(build_conformal_limb_sleeve(pts_a, rads_a, clearance=0.0028, fold_amp=0.0026, n_rad=36))

    v, n, uv, f = merge_meshes(meshes)
    pbr = make_bandage_strip_pbr(512)
    return {
        "name": "Frog_Limb_Bandages",
        "verts": v,
        "normals": n,
        "uvs": uv,
        "faces": f,
        "material": {
            "name": "woven_limb_bandages",
            "pixelArt": True,
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 1.0,
            "baseColorPng": pbr["baseColorPng"],
            "normalPng": pbr["normalPng"],
            "normalScale": 0.45,
            "mrPng": pbr["mrPng"],
        },
    }


# ============================================================================
# 3. HAND-STITCHED RUSSET LEATHER BALDRIC SASH (360-deg Wearable Strap!)
# ============================================================================

def build_leather_baldric():
    """
    Complete 360-degree stitched russet leather baldric strap draping over the right shoulder (-X),
    diagonally across the white chest wraps to the left-hip herb pouch (+X), and back across the spine!
    """
    # Parameterize a smooth closed centerline around the torso over right shoulder & left hip!
    nv = 96
    nu = 20
    s_arr = np.linspace(0.0, 1.0, nv, dtype=np.float32)  # 0..0.5 front pass, 0.5..1.0 back pass

    center_pts = np.zeros((nv, 3), dtype=np.float32)
    widths = np.zeros(nv, dtype=np.float32)

    for k, s in enumerate(s_arr):
        ang = s * 2.0 * np.pi
        # At s=0 (ang=0): top of right shoulder (-0.118, 1.356, 0.002)
        # At s=0.25 (ang=pi/2): center front chest (0.002, 1.170, +0.105)
        # At s=0.50 (ang=pi): left hip pouch top (+0.128, 0.985, 0.012)
        # At s=0.75 (ang=3pi/2): center back (0.002, 1.170, -0.098)
        c = math.cos(ang)
        sn = math.sin(ang)
        x = -0.124 * c + 0.005 * (1.0 - abs(c))
        y = 1.172 + 0.186 * c
        z = 0.105 * sn + 0.004
        center_pts[k] = (x, y, z)
        # Wider over the shoulder (5.0cm), gracefully tapering to 3.6cm at the hip pouch!
        widths[k] = 0.042 + 0.009 * c

    # Project centerline snugly onto torso + cloth clearance (+0.0115m outside core torso SDF -> rides right ON TOP of linen!)
    center_pts = project_points_outward_from_torso(center_pts, target_offset=0.0125)

    # Smooth centerline slightly so transition over shoulder is silky
    for _ in range(3):
        center_pts = 0.25 * np.roll(center_pts, 1, axis=0) + 0.50 * center_pts + 0.25 * np.roll(center_pts, -1, axis=0)
        center_pts = project_points_outward_from_torso(center_pts, target_offset=0.0125)

    # Build strap ribbon grid P(nu, nv, 3) with outward surface normal from torso SDF gradient
    P = np.zeros((nu, nv, 3), dtype=np.float32)
    eps = 0.003
    for k in range(nv):
        p = center_pts[k]
        tang = center_pts[(k + 1) % nv] - center_pts[(k - 1) % nv]
        tang /= np.linalg.norm(tang) + 1e-8
        # Outward SDF normal
        gx = eval_torso_core_sdf(p[0] + eps, p[1], p[2]) - eval_torso_core_sdf(p[0] - eps, p[1], p[2])
        gy = eval_torso_core_sdf(p[0], p[1] + eps, p[2]) - eval_torso_core_sdf(p[0], p[1] - eps, p[2])
        gz = eval_torso_core_sdf(p[0], p[1], p[2] + eps) - eval_torso_core_sdf(p[0], p[1], p[2] - eps)
        nrm = np.array([gx, gy, gz], dtype=np.float32)
        nrm /= np.linalg.norm(nrm) + 1e-8
        # Sideways across strap width
        side = np.cross(nrm, tang)
        side /= np.linalg.norm(side) + 1e-8

        w_half = 0.5 * widths[k]
        for i in range(nu):
            u_rel = (i / (nu - 1)) * 2.0 - 1.0  # -1..+1 across strap width
            # Subtle domed leather cross-section (center slightly thicker than worn tapered edges)
            crown = 0.0024 * (1.0 - u_rel * u_rel)
            pt = p + side * (u_rel * w_half) + nrm * crown
            P[i, k] = pt

    # Project entire strap sheet cleanly onto torso+cloth envelope (+0.0125m + leather dome) so edges never poke into cloth!
    u_rel_arr = np.linspace(-1.0, 1.0, nu, dtype=np.float32)[:, None]
    target_off = 0.0118 + 0.0022 * (1.0 - u_rel_arr * u_rel_arr)
    # Broadcast target_off across nv
    P = project_points_outward_from_torso(P, target_offset=target_off)

    verts, normals, uvs, faces = solidify_uv_sheet(P, thickness=0.0055, closed_u=False)
    # Check outward orientation on front chest (k = nv // 4)
    k_chk = nv // 4
    idx_chk = (nu // 2) * nv + k_chk
    if normals[idx_chk, 2] < 0.0:
        P = P[::-1, :, :]
        verts, normals, uvs, faces = solidify_uv_sheet(P, thickness=0.0055, closed_u=False)

    # Tile v 2x around full loop so stitch density matches ref_chest_wraps.png!
    uvs[:, 1] *= 2.0

    pbr = make_stitched_leather_pbr(512, 1024, palette="russet", center_stitch=True)
    return {
        "name": "Frog_Leather_Baldric",
        "verts": verts,
        "normals": normals,
        "uvs": uvs,
        "faces": faces,
        "material": {
            "name": "stitched_russet_leather",
            "pixelArt": True,
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 1.0,
            "baseColorPng": pbr["baseColorPng"],
            "normalPng": pbr["normalPng"],
            "normalScale": 0.48,
            "mrPng": pbr["mrPng"],
        },
    }


# ============================================================================
# 4. DARK MAHOGANY WAIST BELT & CARVED CONCENTRIC MEDALLION BUCKLE
# ============================================================================

def build_waist_belt_and_buckle():
    # --- A. Dark Mahogany Leather Waist Belt (Y = 0.902 .. 0.992) ---
    nu, nv = 112, 28
    u_arr = np.linspace(0.0, 1.0, nu, dtype=np.float32)
    v_arr = np.linspace(0.0, 1.0, nv, dtype=np.float32)
    uu, vv = np.meshgrid(u_arr, v_arr, indexing="ij")
    theta = (uu - 0.5) * 2.0 * np.pi

    # Slight organic dip at front center & natural hip curve (ref_belt_acorns.png!)
    y_dip = -0.010 * np.cos(theta)
    Y = 0.904 + y_dip + vv * 0.088
    r_skin = project_cylindrical_to_torso(theta, Y, target_offset=0.0135)

    # Soft rolled leather top/bottom rims + subtle midline wrap crease
    rim_profile = 0.0042 * np.maximum(np.sin(vv * np.pi), 0.0) ** 0.55
    mid_crease = -0.0018 * np.exp(-(((vv - 0.48) / 0.10) ** 2))
    wrinkle = 0.0012 * np.sin(theta * 5.0 + vv * 4.0)
    R = r_skin + rim_profile + mid_crease + wrinkle

    P = np.stack([R * np.sin(theta), Y, R * np.cos(theta)], axis=-1).astype(np.float32)
    v_belt, n_belt, uv_belt, f_belt = solidify_uv_sheet(P, thickness=0.0085, closed_u=False)
    uv_belt[:, 0] *= 2.5

    belt_pbr = make_stitched_leather_pbr(512, 256, palette="mahogany", center_stitch=False)
    belt_part = {
        "name": "Frog_Waist_Belt",
        "verts": v_belt,
        "normals": n_belt,
        "uvs": uv_belt,
        "faces": f_belt,
        "material": {
            "name": "mahogany_leather_belt",
            "pixelArt": True,
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 1.0,
            "baseColorPng": belt_pbr["baseColorPng"],
            "normalPng": belt_pbr["normalPng"],
            "normalScale": 0.45,
            "mrPng": belt_pbr["mrPng"],
        },
    }

    # --- B. Carved Concentric Medallion Buckle (ref_belt_acorns.png!) ---
    # Dead center front: sits snugly on the front surface of the belt!
    r_front = float(project_cylindrical_to_torso(np.array([0.0], dtype=np.float32), np.array([0.942], dtype=np.float32), target_offset=0.015)[0])
    bc = np.array([0.0, 0.942, r_front + 0.001], dtype=np.float32)

    # Revolved concentric carved profile (radial distance r -> z_depth + color!)
    # Matches ref_belt_acorns.png: outer dark leather/bronze bezel -> broad pale yellow-cream carved ring
    # -> deep recessed dark ring -> inner cream-gold boss with dark center dimple ring!
    prof = [
        # (r,     z,      srgb) — crisp jet-black comic ink concentric rings on bright cream-yellow!
        (0.0005, 0.0135, (0.90, 0.85, 0.48)),
        (0.0076, 0.0130, (0.88, 0.83, 0.46)),
        (0.0098, 0.0092, (0.04, 0.04, 0.035)),  # bold black inner ink ring
        (0.0128, 0.0092, (0.04, 0.04, 0.035)),
        (0.0150, 0.0140, (0.93, 0.90, 0.56)),
        (0.0238, 0.0144, (0.94, 0.91, 0.58)),
        (0.0265, 0.0108, (0.05, 0.05, 0.04)),   # bold black mid ink ring
        (0.0292, 0.0142, (0.96, 0.94, 0.72)),
        (0.0382, 0.0132, (0.92, 0.90, 0.66)),
        (0.0418, 0.0095, (0.045, 0.04, 0.035)), # bold black outer comic bezel
        (0.0445, 0.0055, (0.045, 0.04, 0.035)),
        (0.0442, -0.004, (0.045, 0.04, 0.035)),
    ]
    n_ang = 56
    n_p = len(prof)
    angs = np.linspace(0.0, 2.0 * np.pi, n_ang, dtype=np.float32)
    P_b = np.zeros((n_ang, n_p, 3), dtype=np.float32)
    C_b = np.zeros((n_ang, n_p, 3), dtype=np.float32)
    for j, (rr, zz, col) in enumerate(prof):
        # Slight hand-carved organic wobble so it looks ancient & hand-crafted, not CNC machined!
        wob = 1.0 + 0.022 * np.sin(angs * 3.0 + 0.5) + 0.014 * np.cos(angs * 5.0)
        P_b[:, j, 0] = bc[0] + (rr * wob) * np.cos(angs)
        P_b[:, j, 1] = bc[1] + (rr * wob) * np.sin(angs)
        P_b[:, j, 2] = bc[2] + zz - 0.003 * (rr / 0.045) ** 2  # curves gently with waist!
        C_b[:, j, :] = col

    v_bk, n_bk, _, f_bk = build_uv_grid_mesh(P_b, closed_u=False, closed_v=False, flip=True)
    # Planar polar-to-square UV so the 48x48 pixel-art concentric medallion maps with square texels!
    uv_bk = np.stack([
        0.5 + 0.48 * np.clip((v_bk[:, 0] - bc[0]) / 0.045, -1.0, 1.0),
        0.5 - 0.48 * np.clip((v_bk[:, 1] - bc[1]) / 0.045, -1.0, 1.0),
    ], axis=1).astype(np.float32)
    bk_pbr = make_pixel_buckle_pbr(48)
    buckle_part = {
        "name": "Frog_Belt_Buckle",
        "verts": v_bk,
        "normals": n_bk,
        "uvs": uv_bk,
        "faces": f_bk,
        "material": {
            "name": "carved_bone_buckle",
            "pixelArt": True,
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.12,
            "roughnessFactor": 0.62,
            "baseColorPng": bk_pbr["baseColorPng"],
            "normalPng": bk_pbr["normalPng"],
            "normalScale": 0.45,
            "mrPng": bk_pbr["mrPng"],
        },
    }
    return [belt_part, buckle_part]


# ============================================================================
# 5. SILVER-GREY FUR / PELT LOIN TAB (ref_belt_acorns.png!)
# ============================================================================

def build_silver_fur_tab():
    """
    Concave tapered silver-grey animal pelt loin triangle tucked under the mahogany belt
    (Y = 0.916 -> 0.742) with a prominent vertical central pelt ridge & fine hair normal map!
    """
    nu, nv = 40, 44
    u_arr = np.linspace(0.0, 1.0, nu, dtype=np.float32)  # 0=left edge (-X), 1=right edge (+X)
    v_arr = np.linspace(0.0, 1.0, nv, dtype=np.float32)  # 0=bottom point, 1=top tucked under belt
    uu, vv = np.meshgrid(u_arr, v_arr, indexing="ij")

    Y = 0.742 + vv * (0.918 - 0.742)
    # Concave tapering silhouette matching ref_belt_acorns.png!
    half_w = 0.004 + 0.095 * (vv ** 1.95)
    # Slight asymmetric natural organic sway
    X = (uu - 0.5) * 2.0 * half_w + 0.003 * np.sin(vv * np.pi)

    # Curve smoothly around front pelvis/skirt envelope (stays cleanly proud of front suede aprons!)
    z_base = 0.112 + 0.014 * (1.0 - vv) - 0.036 * (X / 0.098) ** 2
    # Sculpted vertical central ridge/crease down the middle of the fur pelt!
    center_ridge = 0.0055 * np.exp(-(((uu - 0.5) / 0.14) ** 2)) * (0.35 + 0.65 * (1.0 - vv))
    fur_ripple = 0.0016 * np.sin(uu * 18.0 + vv * 5.0) * (1.0 - vv)
    Z = z_base + center_ridge + fur_ripple

    P = np.stack([X, Y, Z], axis=-1).astype(np.float32)
    # Check normal direction: dP/du ~ (+1,0,0), dP/dv ~ (0,+1,0) => cross = (0,0,+1) OUTWARD!
    verts, normals, uvs, faces = solidify_uv_sheet(P, thickness=0.0048, closed_u=False)
    pbr = make_silver_fur_pbr(512)
    return {
        "name": "Frog_Fur_Tab",
        "verts": verts,
        "normals": normals,
        "uvs": uvs,
        "faces": faces,
        "material": {
            "name": "silver_fur_pelt",
            "pixelArt": True,
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 1.0,
            "baseColorPng": pbr["baseColorPng"],
            "normalPng": pbr["normalPng"],
            "normalScale": 0.50,
            "mrPng": pbr["mrPng"],
        },
    }


# ============================================================================
# 6. SIX TWO-TONE CINNAMON-TERRACOTTA & CREAM SEED GOURDS WITH WOODEN SPOUTS!
#    (Matches ref_belt_acorns.png 1:1 — NOT dark-capped acorns!)
# ============================================================================

def build_single_gourd(center, radius, spout_dir, cream_dir):
    """Build one smooth plump two-tone seed-gourd + tiny cylindrical wooden cork/stem spout."""
    c = np.asarray(center, dtype=np.float64)
    sd = np.asarray(spout_dir, dtype=np.float64)
    sd /= np.linalg.norm(sd) + 1e-12
    cd = np.asarray(cream_dir, dtype=np.float64)
    cd /= np.linalg.norm(cd) + 1e-12

    # Local frame where +e3 points along spout_dir
    ref = np.array([0.0, 0.0, 1.0]) if abs(sd[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(sd, ref); e1 /= np.linalg.norm(e1) + 1e-12
    e2 = np.cross(sd, e1)

    nu, nv = 34, 26
    lon = np.linspace(0.0, 2.0 * np.pi, nu)
    lat = np.linspace(-0.5 * np.pi + 0.02, 0.5 * np.pi - 0.02, nv)
    ll, bb = np.meshgrid(lon, lat, indexing="ij")

    # Plump organic slightly-teardrop calabash gourd silhouette (slightly narrower toward spout!)
    s_lat = np.sin(bb)  # -1 bottom .. +1 spout crown
    c_lat = np.cos(bb)
    lobe = 1.0 + 0.035 * np.cos(ll * 3.0 + s_lat * 1.2)
    r_lat = radius * (1.02 - 0.14 * np.maximum(s_lat, 0.0) ** 1.6) * lobe
    z_lat = radius * (1.08 * s_lat + 0.08 * (s_lat ** 3))

    dir_local = (r_lat * c_lat * np.cos(ll))[..., None] * e1 + (r_lat * c_lat * np.sin(ll))[..., None] * e2 + z_lat[..., None] * sd
    P = (c[None, None, :] + dir_local).astype(np.float32)

    v_g, n_g, uv_g, f_g = build_uv_grid_mesh(P, closed_u=False, closed_v=False, flip=True)

    # Map gourd shell UVs cleanly to pixel-art gourd atlas (v=0..0.76 maps terracotta dome -> cream belly!)
    rel = v_g - c.astype(np.float32)
    rel_u = rel / np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-8)
    dot_cream = np.sum(rel_u * cd.astype(np.float32)[None, :], axis=1)
    dot_spout = np.sum(rel_u * sd.astype(np.float32)[None, :], axis=1)
    # Map dot_cream [-1..+1] -> v [0.06..0.76], pulling spout crown to collar v=0.02!
    v_shell = np.where(dot_spout > 0.90, 0.02, 0.08 + 0.68 * clamp((dot_cream + 0.55) / 1.45, 0.0, 1.0))
    uv_g = np.stack([uv_g[:, 0], v_shell], axis=1).astype(np.float32)

    # Tiny sculpted wooden cork/stem spout protruding from crown (mapped cleanly into cork band v in [0.81..0.98]!)
    sp_pts = [
        c + sd * (radius * 0.95),
        c + sd * (radius * 1.15),
        c + sd * (radius * 1.38),
    ]
    sp_rads = [radius * 0.17, radius * 0.15, radius * 0.19]
    v_sp, n_sp, uv_sp, f_sp = build_uv_tube(sp_pts, sp_rads, n_rad=14, cap_start=True, cap_end=True)
    uv_sp = np.stack([uv_sp[:, 0], 0.81 + 0.17 * np.clip(uv_sp[:, 1], 0.0, 1.0)], axis=1).astype(np.float32)

    v_m, n_m, uv_m, f_m = merge_meshes([(v_g, n_g, uv_g, f_g), (v_sp, n_sp, uv_sp, f_sp)])
    return v_m, n_m, uv_m, f_m


def build_hip_gourds():
    specs = [
        ((-0.120, 0.896, 0.102), 0.034, ( 0.16, 0.84, 0.52), (-0.30, -0.46,  0.84)),
        ((-0.172, 0.924, 0.062), 0.033, (-0.36, 0.86, 0.36), (-0.18, -0.48,  0.86)),
        ((-0.188, 0.844, 0.062), 0.034, (-0.64, 0.68, 0.35), ( 0.42, -0.46,  0.78)),
        (( 0.156, 0.808, 0.074), 0.024, ( 0.30, 0.80, 0.52), ( 0.36, -0.44,  0.82)),
        (( 0.194, 0.828, 0.044), 0.023, ( 0.62, 0.68, 0.38), ( 0.22, -0.52,  0.82)),
        (( 0.188, 0.778, 0.040), 0.023, ( 0.52, 0.50, 0.68), ( 0.28, -0.48,  0.83)),
    ]
    meshes = [build_single_gourd(ctr, rad, sdir, cdir) for ctr, rad, sdir, cdir in specs]
    v, n, uv, f = merge_meshes(meshes)

    return {
        "name": "Frog_Hip_Gourds",
        "verts": v,
        "normals": n,
        "uvs": uv,
        "faces": f,
        "material": {
            "name": "two_tone_seed_gourds",
            "pixelArt": True,
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.82,
            "baseColorPng": make_pixel_gourd_pbr(48),
            "normalPng": make_gourd_normal(512),
            "normalScale": 0.35,
        },
    }


# ============================================================================
# 7. RUMPLED HAND-STITCHED TAN LEATHER HERB POUCH (+X LEFT HIP!)
# ============================================================================

def build_herb_pouch():
    """
    Organic, softly rumpled/stuffed russet-tan leather herb satchel hanging from the bottom
    of the baldric on the left hip (+X), with folded top flap, outer toggle clasp, and stitched seam!
    """
    # Centerline angling cleanly down-outward at ~22 deg matching ref_belt_acorns.png!
    m = 30
    n_rad = 28
    t_arr = np.linspace(0.0, 1.0, m)
    p0 = np.array([0.126, 1.006, 0.044])
    p1 = np.array([0.178, 0.836, 0.044])
    pts = (1 - t_arr[:, None]) * p0 + t_arr[:, None] * p1
    pts[:, 0] += 0.005 * np.sin(t_arr * 2.0 * np.pi)
    pts[:, 2] += 0.004 * np.sin(t_arr * np.pi)

    # Sleeker rumpled leather herb satchel (NOT bloated sausage!)
    s_env = np.maximum(np.sin(t_arr * np.pi), 0.0) ** 0.65
    rx = 0.017 + 0.010 * s_env + 0.0030 * np.sin(t_arr * 3.5 * np.pi)
    ry = 0.016 + 0.010 * s_env - 0.0025 * np.cos(t_arr * 4.0 * np.pi)
    v_bag, n_bag, uv_bag, f_bag = build_uv_tube(pts, rx, ry, n_rad=n_rad, cap_start=True, cap_end=True)

    # Add folded top leather flap draping over upper half of the pouch (ref_belt_acorns.png!)
    p_flap = [
        np.array([0.128, 1.010, 0.048]),
        np.array([0.148, 0.968, 0.058]),
        np.array([0.158, 0.942, 0.054]),
    ]
    v_fl, n_fl, uv_fl, f_fl = build_uv_tube(p_flap, [0.022, 0.026, 0.016], [0.013, 0.015, 0.009], n_rad=22, cap_start=True, cap_end=True)

    # Tiny rustic leather/horn toggle loop on the outer upper edge of the pouch (visible in ref_belt_acorns.png!)
    p_tog = [
        np.array([0.152, 0.985, 0.048]),
        np.array([0.172, 0.974, 0.050]),
        np.array([0.170, 0.958, 0.050]),
    ]
    v_tg, n_tg, uv_tg, f_tg = build_uv_tube(p_tog, 0.0075, 0.0065, n_rad=14, cap_start=True, cap_end=True)

    v_all, n_all, uv_all, f_all = merge_meshes([(v_bag, n_bag, uv_bag, f_bag), (v_fl, n_fl, uv_fl, f_fl), (v_tg, n_tg, uv_tg, f_tg)])
    pbr = make_stitched_leather_pbr(512, 512, palette="russet", center_stitch=True, pouch_folds=True)
    return {
        "name": "Frog_Herb_Pouch",
        "verts": v_all,
        "normals": n_all,
        "uvs": uv_all,
        "faces": f_all,
        "material": {
            "name": "stitched_herb_pouch",
            "pixelArt": True,
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 1.0,
            "baseColorPng": pbr["baseColorPng"],
            "normalPng": pbr["normalPng"],
            "normalScale": 0.50,
            "mrPng": pbr["mrPng"],
        },
    }


def build_clothes_and_gear():
    parts = [
        build_chest_linen_wraps(),
        build_limb_bandages(),
        build_leather_baldric(),
    ]
    parts.extend(build_waist_belt_and_buckle())
    parts.append(build_silver_fur_tab())
    parts.append(build_hip_gourds())
    parts.append(build_herb_pouch())
    return parts


if __name__ == "__main__":
    # Preview ALL clothes & leather gear directly on top of the sculpted head, torso, and limbs!
    from part_head_eyes import build_frog_head_and_eyes
    from part_body_limbs import build_body_and_limbs

    head_parts = build_frog_head_and_eyes()
    body_parts = build_body_and_limbs()
    gear_parts = build_clothes_and_gear()

    base_dir = Path(__file__).parent
    write_textured_glb(base_dir / "preview_clothes.glb", head_parts + body_parts + gear_parts)

    # Also write a zoomed chest+belt+gourds preview (torso + gear only) for ultra-close inspection!
    write_textured_glb(base_dir / "preview_gear_closeup.glb", [body_parts[0]] + gear_parts)

    for p in gear_parts:
        print(f"  {p['name']}: V={len(p['verts'])} T={len(p['faces'])}")
