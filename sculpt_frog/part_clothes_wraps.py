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
    1024x1024 realistic unbleached woven linen cloth PBR set with:
      - Hand-loomed warp & weft thread grain + slub variations
      - Authentic overlapping diagonal shoulder-to-rib bandage strips + criss-cross waist strips
      - Deep realistic ambient-occluded cloth crevices (NOT flat cartoon lines!)
    """
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)
    # Note: image row 0 is v=0 (bottom waist) or v=1 (top)? In glTF UV (0,0) is TOP-LEFT of image!
    # So row y_img corresponds to v_uv = y_img / (size - 1) directly!
    uu, vv = np.meshgrid(u, v)  # shape (size, size): row=v, col=u

    # Fine hand-loomed warp & weft linen thread weave
    slub = fbm_2d(size, size, octaves=5, seed=101, tileable=True)
    warp = 0.5 + 0.5 * np.sin(uu * 2.0 * np.pi * 170.0 + slub * 1.4)
    weft = 0.5 + 0.5 * np.sin(vv * 2.0 * np.pi * 150.0 - slub * 1.4)
    weave = 0.55 * warp + 0.45 * weft
    micro = fbm_2d(size, size, octaves=6, seed=107, tileable=True)

    # Periodic horizontal angle theta in [-pi, pi], front center is u=0.5 (theta=0)
    theta = (uu - 0.5) * 2.0 * np.pi

    # Layered overlapping cloth wrap bands matching ref_chest_wraps.png:
    # 1. Upper diagonal sweep (from right shoulder -X down-left across chest)
    ph_diag = vv * 6.4 + np.sin(theta) * 1.45 + 0.35 * np.cos(theta) + (slub - 0.5) * 0.22
    frac_diag = ph_diag - np.floor(ph_diag)
    # Asymmetric stepped cloth strip: soft arched pillow + crisp tucked-under edge shadow at frac ~ 0.0..0.10
    step_diag = smoothstep(0.0, 0.14, frac_diag) * (1.0 - 0.18 * smoothstep(0.84, 1.0, frac_diag))
    crevice_diag = 1.0 - smoothstep(0.0, 0.11, frac_diag)

    # 2. Lower criss-crossing waist bands (opposite + shallow diagonal angle)
    ph_cross1 = vv * 5.2 - np.sin(theta) * 0.82 + 0.25 * np.cos(2.0 * theta) + (slub - 0.5) * 0.24
    frac_c1 = ph_cross1 - np.floor(ph_cross1)
    step_c1 = smoothstep(0.0, 0.15, frac_c1) * (1.0 - 0.16 * smoothstep(0.85, 1.0, frac_c1))
    crevice_c1 = 1.0 - smoothstep(0.0, 0.11, frac_c1)

    ph_cross2 = vv * 4.5 + np.sin(theta) * 0.65 - 0.2 * np.cos(theta) + (slub - 0.5) * 0.20
    frac_c2 = ph_cross2 - np.floor(ph_cross2)
    step_c2 = smoothstep(0.0, 0.14, frac_c2)
    crevice_c2 = 1.0 - smoothstep(0.0, 0.10, frac_c2)

    # Blend upper diagonal sash (v > 0.45) smoothly into criss-crossed waist strips (v < 0.52)
    upper_w = smoothstep(0.38, 0.62, vv)
    lower_step = 0.58 * step_c1 + 0.42 * step_c2
    lower_crev = np.maximum(crevice_c1 * 0.85, crevice_c2 * 0.72)

    # Fine taut tension wrinkles running along the cloth grain
    wrinkle_u = 0.5 + 0.5 * np.sin((vv * 24.0 + np.sin(theta) * 5.2) * np.pi + slub * 3.5)
    wrinkle_l = 0.5 + 0.5 * np.sin((vv * 20.0 - np.sin(theta) * 3.1) * np.pi + slub * 3.0)
    wrinkles = upper_w * wrinkle_u + (1.0 - upper_w) * wrinkle_l

    strip_h = upper_w * step_diag + (1.0 - upper_w) * lower_step
    crev_ao = clamp(upper_w * crevice_diag + (1.0 - upper_w) * lower_crev, 0.0, 1.0)

    # Deep natural shadowed fold under the right armpit & waist cinch
    belt_ao = 1.0 - smoothstep(0.0, 0.12, vv)
    top_hem_ao = 1.0 - smoothstep(0.92, 1.0, vv)

    # Combined height map for crisp fabric normal map!
    height = (
        0.52 * strip_h
        + 0.14 * wrinkles
        + 0.22 * weave
        + 0.12 * micro
    )
    height = np.clip(height, 0.0, 1.0)

    # Realistic unbleached off-white linen albedo (warm ivory highlights, weathered taupe-grey crevices)
    linen_hi = np.array([0.94, 0.92, 0.88], dtype=np.float32)
    linen_mid = np.array([0.82, 0.79, 0.73], dtype=np.float32)
    linen_shd = np.array([0.36, 0.34, 0.31], dtype=np.float32)

    # Subtle weathered stains / organic cloth tonal variation
    tint = clamp(0.45 + 0.35 * strip_h + 0.12 * (weave - 0.5) - 0.18 * (slub - 0.5), 0.0, 1.0)
    rgb = linen_mid[None, None, :] * (1.0 - tint[..., None]) + linen_hi[None, None, :] * tint[..., None]
    # Darken overlapped strip shadows & belt tuck AO realistically (bolder fold depth for ref_chest_wraps.png!)
    shadow_amt = clamp(crev_ao * 0.82 + (1.0 - wrinkles) * 0.18 + belt_ao * 0.42 + top_hem_ao * 0.18, 0.0, 0.88)
    rgb = rgb * (1.0 - shadow_amt[..., None]) + linen_shd[None, None, :] * shadow_amt[..., None]

    # Roughness (G channel) + Metallic (B=0): matte tactile cloth!
    rough = clamp(0.84 + 0.12 * shadow_amt - 0.04 * weave, 0.76, 0.98)
    mr = np.zeros((size, size, 3), dtype=np.uint8)
    mr[..., 1] = (rough * 255).astype(np.uint8)

    return {
        "baseColorPng": array_to_png_bytes((np.clip(rgb, 0, 1) * 255).astype(np.uint8)),
        "normalPng": height_to_normal_png(height, strength=3.4),
        "mrPng": array_to_png_bytes(mr),
    }


def make_bandage_strip_pbr(size=512):
    """512x512 tight criss-crossing limb bandage linen texture (forearms, elbow, right shin)."""
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    slub = fbm_2d(size, size, octaves=5, seed=131, tileable=True)
    warp = 0.5 + 0.5 * np.sin(uu * 2.0 * np.pi * 110.0 + slub * 1.2)
    weft = 0.5 + 0.5 * np.sin(vv * 2.0 * np.pi * 110.0 - slub * 1.2)
    weave = 0.5 * warp + 0.5 * weft

    # Two intersecting diagonal bandage strip families (+helical and -helical!)
    p1 = vv * 5.0 + uu * 2.0 + (slub - 0.5) * 0.18
    f1 = p1 - np.floor(p1)
    s1 = smoothstep(0.0, 0.15, f1) * (1.0 - 0.15 * smoothstep(0.85, 1.0, f1))
    c1 = 1.0 - smoothstep(0.0, 0.12, f1)

    p2 = vv * 4.0 - uu * 2.0 + 0.45 + (slub - 0.5) * 0.18
    f2 = p2 - np.floor(p2)
    s2 = smoothstep(0.0, 0.15, f2) * (1.0 - 0.15 * smoothstep(0.85, 1.0, f2))
    c2 = 1.0 - smoothstep(0.0, 0.12, f2)

    # Alternate which strip sits on top for authentic woven criss-cross overlap!
    top_mask = smoothstep(0.35, 0.65, 0.5 + 0.5 * np.sin(vv * 2.0 * np.pi * 3.0 + uu * 2.0 * np.pi))
    strip_h = top_mask * s1 + (1.0 - top_mask) * s2
    crev = clamp(np.maximum(c1 * (0.45 + 0.55 * top_mask), c2 * (0.45 + 0.55 * (1.0 - top_mask))), 0.0, 1.0)

    height = np.clip(0.58 * strip_h + 0.28 * weave + 0.14 * slub, 0.0, 1.0)

    hi = np.array([0.93, 0.91, 0.87], dtype=np.float32)
    mid = np.array([0.79, 0.77, 0.71], dtype=np.float32)
    shd = np.array([0.32, 0.30, 0.28], dtype=np.float32)

    t = clamp(0.45 + 0.40 * strip_h + 0.10 * (weave - 0.5), 0.0, 1.0)
    rgb = mid[None, None, :] * (1.0 - t[..., None]) + hi[None, None, :] * t[..., None]
    sh_amt = clamp(crev * 0.76 + (1.0 - strip_h) * 0.18, 0.0, 0.86)
    rgb = rgb * (1.0 - sh_amt[..., None]) + shd[None, None, :] * sh_amt[..., None]

    rough = clamp(0.85 + 0.11 * sh_amt, 0.78, 0.98)
    mr = np.zeros((size, size, 3), dtype=np.uint8)
    mr[..., 1] = (rough * 255).astype(np.uint8)

    return {
        "baseColorPng": array_to_png_bytes((np.clip(rgb, 0, 1) * 255).astype(np.uint8)),
        "normalPng": height_to_normal_png(height, strength=3.4),
        "mrPng": array_to_png_bytes(mr),
    }


def make_stitched_leather_pbr(w=512, h=1024, palette="russet", center_stitch=True):
    """
    Rich pebbled tanned leather PBR with authentic indented hand-sewn whip-stitch seam!
    palette='russet' for baldric & herb pouch; palette='mahogany' for dark waist belt.
    """
    u = np.linspace(0.0, 1.0, w, dtype=np.float32)
    v = np.linspace(0.0, 1.0, h, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    grain1 = fbm_2d(h, w, octaves=6, seed=211, tileable=True)
    grain2 = fbm_2d(h, w, octaves=4, seed=223, tileable=True)
    # Pebbled leather cells
    pebble = clamp(0.55 * grain1 + 0.45 * np.abs(grain2 - 0.5) * 2.0, 0.0, 1.0)

    if palette == "russet":
        c_mid = np.array([0.70, 0.43, 0.25], dtype=np.float32)
        c_hi  = np.array([0.82, 0.55, 0.35], dtype=np.float32)
        c_dk  = np.array([0.33, 0.18, 0.10], dtype=np.float32)
    else:  # dark mahogany waist belt (ref_belt_acorns.png!)
        c_mid = np.array([0.38, 0.17, 0.12], dtype=np.float32)
        c_hi  = np.array([0.50, 0.24, 0.17], dtype=np.float32)
        c_dk  = np.array([0.17, 0.07, 0.05], dtype=np.float32)

    # Edge wear highlights + dark bevel border:
    # For straps (center_stitch=True) bevel u-edges; for horizontal belts (center_stitch=False) bevel v-edges!
    if center_stitch:
        edge_dist = np.minimum(uu, 1.0 - uu)
    else:
        edge_dist = np.minimum(vv, 1.0 - vv)
    edge_bevel = smoothstep(0.0, 0.08, edge_dist)
    edge_rub = smoothstep(0.05, 0.12, edge_dist) * (1.0 - smoothstep(0.14, 0.26, edge_dist))

    height = 0.62 * edge_bevel + 0.24 * pebble + 0.14 * grain1
    stitch_dark = np.zeros((h, w), dtype=np.float32)

    if center_stitch:
        # Organic slightly wandering hand-cut leather seam down the middle (u ~ 0.50)
        seam_u = 0.50 + 0.022 * np.sin(vv * 2.0 * np.pi * 7.0 + grain2 * 2.0)
        d_seam = np.abs(uu - seam_u)
        seam_groove = 1.0 - smoothstep(0.006, 0.024, d_seam)
        height -= 0.28 * seam_groove
        stitch_dark = np.maximum(stitch_dark, seam_groove * 0.72)

        # Crisp hand-sewn cross-stitches / whip-stitches crossing the seam (ref_chest_wraps.png!)
        n_st = 34
        rng = np.random.default_rng(77)
        for k in range(n_st):
            vc = (k + 0.5) / n_st + rng.uniform(-0.005, 0.005)
            uc = 0.50 + 0.022 * math.sin(vc * 2.0 * math.pi * 7.0)
            ang = rng.uniform(-0.48, 0.48)
            half_len = rng.uniform(0.095, 0.135)
            # Distance to tilted stitch segment in (u, v*aspect) space
            aspect = h / float(w)
            du = uu - uc
            dv = (vv - vc) * aspect
            ca, sa = math.cos(ang), math.sin(ang)
            along = du * ca + dv * sa
            perp = -du * sa + dv * ca
            clamped = np.clip(along, -half_len, half_len)
            dist = np.sqrt((along - clamped) ** 2 + perp ** 2)
            st_m = 1.0 - smoothstep(0.008, 0.019, dist)
            # Raised waxed cord thread + dark punctured holes at stitch ends
            hole_d = np.minimum(
                np.sqrt((along - half_len) ** 2 + perp ** 2),
                np.sqrt((along + half_len) ** 2 + perp ** 2),
            )
            hole_m = 1.0 - smoothstep(0.010, 0.024, hole_d)
            height = height + 0.16 * st_m - 0.18 * hole_m
            stitch_dark = np.maximum(stitch_dark, np.maximum(st_m * 0.84, hole_m * 0.70))
    else:
        # Subtle horizontal leather wrap crease down the belt midline (ref_belt_acorns.png!)
        mid_groove = 1.0 - smoothstep(0.015, 0.075, np.abs(vv - 0.48 + 0.04 * (grain2 - 0.5)))
        height -= 0.16 * mid_groove
        stitch_dark = np.maximum(stitch_dark, mid_groove * 0.45)

    height = np.clip(height, 0.0, 1.0)
    rgb = c_mid[None, None, :] * (1.0 - 0.35 * pebble[..., None]) + c_hi[None, None, :] * (0.35 * pebble[..., None])
    rgb = rgb * (1.0 - 0.25 * edge_rub[..., None]) + c_hi[None, None, :] * (0.25 * edge_rub[..., None])
    dark_amt = clamp((1.0 - edge_bevel) * 0.65 + stitch_dark, 0.0, 0.90)
    rgb = rgb * (1.0 - dark_amt[..., None]) + c_dk[None, None, :] * dark_amt[..., None]

    rough = clamp(0.60 + 0.22 * (1.0 - pebble) + 0.16 * stitch_dark - 0.08 * edge_rub, 0.46, 0.95)
    mr = np.zeros((h, w, 3), dtype=np.uint8)
    mr[..., 1] = (rough * 255).astype(np.uint8)

    return {
        "baseColorPng": array_to_png_bytes((np.clip(rgb, 0, 1) * 255).astype(np.uint8)),
        "normalPng": height_to_normal_png(height, strength=3.0),
        "mrPng": array_to_png_bytes(mr),
    }


def make_silver_fur_pbr(size=512):
    """512x512 directional silver-grey animal pelt / fur loin tab PBR (ref_belt_acorns.png!)."""
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    # Vertical fine fur hair strands (stretched vertically 16:1!)
    rng = np.random.default_rng(313)
    raw = rng.random((size // 8, size)).astype(np.float32)
    strands = cv2.resize(raw, (size, size), interpolation=cv2.INTER_CUBIC)
    strands = gaussian_filter(strands, sigma=(6.0, 0.8))
    strands = (strands - strands.min()) / (strands.max() - strands.min() + 1e-8)

    macro = fbm_2d(size, size, octaves=4, seed=317, tileable=False)

    # Central vertical parting ridge + shadowed fur roots under top belt (v near 1.0!)
    center_crease = 1.0 - smoothstep(0.015, 0.09, np.abs(uu - 0.50))
    top_roots = smoothstep(0.76, 0.98, vv) * (0.45 + 0.55 * (1.0 - strands))
    side_shade = smoothstep(0.28, 0.49, np.abs(uu - 0.50))

    c_hi  = np.array([0.84, 0.87, 0.88], dtype=np.float32)
    c_mid = np.array([0.60, 0.64, 0.66], dtype=np.float32)
    c_dk  = np.array([0.20, 0.22, 0.24], dtype=np.float32)

    t = clamp(0.35 + 0.45 * strands + 0.20 * macro, 0.0, 1.0)
    rgb = c_mid[None, None, :] * (1.0 - t[..., None]) + c_hi[None, None, :] * t[..., None]
    shd = clamp(top_roots * 0.72 + center_crease * 0.34 + side_shade * 0.35, 0.0, 0.82)
    rgb = rgb * (1.0 - shd[..., None]) + c_dk[None, None, :] * shd[..., None]

    height = np.clip(0.55 * strands + 0.25 * macro - 0.20 * center_crease, 0.0, 1.0)
    rough = clamp(0.76 + 0.14 * (1.0 - strands), 0.68, 0.95)
    mr = np.zeros((size, size, 3), dtype=np.uint8)
    mr[..., 1] = (rough * 255).astype(np.uint8)

    return {
        "baseColorPng": array_to_png_bytes((np.clip(rgb, 0, 1) * 255).astype(np.uint8)),
        "normalPng": height_to_normal_png(height, strength=2.6),
        "mrPng": array_to_png_bytes(mr),
    }


def make_gourd_normal(size=512):
    n1 = fbm_2d(size, size, octaves=5, seed=409, tileable=True)
    n2 = fbm_2d(size, size, octaves=4, seed=419, tileable=True)
    return height_to_normal_png(0.6 * n1 + 0.4 * n2, strength=0.75)


def make_bone_buckle_pbr(size=512):
    """512x512 carved aged-bone / warm gold medallion buckle PBR."""
    n1 = fbm_2d(size, size, octaves=5, seed=503, tileable=True)
    n2 = fbm_2d(size, size, octaves=4, seed=509, tileable=True)
    h = np.clip(0.65 * n1 + 0.35 * n2, 0.0, 1.0)
    mr = np.zeros((size, size, 3), dtype=np.uint8)
    mr[..., 1] = ((0.36 + 0.16 * (1.0 - h)) * 255).astype(np.uint8)
    mr[..., 2] = int(0.18 * 255)
    return {
        "normalPng": height_to_normal_png(h, strength=1.1),
        "mrPng": array_to_png_bytes(mr),
    }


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
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 1.0,
            "baseColorPng": pbr["baseColorPng"],
            "normalPng": pbr["normalPng"],
            "normalScale": 1.15,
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
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 1.0,
            "baseColorPng": pbr["baseColorPng"],
            "normalPng": pbr["normalPng"],
            "normalScale": 1.15,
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
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 1.0,
            "baseColorPng": pbr["baseColorPng"],
            "normalPng": pbr["normalPng"],
            "normalScale": 1.10,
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
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 1.0,
            "baseColorPng": belt_pbr["baseColorPng"],
            "normalPng": belt_pbr["normalPng"],
            "normalScale": 1.0,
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
        # (r,     z,      srgb)
        (0.0005, 0.0135, (0.85, 0.80, 0.45)),  # center button dome
        (0.0080, 0.0130, (0.83, 0.78, 0.44)),
        (0.0102, 0.0092, (0.18, 0.16, 0.11)),  # crisp inner dark carved ring
        (0.0124, 0.0092, (0.18, 0.16, 0.11)),
        (0.0148, 0.0140, (0.90, 0.87, 0.56)),  # middle raised pale-gold disc
        (0.0235, 0.0144, (0.92, 0.89, 0.58)),
        (0.0265, 0.0110, (0.30, 0.27, 0.18)),  # outer subtle ring groove
        (0.0292, 0.0142, (0.94, 0.91, 0.65)),  # wide outer cream-bone bevel rim
        (0.0385, 0.0132, (0.88, 0.85, 0.60)),
        (0.0422, 0.0095, (0.24, 0.18, 0.12)),  # dark weathered bronze/leather outer bezel
        (0.0445, 0.0055, (0.20, 0.14, 0.10)),
        (0.0442, -0.004, (0.18, 0.12, 0.08)),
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

    v_bk, n_bk, uv_bk, f_bk = build_uv_grid_mesh(P_b, closed_u=False, closed_v=False, flip=True)
    c_bk = np.power(C_b.reshape(-1, 3), 2.2).astype(np.float32)
    bk_pbr = make_bone_buckle_pbr(512)
    buckle_part = {
        "name": "Frog_Belt_Buckle",
        "verts": v_bk,
        "normals": n_bk,
        "uvs": uv_bk,
        "colors": c_bk,
        "faces": f_bk,
        "material": {
            "name": "carved_bone_buckle",
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.15,
            "roughnessFactor": 0.52,
            "normalPng": bk_pbr["normalPng"],
            "normalScale": 0.65,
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
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 1.0,
            "baseColorPng": pbr["baseColorPng"],
            "normalPng": pbr["normalPng"],
            "normalScale": 1.25,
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

    # Two-tone natural seed-gourd coloration (cinnamon-terracotta dome + pale cream crescent underside!)
    rel = v_g - c.astype(np.float32)
    rel_u = rel / np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-8)
    dot_cream = np.sum(rel_u * cd.astype(np.float32)[None, :], axis=1)
    # Organic slightly curved seam line between terracotta and cream (clean crescent on lower-front ~1/3!)
    wob = 0.07 * np.sin(rel_u[:, 0] * 7.0 + rel_u[:, 1] * 6.0)
    cream_mask = smoothstep(0.32, 0.46, dot_cream + wob)
    # Dark collar shadow right around the base of the wooden spout
    dot_spout = np.sum(rel_u * sd.astype(np.float32)[None, :], axis=1)
    collar_shd = smoothstep(0.89, 0.98, dot_spout)

    c_terra = np.array([0.76, 0.47, 0.28], dtype=np.float32)
    c_terra_dk = np.array([0.52, 0.29, 0.16], dtype=np.float32)
    c_cream = np.array([0.92, 0.85, 0.67], dtype=np.float32)
    c_seam = np.array([0.22, 0.12, 0.07], dtype=np.float32)

    mottle = 0.5 + 0.25 * np.sin(v_g[:, 0] * 95 + v_g[:, 1] * 85)
    base = c_terra * (1.0 - 0.18 * mottle[:, None]) + c_terra_dk * (0.18 * mottle[:, None])
    srgb_g = base * (1.0 - cream_mask[:, None]) + c_cream * cream_mask[:, None]
    srgb_g = srgb_g * (1.0 - 0.65 * collar_shd[:, None]) + c_seam * (0.65 * collar_shd[:, None])

    # Tiny sculpted wooden cork/stem spout protruding from crown!
    sp_pts = [
        c + sd * (radius * 0.95),
        c + sd * (radius * 1.15),
        c + sd * (radius * 1.38),
    ]
    sp_rads = [radius * 0.17, radius * 0.15, radius * 0.19]  # slightly flared rim!
    v_sp, n_sp, uv_sp, f_sp = build_uv_tube(sp_pts, sp_rads, n_rad=14, cap_start=True, cap_end=True)
    # Cork wood color (warm pale-brown driftwood cork with dark top hollow)
    c_cork = np.array([0.66, 0.50, 0.35], dtype=np.float32)
    c_cork_dk = np.array([0.28, 0.19, 0.12], dtype=np.float32)
    tip_t = np.clip((np.sum((v_sp - sp_pts[0].astype(np.float32)) * sd.astype(np.float32)[None, :], axis=1)) / (radius * 0.45), 0.0, 1.0)
    srgb_sp = c_cork * (1.0 - 0.35 * (1.0 - tip_t[:, None])) + c_cork_dk * (0.35 * (1.0 - tip_t[:, None]))

    v_m, n_m, uv_m, f_m = merge_meshes([(v_g, n_g, uv_g, f_g), (v_sp, n_sp, uv_sp, f_sp)])
    col_m = np.concatenate([srgb_g, srgb_sp], axis=0)
    return v_m, n_m, uv_m, f_m, col_m


def build_hip_gourds():
    # Exact 6 gourds matching ref_belt_acorns.png:
    # 3 plump gourds clustered on Right Hip (-X), 3 smaller gourds dangling under Left Herb Pouch (+X)!
    specs = [
        # Right hip (-X): cleanly outside the suede skirt & belt (zero skirt-gourd clipping!)
        ((-0.120, 0.896, 0.102), 0.034, ( 0.16, 0.84, 0.52), (-0.30, -0.46,  0.84)),  # front-inner
        ((-0.172, 0.924, 0.062), 0.033, (-0.36, 0.86, 0.36), (-0.18, -0.48,  0.86)),  # upper-outer
        ((-0.188, 0.844, 0.062), 0.034, (-0.64, 0.68, 0.35), ( 0.42, -0.46,  0.78)),  # lower-outer
        # Left hip (+X) cleanly beneath stitched herb pouch:
        (( 0.156, 0.808, 0.074), 0.024, ( 0.30, 0.80, 0.52), ( 0.36, -0.44,  0.82)),  # front-inner
        (( 0.194, 0.828, 0.044), 0.023, ( 0.62, 0.68, 0.38), ( 0.22, -0.52,  0.82)),  # outer-upper
        (( 0.188, 0.778, 0.040), 0.023, ( 0.52, 0.50, 0.68), ( 0.28, -0.48,  0.83)),  # outer-bottom
    ]
    v_list, n_list, uv_list, f_list, c_list = [], [], [], [], []
    offset = 0
    for ctr, rad, sdir, cdir in specs:
        v, n, uv, f, col = build_single_gourd(ctr, rad, sdir, cdir)
        v_list.append(v); n_list.append(n); uv_list.append(uv)
        f_list.append(f + offset); c_list.append(col)
        offset += len(v)

    return {
        "name": "Frog_Hip_Gourds",
        "verts": np.concatenate(v_list, axis=0),
        "normals": np.concatenate(n_list, axis=0),
        "uvs": np.concatenate(uv_list, axis=0),
        "colors": np.power(np.concatenate(c_list, axis=0), 2.2).astype(np.float32),
        "faces": np.concatenate(f_list, axis=0),
        "material": {
            "name": "two_tone_seed_gourds",
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.64,
            "normalPng": make_gourd_normal(512),
            "normalScale": 0.45,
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
    pbr = make_stitched_leather_pbr(512, 512, palette="russet", center_stitch=True)
    return {
        "name": "Frog_Herb_Pouch",
        "verts": v_all,
        "normals": n_all,
        "uvs": uv_all,
        "faces": f_all,
        "material": {
            "name": "stitched_herb_pouch",
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 1.0,
            "baseColorPng": pbr["baseColorPng"],
            "normalPng": pbr["normalPng"],
            "normalScale": 1.15,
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
