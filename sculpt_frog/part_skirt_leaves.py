"""
PART 5: Draped Weathered Suede / Buckskin Hide Skirt Aprons with Hand-Stitched Vertical
Patchwork Seams + ~96 Sculpted 3D Curved Veined Botanical Reed/Willow Leaves!
Matches ref_skirt_leaves.png 1:1 (asymmetric diagonal leaf-filled front slit, tattered pointed
hide hems, lush jagged side & lower leaf fringe, and complete 360-degree back coverage!).
"""

import math
from pathlib import Path
import numpy as np

from core import (
    clamp,
    smoothstep,
    build_uv_grid_mesh,
    solidify_uv_sheet,
    merge_meshes,
    fbm_2d,
    height_to_normal_png,
    array_to_png_bytes,
    write_textured_glb,
)
from pixel_art import (
    PALETTE_SUEDE_SKIRT,
    PALETTE_LEAVES,
    pixelize_highres_albedo,
    make_pixel_normal_png,
    make_pixel_mr_png,
)


# ============================================================================
# Photorealistic PBR Texture Sets: Weathered Stitched Suede & Veined Leaf!
# ============================================================================

def make_suede_hide_pbr(size=1024):
    """
    1024x1024 mottled weathered buckskin/suede leather hide PBR with:
      - Velvety organic suede micro-nap & earthy sun-faded weathering
      - Damp lower-hem & upper-waist shadow darkening
      - Authentic crooked hand-sewn vertical patchwork seams with irregular dark cross-stitches
        (matching ref_skirt_leaves.png 1:1!)
    """
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)  # row = v (0=bottom hem, 1=waist), col = u

    nap1 = fbm_2d(size, size, octaves=6, seed=601, tileable=True)
    nap2 = fbm_2d(size, size, octaves=5, seed=607, tileable=True)
    mottle = fbm_2d(size, size, octaves=4, seed=613, tileable=True)

    # Velvety fine suede grain (high frequency micro-speckle)
    rng = np.random.default_rng(617)
    speck = rng.random((size, size)).astype(np.float32)
    suede_grain = 0.55 * nap1 + 0.30 * nap2 + 0.15 * speck

    # Subtle vertical gravity drape shadow ripples baked gently into cloth shading
    drape = 0.5 + 0.5 * np.sin(uu * 2.0 * np.pi * 4.5 + mottle * 1.6) * (1.0 - 0.5 * vv)

    # Rich warm weathered earthy suede-buckskin brown palette + crisp jet-black comic ink borders & stitches!
    c_mid = np.array([0.52, 0.41, 0.28], dtype=np.float32)
    c_hi  = np.array([0.62, 0.50, 0.36], dtype=np.float32)
    c_dk  = np.array([0.28, 0.20, 0.13], dtype=np.float32)
    c_ink = np.array([0.04, 0.035, 0.03], dtype=np.float32)

    t_m = clamp(0.35 + 0.45 * mottle + 0.20 * (suede_grain - 0.5), 0.0, 1.0)
    rgb = c_mid[None, None, :] * (1.0 - t_m[..., None]) + c_hi[None, None, :] * t_m[..., None]

    # Crisp JET-BLACK hand-inked outer & diagonal-cut borders + vertical frayed-hem pen hatching (ref_skirt_leaves.png!)
    edge_u = np.minimum(uu, 1.0 - uu)
    edge_ink = 1.0 - smoothstep(0.012, 0.034, edge_u + (nap2 - 0.5) * 0.012)
    hem_hatch = smoothstep(0.35, 0.72, 0.5 + 0.5 * np.sin(uu * 2.0 * np.pi * 28.0 + nap1 * 4.5))
    hem_ink = (1.0 - smoothstep(0.0, 0.055 + 0.105 * hem_hatch, vv)) * (0.45 + 0.55 * hem_hatch)
    hem_border = 1.0 - smoothstep(0.0, 0.026, vv)

    hem_wear = (1.0 - smoothstep(0.0, 0.26, vv)) * (0.5 + 0.5 * nap2)
    belt_shd = smoothstep(0.86, 1.0, vv) * 0.55
    base_shd = clamp(hem_wear * 0.42 + belt_shd + (1.0 - drape) * 0.14, 0.0, 0.72)
    rgb = rgb * (1.0 - base_shd[..., None]) + c_dk[None, None, :] * base_shd[..., None]

    height = 0.60 + 0.24 * suede_grain + 0.10 * drape - 0.12 * edge_ink
    stitch_mask = clamp(np.maximum.reduce([edge_ink * 0.94, hem_ink * 0.86, hem_border * 0.95]), 0.0, 1.0)

    # --- AUTHENTIC CROOKED HAND-STITCHED VERTICAL PATCHWORK SEAMS (ref_skirt_leaves.png!) ---
    # 3 rustic uneven patchwork seams across the hide UV sheet:
    #   Seam 1 (outer side, u ~ 0.22): long crooked seam running from v=0.14..0.88
    #   Seam 2 (upper-middle, u ~ 0.62): short mend patch seam running from v=0.64..0.88
    #   Seam 3 (lower-middle, u ~ 0.44): short diagonal repair seam running from v=0.34..0.52
    seam_specs = [
        (0.24, 0.14, 0.88, 13, 0.028, 701),
        (0.62, 0.64, 0.88,  5, 0.020, 709),
        (0.45, 0.34, 0.53,  4, 0.018, 719),
    ]
    for u0, v0, v1, n_cross, wob_amp, seed in seam_specs:
        srng = np.random.default_rng(seed)
        in_v = smoothstep(v0 - 0.015, v0 + 0.015, vv) * (1.0 - smoothstep(v1 - 0.015, v1 + 0.015, vv))
        seam_u = u0 + wob_amp * np.sin(vv * 17.0 + seed) + 0.010 * np.cos(vv * 31.0)
        d_s = np.abs(uu - seam_u)
        groove = (1.0 - smoothstep(0.0025, 0.0095, d_s)) * in_v
        # Puckered hide ridge slightly raised on either side of the sewn seam!
        pucker = (smoothstep(0.006, 0.016, d_s) * (1.0 - smoothstep(0.016, 0.036, d_s))) * in_v
        height = height - 0.24 * groove + 0.07 * pucker
        stitch_mask = np.maximum(stitch_mask, groove * 0.78)

        # Irregular waxed-sinew cross-stitches crossing the crooked seam!
        for k in range(n_cross):
            vc = v0 + (k + 0.5) / n_cross * (v1 - v0) + srng.uniform(-0.012, 0.012)
            uc = u0 + wob_amp * math.sin(vc * 17.0 + seed) + 0.010 * math.cos(vc * 31.0)
            ang = srng.uniform(-0.62, 0.62)
            hlen = srng.uniform(0.018, 0.030)
            du = uu - uc
            dv = vv - vc
            ca, sa = math.cos(ang), math.sin(ang)
            along = du * ca + dv * sa
            perp = -du * sa + dv * ca
            cl = np.clip(along, -hlen, hlen)
            dist = np.sqrt((along - cl) ** 2 + perp ** 2)
            st = 1.0 - smoothstep(0.0042, 0.0092, dist)
            # Puncture dimples at stitch endpoints
            hd = np.minimum(np.sqrt((along - hlen) ** 2 + perp ** 2), np.sqrt((along + hlen) ** 2 + perp ** 2))
            hm = 1.0 - smoothstep(0.003, 0.0085, hd)
            height = height + 0.14 * st - 0.16 * hm
            stitch_mask = np.maximum(stitch_mask, np.maximum(st * 0.96, hm * 0.75))

    rgb = rgb * (1.0 - stitch_mask[..., None]) + c_ink[None, None, :] * stitch_mask[..., None]

    # Matte velvety suede roughness + crisp 128x128 Bayer-dithered GL_NEAREST pixel-art suede!
    rough = clamp(0.86 + 0.10 * (1.0 - suede_grain) + 0.06 * stitch_mask, 0.80, 0.98)

    return {
        "baseColorPng": pixelize_highres_albedo(rgb, 128, 128, PALETTE_SUEDE_SKIRT, dither_strength=0.13, ink_preserve=0.88, ink_thresh=0.22),
        "normalPng": make_pixel_normal_png(np.clip(height, 0, 1), 128, 128, strength=1.5),
        "mrPng": make_pixel_mr_png(rough, 128, 128),
    }


def make_botanical_leaf_pbr(size=512):
    """
    512x512 realistic botanical willow/reed leaf PBR with crisp raised central midrib,
    angled pinnate lateral veins, variegated olive/forest-moss chlorophyll mottling,
    and natural base ambient occlusion!
    u in [0..1] across blade width (0.5 = central midrib); v in [0..1] base -> pointed tip.
    """
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    du = np.abs(uu - 0.5)
    mottle = fbm_2d(size, size, octaves=5, seed=809, tileable=False)

    # Raised central midrib tapering cleanly toward leaf tip!
    midrib_w = 0.036 * (1.0 - 0.75 * vv) + 0.006
    midrib = 1.0 - smoothstep(0.0, midrib_w, du)

    # Diagonal pinnate lateral veins branching upward from midrib at ~50 deg!
    v_vein = vv * 18.0 - du * 14.0 + (mottle - 0.5) * 0.6
    lat_veins = np.exp(-((np.sin(v_vein * np.pi)) ** 2) * 14.0) * smoothstep(0.02, 0.08, du) * (1.0 - smoothstep(0.36, 0.49, du))

    # Fine leaf lamina cell texture + slight trough curvature
    trough = du * 0.65
    height = np.clip(0.45 + 0.28 * midrib + 0.14 * lat_veins + 0.10 * mottle + 0.08 * trough, 0.0, 1.0)

    # 2D Hand-Inked Woodland Sage-Olive Leaves matching ref_skirt_leaves.png 1:1!
    c_mid  = np.array([0.33, 0.46, 0.25], dtype=np.float32)
    c_hi   = np.array([0.46, 0.58, 0.34], dtype=np.float32)
    c_ink  = np.array([0.04, 0.055, 0.035], dtype=np.float32)

    rgb = c_mid[None, None, :] * (1.0 - 0.50 * mottle[..., None]) + c_hi[None, None, :] * (0.50 * mottle[..., None])
    # Bold jet-black comic ink outlines along leaf margins, crisp black midrib & angled vein sketch strokes!
    edge_ink = smoothstep(0.36, 0.46, du)
    tip_ink = smoothstep(0.92, 0.99, vv)
    midrib_ink = 1.0 - smoothstep(0.006, 0.026 * (1.0 - 0.55 * vv) + 0.008, du)
    vein_ink = lat_veins * 0.84
    base_ink = (1.0 - smoothstep(0.0, 0.24, vv)) * 0.82
    dark = clamp(np.maximum.reduce([edge_ink * 0.95, tip_ink * 0.92, midrib_ink * 0.90, vein_ink, base_ink]), 0.0, 0.96)
    rgb = rgb * (1.0 - dark[..., None]) + c_ink[None, None, :] * dark[..., None]

    # Matte botanical leaf roughness + crisp 36x72 GL_NEAREST pixel-art leaf with 1px ink outline & stepped veins!
    rough = clamp(0.80 + 0.14 * dark, 0.74, 0.96)

    return {
        "baseColorPng": pixelize_highres_albedo(rgb, 36, 72, PALETTE_LEAVES, dither_strength=0.11, ink_preserve=0.90, ink_thresh=0.22),
        "normalPng": make_pixel_normal_png(height, 36, 72, strength=1.2),
        "mrPng": make_pixel_mr_png(rough, 36, 72),
    }


# ============================================================================
# 1. DRAPED WEATHERED SUEDE HIDE APRON PANELS (Front-Right, Front-Left, Back)
# ============================================================================

def build_draped_apron_panel(
    theta_left_fn,
    theta_right_fn,
    y_bot_fn,
    y_top=0.910,
    r_waist_x=0.128,
    r_waist_z=0.098,
    flare_x=0.088,
    flare_z=0.048,
    fold_seed=1.0,
    nu=44,
    nv=54,
    thickness=0.0068,
):
    """
    Construct a thick, organically draped weathered suede hide apron panel spanning between
    theta_left_fn(v) and theta_right_fn(v) (theta=0 is +Z front, -pi/2 is -X right, +pi/2 is +X left),
    from bottom edge y_bot_fn(u) up to waist y_top!
    """
    u_arr = np.linspace(0.0, 1.0, nu, dtype=np.float32)
    v_arr = np.linspace(0.0, 1.0, nv, dtype=np.float32)  # 0 = bottom worn hem, 1 = tucked under belt
    uu, vv = np.meshgrid(u_arr, v_arr, indexing="ij")

    th_l = theta_left_fn(vv)
    th_r = theta_right_fn(vv)
    theta = th_l + uu * (th_r - th_l)

    y_bot = y_bot_fn(uu)
    # Subtle tattered organic fray undulation along bottom hide hem!
    fray = 0.010 * np.sin(uu * 19.0 + fold_seed * 3.1) * (1.0 - vv) ** 2.0
    Y = y_bot + fray + vv * (y_top - (y_bot + fray))

    # Drop factor s in [0..1] (0 at waist -> 1 at knee hem)
    s = clamp((y_top - Y) / 0.56, 0.0, 1.0)

    # Elliptical skirt envelope flaring gently outward like real heavy buckskin around slender legs!
    # Stays cleanly behind the silver fur tab at top front center (Y > 0.74, |theta| < 0.55)!
    rx = r_waist_x + flare_x * (s ** 0.82)
    rz = r_waist_z + flare_z * (s ** 0.88)

    # Natural vertical gravity cloth folds growing smoothly downward from the cinched belt!
    drape_wave = (
        0.0095 * np.sin(uu * 3.0 * np.pi + fold_seed)
        + 0.0048 * np.sin(uu * 7.0 * np.pi + fold_seed * 2.3 + vv * 1.4)
        + 0.0032 * np.cos(theta * 5.0 + fold_seed)
    ) * (s ** 0.90)

    # Keep top center smoothly tucked behind silver fur tab (Z <= 0.102 at top center)
    tab_tuck = np.exp(-((theta / 0.55) ** 2)) * smoothstep(0.70, 0.90, Y) * 0.008

    X = (rx + drape_wave) * np.sin(theta)
    Z = (rz + drape_wave - tab_tuck) * np.cos(theta)

    P = np.stack([X, Y, Z], axis=-1).astype(np.float32)
    v, n, uv, f = solidify_uv_sheet(P, thickness=thickness, closed_u=False)

    # Guarantee outward normals (check midpoint radial dot product!)
    mid_idx = (nu // 2) * nv + (nv // 2)
    rad_out = np.array([v[mid_idx, 0], 0.0, v[mid_idx, 2]], dtype=np.float32)
    if float(np.dot(n[mid_idx], rad_out)) < 0.0:
        P = P[::-1, :, :]
        v, n, uv, f = solidify_uv_sheet(P, thickness=thickness, closed_u=False)
    return v, n, uv, f


def build_suede_skirt_aprons():
    # --- 1. Front-Right Wide Asymmetric Suede Apron (-X, Viewer Left in ref_skirt_leaves.png!) ---
    # Bold wide buckskin flap sweeping from right side (-1.70 rad) across center (+0.58 rad at top
    # under belt/fur tab) and cutting cleanly DIAGONALLY down-left to its sharp pointed tip!
    def fr_th_left(vv):
        return -1.46 - 0.26 * (vv ** 0.75)

    def fr_th_right(vv):
        # Sweeps dramatically from +0.58 at waist diagonally down-left to -0.52 at bottom hem!
        return -0.52 + 1.10 * (vv ** 0.82)

    def fr_y_bot(uu):
        # Bold weathered V-taper hem peaking lowest around Y=0.35!
        return 0.350 + 0.105 * ((uu - 0.52) * 2.0) ** 2

    m_fr = build_draped_apron_panel(
        fr_th_left, fr_th_right, fr_y_bot,
        y_top=0.942, r_waist_x=0.130, r_waist_z=0.102,
        flare_x=0.076, flare_z=0.048, fold_seed=1.2,
    )

    # --- 2. Front-Left Draped Suede Apron (+X, Viewer Right in ref_skirt_leaves.png!) ---
    # Cleanly overlaps behind the belt/fur-tab corner at top (zero bare skin gap!), then opens
    # into the parallel diagonal leaf-filled slit down to its pointed tip at Y=0.34!
    def fl_th_left(vv):
        return 0.22 + 0.38 * (vv ** 1.05)

    def fl_th_right(vv):
        return 1.38 + 0.34 * (vv ** 0.75)

    def fl_y_bot(uu):
        return 0.345 + 0.115 * np.abs(uu - 0.24) ** 1.45

    m_fl = build_draped_apron_panel(
        fl_th_left, fl_th_right, fl_y_bot,
        y_top=0.942, r_waist_x=0.130, r_waist_z=0.102,
        flare_x=0.076, flare_z=0.048, fold_seed=3.7,
    )

    # --- 3. Back Draped Suede Hide Apron (-Z, Complete 360-deg Woodland Druid Skirt!) ---
    def bk_th_left(vv):
        return 1.56 + 0.12 * (1.0 - vv)

    def bk_th_right(vv):
        return (2.0 * math.pi - 1.56) - 0.12 * (1.0 - vv)

    def bk_y_bot(uu):
        return 0.390 + 0.050 * np.sin(uu * 2.0 * math.pi) ** 2 + 0.025 * ((uu - 0.5) * 2.0) ** 2

    m_bk = build_draped_apron_panel(
        bk_th_left, bk_th_right, bk_y_bot,
        y_top=0.942, r_waist_x=0.130, r_waist_z=0.100,
        flare_x=0.082, flare_z=0.068, fold_seed=5.4,
    )

    v, n, uv, f = merge_meshes([m_fr, m_fl, m_bk])
    # Per-vertex panel IDs (0=Front-Right -> thigh_R, 1=Front-Left -> thigh_L, 2=Back) so legs NEVER phase through skirt!
    panel_ids = np.concatenate([
        np.full(len(m_fr[0]), 0, dtype=np.int8),
        np.full(len(m_fl[0]), 1, dtype=np.int8),
        np.full(len(m_bk[0]), 2, dtype=np.int8),
    ])
    pbr = make_suede_hide_pbr(1024)
    return {
        "name": "Frog_Suede_Skirt",
        "verts": v,
        "normals": n,
        "uvs": uv,
        "faces": f,
        "panel_ids": panel_ids,
        "material": {
            "name": "weathered_stitched_suede",
            "pixelArt": True,
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 1.0,
            "baseColorPng": pbr["baseColorPng"],
            "normalPng": pbr["normalPng"],
            "normalScale": 0.55,
            "mrPng": pbr["mrPng"],
        },
    }


# ============================================================================
# 2. ~96 SCULPTED 3D CURVED VEINED BOTANICAL REED/WILLOW LEAVES!
#    (Cascading down diagonal front slit + jagged outer sides + 360-deg lower hem!)
# ============================================================================

def build_single_leaf_blade(base_pos, down_dir, out_dir, length, width, arch=0.022, twist=0.15, nu=7, nv=14):
    """
    Build one sharp lanceolate sword-shaped botanical reed/willow leaf with:
      - Curved longitudinal botanical arch (outward flare then graceful downward droop)
      - Subtle V-trough cross-section along central midrib
      - Natural axial twist for lush 3D organic volume!
    """
    p0 = np.asarray(base_pos, dtype=np.float64)
    d_dn = np.asarray(down_dir, dtype=np.float64)
    d_dn /= np.linalg.norm(d_dn) + 1e-12
    d_out = np.asarray(out_dir, dtype=np.float64)
    d_out -= d_dn * np.dot(d_out, d_dn)
    d_out /= np.linalg.norm(d_out) + 1e-12
    d_side = np.cross(d_dn, d_out)
    d_side /= np.linalg.norm(d_side) + 1e-12

    u_arr = np.linspace(0.0, 1.0, nu)
    v_arr = np.linspace(0.0, 1.0, nv)  # 0=base stem -> 1=razor-sharp pointed leaf tip!
    uu, vv = np.meshgrid(u_arr, v_arr, indexing="ij")

    # Lanceolate willow/reed leaf width profile: slender base -> broadest at v=0.32 -> razor point at v=1.0!
    w_prof = width * np.sin(np.power(vv, 0.72) * np.pi) ** 0.85 * (1.0 - 0.15 * vv)
    # Slight organic sideways curve along leaf length
    s_curve = 0.012 * (vv ** 2) * math.sin(twist * 5.0)
    u_rel = (uu - 0.5) * 2.0  # -1..+1 across leaf width

    # Subtle V-trough cross-section (edges lift slightly above midrib crease!)
    trough_z = 0.0042 * (np.abs(u_rel) ** 1.3) * np.sin(vv * np.pi)
    # Longitudinal botanical arch: bows slightly outward at mid-blade then curls gently downward at tip
    arch_out = arch * np.sin(vv * np.pi * 0.88)

    tw_ang = twist * vv
    ct = np.cos(tw_ang)
    st = np.sin(tw_ang)
    # Local twisted basis
    loc_side = ct[..., None] * d_side + st[..., None] * d_out
    loc_out  = -st[..., None] * d_side + ct[..., None] * d_out

    P = (
        p0[None, None, :]
        + (vv * length)[..., None] * d_dn
        + (u_rel * 0.5 * w_prof + s_curve)[..., None] * loc_side
        + (arch_out + trough_z)[..., None] * loc_out
    )

    v, n, uv, f = build_uv_grid_mesh(P.astype(np.float32), closed_u=False, closed_v=False, flip=False)
    # Ensure front normal faces generally along d_out
    mid = (nu // 2) * nv + (nv // 2)
    if float(np.dot(n[mid], d_out.astype(np.float32))) < 0.0:
        v, n, uv, f = build_uv_grid_mesh(P.astype(np.float32), closed_u=False, closed_v=False, flip=True)
    return v, n, uv, f


def build_botanical_skirt_leaves():
    """
    Strictly UNDER-LAYERED botanical reed/willow leaves + deep dark woodland shadow underskirt!
    Every single leaf sits STRICTLY BEHIND the suede hide apron radius so ZERO leaves pierce
    the front of the brown suede panels — they peek out authentically through:
      1) The diagonal center V-slit between the two brown hide aprons
      2) Compact sharp serrated forest-green tips along the outer edges (-X / +X)
      3) Lush layered leaf tips emerging 5-8 cm below the tattered bottom hide hems (above shin wrap!)
    """
    rng = np.random.default_rng(909)
    leaf_meshes = []
    leaf_side_tags = []  # 0 = Right leg (-X), 1 = Left leg (+X) — EVERY vertex of ONE leaf shares ONE leg!

    def add_leaf(mesh, base_x):
        leaf_meshes.append(mesh)
        leaf_side_tags.append(np.full(len(mesh[0]), 0 if base_x < 0.0 else 1, dtype=np.int8))

    def skirt_pos(theta, y, r_extra=0.0):
        s = clamp((0.916 - y) / 0.56, 0.0, 1.0)
        rx = 0.124 + 0.070 * (s ** 0.82) + r_extra
        rz = 0.094 + 0.042 * (s ** 0.88) + r_extra
        return np.array([rx * math.sin(theta), y, rz * math.cos(theta)], dtype=np.float64)

    # --- LAYER A: HERO FRONT DIAGONAL SLIT LEAVES (Strictly behind cut edges — ZERO suede poke-through!) ---
    for k in range(26):
        t = k / 25.0
        y_base = 0.880 - t * 0.44 + rng.uniform(-0.012, 0.012)
        vv_slit = clamp((y_base - 0.35) / 0.56, 0.0, 1.0)
        th_l = -0.52 + 1.10 * (vv_slit ** 0.82)
        th_r =  0.22 + 0.38 * (vv_slit ** 1.05)
        th_mid = 0.5 * (th_l + th_r) + rng.uniform(-0.14, 0.14)
        base = skirt_pos(th_mid, y_base, r_extra=-0.018 + rng.uniform(-0.004, 0.003))
        out_dir = np.array([math.sin(th_mid), 0.04, math.cos(th_mid)])
        lean = -0.38 if (k % 2 == 0) else 0.18
        tang_side = np.array([math.cos(th_mid), 0.0, -math.sin(th_mid)])
        down_dir = np.array([0.0, -1.0, 0.0]) + lean * tang_side + 0.055 * out_dir
        length = rng.uniform(0.14, 0.21)
        width = rng.uniform(0.036, 0.052)
        add_leaf(build_single_leaf_blade(
            base, down_dir, out_dir, length, width,
            arch=rng.uniform(0.004, 0.008), twist=rng.uniform(-0.20, 0.20),
        ), base[0])

    # --- LAYER B: COMPACT SHARP OUTER-SIDE FRINGE LEAVES (ref_skirt_leaves.png -X & +X jagged edge!) ---
    for side_sgn, n_side in [(-1.0, 14), (1.0, 10)]:
        for k in range(n_side):
            t = k / max(1, n_side - 1)
            y_base = 0.82 - t * 0.38 + rng.uniform(-0.015, 0.015)
            th = side_sgn * (1.50 + rng.uniform(-0.14, 0.18))
            base = skirt_pos(th, y_base, r_extra=-0.014)
            out_dir = np.array([math.sin(th), 0.03, math.cos(th)])
            flare = rng.uniform(0.18, 0.30)
            down_dir = np.array([side_sgn * flare, -1.0, rng.uniform(-0.08, 0.10)])
            length = rng.uniform(0.14, 0.20)
            width = rng.uniform(0.038, 0.052)
            add_leaf(build_single_leaf_blade(
                base, down_dir, out_dir, length, width,
                arch=rng.uniform(0.006, 0.012), twist=rng.uniform(-0.22, 0.22),
            ), base[0])

    # --- LAYER C: 360-DEGREE LOWER HEM LEAF FRINGE (Strictly tucked UNDER bottom hide hem!) ---
    for tier_y, n_ring, len_lo, len_hi, r_ex in [
        (0.51, 24, 0.15, 0.20, -0.018),
        (0.45, 28, 0.13, 0.18, -0.014),
    ]:
        for k in range(n_ring):
            th = -math.pi + (k + rng.uniform(-0.22, 0.22)) / n_ring * 2.0 * math.pi
            y_b = tier_y + rng.uniform(-0.018, 0.018)
            base = skirt_pos(th, y_b, r_extra=r_ex)
            out_dir = np.array([math.sin(th), 0.04, math.cos(th)])
            tang_side = np.array([math.cos(th), 0.0, -math.sin(th)])
            down_dir = (
                np.array([0.0, -1.0, 0.0])
                + rng.uniform(0.04, 0.10) * out_dir
                + rng.uniform(-0.18, 0.18) * tang_side
            )
            length = rng.uniform(len_lo, len_hi)
            width = rng.uniform(0.040, 0.056)
            add_leaf(build_single_leaf_blade(
                base, down_dir, out_dir, length, width,
                arch=rng.uniform(0.005, 0.010), twist=rng.uniform(-0.22, 0.22),
            ), base[0])

    v, n, uv, f = merge_meshes(leaf_meshes)
    side_ids = np.concatenate(leaf_side_tags)
    pbr = make_botanical_leaf_pbr(512)
    return {
        "name": "Frog_Skirt_Leaves",
        "verts": v,
        "normals": n,
        "uvs": uv,
        "faces": f,
        "side_ids": side_ids,
        "material": {
            "name": "botanical_reed_leaves",
            "pixelArt": True,
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 1.0,
            "doubleSided": True,
            "baseColorPng": pbr["baseColorPng"],
            "normalPng": pbr["normalPng"],
            "normalScale": 0.50,
            "mrPng": pbr["mrPng"],
        },
    }


def build_dark_underskirt_liner():
    """
    Two independent overlapping dark woodland-shadow half-liners (Right leg -X & Left leg +X)
    tucked strictly inside the leaves & hide so legs can stride freely in Walk_Stalk WITHOUT
    ever stretching a rubber sheet between the knees!
    """
    nu, nv = 30, 18
    u_arr = np.linspace(0.0, 1.0, nu, dtype=np.float32)
    v_arr = np.linspace(0.0, 1.0, nv, dtype=np.float32)
    uu, vv = np.meshgrid(u_arr, v_arr, indexing="ij")

    halves = []
    side_tags = []
    # Front-only independent dark shadow half-liners behind the diagonal front slit
    # (back is already 100% covered by the solid back suede apron — never peeks out of the back!)
    for s_id, th0, th1, r_pad in [(0, -1.15, 0.14, 0.0), (1, -0.14, 1.15, -0.003)]:
        theta = th0 + uu * (th1 - th0)
        y_bot = 0.485 + 0.020 * np.sin(theta * 4.0)
        Y = y_bot + vv * (0.942 - y_bot)
        s = clamp((0.942 - Y) / 0.56, 0.0, 1.0)
        rx = 0.118 + 0.062 * (s ** 0.85) + r_pad
        rz = 0.090 + 0.036 * (s ** 0.88) + r_pad
        P = np.stack([rx * np.sin(theta), Y, rz * np.cos(theta)], axis=-1).astype(np.float32)
        m = build_uv_grid_mesh(P, closed_u=False, closed_v=False, flip=False)
        halves.append(m)
        side_tags.append(np.full(len(m[0]), s_id, dtype=np.int8))

    v, n, uv, f = merge_meshes(halves)
    return {
        "name": "Frog_Skirt_ShadowLiner",
        "verts": v,
        "normals": n,
        "uvs": uv,
        "faces": f,
        "side_ids": np.concatenate(side_tags),
        "material": {
            "name": "woodland_shadow_liner",
            "baseColorFactor": [0.045, 0.062, 0.038, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.96,
            "doubleSided": True,
        },
    }


def build_skirt_and_leaves():
    return [
        build_dark_underskirt_liner(),
        build_suede_skirt_aprons(),
        build_botanical_skirt_leaves(),
    ]


if __name__ == "__main__":
    from part_head_eyes import build_frog_head_and_eyes
    from part_body_limbs import build_body_and_limbs
    from part_clothes_wraps import build_clothes_and_gear

    head_parts = build_frog_head_and_eyes()
    body_parts = build_body_and_limbs()
    gear_parts = build_clothes_and_gear()
    skirt_parts = build_skirt_and_leaves()

    base_dir = Path(__file__).parent
    # Skirt + Belt + Legs closeup preview!
    write_textured_glb(
        base_dir / "preview_skirt.glb",
        [body_parts[3], body_parts[4]] + gear_parts[3:] + skirt_parts,
    )
    # Full dressed character preview (everything except staff so far!)
    write_textured_glb(
        base_dir / "preview_dressed.glb",
        head_parts + body_parts + gear_parts + skirt_parts,
    )
    for p in skirt_parts:
        print(f"  {p['name']}: V={len(p['verts'])} T={len(p['faces'])}")
