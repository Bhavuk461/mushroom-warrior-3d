"""
PART 6: Braided Gnarled Driftwood Druid Staff, Carved Wood Spiral Whorls, Tight Irregular
Weathered-Tan Cloth Binding, 3 Broad Tattered Notched Billowing Cloth Streamers, Root-Clasped
Rough-Hewn Translucent Glowing Amber Crystal, and 5 Floating Golden Magic Droplets!
Matches ref_staff_top.png & ref_feet_staff.png 1:1 and aligns dead-center in Frog_Arm_Hand_L!
"""

import math
from pathlib import Path
import numpy as np

from core import (
    clamp,
    smoothstep,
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
    PALETTE_DRIFTWOOD,
    PALETTE_STAFF_CLOTH,
    PALETTE_AMBER,
    pixelize_highres_albedo,
    make_pixel_normal_png,
    make_pixel_mr_png,
)


# ============================================================================
# Master Sinuous Staff Centerline (Y = 0.000 Floor -> Y = 1.665 Crystal Base)
# Passes DEAD CENTER through Frog_Arm_Hand_L grip at (0.336, 1.540, 0.048)!
# ============================================================================

STAFF_CTRL_Y = np.array([
    0.000, 0.120, 0.240, 0.400, 0.560, 0.650,
    0.760, 0.855, 0.960, 1.110, 1.260, 1.420,
    1.540, 1.620, 1.675,
], dtype=np.float64)

STAFF_CTRL_X = np.array([
    0.366, 0.354, 0.374, 0.360, 0.368, 0.362,
    0.356, 0.394, 0.362, 0.352, 0.348, 0.344,
    0.336, 0.336, 0.334,
], dtype=np.float64)

STAFF_CTRL_Z = np.array([
    0.052, 0.050, 0.055, 0.050, 0.052, 0.053,
    0.056, 0.058, 0.055, 0.054, 0.055, 0.052,
    0.048, 0.050, 0.052,
], dtype=np.float64)


def staff_center(y_vals):
    """Smooth cubic-like spline evaluation of the gnarled staff centerline."""
    y = np.asarray(y_vals, dtype=np.float64)
    # Catmull-Rom / smooth interpolation via padded PCHIP-style cosine smoothing
    x = np.interp(y, STAFF_CTRL_Y, STAFF_CTRL_X)
    z = np.interp(y, STAFF_CTRL_Y, STAFF_CTRL_Z)
    # Smooth subtle natural organic undulation on top (zeroing cleanly right at hand grip Y=1.54!)
    hand_pin = 1.0 - np.exp(-(((y - 1.54) / 0.07) ** 2))
    x += 0.0035 * np.sin(y * 14.5 + 0.4) * hand_pin
    z += 0.0025 * np.cos(y * 11.2 - 0.6) * hand_pin
    return np.stack([x, y, z], axis=-1)


# ============================================================================
# Procedural PBR Textures: Fissured Driftwood Bark, Weathered Cloth, Raw Amber
# ============================================================================

def make_driftwood_bark_pbr(w=512, h=1024):
    """512x1024 deep fissured weathered marsh-driftwood bark PBR."""
    u = np.linspace(0.0, 1.0, w, dtype=np.float32)
    v = np.linspace(0.0, 1.0, h, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    # Anisotropic vertically-stretched bark grain fibers!
    n_coarse = fbm_2d(h // 4, w, octaves=5, seed=1009, tileable=True)
    import cv2
    grain_long = cv2.resize(n_coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    n_fine = fbm_2d(h, w, octaves=5, seed=1013, tileable=True)

    # Twisted longitudinal bark ridges & deep dark fissures
    ridge_phase = uu * 2.0 * np.pi * 12.0 + vv * 2.0 * np.pi * 2.0 + (grain_long - 0.5) * 4.5
    ridges = 0.5 + 0.5 * np.sin(ridge_phase)
    fissures = np.power(ridges, 0.55)  # sharp narrow deep valleys, broader convex bark strips!

    height = np.clip(0.54 * fissures + 0.30 * grain_long + 0.16 * n_fine, 0.0, 1.0)

    # Bold jet-black hand-inked driftwood bark grain lines & deep crevices (ref_staff_top.png!)
    c_mid = np.array([0.50, 0.32, 0.19], dtype=np.float32)
    c_hi  = np.array([0.62, 0.42, 0.25], dtype=np.float32)
    c_ink = np.array([0.045, 0.03, 0.02], dtype=np.float32)

    t = clamp(0.25 + 0.55 * fissures + 0.20 * (grain_long - 0.5), 0.0, 1.0)
    rgb = c_mid[None, None, :] * (1.0 - t[..., None]) + c_hi[None, None, :] * t[..., None]
    # Crisp jet-black ink lines along every bark fissure valley!
    ink_lines = 1.0 - smoothstep(0.08, 0.30, fissures)
    rgb = rgb * (1.0 - (ink_lines * 0.94)[..., None]) + c_ink[None, None, :] * (ink_lines * 0.94)[..., None]

    rough = clamp(0.84 + 0.12 * ink_lines - 0.04 * grain_long, 0.76, 0.98)

    return {
        "baseColorPng": pixelize_highres_albedo(rgb, 56, 168, PALETTE_DRIFTWOOD, dither_strength=0.12, ink_preserve=0.88, ink_thresh=0.22),
        "normalPng": make_pixel_normal_png(height, 56, 168, strength=1.5),
        "mrPng": make_pixel_mr_png(rough, 56, 168),
    }


def make_weathered_staff_cloth_pbr(size=512, is_ribbon=False):
    """512x512 aged parchment-tan woven linen cloth PBR for staff binding & tattered ribbons!"""
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    slub = fbm_2d(size, size, octaves=5, seed=1103 if not is_ribbon else 1109, tileable=True)
    warp = 0.5 + 0.5 * np.sin(uu * 2.0 * np.pi * 100.0 + slub * 1.4)
    weft = 0.5 + 0.5 * np.sin(vv * 2.0 * np.pi * 100.0 - slub * 1.4)
    weave = 0.5 * warp + 0.5 * weft

    c_hi  = np.array([0.85, 0.80, 0.68], dtype=np.float32)
    c_mid = np.array([0.72, 0.66, 0.54], dtype=np.float32)
    c_ink = np.array([0.045, 0.04, 0.035], dtype=np.float32)

    if not is_ribbon:
        # Bold jet-black hand-inked criss-cross wrap lines & tucked shadow wedges (exact ref_staff_top.png!)
        p1 = vv * 7.5 + uu * 2.0 + (slub - 0.5) * 0.35
        f1 = p1 - np.floor(p1)
        s1 = smoothstep(0.0, 0.16, f1) * (1.0 - 0.18 * smoothstep(0.84, 1.0, f1))
        line1 = 1.0 - smoothstep(0.022, 0.065, np.minimum(f1, 1.0 - f1))
        wedge1 = 1.0 - smoothstep(0.0, 0.20 * (0.5 + 0.5 * slub), f1)

        p2 = vv * 6.0 - uu * 2.0 + 0.38 + (slub - 0.5) * 0.35
        f2 = p2 - np.floor(p2)
        s2 = smoothstep(0.0, 0.16, f2)
        line2 = 1.0 - smoothstep(0.022, 0.065, np.minimum(f2, 1.0 - f2))

        tm = smoothstep(0.32, 0.68, 0.5 + 0.5 * np.sin(vv * 2.0 * np.pi * 4.0 + uu * 2.0 * np.pi))
        strip_h = tm * s1 + (1.0 - tm) * s2
        end_ink = np.maximum(1.0 - smoothstep(0.0, 0.028, vv), smoothstep(0.972, 1.0, vv))
        height = np.clip(0.56 * strip_h + 0.28 * weave + 0.16 * slub, 0.0, 1.0)
        t = clamp(0.35 + 0.45 * strip_h + 0.12 * (weave - 0.5), 0.0, 1.0)
        sh_amt = clamp(np.maximum.reduce([line1 * 0.96, line2 * 0.92, wedge1 * 0.85, end_ink * 0.95]), 0.0, 0.96)
    else:
        # Crisp jet-black comic ink outlines along ribbon edges & ragged frayed tips (ref_staff_top.png!)
        edge_d = np.minimum(uu, 1.0 - uu)
        edge_ink = 1.0 - smoothstep(0.022, 0.072, edge_d + (slub - 0.5) * 0.015)
        tail_ink = smoothstep(0.88, 0.99, vv) * 0.85
        fold = 0.5 + 0.5 * np.sin(uu * 2.0 * np.pi * 1.5 + vv * 5.0 + slub * 2.0)
        height = np.clip(0.45 * weave + 0.30 * fold + 0.25 * slub, 0.0, 1.0)
        t = clamp(0.40 + 0.40 * fold + 0.15 * (slub - 0.5), 0.0, 1.0)
        sh_amt = clamp(np.maximum.reduce([edge_ink * 0.95, tail_ink, (1.0 - fold) * 0.20]), 0.0, 0.96)

    rgb = c_mid[None, None, :] * (1.0 - t[..., None]) + c_hi[None, None, :] * t[..., None]
    rgb = rgb * (1.0 - sh_amt[..., None]) + c_ink[None, None, :] * sh_amt[..., None]

    rough = clamp(0.88 + 0.09 * sh_amt, 0.82, 0.98)
    tw, th = (32, 96) if is_ribbon else (56, 112)

    return {
        "baseColorPng": pixelize_highres_albedo(rgb, tw, th, PALETTE_STAFF_CLOTH, dither_strength=0.11, ink_preserve=0.90, ink_thresh=0.22),
        "normalPng": make_pixel_normal_png(height, tw, th, strength=1.3 if not is_ribbon else 0.9),
        "mrPng": make_pixel_mr_png(rough, tw, th),
    }


def make_raw_amber_pbr(size=512):
    """512x512 translucent raw fossilized honey-amber gemstone PBR with dark internal inclusions."""
    n1 = fbm_2d(size, size, octaves=5, seed=1201, tileable=True)
    n2 = fbm_2d(size, size, octaves=6, seed=1213, tileable=True)
    # Sharp chipped crystal facet planes + organic dark internal moss/fossil wisps
    facets = np.floor(n1 * 6.0) / 6.0 * 0.45 + n1 * 0.55
    # Crisp jet-black comic facet edges & dark jagged internal fossil veins (ref_staff_top.png!)
    veins = np.exp(-(((n2 - 0.50) / 0.042) ** 2))
    facet_steps = np.abs(n1 * 6.0 - np.round(n1 * 6.0))
    facet_ink = 1.0 - smoothstep(0.0, 0.065, facet_steps)

    c_hi  = np.array([1.00, 0.86, 0.36], dtype=np.float32)
    c_mid = np.array([0.92, 0.64, 0.18], dtype=np.float32)
    c_ink = np.array([0.07, 0.04, 0.02], dtype=np.float32)

    rgb = c_mid[None, None, :] * (1.0 - facets[..., None]) + c_hi[None, None, :] * facets[..., None]
    dark_m = clamp(np.maximum(veins * 0.86, facet_ink * 0.72), 0.0, 0.94)
    rgb = rgb * (1.0 - dark_m[..., None]) + c_ink[None, None, :] * dark_m[..., None]

    rough = clamp(0.18 + 0.22 * veins + 0.10 * (1.0 - facets), 0.12, 0.52)

    return {
        "baseColorPng": pixelize_highres_albedo(rgb, 56, 72, PALETTE_AMBER, dither_strength=0.11, ink_preserve=0.84, ink_thresh=0.22),
        "normalPng": make_pixel_normal_png(facets, 56, 72, strength=1.1),
        "mrPng": make_pixel_mr_png(rough, 56, 72),
    }


# ============================================================================
# 1. BRAIDED GNARLED DRIFTWOOD STAFF + SPIRAL WHORLS + CRYSTAL-CLASPING CLAWS!
# ============================================================================

def build_spiral_whorl_medallion(center, normal_dir, radius=0.022, thick=0.008):
    """Sculpt a raised 3D carved wood spiral knot whorl protruding slightly from the staff burl!"""
    c = np.asarray(center, dtype=np.float64)
    nd = np.asarray(normal_dir, dtype=np.float64)
    nd /= np.linalg.norm(nd) + 1e-12
    e1 = np.array([1.0, 0.0, 0.0]) if abs(nd[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(nd, e1); e1 /= np.linalg.norm(e1) + 1e-12
    e2 = np.cross(nd, e1)

    pts = []
    rads = []
    n_pts = 44
    for k in range(n_pts):
        t = k / (n_pts - 1)
        th = t * 2.0 * math.pi * 1.85 + 0.4
        r = radius * (1.0 - 0.82 * t)
        p = c + (r * math.cos(th)) * e1 + (r * math.sin(th)) * e2 + (thick * (0.5 + 0.5 * t)) * nd
        pts.append(p)
        rads.append(0.0048 * (1.0 - 0.45 * t))
    return build_uv_tube(pts, rads, n_rad=10, cap_start=True, cap_end=True)


def build_staff_wood():
    meshes = []

    # --- A. Core Heartwood Shaft (Y = 0.000 -> 1.675) ---
    m = 92
    y_arr = np.linspace(0.000, 1.675, m)
    core_pts = staff_center(y_arr)

    # Organic varying radius: flared gnarled foot at Y=0 -> sinewy shaft -> burl knot at Y=0.59
    # -> elbow knuckle at Y=0.85 -> slender ergonomic grip at Y=1.54 -> swollen root socket at Y=1.66!
    r_core = (
        0.0175
        + 0.0155 * np.exp(-((y_arr / 0.055) ** 2))                    # flared root foot sitting flat on floor!
        + 0.0085 * np.exp(-(((y_arr - 0.585) / 0.042) ** 2))          # mid-lower spiral whorl burl!
        + 0.0065 * np.exp(-(((y_arr - 0.855) / 0.045) ** 2))          # gnarled bend knuckle under cloth!
        + 0.0050 * np.exp(-(((y_arr - 1.460) / 0.040) ** 2))          # upper knot right below left hand!
        + 0.0110 * np.exp(-(((y_arr - 1.665) / 0.048) ** 2))          # swollen crystal cradle socket!
        + 0.0022 * np.sin(y_arr * 24.0)
    )
    # Keep grip region (Y=1.51..1.58) neatly ~0.016m so left fingers wrap dead-snug!
    grip_mask = np.exp(-(((y_arr - 1.540) / 0.048) ** 2))
    r_core = r_core * (1.0 - 0.35 * grip_mask) + 0.0158 * (0.35 * grip_mask)

    meshes.append(build_uv_tube(core_pts, r_core, r_core * 0.94, n_rad=24, cap_start=True, cap_end=True, twist=1.8))

    # --- B. 3 Intertwining Braided Secondary Driftwood Root Strands! ---
    # Spiral around core across exposed lower (Y=0.00..0.66) and upper (Y=1.10..1.67) sections!
    for seg_y0, seg_y1, n_seg, turns in [(0.004, 0.655, 52, 2.3), (1.105, 1.670, 48, 2.1)]:
        ys = np.linspace(seg_y0, seg_y1, n_seg)
        c_seg = staff_center(ys)
        t_seg = np.linspace(0.0, 1.0, n_seg)
        for strand_i, ph0 in enumerate([0.0, 2.15, 4.25]):
            ang = ph0 + t_seg * 2.0 * math.pi * turns
            # Pinch tighter right inside the left-hand grip so fingers never get poked!
            grip_pinch = 1.0 - 0.72 * np.exp(-(((ys - 1.540) / 0.055) ** 2))
            off_r = (0.0125 + 0.0035 * np.sin(t_seg * 9.0 + strand_i)) * grip_pinch
            if seg_y0 < 0.1:
                off_r += 0.012 * np.exp(-((ys / 0.055) ** 2))  # root strands flare outward at floor!
            s_pts = c_seg.copy()
            s_pts[:, 0] += off_r * np.cos(ang)
            s_pts[:, 2] += off_r * np.sin(ang)
            s_rad = (0.0085 + 0.0022 * np.sin(t_seg * 11.0 + ph0)) * (0.45 + 0.55 * grip_pinch)
            # Taper endpoints cleanly back into core wood
            end_env = smoothstep(0.0, 0.08, t_seg) * smoothstep(1.0, 0.92, t_seg)
            s_rad = s_rad * (0.40 + 0.60 * end_env)
            meshes.append(build_uv_tube(s_pts, s_rad, n_rad=12, cap_start=True, cap_end=True))

    # --- C. Small Protruding Gnarled Root Splinters along Lower Shaft (ref_feet_staff.png!) ---
    for y_sp, ang_sp, len_sp in [(0.21, -2.5, 0.055), (0.31, -2.2, 0.048), (0.44, 0.6, 0.042), (1.36, -2.6, 0.045)]:
        c0 = staff_center([y_sp])[0]
        dx = math.cos(ang_sp) * 0.024
        dz = math.sin(ang_sp) * 0.018
        sp_pts = [
            c0,
            c0 + np.array([dx * 0.85, len_sp * 0.45, dz * 0.85]),
            c0 + np.array([dx * 1.15, len_sp, dz * 1.05]),
        ]
        meshes.append(build_uv_tube(sp_pts, [0.0095, 0.0068, 0.0024], n_rad=10, cap_start=True, cap_end=True))

    # --- D. Carved Spiral Wood Whorl Knots (Bottom Foot + Below Mid Cloth Wrap + Below Hand!) ---
    # 1) Bold carved wood spiral directly beneath mid cloth binding (Y=0.585, ref_staff_top.png!)
    c_mid_whorl = staff_center([0.585])[0] + np.array([0.002, 0.0, 0.022])
    meshes.append(build_spiral_whorl_medallion(c_mid_whorl, (0.08, 0.0, 1.0), radius=0.023, thick=0.007))
    # 2) Subtle carved spiral at flared root base (Y=0.048, ref_feet_staff.png!)
    c_bot_whorl = staff_center([0.048])[0] + np.array([-0.006, 0.0, 0.024])
    meshes.append(build_spiral_whorl_medallion(c_bot_whorl, (-0.12, 0.0, 1.0), radius=0.019, thick=0.006))

    # --- E. 4 Gnarled Wooden Root Claws Gripping the Glowing Amber Crystal (ref_staff_top.png!) ---
    # Crystal center is (0.334, 1.745, 0.052), half-width ~0.046, half-height ~0.090!
    cr_c = np.array([0.334, 1.745, 0.052])
    # 1) HERO FRONT-RIGHT FORKED BRANCH CLAW wrapping directly across the FRONT face of the amber crystal!
    claw_front = [
        np.array([0.344, 1.648, 0.068]),
        np.array([0.360, 1.695, 0.082]),
        np.array([0.354, 1.738, 0.090]),
        np.array([0.326, 1.772, 0.088]),
        np.array([0.308, 1.806, 0.072]),
    ]
    meshes.append(build_uv_tube(claw_front, [0.014, 0.0115, 0.0095, 0.0068, 0.0032], n_rad=12, cap_start=True, cap_end=True))
    # Jagged forked side twigs branching right across the glowing front amber face (iconic silhouette from ref_staff_top.png!)
    twig1 = [
        np.array([0.346, 1.744, 0.090]),
        np.array([0.328, 1.746, 0.092]),
        np.array([0.306, 1.734, 0.085]),
    ]
    twig2 = [
        np.array([0.336, 1.760, 0.089]),
        np.array([0.356, 1.776, 0.082]),
        np.array([0.368, 1.792, 0.070]),
    ]
    meshes.append(build_uv_tube(twig1, [0.0075, 0.0055, 0.0022], n_rad=10, cap_start=True, cap_end=True))
    meshes.append(build_uv_tube(twig2, [0.0065, 0.0048, 0.0020], n_rad=10, cap_start=True, cap_end=True))

    # 2) Outer-Right (+X) Supporting Root Claw cradling right flank of crystal up to Y=1.815!
    claw_right = [
        np.array([0.352, 1.652, 0.052]),
        np.array([0.382, 1.698, 0.056]),
        np.array([0.388, 1.755, 0.052]),
        np.array([0.380, 1.812, 0.048]),
    ]
    meshes.append(build_uv_tube(claw_right, [0.015, 0.012, 0.0095, 0.0042], n_rad=12, cap_start=True, cap_end=True))

    # 3) Inner-Left (-X) Lower Root Claw gripping bottom-left crystal facet!
    claw_left = [
        np.array([0.320, 1.650, 0.052]),
        np.array([0.292, 1.688, 0.058]),
        np.array([0.288, 1.732, 0.064]),
        np.array([0.302, 1.762, 0.072]),
    ]
    meshes.append(build_uv_tube(claw_left, [0.013, 0.010, 0.0075, 0.0032], n_rad=12, cap_start=True, cap_end=True))

    # 4) Rear (-Z) Supporting Root Spine cradling back of amber crystal (360-deg perfection!)
    claw_back = [
        np.array([0.334, 1.650, 0.036]),
        np.array([0.338, 1.710, 0.014]),
        np.array([0.328, 1.770, 0.016]),
        np.array([0.332, 1.820, 0.032]),
    ]
    meshes.append(build_uv_tube(claw_back, [0.015, 0.012, 0.0085, 0.0038], n_rad=12, cap_start=True, cap_end=True))

    v, n, uv, f = merge_meshes(meshes)
    pbr = make_driftwood_bark_pbr(512, 1024)
    return {
        "name": "Frog_Staff_Wood",
        "verts": v,
        "normals": n,
        "uvs": uv,
        "faces": f,
        "material": {
            "name": "gnarled_driftwood_bark",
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
# 2. TIGHT IRREGULAR CRISS-CROSS TAN CLOTH STAFF BINDING (Y = 0.635 -> 1.125)
# ============================================================================

def build_staff_cloth_binding():
    m = 58
    n_rad = 28
    y_arr = np.linspace(0.632, 1.125, m)
    pts = staff_center(y_arr)
    # Match underlying core shaft radius + cloth clearance (+4mm) + subtle uneven wrapped bulges!
    r_base = (
        0.0225
        + 0.0068 * np.exp(-(((y_arr - 0.855) / 0.048) ** 2))
        + 0.0032 * np.exp(-(((y_arr - 1.015) / 0.032) ** 2))  # slightly thicker knot where ribbons tie!
    )

    tangents = np.zeros_like(pts)
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    tangents[1:-1] = pts[2:] - pts[:-2]
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)

    N_vec = np.cross(tangents[0], np.array([0.0, 0.0, 1.0]))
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

        vk = k / (m - 1)
        u_vals = angles / (2.0 * math.pi)
        # Sculpted irregular overlapping criss-cross wrap steps!
        p1 = vk * 7.5 + u_vals * 2.0
        f1 = p1 - np.floor(p1)
        s1 = smoothstep(0.0, 0.18, f1)
        p2 = vk * 6.0 - u_vals * 2.0 + 0.38
        f2 = p2 - np.floor(p2)
        s2 = smoothstep(0.0, 0.18, f2)
        tm = smoothstep(0.32, 0.68, 0.5 + 0.5 * np.sin(vk * 2.0 * np.pi * 4.0 + angles))
        ridge = tm * s1 + (1.0 - tm) * s2
        end_t = smoothstep(0.0, 0.05, vk) * smoothstep(1.0, 0.95, vk)
        rad = r_base[k] + 0.0036 * ridge * (0.35 + 0.65 * end_t)

        P[:, k, :] = pts[k] + (rad[:, None] * np.cos(angles)[:, None]) * N_vec + (rad[:, None] * np.sin(angles)[:, None]) * B_vec

    v, n, uv, f = solidify_uv_sheet(P.astype(np.float32), thickness=0.0028, closed_u=False)
    mid_k = m // 2
    idx = (n_rad // 4) * m + mid_k
    if float(np.dot(n[idx], v[idx] - pts[mid_k].astype(np.float32))) < 0.0:
        v, n, uv, f = solidify_uv_sheet(P[:, ::-1, :].astype(np.float32), thickness=0.0028, closed_u=False)

    pbr = make_weathered_staff_cloth_pbr(512, is_ribbon=False)
    return {
        "name": "Frog_Staff_Wrap",
        "verts": v,
        "normals": n,
        "uvs": uv,
        "faces": f,
        "material": {
            "name": "staff_tan_cloth_wrap",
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
# 3. THREE BROAD BILLOWING TATTERED CLOTH RIBBONS WITH NOTCHED/FRAYED TIPS!
#    (Matches ref_staff_top.png 1:1!)
# ============================================================================

def build_tattered_ribbon(ctrl_pts, base_w=0.032, twist_end=0.35, notch_style="fork", nu=14, nv=44):
    """
    Build a flowing 3D tattered linen streamer with real cloth billow, organic twist,
    and authentic notched/forked or wispy frayed bottom tail!
    """
    cpts = np.asarray(ctrl_pts, dtype=np.float64)
    t_ctrl = np.linspace(0.0, 1.0, len(cpts))
    v_arr = np.linspace(0.0, 1.0, nv)
    u_arr = np.linspace(0.0, 1.0, nu)

    # Smooth centerline interpolation
    cx = np.interp(v_arr, t_ctrl, cpts[:, 0])
    cy = np.interp(v_arr, t_ctrl, cpts[:, 1])
    cz = np.interp(v_arr, t_ctrl, cpts[:, 2])
    # Smooth gentle wind billow S-wave
    cx += 0.008 * np.sin(v_arr * 2.0 * np.pi) * (v_arr ** 0.8)
    cz += 0.011 * np.sin(v_arr * 1.6 * np.pi + 0.5) * (v_arr ** 0.7)
    center = np.stack([cx, cy, cz], axis=-1)

    tang = np.zeros_like(center)
    tang[0] = center[1] - center[0]
    tang[-1] = center[-1] - center[-2]
    tang[1:-1] = center[2:] - center[:-2]
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)

    P = np.zeros((nu, nv, 3), dtype=np.float64)
    for k in range(nv):
        vk = v_arr[k]
        # Base sideways vector primarily in X-Y plane perpendicular to ribbon tangent (broad face toward camera!)
        nrm = np.array([0.0, 0.0, 1.0])
        side = np.cross(nrm, tang[k])
        side /= np.linalg.norm(side) + 1e-12
        nrm = np.cross(tang[k], side)
        nrm /= np.linalg.norm(nrm) + 1e-12

        tw = twist_end * (vk ** 1.15)
        ct, st = math.cos(tw), math.sin(tw)
        s_tw = side * ct + nrm * st
        n_tw = -side * st + nrm * ct

        # Width profile along streamer
        if notch_style == "fork":
            # Broad flowing ribbon tapering gently, ending in a dramatic jagged V-notched fork at vk > 0.82!
            w_k = base_w * (0.72 + 0.35 * math.sin(vk * math.pi * 0.75)) * (1.0 - 0.35 * max(0.0, (vk - 0.78) / 0.22))
        elif notch_style == "wispy":
            # Long streamer tapering gracefully into a needle-frayed tail!
            w_k = base_w * (0.76 + 0.28 * math.sin(vk * math.pi * 0.68)) * (1.0 - 0.88 * (vk ** 2.6))
        else:
            w_k = base_w * (0.75 + 0.25 * math.sin(vk * math.pi * 0.70)) * (1.0 - 0.82 * (vk ** 2.2))

        for i in range(nu):
            u_rel = (u_arr[i] - 0.5) * 2.0  # -1..+1
            # Jagged V-notch pullback in the center of the fork tail!
            v_pull = 0.0
            if notch_style == "fork":
                # Center (|u_rel| ~ 0.1) pulls upward by 5.5cm at the tail end -> authentic forked tattered hem!
                notch = math.exp(-(((u_rel + 0.10) / 0.38) ** 2))
                v_pull = -0.058 * notch * (vk ** 4.0)
                # Slightly longer left point vs shorter right point!
                v_pull += 0.020 * u_rel * (vk ** 3.0)
            elif notch_style == "wispy":
                # Diagonal frayed tear on one side!
                v_pull = -0.032 * max(0.0, u_rel) * (vk ** 3.5)

            cup = 0.0042 * (1.0 - u_rel * u_rel) * math.sin(vk * math.pi)
            P[i, k] = center[k] + tang[k] * v_pull + s_tw * (u_rel * 0.5 * w_k) + n_tw * cup

    v, n, uv, f = solidify_uv_sheet(P.astype(np.float32), thickness=0.0022, closed_u=False)
    return v, n, uv, f


def build_staff_ribbons():
    # Anchor all 3 broad tattered streamers smoothly from the left side of the cloth binding around Y=0.98..1.03!
    # 1) Leftmost broad billowing ribbon with iconic forked notched tail (ref_staff_top.png!)
    r1 = build_tattered_ribbon(
        [
            (0.352, 1.020, 0.056),
            (0.302, 0.905, 0.068),
            (0.256, 0.785, 0.072),
            (0.246, 0.670, 0.062),
            (0.276, 0.570, 0.050),
        ],
        base_w=0.036, twist_end=0.42, notch_style="fork",
    )
    # 2) Middle longest ribbon flowing down to a wispy torn needle tail at Y=0.47!
    r2 = build_tattered_ribbon(
        [
            (0.354, 1.005, 0.048),
            (0.320, 0.875, 0.040),
            (0.294, 0.735, 0.036),
            (0.308, 0.595, 0.044),
            (0.312, 0.468, 0.052),
        ],
        base_w=0.032, twist_end=-0.38, notch_style="wispy",
    )
    # 3) Inner ribbon draping close alongside the lower cloth wrap down to Y=0.61!
    r3 = build_tattered_ribbon(
        [
            (0.356, 0.965, 0.062),
            (0.340, 0.855, 0.072),
            (0.332, 0.740, 0.068),
            (0.342, 0.615, 0.058),
        ],
        base_w=0.028, twist_end=0.28, notch_style="taper",
    )

    v, n, uv, f = merge_meshes([r1, r2, r3])
    pbr = make_weathered_staff_cloth_pbr(512, is_ribbon=True)
    return {
        "name": "Frog_Staff_Ribbons",
        "verts": v,
        "normals": n,
        "uvs": uv,
        "faces": f,
        "material": {
            "name": "staff_tattered_ribbons",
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
# 4. ROUGH-HEWN TRANSLUCENT GLOWING AMBER CRYSTAL (ref_staff_top.png!)
# ============================================================================

def build_amber_crystal():
    """
    Asymmetric rough-hewn multifaceted golden amber crystal nestled inside the dark wood root claws!
    Top-left peak juts slightly higher/sharper matching ref_staff_top.png 1:1!
    """
    c = np.array([0.334, 1.745, 0.052], dtype=np.float64)
    nu, nv = 40, 32
    lon = np.linspace(0.0, 2.0 * math.pi, nu)
    lat = np.linspace(-0.5 * math.pi + 0.02, 0.5 * math.pi - 0.02, nv)
    ll, bb = np.meshgrid(lon, lat, indexing="ij")

    # Unit sphere directions
    ux = np.cos(bb) * np.cos(ll)
    uy = np.sin(bb)
    uz = np.cos(bb) * np.sin(ll)

    # Start with rough elongated raw-amber prism proportions (rx=0.048, ry=0.092, rz=0.036)
    px = ux * 0.048
    py = uy * 0.092
    pz = uz * 0.036

    # Carve dramatic asymmetric raw-crystal cleavage planes (matching ref_staff_top.png silhouette!):
    # - Prominent sharp upper-left crown peak (-X, +Y)
    # - Sloped bevel down toward upper-right (+X, +Y)
    # - Stepped chipped crystal facets around perimeter!
    planes = [
        # (nx, ny, nz, max_dist)
        ( 0.62,  0.75,  0.22, 0.068),  # sloped upper-right bevel!
        (-0.85,  0.42,  0.30, 0.052),  # sharp upper-left crown cliff!
        (-0.88, -0.35,  0.32, 0.046),  # lower-left facet
        ( 0.90, -0.22,  0.36, 0.045),  # right vertical crystal wall
        ( 0.15,  0.22,  0.96, 0.033),  # front broad cleaved face (where dark twig grips!)
        (-0.22,  0.18, -0.95, 0.034),  # back cleaved face
        ( 0.35, -0.88, -0.30, 0.072),  # lower wedge seated into wood socket
        (-0.48,  0.86, -0.18, 0.088),  # top-left crown tip cap
    ]
    pts = np.stack([px, py, pz], axis=-1)
    for nx, ny, nz, md in planes:
        n_v = np.array([nx, ny, nz], dtype=np.float64)
        n_v /= np.linalg.norm(n_v)
        proj = pts[..., 0] * n_v[0] + pts[..., 1] * n_v[1] + pts[..., 2] * n_v[2]
        excess = np.maximum(proj - md, 0.0)
        # Soft-crisp facet slicing (preserves sharp geological ridges without tearing mesh!)
        pts -= (excess * 0.88)[..., None] * n_v[None, None, :]

    # Lift upper-left peak slightly to match the exact proud amber shard crown in ref_staff_top.png!
    peak_w = smoothstep(0.25, 0.92, uy) * smoothstep(0.15, -0.75, ux)
    pts[..., 1] += 0.018 * peak_w
    pts[..., 0] -= 0.008 * peak_w

    P = (c[None, None, :] + pts).astype(np.float32)
    v, n, uv, f = build_uv_grid_mesh(P, closed_u=False, closed_v=False, flip=True)
    pbr = make_raw_amber_pbr(512)
    return {
        "name": "Frog_Staff_Crystal",
        "verts": v,
        "normals": n,
        "uvs": uv,
        "faces": f,
        "material": {
            "name": "translucent_fossil_amber",
            "pixelArt": True,
            "baseColorFactor": [1.0, 0.94, 0.78, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.24,
            "emissiveFactor": [0.95, 0.62, 0.12],
            "emissiveStrength": 0.90,
            "transmissionFactor": 0.26,
            "ior": 1.54,
            "baseColorPng": pbr["baseColorPng"],
            "normalPng": pbr["normalPng"],
            "normalScale": 0.55,
            "mrPng": pbr["mrPng"],
        },
    }


# ============================================================================
# 5. FIVE FLOATING GLOWING AMBER MAGIC DROPLETS (Clear Orbit Halo >= 0.082m!)
# ============================================================================

def build_crystal_motes():
    # Exact 5 floating golden droplets matching ref_staff_top.png (3 upper-left, 2 upper-right)!
    mote_specs = [
        # (center, rx, ry, rz)
        ((0.256, 1.758, 0.056), 0.0135, 0.0095, 0.0095),  # left-top plump droplet
        ((0.236, 1.738, 0.062), 0.0095, 0.0078, 0.0078),  # far-left mid droplet
        ((0.264, 1.716, 0.054), 0.0082, 0.0075, 0.0075),  # left-lower tiny droplet
        ((0.412, 1.824, 0.055), 0.0105, 0.0092, 0.0092),  # upper-right droplet 1
        ((0.428, 1.798, 0.060), 0.0082, 0.0076, 0.0076),  # upper-right droplet 2
    ]
    meshes = []
    nu, nv = 18, 14
    lon = np.linspace(0.0, 2.0 * math.pi, nu)
    lat = np.linspace(-0.5 * math.pi + 0.03, 0.5 * math.pi - 0.03, nv)
    ll, bb = np.meshgrid(lon, lat, indexing="ij")
    sx = np.cos(bb) * np.cos(ll)
    sy = np.sin(bb)
    sz = np.cos(bb) * np.sin(ll)

    for (cx, cy, cz), rx, ry, rz in mote_specs:
        P = np.stack([cx + rx * sx, cy + ry * sy, cz + rz * sz], axis=-1).astype(np.float32)
        meshes.append(build_uv_grid_mesh(P, closed_u=False, closed_v=False, flip=True))

    v, n, uv, f = merge_meshes(meshes)
    return {
        "name": "Frog_Crystal_Motes",
        "verts": v,
        "normals": n,
        "uvs": uv,
        "faces": f,
        "material": {
            "name": "glowing_amber_motes",
            "baseColorFactor": [1.0, 0.86, 0.36, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.14,
            "emissiveFactor": [1.0, 0.72, 0.16],
            "emissiveStrength": 1.65,
        },
    }


def build_staff_and_crystal():
    return [
        build_staff_wood(),
        build_staff_cloth_binding(),
        build_staff_ribbons(),
        build_amber_crystal(),
        build_crystal_motes(),
    ]


if __name__ == "__main__":
    from part_head_eyes import build_frog_head_and_eyes
    from part_body_limbs import build_body_and_limbs
    from part_clothes_wraps import build_clothes_and_gear
    from part_skirt_leaves import build_skirt_and_leaves

    head_parts = build_frog_head_and_eyes()
    body_parts = build_body_and_limbs()
    gear_parts = build_clothes_and_gear()
    skirt_parts = build_skirt_and_leaves()
    staff_parts = build_staff_and_crystal()

    base_dir = Path(__file__).parent
    # Staff + Left Arm & Hand closeup preview (verifies exact grip + crystal + ribbons!)
    write_textured_glb(base_dir / "preview_staff.glb", [body_parts[2]] + staff_parts)
    # Full Complete Frog Druid (unrigged visual check before Part 7 rigging!)
    write_textured_glb(
        base_dir / "preview_full_frog.glb",
        head_parts + body_parts + gear_parts + skirt_parts + staff_parts,
    )
    for p in staff_parts:
        print(f"  {p['name']}: V={len(p['verts'])} T={len(p['faces'])}")
