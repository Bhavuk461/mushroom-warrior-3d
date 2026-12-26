"""
PART 1 (v3 — 1:1 Master Sculpt): Frog Druid Head & Realistic Wet Hooded Eyes.
- Outward-wound textured wet eyeballs (flip=True!) with bold horizontal amphibian bean pupils
- Low compact brow ridges + flat continuous forehead bridge matching ref_head_eyes.png
- Heavy sleepy hooded upper eyelids for the wise calm shaman expression
- Trilinear-interpolated curvature AO (ZERO voxel banding / silky-smooth skin!)
- Soft V-tapered jaw-to-neck transition + arched tapered plum mouth + delicate S-spiral neck tattoo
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
    build_uv_grid_mesh,
    fbm_2d,
    height_to_normal_png,
    array_to_png_bytes,
    write_textured_glb,
)
from pixel_art import (
    PALETTE_EYES,
    PALETTE_SKIN_HEAD,
    pixelize_highres_albedo,
    make_pixel_normal_png,
    split_uv_seam,
    bake_srgb_verts_to_pixel_texture,
)


def make_frog_eye_textures(size=512):
    """
    512x512 realistic amphibian golden-amber iris + horizontal curved dark bean pupil
    tucked slightly upward under the sleepy hooded upper eyelid.
    """
    # Note: image row yy=0 is top (v=0 -> lat=+pi/2), col xx=0.5 is front (u=0.5 -> lon=0 -> +Z)
    yy, xx = np.meshgrid(np.linspace(0, 1, size), np.linspace(0, 1, size), indexing="ij")
    lon = (xx - 0.5) * 2.0 * np.pi
    lat = (0.5 - yy) * np.pi
    sx = np.cos(lat) * np.sin(lon)
    sy = np.sin(lat)
    sz = np.cos(lat) * np.cos(lon)

    dx = sx
    dy = sy
    ang = np.arctan2(dy, dx)
    rad = np.sqrt(dx * dx + dy * dy)
    in_front = sz > 0.0

    noise_fine = fbm_2d(size, size, octaves=5, seed=101, tileable=True)
    radial_rays = 0.5 + 0.5 * np.sin(ang * 44.0 + noise_fine * 4.0)
    radial_rays2 = 0.5 + 0.5 * np.cos(ang * 25.0 - noise_fine * 2.6)
    iris_tex = 0.65 * radial_rays + 0.35 * radial_rays2

    col = np.zeros((size, size, 3), dtype=np.float32)
    col[..., 0] = 0.52
    col[..., 1] = 0.42
    col[..., 2] = 0.18

    iris_mask = in_front & (rad < 0.90)
    limbal = smoothstep(0.62, 0.88, rad)
    center_bright = 1.0 - smoothstep(0.18, 0.58, rad)

    ir_r = (0.91 + 0.08 * iris_tex + 0.05 * center_bright) * (1.0 - 0.38 * limbal)
    ir_g = (0.80 + 0.08 * iris_tex + 0.05 * center_bright) * (1.0 - 0.44 * limbal)
    ir_b = (0.33 + 0.05 * iris_tex + 0.03 * center_bright) * (1.0 - 0.38 * limbal)

    veins = smoothstep(0.75, 0.90, noise_fine) * (1.0 - limbal) * 0.20
    ir_r = np.clip(ir_r - veins, 0.05, 1.0)
    ir_g = np.clip(ir_g - veins * 1.1, 0.04, 1.0)
    ir_b = np.clip(ir_b - veins * 0.8, 0.02, 1.0)

    col[..., 0] = np.where(iris_mask, ir_r, col[..., 0])
    col[..., 1] = np.where(iris_mask, ir_g, col[..., 1])
    col[..., 2] = np.where(iris_mask, ir_b, col[..., 2])

    # Bold iconic curved horizontal amphibian bean pupil right under upper lid hood!
    py_arch = (dy - 0.09) + 0.42 * (dx * dx)
    pupil_d = np.sqrt((dx / 0.36) ** 2 + (py_arch / 0.145) ** 2)
    pupil_mask = in_front.astype(np.float32) * (1.0 - smoothstep(0.84, 1.02, pupil_d))

    # Warm luminous gold highlight ring hugging right below pupil
    pupil_rim = in_front.astype(np.float32) * smoothstep(0.95, 1.08, pupil_d) * (1.0 - smoothstep(1.08, 1.38, pupil_d))
    col[..., 0] = np.clip(col[..., 0] + 0.10 * pupil_rim, 0, 1)
    col[..., 1] = np.clip(col[..., 1] + 0.08 * pupil_rim, 0, 1)

    col = col * (1.0 - pupil_mask[..., None]) + np.array([0.025, 0.022, 0.018], dtype=np.float32) * pupil_mask[..., None]

    # Crisp hand-inked dark limbal ring framing the golden-yellow comic iris (ref_head_eyes.png!)
    ink_limbal = in_front.astype(np.float32) * smoothstep(0.76, 0.89, rad) * (1.0 - smoothstep(0.92, 0.99, rad))
    col = col * (1.0 - ink_limbal[..., None] * 0.82) + np.array([0.04, 0.04, 0.035], dtype=np.float32) * (ink_limbal[..., None] * 0.82)

    # Crisp 2x2 pixel-art white catchlight sparkle tucked on upper-left of each iris!
    spark = in_front.astype(np.float32) * (1.0 - smoothstep(0.06, 0.14, np.sqrt((dx + 0.24) ** 2 + (dy - 0.24) ** 2)))
    col = col * (1.0 - spark[..., None]) + np.array([1.0, 0.99, 0.92], dtype=np.float32) * spark[..., None]

    # Subtle upper-lid ambient shadow
    lid_shadow = smoothstep(0.32, 0.72, dy) * 0.34
    col *= (1.0 - lid_shadow[..., None])

    base_png = pixelize_highres_albedo(col, 80, 56, PALETTE_EYES, dither_strength=0.10, ink_preserve=0.80, ink_thresh=0.18)
    h_map = 0.5 + 0.05 * iris_tex * (1.0 - pupil_mask)
    norm_png = make_pixel_normal_png(h_map, 80, 56, strength=0.35)
    return base_png, norm_png


def make_skin_micro_normal(size=512):
    """Pixel-stepped organic amphibian skin micro-normal."""
    n1 = fbm_2d(size, size, octaves=6, seed=77, tileable=True)
    n2 = fbm_2d(size, size, octaves=5, seed=213, tileable=True)
    pores = 0.65 * n1 + 0.35 * smoothstep(0.45, 0.80, n2)
    return make_pixel_normal_png(pores, 160, 96, strength=0.45)


def build_eyeball_mesh(cx, cy, cz, r, yaw_deg, pitch_deg=0.0):
    """
    Outward-wound (flip=True!) high-res UV sphere with iris centered at u=0.5, v=0.5 facing +Z.
    """
    nu, nv = 49, 33
    u = np.linspace(0.0, 1.0, nu)
    v = np.linspace(0.0, 1.0, nv)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    lon = (uu - 0.5) * 2.0 * np.pi
    lat = (0.5 - vv) * np.pi

    lx = r * 1.06 * np.cos(lat) * np.sin(lon)
    ly = r * 0.90 * np.sin(lat)
    lz = r * 0.98 * np.cos(lat) * np.cos(lon)

    pr = math.radians(pitch_deg)
    yr = math.radians(yaw_deg)
    cp, sp = math.cos(pr), math.sin(pr)
    cyw, syw = math.cos(yr), math.sin(yr)

    y1 = ly * cp - lz * sp
    z1 = ly * sp + lz * cp
    x2 = lx * cyw + z1 * syw
    z2 = -lx * syw + z1 * cyw

    P = np.stack([cx + x2, cy + y1, cz + z2], axis=-1)
    # CRITICAL: flip=True produces OUTWARD-pointing normals on (+X, -Y) UV grid!
    return build_uv_grid_mesh(P, closed_u=False, closed_v=False, flip=True)


def build_frog_head_and_eyes():
    bmin = np.array([-0.148, 1.385, -0.115], dtype=np.float32)
    bmax = np.array([ 0.148, 1.668,  0.158], dtype=np.float32)
    nx, ny, nz = 128, 124, 118

    xs = np.linspace(bmin[0], bmax[0], nx, dtype=np.float32)
    ys = np.linspace(bmin[1], bmax[1], ny, dtype=np.float32)
    zs = np.linspace(bmin[2], bmax[2], nz, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    aX = np.abs(X)

    # --- 1. FLAT-CROWNED TRAPEZOIDAL TREE-FROG SKULL (MATCHES REF_HEAD_EYES!) ---
    # High broad cranium reaching cleanly to Y = 1.640 across the entire forehead!
    d_skull = sd_ellipsoid(X, Y, Z, 0.0, 1.584, 0.008, 0.104, 0.062, 0.095)
    # Blunt forward tree-frog snout sloping cleanly to mouth
    d_snout = sd_ellipsoid(X, Y, Z, 0.0, 1.578, 0.056, 0.092, 0.056, 0.066)
    d_head = smin(d_skull, d_snout, k=0.042)

    # Angular flaring cheek / jaw-corner fullness right at mouth level
    d_cheek = sd_ellipsoid(aX, Y, Z, 0.088, 1.538, 0.022, 0.036, 0.032, 0.055)
    d_head = smin(d_head, d_cheek, k=0.032)

    # Softly flatten top crown plane at Y = 1.638 (continuous brow line, NO giant U-valley!)
    d_head = smax(d_head, Y - 1.639, k=0.016)

    # --- 2. SOFT V-TAPERED JAW & SLENDER AMPHIBIAN NECK ---
    d_jaw = sd_ellipsoid(X, Y, Z, 0.0, 1.514, 0.030, 0.092, 0.038, 0.074)
    d_head = smin(d_head, d_jaw, k=0.026)

    # Smooth V-tapered jaw-to-throat bridge (eliminates abrupt horizontal shelf under jaw!)
    d_neck = sd_capsule(X, Y, Z, (0.0, 1.375, -0.008), (0.0, 1.505, 0.008), 0.056, 0.056)
    d_head = smin(d_head, d_neck, k=0.044)

    # Soft front throat vocal sac
    d_throat = sd_ellipsoid(X, Y, Z, 0.0, 1.474, 0.030, 0.046, 0.044, 0.038)
    d_head = smin(d_head, d_throat, k=0.026)

    # Subtle diagonal neck tendons
    d_tendon = sd_capsule(aX, Y, Z, (0.048, 1.494, 0.022), (0.015, 1.390, 0.048), 0.009, 0.007)
    d_head = smin(d_head, d_tendon, k=0.014)

    # --- 3. LOW COMPACT EYE DOMES & SLEEPY HOODED EYELIDS (MATCHES REF_HEAD_EYES 1:1!) ---
    # Eyes tucked compactly into the skull corners, rising only ~6mm above brow line!
    EX, EY, EZ = 0.074, 1.616, 0.082
    ER = 0.0225

    # Low compact brow mound (NOT giant cartoon frog binoculars!)
    d_eye_mound = sd_ellipsoid(aX, Y, Z, EX - 0.003, EY + 0.004, EZ - 0.012, 0.031, 0.027, 0.033)
    d_head = smin(d_head, d_eye_mound, k=0.018)

    # Clean forward-open orbital socket cavity (zero clipping with eyeballs!)
    d_orbit_cut = sd_capsule(aX, Y, Z, (EX, EY, EZ - 0.004), (EX + 0.008, EY - 0.002, EZ + 0.042), ER + 0.003, ER + 0.006)
    d_head = smax(d_head, -d_orbit_cut, k=0.004)

    # Sleek OVAL eyelid rim (slightly squished vertically to create calm sleepy oval eye shape!)
    d_e_rel_x = (aX - EX) / 1.08
    d_e_rel_y = (Y - (EY + 0.001)) / 0.86
    d_e_rel_z = Z - (EZ + 0.005)
    r_eyering = np.sqrt(d_e_rel_x ** 2 + d_e_rel_y ** 2)
    d_lid_rim = np.sqrt((r_eyering - (ER + 0.001)) ** 2 + d_e_rel_z ** 2) - 0.0055

    # Heavy calm upper eyelid hood gently drooping over top 24% of eye!
    d_upper_hood = sd_ellipsoid(aX, Y, Z, EX, EY + 0.018, EZ + 0.010, 0.028, 0.010, 0.022)
    d_lid_comb = smin(d_lid_rim, d_upper_hood, k=0.005)

    # Strict inner sphere clearance so ZERO eyelid vertex EVER clips the golden eyeball!
    d_ball_clear = sd_sphere(aX, Y, Z, EX, EY, EZ, ER + 0.0018)
    d_lid_comb = smax(d_lid_comb, -d_ball_clear, k=0.002)
    d_head = smin(d_head, d_lid_comb, k=0.006)

    # Subtle curved cheek crease descending from eye corner
    d_tear_soft = sd_capsule(aX, Y, Z, (0.068, 1.590, 0.104), (0.078, 1.558, 0.098), 0.0022, 0.0018)
    d_head = smax(d_head, -d_tear_soft, k=0.004)

    # --- 4. WIDE ARCHED AMPHIBIAN MOUTH & INTEGRATED UPPER LIP ---
    mx_norm = aX / 0.106
    y_mouth_arch = 1.554 - 0.017 * (mx_norm ** 1.8)
    z_mouth_arc = 0.119 - 0.054 * (mx_norm ** 2)
    corner_fade = 1.0 - smoothstep(0.76, 1.03, mx_norm)

    dy_m = Y - y_mouth_arch
    dz_m = Z - z_mouth_arc
    slit_half_h = 0.0018 + 0.0024 * corner_fade
    d_mouth_slit = np.sqrt((dy_m / (slit_half_h + 1e-4)) ** 2 + (np.maximum(0.0, -dz_m) / 0.022) ** 2) * 0.005 - 0.0048
    d_mouth_mask = np.maximum(d_mouth_slit, (mx_norm - 1.01) * 0.05)
    d_mouth_mask = np.maximum(d_mouth_mask, (0.045 - Z))
    d_head = smax(d_head, -d_mouth_mask, k=0.003)

    lip_thick = 0.0015 + 0.0052 * (1.0 - smoothstep(0.0, 0.98, mx_norm))
    d_lip_roll = np.sqrt((Y - (y_mouth_arch + 0.0052 * corner_fade)) ** 2 + (Z - (z_mouth_arc - 0.002)) ** 2) - lip_thick
    d_lip_roll = np.maximum(d_lip_roll, (mx_norm - 1.00) * 0.05)
    d_head = smin(d_head, d_lip_roll, k=0.005)

    # --- 5. TINY SUBTLE NOSTRILS ---
    d_nos_mound = sd_sphere(aX, Y, Z, 0.015, 1.608, 0.114, 0.0050)
    d_head = smin(d_head, d_nos_mound, k=0.005)
    d_nos_pit = sd_sphere(aX, Y, Z, 0.015, 1.607, 0.119, 0.0020)
    d_head = smax(d_head, -d_nos_pit, k=0.002)

    verts, normals, faces = extract_sdf_mesh(d_head, bmin, bmax, smooth_iters=14, taubin_lam=0.45, taubin_mu=-0.465)

    vx, vy, vz = verts[:, 0], verts[:, 1], verts[:, 2]
    # Seamless 1:1 cylindrical pixel-art UV unwrap (u=0.5 front center, v=0 top crown -> v=1 neck base!)
    ang_u = np.arctan2(vx, vz) / (2.0 * np.pi) + 0.5
    v_coord = 1.0 - np.clip((vy - bmin[1]) / (bmax[1] - bmin[1]), 0.0, 1.0)
    uvs = np.stack([ang_u, v_coord], axis=1).astype(np.float32)

    # --- 6. SILKY TRILINEAR AO + PAINTERLY SKIN + CRISP NECK SPIRAL TATTOO! ---
    def sample_sdf_trilinear(pts):
        gx = (pts[:, 0] - bmin[0]) / (bmax[0] - bmin[0]) * (nx - 1)
        gy = (pts[:, 1] - bmin[1]) / (bmax[1] - bmin[1]) * (ny - 1)
        gz = (pts[:, 2] - bmin[2]) / (bmax[2] - bmin[2]) * (nz - 1)
        return map_coordinates(d_head, [gx, gy, gz], order=1, mode="nearest")

    ao_s1 = np.clip(sample_sdf_trilinear(verts + normals * 0.006) / 0.006, 0.0, 1.0)
    ao_s2 = np.clip(sample_sdf_trilinear(verts + normals * 0.016) / 0.016, 0.0, 1.0)
    ao = 0.56 + 0.44 * (0.55 * ao_s1 + 0.45 * ao_s2)

    mottle = (
        0.5
        + 0.25 * np.sin(vx * 52.0 + vy * 42.0 + vz * 46.0)
        + 0.15 * np.cos(vx * 105.0 - vy * 82.0 + vz * 78.0)
        + 0.10 * np.sin(vx * 190.0 + vy * 160.0 - vz * 150.0)
    )

    teal_top   = np.array([0.34, 0.65, 0.53], dtype=np.float32)
    teal_dark  = np.array([0.22, 0.47, 0.39], dtype=np.float32)
    chartreuse = np.array([0.70, 0.80, 0.49], dtype=np.float32)
    cream_chin = np.array([0.87, 0.79, 0.57], dtype=np.float32)
    lip_plum   = np.array([0.49, 0.24, 0.23], dtype=np.float32)
    ink_dark   = np.array([0.10, 0.12, 0.10], dtype=np.float32)

    srgb = teal_top * (1.0 - 0.26 * mottle[:, None]) + teal_dark * (0.26 * mottle[:, None])

    # Warm sunlit sage-yellow wash across upper brow & viewer-right cheek (+X)
    brow_warm = smoothstep(1.57, 1.635, vy) * smoothstep(0.03, 0.11, vz) * smoothstep(-0.03, 0.075, vx) * 0.48
    srgb = srgb * (1.0 - brow_warm[:, None]) + chartreuse * brow_warm[:, None]

    # Soft organic teal-to-cream transition (viewer-left side of neck stays slightly teal just like sketch!)
    av_x = np.abs(vx)
    y_split = 1.552 - 0.017 * ((av_x / 0.106) ** 1.8) + 0.015 * smoothstep(0.02, 0.095, vx)
    below_mouth = 1.0 - smoothstep(y_split - 0.020, y_split + 0.010, vy)
    front_side = smoothstep(-0.028, 0.030, vz)
    # Asymmetric slight teal wash along viewer-left (-X) neck side matching ref_head_eyes.png!
    neck_cream_w = smoothstep(0.056, 0.024, av_x) * smoothstep(-0.020, 0.025, vz) * (1.0 - 0.65 * smoothstep(-0.025, -0.052, vx))
    jaw_cream_mask = np.maximum(below_mouth * front_side, (1.0 - smoothstep(1.485, 1.535, vy)) * neck_cream_w)
    jaw_cream_mask = clamp(jaw_cream_mask + (mottle - 0.5) * 0.14 * jaw_cream_mask * (1.0 - jaw_cream_mask), 0.0, 1.0)
    srgb = srgb * (1.0 - jaw_cream_mask[:, None]) + cream_chin * jaw_cream_mask[:, None]

    # Arched tapered plum upper lip carrying cleanly out toward the mouth corners!
    mx_v = av_x / 0.105
    ym_v = 1.554 - 0.017 * (mx_v ** 1.8)
    dy_v = vy - ym_v
    in_mouth_x = 1.0 - smoothstep(0.90, 1.02, mx_v)
    in_front_m = smoothstep(0.044, 0.084, vz)
    lip_half_h = 0.0022 + 0.0074 * (1.0 - smoothstep(0.0, 0.99, mx_v))
    lip_band = in_mouth_x * in_front_m * (1.0 - smoothstep(lip_half_h * 0.55, lip_half_h * 1.15, np.abs(dy_v - lip_half_h * 0.55)))
    srgb = srgb * (1.0 - lip_band[:, None] * 0.92) + lip_plum * (lip_band[:, None] * 0.92)

    # Crisp hand-inked upper lip outline + bold mouth slit (ref_head_eyes.png!)
    upper_lip_outline = in_mouth_x * in_front_m * (1.0 - smoothstep(0.0010, 0.0026, np.abs(dy_v - lip_half_h * 1.15)))
    srgb = srgb * (1.0 - upper_lip_outline[:, None] * 0.78) + ink_dark * (upper_lip_outline[:, None] * 0.78)

    mouth_line = in_mouth_x * in_front_m * (1.0 - smoothstep(0.0015, 0.0036, np.abs(dy_v + 0.0008)))
    srgb = srgb * (1.0 - mouth_line[:, None] * 0.92) + ink_dark * (mouth_line[:, None] * 0.92)

    # Crisp nostril ink marks
    nos_d = np.sqrt((av_x - 0.015) ** 2 + (vy - 1.607) ** 2 + (vz - 0.118) ** 2)
    nos_mask = 1.0 - smoothstep(0.0022, 0.0044, nos_d)
    srgb = srgb * (1.0 - nos_mask[:, None] * 0.85) + ink_dark * (nos_mask[:, None] * 0.85)

    # Bold comic ink eyelid rim shadow framing golden eyes
    eye_d = np.sqrt((av_x - EX) ** 2 + (vy - EY) ** 2 + (vz - EZ) ** 2)
    rim_dark = (1.0 - smoothstep(ER + 0.0010, ER + 0.0092, eye_d)) * 0.82
    srgb = srgb * (1.0 - rim_dark[:, None]) + ink_dark * rim_dark[:, None]

    # --- HAND-INKED 2D SKETCH ACCENT STROKES ON FACE & THROAT (ref_head_eyes.png!) ---
    def paint_ink_stroke(pts_2d, roi, r0=0.0011, r1=0.0024, strength=0.84):
        if not np.any(roi):
            return
        p2 = verts[roi][:, [0, 1]]
        c = np.asarray(pts_2d, dtype=np.float32)
        diff = p2[:, None, :] - c[None, :, :]
        md = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))
        a = (1.0 - smoothstep(r0, r1, md)) * strength
        srgb[roi] = srgb[roi] * (1.0 - a[:, None]) + ink_dark * a[:, None]

    front_face = vz > 0.035
    cheek_slate = np.array([0.13, 0.27, 0.25], dtype=np.float32)
    # Subtle short cheekbone crease below eyes (avoids harsh vertical tear-streak!)
    for sgn in (-1.0, 1.0):
        cheek_arc = [(sgn * (0.068 + 0.008 * (k / 15.0)), 1.592 - 0.018 * (k / 15.0)) for k in range(16)]
        p2 = verts[front_face][:, [0, 1]]
        c = np.asarray(cheek_arc, dtype=np.float32)
        diff = p2[:, None, :] - c[None, :, :]
        md = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))
        a = (1.0 - smoothstep(0.0009, 0.0022, md)) * 0.42
        srgb[front_face] = srgb[front_face] * (1.0 - a[:, None]) + cheek_slate * a[:, None]
        # Subtle under-eye shadow fold line
        under_eye = [(sgn * (0.056 + 0.028 * (k / 15.0)), 1.594 - 0.004 * math.sin((k / 15.0) * math.pi)) for k in range(16)]
        paint_ink_stroke(under_eye, front_face, r0=0.0009, r1=0.0020, strength=0.62)

    # Expressive chin-dimple & diagonal throat tendon pen strokes (exact ref_head_eyes.png details!)
    chin_stroke1 = [(-0.010 + 0.028 * (k / 15.0), 1.522 + 0.007 * (k / 15.0)) for k in range(16)]
    chin_stroke2 = [(-0.002 + 0.015 * (k / 11.0), 1.512 + 0.005 * (k / 11.0)) for k in range(12)]
    neck_tendon_l = [(-0.044 + 0.022 * (k / 19.0), 1.494 - 0.040 * (k / 19.0)) for k in range(20)]
    neck_tendon_l2 = [(-0.038 + 0.024 * (k / 17.0), 1.454 - 0.036 * (k / 17.0)) for k in range(18)]
    neck_mid_line = [(-0.014 + 0.016 * (k / 17.0), 1.472 - 0.048 * (k / 17.0)) for k in range(18)]
    for st, strg in [
        (chin_stroke1, 0.84),
        (chin_stroke2, 0.72),
        (neck_tendon_l, 0.82),
        (neck_tendon_l2, 0.76),
        (neck_mid_line, 0.72),
    ]:
        paint_ink_stroke(st, vz > 0.018, r0=0.0012, r1=0.0025, strength=strg)

    # Exact delicate curved throat spiral tattoo (ref_head_eyes.png: high on viewer-right neck, tail sweeps down toward center-chest!)
    ts_pts = []
    for k in range(110):
        t = k / 109.0
        th = -2.65 * np.pi * t + 3.55
        r_sp = 0.019 * (1.0 - 0.86 * t)
        ts_pts.append((0.029 + r_sp * math.cos(th), 1.466 + r_sp * math.sin(th)))
    p0x, p0y = ts_pts[0]
    # Tail flows softly downward-inward toward center collarbone scroll!
    for k in range(60):
        t = k / 59.0
        sx_t = p0x + 0.014 * math.sin(t * math.pi) - 0.014 * t
        sy_t = p0y - 0.068 * t
        ts_pts.append((sx_t, sy_t))
    ts_pts = np.array(ts_pts, dtype=np.float32)

    neck_roi = (vx > -0.005) & (vx < 0.068) & (vy > 1.388) & (vy < 1.500) & (vz > 0.018)
    if np.any(neck_roi):
        p2 = verts[neck_roi][:, [0, 1]]
        diff = p2[:, None, :] - ts_pts[None, :, :]
        min_d = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))
        tat_alpha = 1.0 - smoothstep(0.0014, 0.0026, min_d)
        srgb[neck_roi] = srgb[neck_roi] * (1.0 - tat_alpha[:, None] * 0.94) + ink_dark * (tat_alpha[:, None] * 0.94)

    srgb = np.clip(srgb * ao[:, None], 0.0, 1.0)
    # Split back UV seam cleanly & bake into crisp 192x112 GL_NEAREST Bayer-dithered pixel-art texture!
    verts, normals, uvs, faces, srgb = split_uv_seam(verts, normals, uvs, faces, srgb)
    head_pixel_png = bake_srgb_verts_to_pixel_texture(
        uvs, srgb, tex_w=192, tex_h=112, palette_rgb=PALETTE_SKIN_HEAD,
        dither_strength=0.11, ink_preserve=0.82, ink_thresh=0.22,
    )

    head_part = {
        "name": "Frog_Head_Sculpted",
        "verts": verts,
        "normals": normals,
        "uvs": uvs,
        "faces": faces,
        "material": {
            "name": "frog_head_skin",
            "pixelArt": True,
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.84,
            "baseColorPng": head_pixel_png,
            "normalPng": make_skin_micro_normal(512),
            "normalScale": 0.25,
        },
    }

    # --- 7. OUTWARD-WOUND WET GOLDEN PIXEL EYES WITH CRISP HORIZONTAL AMPHIBIAN PUPILS ---
    eye_base_png, eye_norm_png = make_frog_eye_textures(512)
    ev_r, en_r, euv_r, ef_r = build_eyeball_mesh(-EX, EY, EZ, ER, yaw_deg=-10.0, pitch_deg=-2.0)
    ev_l, en_l, euv_l, ef_l = build_eyeball_mesh( EX, EY, EZ, ER, yaw_deg= 10.0, pitch_deg=-2.0)

    N_r = len(ev_r)
    eyes_part = {
        "name": "Frog_Wet_Eyes",
        "verts": np.concatenate([ev_r, ev_l], axis=0),
        "normals": np.concatenate([en_r, en_l], axis=0),
        "uvs": np.concatenate([euv_r, euv_l], axis=0),
        "faces": np.concatenate([ef_r, ef_l + N_r], axis=0),
        "material": {
            "name": "frog_wet_eye",
            "pixelArt": True,
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.14,
            "baseColorPng": eye_base_png,
            "normalPng": eye_norm_png,
            "normalScale": 0.30,
        },
    }

    return [head_part, eyes_part]


if __name__ == "__main__":
    parts = build_frog_head_and_eyes()
    out_glb = Path(__file__).parent / "preview_head.glb"
    nbytes = write_textured_glb(out_glb, parts)
    for p in parts:
        print(f"  {p['name']}: V={len(p['verts'])} T={len(p['faces'])}")
    print(f"Wrote {out_glb} ({nbytes / 1024:.1f} KB)")
