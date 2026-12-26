"""
Pixel-Art Texture & Shading Toolkit for the 3D Frog Druid:
  - Curated Hue-Shifted Master Pixel Palettes (cool teal/indigo shadows -> warm sunlit highlights)
  - Authentic 4x4 Bayer Ordered Dithering
  - Ink-Preserving Downsampling (keeps 1px black comic/pixel lines razor sharp!)
  - Pixel-Stepped Normal Map Generator
  - Seamless Cylindrical UV Seam Splitter + Vectorized Supersampled Pixel-Atlas Baker
    so even SDF-sculpted organic meshes (head, tattoos, hands, feet, gourds) render with
    crisp, uniform square pixels instead of smooth vertex gradients!
"""

import numpy as np
import cv2
from core import array_to_png_bytes, height_to_normal_png


# ============================================================================
# 4x4 Ordered Bayer Dither Matrix normalized to [-0.5, +0.5]
# ============================================================================

BAYER_4X4 = (
    np.array([
        [ 0,  8,  2, 10],
        [12,  4, 14,  6],
        [ 3, 11,  1,  9],
        [15,  7, 13,  5],
    ], dtype=np.float32) / 16.0 - 0.5
)


def hex_to_rgb01(hex_list):
    out = []
    for h in hex_list:
        h = h.lstrip("#")
        out.append([int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0])
    return np.array(out, dtype=np.float32)


# ============================================================================
# Curated Hue-Shifted Master Palettes (Sampled & Refined from the 2D Sketch!)
# ============================================================================

PALETTE_SKIN_HEAD = hex_to_rgb01([
    "#0D1418",  # deep blue-black ink (eyes, mouth, cheek strokes, neck spiral)
    "#1C3A3C",  # deep teal-slate shadow
    "#326A5F",  # shadow teal
    "#51987E",  # mid amphibian sage-teal
    "#7BBF96",  # sunlit mint-teal highlight
    "#A9CA74",  # sunlit brow chartreuse
    "#6B5E3E",  # olive-cream shadow
    "#B6A46E",  # mid throat parchment
    "#DFCF94",  # warm throat cream
    "#F5ECC2",  # sunlit chin highlight
    "#3B161C",  # deep plum lip shade
    "#7D3435",  # plum upper lip mid
    "#AC534F",  # plum lip highlight
])

PALETTE_SKIN_BODY = hex_to_rgb01([
    "#0D1418",  # crisp jet ink (calligraphic tattoos, pad borders, ankle strokes)
    "#1C3A3C",  # deep teal shadow
    "#336A5F",  # teal shade
    "#51987E",  # amphibian teal mid
    "#7BBF96",  # bright mint-teal
    "#A8C872",  # sunlit left-hand chartreuse
    "#6B5E3E",  # olive belly shade
    "#B6A46E",  # warm parchment shade
    "#DFCF94",  # chest cream
    "#F4E9BE",  # cream highlight
    "#8E6319",  # deep gold pad shade
    "#D4A433",  # golden pad mid
    "#F4D35E",  # bright golden pad
    "#FFF2A6",  # golden pad highlight
])

PALETTE_EYES = hex_to_rgb01([
    "#0B0C10",  # crisp black curved bean pupil & limbal outline
    "#4B3314",  # warm umber iris shadow
    "#9E7322",  # amber iris mid-shade
    "#DFB53B",  # bright golden iris
    "#F8DF73",  # luminous gold rim
    "#FFFCE6",  # crisp pixel catchlight sparkle!
])

PALETTE_LINEN = hex_to_rgb01([
    "#0D0F14",  # jet blue-black ink sketch lines & shadow wedges
    "#303440",  # deep charcoal fold shadow
    "#787D87",  # cool slate cloth shade
    "#C8C7C0",  # warm off-white cloth mid
    "#EBEAE2",  # bright linen
    "#FAF9F2",  # crisp paper-white highlight
])

PALETTE_RUSSET_LEATHER = hex_to_rgb01([
    "#140B0A",  # jet ink strap borders, stitches & pouch fold shadows
    "#4C2217",  # deep rust shade
    "#8A492C",  # dark terracotta
    "#BF7244",  # warm russet leather mid
    "#DF945E",  # worn sunlit edge highlight
])

PALETTE_MAHOGANY_BELT = hex_to_rgb01([
    "#12080A",  # ink borders & center crease
    "#3E1817",  # dark burgundy-mahogany
    "#6B2B23",  # warm mahogany mid
    "#964435",  # worn leather highlight
])

PALETTE_SILVER_FUR = hex_to_rgb01([
    "#11151C",  # crisp ink borders & vertical fur-tuft strokes
    "#4E5763",  # cool steel-grey fur shade
    "#949FA8",  # silver-grey mid
    "#CBD3D8",  # frosted silver
    "#EDF2F2",  # bright white fur highlight
])

PALETTE_BUCKLE = hex_to_rgb01([
    "#101010",  # crisp black concentric rings
    "#8D7D3B",  # aged bone shadow
    "#D6CA6A",  # golden-cream mid
    "#F2EA94",  # bright carved bone highlight
    "#FFFAD0",  # bone specular pixel
])

PALETTE_GOURDS = hex_to_rgb01([
    "#180E0A",  # dark ink collar & speckles
    "#63331E",  # cork / deep terracotta shade
    "#A65F35",  # warm cinnamon terracotta
    "#D2834F",  # sunlit terracotta
    "#A59168",  # cream belly shadow
    "#E3D1A3",  # pale cream crescent
    "#F7EDD0",  # bright cream highlight
])

PALETTE_SUEDE_SKIRT = hex_to_rgb01([
    "#130E0B",  # jet ink outer borders, fray hatching & X-stitches
    "#443120",  # damp dark earth suede shade
    "#6E5338",  # mid shadow buckskin
    "#947451",  # warm weathered suede mid
    "#B9976D",  # rubbed suede highlight
])

PALETTE_LEAVES = hex_to_rgb01([
    "#0C150D",  # jet forest-black leaf outline & ink veins
    "#233C1F",  # deep woodland moss shade
    "#436430",  # rich olive-forest mid
    "#6C8E46",  # bright sage-moss blade
    "#97B562",  # sunlit midrib highlight
])

PALETTE_DRIFTWOOD = hex_to_rgb01([
    "#140B08",  # deep black ink bark fissures
    "#422616",  # dark walnut bark
    "#74482A",  # gnarled driftwood mid
    "#A36B41",  # warm dry bark ridge
    "#C88E5B",  # sunlit wood highlight
])

PALETTE_STAFF_CLOTH = hex_to_rgb01([
    "#13110F",  # crisp black criss-cross wrap ink lines & borders
    "#574F3E",  # weathered khaki shadow
    "#9B9074",  # aged parchment mid
    "#CFC5A8",  # warm oatmeal tan
    "#EAE2CB",  # sunlit linen highlight
])

PALETTE_AMBER = hex_to_rgb01([
    "#241005",  # dark fossil vein ink & angular cracks
    "#8E3D0C",  # deep burnt amber
    "#DF7F16",  # rich honey amber
    "#FFBD2E",  # glowing golden amber
    "#FFF28C",  # incandescent molten core
    "#FFFFD4",  # sparkle pixel
])


# ============================================================================
# Ordered Bayer Dithering + Palette Quantization (Authentic Pixel Art!)
# ============================================================================

def quantize_palette_dither(rgb_f32, palette_rgb, dither_strength=0.12):
    """
    Snap (H, W, 3) float32 sRGB image onto a curated pixel-art palette using exact
    4x4 Bayer ordered dithering and perceptual RGB weights (2, 4, 3).
    """
    h, w, _ = rgb_f32.shape
    by = np.arange(h) % 4
    bx = np.arange(w) % 4
    bayer = BAYER_4X4[by[:, None], bx[None, :]][..., None]

    dithered = np.clip(rgb_f32 + bayer * dither_strength, 0.0, 1.0)
    # Perceptual weighted distance to palette entries: (H, W, K)
    diff = dithered[:, :, None, :] - palette_rgb[None, None, :, :]
    weights = np.array([2.0, 4.0, 3.0], dtype=np.float32)
    dist2 = np.sum(diff * diff * weights[None, None, None, :], axis=-1)
    idx = np.argmin(dist2, axis=-1)
    return palette_rgb[idx]


def pixelize_highres_albedo(rgb_hi, target_w, target_h, palette_rgb, dither_strength=0.11, ink_preserve=0.65, ink_thresh=0.18):
    """
    Convert a high-res procedural sRGB canvas (H_hi, W_hi, 3) into a razor-crisp pixel-art texture
    (target_h, target_w, 3) that:
      1. Preserves crisp 1px dark hand-inked lines (never blurring thin black strokes into mush!)
      2. Quantizes cleanly into the curated hue-shifted palette with 4x4 Bayer ordered dithering!
    """
    rgb_hi = np.clip(rgb_hi.astype(np.float32), 0.0, 1.0)
    # 1. Clean area average for smooth color washes
    avg_lo = cv2.resize(rgb_hi, (target_w, target_h), interpolation=cv2.INTER_AREA)

    if ink_preserve > 0.0:
        # 2. Detect thin ink pixels via block-minimum luminance (preserves every 1px sketch line!)
        luma = 0.299 * rgb_hi[..., 0] + 0.587 * rgb_hi[..., 1] + 0.114 * rgb_hi[..., 2]
        # Morphological erode slightly if huge downscale ratio, then block min via resize on inverted mask
        H, W = luma.shape
        bh = max(1, H // target_h)
        bw = max(1, W // target_w)
        # Fast exact block-min over resized multiple
        H2, W2 = target_h * bh, target_w * bw
        luma_r = cv2.resize(luma, (W2, H2), interpolation=cv2.INTER_AREA) if (H2 != H or W2 != W) else luma
        block_min = luma_r.reshape(target_h, bh, target_w, bw).min(axis=(1, 3))
        block_p20 = np.percentile(luma_r.reshape(target_h, bh, target_w, bw), 20, axis=(1, 3))
        # Blend block_min & 20th-percentile so solid ink lines survive cleanly without bloating thick blobs!
        ink_luma = 0.45 * block_min + 0.55 * block_p20
        ink_mask = np.clip((ink_thresh - ink_luma) / max(ink_thresh, 1e-5), 0.0, 1.0) * ink_preserve
        # Darken avg_lo toward darkest ink stop where ink_mask triggers
        darkest = palette_rgb[0]
        avg_lo = avg_lo * (1.0 - ink_mask[..., None]) + darkest[None, None, :] * ink_mask[..., None]

    pix_rgb = quantize_palette_dither(avg_lo, palette_rgb, dither_strength=dither_strength)
    return array_to_png_bytes((np.clip(pix_rgb, 0.0, 1.0) * 255.0).astype(np.uint8))


def make_pixel_normal_png(height_hi, target_w, target_h, strength=1.2):
    """Downsample height map onto exact pixel grid first so bevel normals align with square texels!"""
    h_lo = cv2.resize(height_hi.astype(np.float32), (target_w, target_h), interpolation=cv2.INTER_AREA)
    return height_to_normal_png(h_lo, strength=strength)


def make_pixel_mr_png(rough_hi, target_w, target_h, metallic_val=0.0):
    """Pixel-aligned metallic-roughness PNG (G=rough, B=metallic)."""
    r_lo = cv2.resize(rough_hi.astype(np.float32), (target_w, target_h), interpolation=cv2.INTER_AREA)
    mr = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    mr[..., 1] = (np.clip(r_lo, 0.0, 1.0) * 255.0).astype(np.uint8)
    if metallic_val > 0.0:
        mr[..., 2] = int(np.clip(metallic_val, 0.0, 1.0) * 255.0)
    return array_to_png_bytes(mr)


# ============================================================================
# Seamless Cylindrical UV Seam Splitter + Pixel-Atlas Baker for SDF Meshes!
# ============================================================================

def split_uv_seam(verts, normals, uvs, faces, srgb=None):
    """
    Fix cylindrical atan2 UV wrapping across u=0 / u=1 seam:
    Any triangle spanning (max_u - min_u) > 0.5 duplicates its low-u vertices with u += 1.0
    so ZERO triangles smear across the pixel-art texture at the back seam!
    """
    u = uvs[:, 0]
    tri_u = u[faces]  # (F, 3)
    span = tri_u.max(axis=1) - tri_u.min(axis=1)
    seam_tris = np.where(span > 0.5)[0]
    if len(seam_tris) == 0:
        return verts, normals, uvs, faces, srgb

    v_list = [verts]
    n_list = [normals]
    uv_list = [uvs]
    c_list = [srgb] if srgb is not None else None
    new_faces = faces.copy()

    dup_map = {}
    next_idx = len(verts)
    add_v, add_n, add_uv, add_c = [], [], [], []

    for fi in seam_tris:
        for k in range(3):
            vi = int(new_faces[fi, k])
            if u[vi] < 0.5:
                if vi not in dup_map:
                    dup_map[vi] = next_idx
                    next_idx += 1
                    add_v.append(verts[vi])
                    add_n.append(normals[vi])
                    add_uv.append([uvs[vi, 0] + 1.0, uvs[vi, 1]])
                    if srgb is not None:
                        add_c.append(srgb[vi])
                new_faces[fi, k] = dup_map[vi]

    if add_v:
        v_list.append(np.array(add_v, dtype=np.float32))
        n_list.append(np.array(add_n, dtype=np.float32))
        uv_list.append(np.array(add_uv, dtype=np.float32))
        if c_list is not None:
            c_list.append(np.array(add_c, dtype=np.float32))

    out_v = np.concatenate(v_list, axis=0)
    out_n = np.concatenate(n_list, axis=0)
    out_uv = np.concatenate(uv_list, axis=0)
    out_c = np.concatenate(c_list, axis=0) if c_list is not None else None
    return out_v, out_n, out_uv, new_faces, out_c


def bake_srgb_verts_to_pixel_texture(uvs, srgb_verts, tex_w, tex_h, palette_rgb, dither_strength=0.11, ink_preserve=0.72, ink_thresh=0.22):
    """
    Bake dense SDF mesh vertex colors (srgb_verts in [0,1]) onto a crisp (tex_h, tex_w)
    pixel-art texture via supersampled 2x UV splatting + hole-fill dilation + ink-preserving
    Bayer-dithered palette quantization!
    """
    # Supersample 2x for clean coverage & ink preservation
    sw, sh = tex_w * 2, tex_h * 2
    u = np.mod(uvs[:, 0], 1.0)
    v = np.clip(uvs[:, 1], 0.0, 0.9999)
    px = np.clip((u * sw).astype(np.int32), 0, sw - 1)
    py = np.clip((v * sh).astype(np.int32), 0, sh - 1)

    acc_rgb = np.zeros((sh, sw, 3), dtype=np.float32)
    acc_cnt = np.zeros((sh, sw), dtype=np.float32)
    min_luma = np.ones((sh, sw), dtype=np.float32)

    luma = 0.299 * srgb_verts[:, 0] + 0.587 * srgb_verts[:, 1] + 0.114 * srgb_verts[:, 2]
    np.add.at(acc_rgb, (py, px), srgb_verts)
    np.add.at(acc_cnt, (py, px), 1.0)
    np.minimum.at(min_luma, (py, px), luma)

    valid = acc_cnt > 0.5
    canvas = np.zeros((sh, sw, 3), dtype=np.float32)
    canvas[valid] = acc_rgb[valid] / acc_cnt[valid, None]

    # Fill any empty UV gaps via nearest-valid-pixel distance transform (zero black pinholes!)
    if not np.all(valid):
        # Wrap horizontally for seamless cylinder dilation
        pad = 8
        valid_pad = np.pad(valid, ((0, 0), (pad, pad)), mode="wrap")
        canvas_pad = np.pad(canvas, ((0, 0), (pad, pad), (0, 0)), mode="wrap")
        _, labels = cv2.distanceTransformWithLabels(
            (~valid_pad).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
        )
        # Map labels back to nearest valid pixel coordinates
        vy, vx = np.where(valid_pad)
        if len(vy) > 0:
            # OpenCV labels are 1-indexed over zero pixels in row-major order
            lbl_idx = np.clip(labels - 1, 0, len(vy) - 1)
            filled_pad = canvas_pad[vy[lbl_idx], vx[lbl_idx]]
            canvas = filled_pad[:, pad:pad + sw]

    # Preserve crisp dark ink strokes (tattoos, mouth, eyes, cheek/neck pen lines, toe borders!)
    if ink_preserve > 0.0:
        darkest = palette_rgb[0]
        ink_m = np.where(valid, np.clip((ink_thresh - min_luma) / max(ink_thresh, 1e-5), 0.0, 1.0) * ink_preserve, 0.0)
        canvas = canvas * (1.0 - ink_m[..., None]) + darkest[None, None, :] * ink_m[..., None]

    return pixelize_highres_albedo(
        canvas, tex_w, tex_h, palette_rgb,
        dither_strength=dither_strength, ink_preserve=ink_preserve * 0.85, ink_thresh=ink_thresh,
    )


def build_split_atlas_uv(verts, normals, faces, srgb, island_mask_fn, uv_island0_fn, uv_island1_fn):
    """
    Split a mesh cleanly into 2 non-overlapping UV islands (e.g., Front vs Back for hands/arms,
    or Leg-Cylinder vs Top-Down Foot for webbed feet) by duplicating boundary vertices between
    island-0 faces and island-1 faces so ZERO triangles stretch across islands!
    """
    tri_centers = (verts[faces[:, 0]] + verts[faces[:, 1]] + verts[faces[:, 2]]) / 3.0
    tri_norms = normals[faces[:, 0]] + normals[faces[:, 1]] + normals[faces[:, 2]]
    is_i1 = island_mask_fn(tri_centers, tri_norms)  # bool (F,)

    f0 = faces[~is_i1]
    f1 = faces[is_i1]

    # Separate vertex pools cleanly for island 0 and island 1 (only ~1-2% extra boundary verts)
    u0_idx, inv0 = np.unique(f0.ravel(), return_inverse=True)
    u1_idx, inv1 = np.unique(f1.ravel(), return_inverse=True)

    v0, n0, c0 = verts[u0_idx], normals[u0_idx], srgb[u0_idx]
    uv0 = uv_island0_fn(v0)
    f0_new = inv0.reshape(-1, 3).astype(np.uint32)

    v1, n1, c1 = verts[u1_idx], normals[u1_idx], srgb[u1_idx]
    uv1 = uv_island1_fn(v1)
    f1_new = inv1.reshape(-1, 3).astype(np.uint32) + len(v0)

    out_v = np.concatenate([v0, v1], axis=0)
    out_n = np.concatenate([n0, n1], axis=0)
    out_uv = np.concatenate([uv0, uv1], axis=0).astype(np.float32)
    out_c = np.concatenate([c0, c1], axis=0)
    out_f = np.concatenate([f0_new, f1_new], axis=0)
    return out_v, out_n, out_uv, out_f, out_c


def bake_dual_island_pixel_texture(uvs, srgb_verts, tex_w, tex_h, palette_rgb, dither_strength=0.11, ink_preserve=0.72, ink_thresh=0.22):
    """
    Bake non-wrapping dual-island UV atlas (e.g. Left half Front / Right half Back, or Top Leg / Bottom Foot)
    onto a crisp (tex_h, tex_w) pixel-art texture with nearest-pixel edge bleed (no horizontal wrap!).
    """
    sw, sh = tex_w * 2, tex_h * 2
    px = np.clip((np.clip(uvs[:, 0], 0.0, 0.9999) * sw).astype(np.int32), 0, sw - 1)
    py = np.clip((np.clip(uvs[:, 1], 0.0, 0.9999) * sh).astype(np.int32), 0, sh - 1)

    acc_rgb = np.zeros((sh, sw, 3), dtype=np.float32)
    acc_cnt = np.zeros((sh, sw), dtype=np.float32)
    min_luma = np.ones((sh, sw), dtype=np.float32)

    luma = 0.299 * srgb_verts[:, 0] + 0.587 * srgb_verts[:, 1] + 0.114 * srgb_verts[:, 2]
    np.add.at(acc_rgb, (py, px), srgb_verts)
    np.add.at(acc_cnt, (py, px), 1.0)
    np.minimum.at(min_luma, (py, px), luma)

    valid = acc_cnt > 0.5
    canvas = np.zeros((sh, sw, 3), dtype=np.float32)
    canvas[valid] = acc_rgb[valid] / acc_cnt[valid, None]

    if not np.all(valid):
        _, labels = cv2.distanceTransformWithLabels(
            (~valid).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
        )
        vy, vx = np.where(valid)
        if len(vy) > 0:
            lbl_idx = np.clip(labels - 1, 0, len(vy) - 1)
            canvas = canvas[vy[lbl_idx], vx[lbl_idx]]

    if ink_preserve > 0.0:
        darkest = palette_rgb[0]
        ink_m = np.where(valid, np.clip((ink_thresh - min_luma) / max(ink_thresh, 1e-5), 0.0, 1.0) * ink_preserve, 0.0)
        canvas = canvas * (1.0 - ink_m[..., None]) + darkest[None, None, :] * ink_m[..., None]

    return pixelize_highres_albedo(
        canvas, tex_w, tex_h, palette_rgb,
        dither_strength=dither_strength, ink_preserve=ink_preserve * 0.85, ink_thresh=ink_thresh,
    )
