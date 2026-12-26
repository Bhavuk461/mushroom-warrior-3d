"""
Core organic digital-sculpting, UV-mapping, procedural PBR texture generation,
and glTF 2.0 (.glb) preview/export utilities for ultra-detailed character creation.
"""

import io
import json
import math
import struct
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes


# ============================================================================
# Coordinate Convention:
# All sculpting is performed directly in glTF Y-Up Right-Handed space (meters):
#   +X = Character Left (Viewer Right)
#   +Y = Up (Floor at Y = 0.00, Head top ~1.65, Staff crystal ~1.84)
#   +Z = Front (facing camera)
# ============================================================================

def clamp(x, lo, hi):
    return np.minimum(np.maximum(x, lo), hi)


def smoothstep(e0, e1, x):
    t = clamp((x - e0) / (e1 - e0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ============================================================================
# Smooth Signed Distance Field (SDF) Sculpting Primitives (ZBrush-style!)
# ============================================================================

def smin(a, b, k=0.02):
    """Polynomial smooth minimum (organic clay fusion)."""
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def smax(a, b, k=0.02):
    """Polynomial smooth maximum (organic clay carving)."""
    return -smin(-a, -b, k)


def sd_sphere(X, Y, Z, cx, cy, cz, r):
    return np.sqrt((X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz) ** 2) - r


def sd_ellipsoid(X, Y, Z, cx, cy, cz, rx, ry, rz):
    px = (X - cx) / rx
    py = (Y - cy) / ry
    pz = (Z - cz) / rz
    k0 = np.sqrt(px * px + py * py + pz * pz) + 1e-12
    px2 = (X - cx) / (rx * rx)
    py2 = (Y - cy) / (ry * ry)
    pz2 = (Z - cz) / (rz * rz)
    k1 = np.sqrt(px2 * px2 + py2 * py2 + pz2 * pz2) + 1e-12
    return k0 * (k0 - 1.0) / k1


def sd_capsule(X, Y, Z, a, b, r0, r1=None):
    """Tapered organic capsule from point a=(ax,ay,az) to b=(bx,by,bz)."""
    if r1 is None:
        r1 = r0
    ax, ay, az = a
    bx, by, bz = b
    pax, pay, paz = X - ax, Y - ay, Z - az
    bax, bay, baz = bx - ax, by - ay, bz - az
    ba2 = bax * bax + bay * bay + baz * baz + 1e-12
    h = np.clip((pax * bax + pay * bay + paz * baz) / ba2, 0.0, 1.0)
    dx = pax - bax * h
    dy = pay - bay * h
    dz = paz - baz * h
    r = r0 + (r1 - r0) * h
    return np.sqrt(dx * dx + dy * dy + dz * dz) - r


def sd_elliptic_capsule(X, Y, Z, a, b, rx0, rz0, rx1=None, rz1=None):
    """Tapered capsule with independent X and Z radii (great for flattened limbs/fingers)."""
    if rx1 is None:
        rx1 = rx0
    if rz1 is None:
        rz1 = rz0
    ax, ay, az = a
    bx, by, bz = b
    pax, pay, paz = X - ax, Y - ay, Z - az
    bax, bay, baz = bx - ax, by - ay, bz - az
    ba2 = bax * bax + bay * bay + baz * baz + 1e-12
    h = np.clip((pax * bax + pay * bay + paz * baz) / ba2, 0.0, 1.0)
    dx = pax - bax * h
    dy = pay - bay * h
    dz = paz - baz * h
    rx = rx0 + (rx1 - rx0) * h
    rz = rz0 + (rz1 - rz0) * h
    rm = 0.5 * (rx + rz)
    # Approximate anisotropic radial distance
    return np.sqrt((dx / (rx / rm)) ** 2 + dy ** 2 + (dz / (rz / rm)) ** 2) - rm


def extract_sdf_mesh(sdf_grid, bounds_min, bounds_max, smooth_iters=4, taubin_lam=0.45, taubin_mu=-0.47):
    """Extract clean watertight triangle mesh from a 3D SDF grid + Taubin volume-preserving smoothing."""
    nx, ny, nz = sdf_grid.shape
    spacing = (
        (bounds_max[0] - bounds_min[0]) / (nx - 1),
        (bounds_max[1] - bounds_min[1]) / (ny - 1),
        (bounds_max[2] - bounds_min[2]) / (nz - 1),
    )
    verts, faces, _, _ = marching_cubes(sdf_grid, level=0.0, spacing=spacing)
    verts = verts.astype(np.float32)
    verts[:, 0] += bounds_min[0]
    verts[:, 1] += bounds_min[1]
    verts[:, 2] += bounds_min[2]
    # marching_cubes returns outward normals for positive-outside fields when we flip winding if needed:
    # Verify outward winding via signed volume!
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    signed_vol = np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0
    if signed_vol < 0:
        faces = faces[:, [0, 2, 1]].copy()
    faces = faces.astype(np.uint32)

    if smooth_iters > 0:
        verts = taubin_smooth(verts, faces, iterations=smooth_iters, lam=taubin_lam, mu=taubin_mu)

    normals = compute_vertex_normals(verts, faces)
    return verts, normals, faces


def taubin_smooth(verts, faces, iterations=4, lam=0.45, mu=-0.47):
    """Volume-preserving Taubin Laplacian smoothing to remove marching-cubes stair-stepping."""
    v = verts.astype(np.float64).copy()
    n = len(v)
    e0 = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]])
    e1 = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]])
    deg = np.bincount(e0, minlength=n).astype(np.float64)
    deg = np.maximum(deg, 1.0)[:, None]

    for _ in range(iterations):
        for factor in (lam, mu):
            acc = np.zeros_like(v)
            np.add.at(acc, e0, v[e1])
            avg = acc / deg
            v = v + factor * (avg - v)
    return v.astype(np.float32)


def compute_vertex_normals(verts, faces):
    """Area-weighted smooth vertex normals."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = vn / np.maximum(lens, 1e-12)
    return vn.astype(np.float32)


def compute_tangents(verts, normals, uvs, faces):
    """Compute MikkTSpace-compatible per-vertex VEC4 tangents for glTF normal maps."""
    n = len(verts)
    tan1 = np.zeros((n, 3), dtype=np.float64)
    tan2 = np.zeros((n, 3), dtype=np.float64)

    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    v0, v1, v2 = verts[i0], verts[i1], verts[i2]
    uv0, uv1, uv2 = uvs[i0], uvs[i1], uvs[i2]

    dp1 = v1 - v0
    dp2 = v2 - v0
    du1 = uv1[:, 0] - uv0[:, 0]
    dv1 = uv1[:, 1] - uv0[:, 1]
    du2 = uv2[:, 0] - uv0[:, 0]
    dv2 = uv2[:, 1] - uv0[:, 1]

    det = du1 * dv2 - du2 * dv1
    inv_det = np.where(np.abs(det) > 1e-10, 1.0 / np.where(np.abs(det) > 1e-10, det, 1.0), 0.0)

    sdir = (dp1 * dv2[:, None] - dp2 * dv1[:, None]) * inv_det[:, None]
    tdir = (dp2 * du1[:, None] - dp1 * du2[:, None]) * inv_det[:, None]

    np.add.at(tan1, i0, sdir); np.add.at(tan1, i1, sdir); np.add.at(tan1, i2, sdir)
    np.add.at(tan2, i0, tdir); np.add.at(tan2, i1, tdir); np.add.at(tan2, i2, tdir)

    # Gram-Schmidt orthogonalize
    dot_nt = np.sum(normals * tan1, axis=1, keepdims=True)
    t_ortho = tan1 - normals * dot_nt
    t_len = np.linalg.norm(t_ortho, axis=1, keepdims=True)
    # Fallback tangent when degenerate
    fallback = np.cross(normals, np.where(np.abs(normals[:, 1:2]) < 0.9, [0, 1, 0], [1, 0, 0]))
    fallback /= np.maximum(np.linalg.norm(fallback, axis=1, keepdims=True), 1e-12)
    t_unit = np.where(t_len > 1e-8, t_ortho / np.maximum(t_len, 1e-8), fallback)

    cross_nt = np.cross(normals, t_unit)
    handedness = np.where(np.sum(cross_nt * tan2, axis=1) < 0.0, -1.0, 1.0)
    tangents = np.concatenate([t_unit, handedness[:, None]], axis=1).astype(np.float32)
    return tangents


# ============================================================================
# Parametric High-Res UV-Mapped Grid & Thickened Cloth Sheet Builders
# ============================================================================

def build_uv_grid_mesh(P, closed_u=False, closed_v=False, flip=False):
    """
    Build a smooth triangle mesh from a 3D grid P of shape (nu, nv, 3) with exact UVs [0..1]^2.
    """
    nu, nv, _ = P.shape
    verts = P.reshape(-1, 3).astype(np.float32)
    u_coords = np.linspace(0.0, 1.0, nu, dtype=np.float32)
    v_coords = np.linspace(0.0, 1.0, nv, dtype=np.float32)
    uu, vv = np.meshgrid(u_coords, v_coords, indexing="ij")
    uvs = np.stack([uu.ravel(), vv.ravel()], axis=1).astype(np.float32)

    u_max = nu if closed_u else nu - 1
    v_max = nv if closed_v else nv - 1
    i_idx, j_idx = np.meshgrid(np.arange(u_max), np.arange(v_max), indexing="ij")
    i0 = i_idx.ravel()
    j0 = j_idx.ravel()
    i1 = (i0 + 1) % nu
    j1 = (j0 + 1) % nv

    a = i0 * nv + j0
    b = i1 * nv + j0
    c = i1 * nv + j1
    d = i0 * nv + j1

    if flip:
        f1 = np.stack([a, c, b], axis=1)
        f2 = np.stack([a, d, c], axis=1)
    else:
        f1 = np.stack([a, b, c], axis=1)
        f2 = np.stack([a, c, d], axis=1)
    faces = np.concatenate([f1, f2], axis=0).astype(np.uint32)
    normals = compute_vertex_normals(verts, faces)
    return verts, normals, uvs, faces


def solidify_uv_sheet(P, thickness=0.008, closed_u=False):
    """
    Turn a single-sided UV surface grid P (nu, nv, 3) into a real watertight thick 3D cloth/leather
    sheet with front face, offset back face, and stitched rim edges!
    """
    nu, nv, _ = P.shape
    v_front, n_front, uv_front, f_front = build_uv_grid_mesh(P, closed_u=closed_u, closed_v=False, flip=False)
    n_grid = n_front.reshape(nu, nv, 3)
    P_back = P - n_grid * thickness
    v_back, _, uv_back, f_back = build_uv_grid_mesh(P_back, closed_u=closed_u, closed_v=False, flip=True)

    N = len(v_front)
    verts = np.concatenate([v_front, v_back], axis=0)
    uvs = np.concatenate([uv_front, uv_back], axis=0)
    faces_list = [f_front, f_back + N]

    # Stitch v=0 edge and v=nv-1 edge
    u_lim = nu if closed_u else nu - 1
    for j_edge, rev in [(0, True), (nv - 1, False)]:
        i0 = np.arange(u_lim)
        i1 = (i0 + 1) % nu
        a = i0 * nv + j_edge
        b = i1 * nv + j_edge
        c = b + N
        d = a + N
        if rev:
            faces_list.append(np.stack([a, c, b], axis=1).astype(np.uint32))
            faces_list.append(np.stack([a, d, c], axis=1).astype(np.uint32))
        else:
            faces_list.append(np.stack([a, b, c], axis=1).astype(np.uint32))
            faces_list.append(np.stack([a, c, d], axis=1).astype(np.uint32))

    # If open in u, stitch u=0 and u=nu-1 edges
    if not closed_u:
        for i_edge, rev in [(0, False), (nu - 1, True)]:
            j0 = np.arange(nv - 1)
            j1 = j0 + 1
            a = i_edge * nv + j0
            b = i_edge * nv + j1
            c = b + N
            d = a + N
            if rev:
                faces_list.append(np.stack([a, c, b], axis=1).astype(np.uint32))
                faces_list.append(np.stack([a, d, c], axis=1).astype(np.uint32))
            else:
                faces_list.append(np.stack([a, b, c], axis=1).astype(np.uint32))
                faces_list.append(np.stack([a, c, d], axis=1).astype(np.uint32))

    faces = np.concatenate(faces_list, axis=0)
    normals = compute_vertex_normals(verts, faces)
    return verts, normals, uvs, faces


def build_uv_tube(path_pts, radii_x, radii_y=None, n_rad=24, cap_start=True, cap_end=True, twist=0.0):
    """
    Parallel-transport swept organic tube along 3D polyline with independent cross-section radii
    and clean UVs (u around circumference, v along length).
    """
    pts = np.asarray(path_pts, dtype=np.float64)
    m = len(pts)
    rx = np.full(m, radii_x, dtype=np.float64) if np.isscalar(radii_x) else np.asarray(radii_x, dtype=np.float64)
    ry = rx if radii_y is None else (np.full(m, radii_y, dtype=np.float64) if np.isscalar(radii_y) else np.asarray(radii_y, dtype=np.float64))

    tangents = np.zeros_like(pts)
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    if m > 2:
        tangents[1:-1] = pts[2:] - pts[:-2]
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)

    # Initial frame
    up_ref = np.array([0.0, 0.0, 1.0]) if abs(tangents[0, 2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    N_vec = np.cross(tangents[0], up_ref)
    N_vec /= np.linalg.norm(N_vec) + 1e-12
    B_vec = np.cross(tangents[0], N_vec)

    # Extra ring duplicate for UV seam closure (n_rad + 1)
    angles = np.linspace(0.0, 2.0 * np.pi, n_rad + 1)
    P = np.zeros((n_rad + 1, m, 3), dtype=np.float64)

    for k in range(m):
        if k > 0:
            # Parallel transport N_vec from tangents[k-1] to tangents[k]
            axis = np.cross(tangents[k - 1], tangents[k])
            s = np.linalg.norm(axis)
            c = np.clip(np.dot(tangents[k - 1], tangents[k]), -1.0, 1.0)
            if s > 1e-8:
                axis /= s
                ang = math.atan2(s, c)
                # Rodrigues rotation
                N_vec = (
                    N_vec * math.cos(ang)
                    + np.cross(axis, N_vec) * math.sin(ang)
                    + axis * np.dot(axis, N_vec) * (1.0 - math.cos(ang))
                )
                N_vec -= tangents[k] * np.dot(N_vec, tangents[k])
                N_vec /= np.linalg.norm(N_vec) + 1e-12
            B_vec = np.cross(tangents[k], N_vec)

        tw = twist * (k / max(1, m - 1))
        ct, st = math.cos(tw), math.sin(tw)
        N_tw = N_vec * ct + B_vec * st
        B_tw = -N_vec * st + B_vec * ct

        ca = np.cos(angles)[:, None]
        sa = np.sin(angles)[:, None]
        P[:, k, :] = pts[k] + ca * (rx[k] * N_tw) + sa * (ry[k] * B_tw)

    verts, normals, uvs, faces = build_uv_grid_mesh(P, closed_u=False, closed_v=False, flip=False)
    v_list = [verts]
    uv_list = [uvs]
    f_list = [faces]

    if cap_start:
        c_idx = len(verts)
        v_list.append(pts[0:1].astype(np.float32))
        uv_list.append(np.array([[0.5, 0.0]], dtype=np.float32))
        cap_f = []
        for i in range(n_rad):
            cap_f.append([c_idx, (i + 1) * m, i * m])
        f_list.append(np.array(cap_f, dtype=np.uint32))

    if cap_end:
        c_idx = sum(len(x) for x in v_list)
        v_list.append(pts[-1:].astype(np.float32))
        uv_list.append(np.array([[0.5, 1.0]], dtype=np.float32))
        cap_f = []
        for i in range(n_rad):
            cap_f.append([c_idx, i * m + (m - 1), (i + 1) * m + (m - 1)])
        f_list.append(np.array(cap_f, dtype=np.uint32))

    verts = np.concatenate(v_list, axis=0)
    uvs = np.concatenate(uv_list, axis=0)
    faces = np.concatenate(f_list, axis=0)
    normals = compute_vertex_normals(verts, faces)
    return verts, normals, uvs, faces


def merge_meshes(mesh_list):
    """Merge list of (verts, normals, uvs, faces) tuples into a single mesh."""
    v_all, n_all, uv_all, f_all = [], [], [], []
    offset = 0
    for v, n, uv, f in mesh_list:
        v_all.append(v.astype(np.float32))
        n_all.append(n.astype(np.float32))
        uv_all.append(uv.astype(np.float32))
        f_all.append(f.astype(np.uint32) + offset)
        offset += len(v)
    return (
        np.concatenate(v_all, axis=0),
        np.concatenate(n_all, axis=0),
        np.concatenate(uv_all, axis=0),
        np.concatenate(f_all, axis=0),
    )


# ============================================================================
# Procedural Noise & PBR Texture Helpers (Albedo, Normal, Roughness PNGs!)
# ============================================================================

def fbm_2d(h, w, octaves=5, seed=42, tileable=True):
    """Smooth multi-octave 2D value noise in [0, 1]."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    total_amp = 0.0
    for o in range(octaves):
        freq = 2 ** (o + 2)
        gh = max(2, min(h, freq))
        gw = max(2, min(w, freq))
        grid = rng.random((gh, gw), dtype=np.float32)
        if tileable:
            # Periodic upsample via tiling before cubic resize
            pad = np.pad(grid, ((1, 1), (1, 1)), mode="wrap")
            up = cv2.resize(pad, (w + int(2 * w / gw), h + int(2 * h / gh)), interpolation=cv2.INTER_CUBIC)
            py = int(h / gh)
            px = int(w / gw)
            layer = up[py:py + h, px:px + w]
            if layer.shape != (h, w):
                layer = cv2.resize(layer, (w, h), interpolation=cv2.INTER_CUBIC)
        else:
            layer = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        acc += amp * layer
        total_amp += amp
        amp *= 0.5
    out = acc / total_amp
    return np.clip((out - out.min()) / (out.max() - out.min() + 1e-8), 0.0, 1.0)


def height_to_normal_png(height_map, strength=2.5):
    """Convert float32 height map [0..1] to OpenGL tangent-space RGB normal map PNG bytes."""
    gx = cv2.Sobel(height_map.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3) * strength
    gy = cv2.Sobel(height_map.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3) * strength
    nx = -gx
    ny = -gy
    nz = np.ones_like(height_map, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    rgb = np.stack([(nx * inv_len * 0.5 + 0.5), (ny * inv_len * 0.5 + 0.5), (nz * inv_len * 0.5 + 0.5)], axis=-1)
    return array_to_png_bytes((np.clip(rgb, 0, 1) * 255).astype(np.uint8))


def array_to_png_bytes(arr_uint8):
    buf = io.BytesIO()
    Image.fromarray(arr_uint8).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


# ============================================================================
# Lightweight glTF 2.0 (.glb) Writer Supporting Embedded PBR Textures & Skinning!
# ============================================================================

def write_textured_glb(
    out_path,
    parts,
    joints=None,
    inverse_bind_matrices=None,
    animations=None,
):
    """
    parts: list of dicts:
      {
        "name": str,
        "verts": float32 (N, 3),
        "normals": float32 (N, 3),
        "uvs": float32 (N, 2) or None,
        "colors": float32 (N, 3) or None,     # optional linear vertex colors
        "joints": uint16 (N, 4) or None,
        "weights": float32 (N, 4) or None,
        "faces": uint32 (M, 3),
        "material": {
          "name": str,
          "baseColorFactor": [r, g, b, a],
          "metallicFactor": float,
          "roughnessFactor": float,
          "emissiveFactor": [r, g, b],
          "emissiveStrength": float,
          "doubleSided": bool,
          "baseColorPng": bytes or None,
          "normalPng": bytes or None,
          "normalScale": float,
          "mrPng": bytes or None,             # metallic-roughness (G=rough, B=metal)
          "transmissionFactor": float,
          "ior": float,
        }
      }
    """
    bin_chunks = []
    bin_len = 0
    buffer_views = []
    accessors = []
    images = []
    textures = []
    samplers = [
        {"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497},  # 0: Smooth linear PBR
        {"magFilter": 9728, "minFilter": 9728, "wrapS": 10497, "wrapT": 10497},  # 1: Crisp GL_NEAREST Pixel Art!
    ]
    materials = []
    meshes = []
    extensions_used = set()

    def append_bytes(raw_bytes, target=None):
        nonlocal bin_len
        pad = (4 - (bin_len % 4)) % 4
        if pad:
            bin_chunks.append(b"\x00" * pad)
            bin_len += pad
        off = bin_len
        bin_chunks.append(raw_bytes)
        bin_len += len(raw_bytes)
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(raw_bytes)}
        if target is not None:
            bv["target"] = target
        idx = len(buffer_views)
        buffer_views.append(bv)
        return idx

    def add_accessor(arr, comp_type, acc_type, target=None, minmax=False):
        arr = np.ascontiguousarray(arr)
        bv_idx = append_bytes(arr.tobytes(), target)
        acc = {"bufferView": bv_idx, "componentType": comp_type, "count": len(arr), "type": acc_type}
        if minmax:
            if acc_type == "SCALAR":
                acc["min"] = [float(arr.min())]
                acc["max"] = [float(arr.max())]
            else:
                acc["min"] = [float(x) for x in arr.min(axis=0)]
                acc["max"] = [float(x) for x in arr.max(axis=0)]
        idx = len(accessors)
        accessors.append(acc)
        return idx

    png_tex_cache = {}

    def add_png_texture(png_bytes, sampler_idx=0):
        key = (png_bytes, sampler_idx)
        if key in png_tex_cache:
            return png_tex_cache[key]
        bv_idx = append_bytes(png_bytes, None)
        img_idx = len(images)
        images.append({"bufferView": bv_idx, "mimeType": "image/png"})
        tex_idx = len(textures)
        textures.append({"sampler": sampler_idx, "source": img_idx})
        png_tex_cache[key] = tex_idx
        return tex_idx

    # Build materials & meshes
    mesh_node_entries = []
    for part in parts:
        m = part["material"]
        samp_idx = 1 if m.get("pixelArt") else 0
        pbr = {
            "baseColorFactor": m.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0]),
            "metallicFactor": m.get("metallicFactor", 0.0),
            "roughnessFactor": m.get("roughnessFactor", 0.65),
        }
        if m.get("baseColorPng"):
            pbr["baseColorTexture"] = {"index": add_png_texture(m["baseColorPng"], samp_idx)}
        if m.get("mrPng"):
            pbr["metallicRoughnessTexture"] = {"index": add_png_texture(m["mrPng"], samp_idx)}

        mat_def = {"name": m.get("name", part["name"] + "_mat"), "pbrMetallicRoughness": pbr}
        if m.get("doubleSided"):
            mat_def["doubleSided"] = True
        if m.get("normalPng"):
            mat_def["normalTexture"] = {
                "index": add_png_texture(m["normalPng"], samp_idx),
                "scale": m.get("normalScale", 1.0),
            }
        if m.get("emissiveFactor"):
            mat_def["emissiveFactor"] = m["emissiveFactor"]
            if m.get("emissiveStrength", 1.0) != 1.0:
                extensions_used.add("KHR_materials_emissive_strength")
                mat_def.setdefault("extensions", {})["KHR_materials_emissive_strength"] = {
                    "emissiveStrength": m["emissiveStrength"]
                }
        if m.get("transmissionFactor", 0.0) > 0.0:
            extensions_used.add("KHR_materials_transmission")
            mat_def.setdefault("extensions", {})["KHR_materials_transmission"] = {
                "transmissionFactor": m["transmissionFactor"]
            }
            if m.get("ior"):
                extensions_used.add("KHR_materials_ior")
                mat_def["extensions"]["KHR_materials_ior"] = {"ior": m["ior"]}

        mat_idx = len(materials)
        materials.append(mat_def)

        verts = np.ascontiguousarray(part["verts"], dtype=np.float32)
        normals = np.ascontiguousarray(part["normals"], dtype=np.float32)
        faces = np.ascontiguousarray(part["faces"], dtype=np.uint32)

        attrs = {
            "POSITION": add_accessor(verts, 5126, "VEC3", 34962, minmax=True),
            "NORMAL": add_accessor(normals, 5126, "VEC3", 34962, minmax=False),
        }
        if part.get("uvs") is not None:
            uvs = np.ascontiguousarray(part["uvs"], dtype=np.float32)
            attrs["TEXCOORD_0"] = add_accessor(uvs, 5126, "VEC2", 34962, minmax=False)
            if m.get("normalPng"):
                tangents = compute_tangents(verts, normals, uvs, faces)
                attrs["TANGENT"] = add_accessor(tangents, 5126, "VEC4", 34962, minmax=False)
        if part.get("colors") is not None:
            cols = np.ascontiguousarray(part["colors"], dtype=np.float32)
            attrs["COLOR_0"] = add_accessor(cols, 5126, "VEC3", 34962, minmax=False)
        if part.get("joints") is not None and part.get("weights") is not None:
            attrs["JOINTS_0"] = add_accessor(np.ascontiguousarray(part["joints"], dtype=np.uint16), 5123, "VEC4", 34962)
            attrs["WEIGHTS_0"] = add_accessor(np.ascontiguousarray(part["weights"], dtype=np.float32), 5126, "VEC4", 34962)

        flat_idx = faces.ravel()
        if len(verts) <= 65535:
            idx_acc = add_accessor(flat_idx.astype(np.uint16), 5123, "SCALAR", 34963)
        else:
            idx_acc = add_accessor(flat_idx.astype(np.uint32), 5125, "SCALAR", 34963)

        mesh_idx = len(meshes)
        meshes.append({
            "name": part["name"],
            "primitives": [{"attributes": attrs, "indices": idx_acc, "material": mat_idx, "mode": 4}],
        })
        mesh_node_entries.append((part["name"], mesh_idx, part.get("joints") is not None))

    nodes = [{"name": "FrogDruid_Root", "children": []}]
    skins = []
    joint_node_indices = []

    if joints is not None and inverse_bind_matrices is not None:
        for jdef in joints:
            n_idx = len(nodes)
            joint_node_indices.append(n_idx)
            jnode = {"name": jdef["name"]}
            t = jdef.get("translation")
            r = jdef.get("rotation")
            if t is not None and (abs(t[0]) + abs(t[1]) + abs(t[2]) > 1e-7):
                jnode["translation"] = [round(float(x), 6) for x in t]
            if r is not None and (abs(r[3] - 1.0) > 1e-6 or abs(r[0]) + abs(r[1]) + abs(r[2]) > 1e-6):
                jnode["rotation"] = [round(float(x), 6) for x in r]
            nodes.append(jnode)

        for idx, jdef in enumerate(joints):
            child_n = joint_node_indices[idx]
            p_idx = jdef["parent"]
            if p_idx is None:
                nodes[0]["children"].append(child_n)
            else:
                parent_n = joint_node_indices[p_idx]
                nodes[parent_n].setdefault("children", []).append(child_n)

        ibm_acc = add_accessor(np.ascontiguousarray(inverse_bind_matrices, dtype=np.float32), 5126, "MAT4")
        skins.append({
            "name": "FrogDruid_Rig",
            "inverseBindMatrices": ibm_acc,
            "skeleton": joint_node_indices[0],
            "joints": joint_node_indices,
        })

    for name, mesh_idx, is_skinned in mesh_node_entries:
        mnode = {"name": name, "mesh": mesh_idx}
        if is_skinned and skins:
            mnode["skin"] = 0
        m_idx = len(nodes)
        nodes.append(mnode)
        nodes[0]["children"].append(m_idx)

    out_anims = []
    if animations and joint_node_indices:
        for clip in animations:
            t_acc = add_accessor(np.ascontiguousarray(clip["times"], dtype=np.float32), 5126, "SCALAR", minmax=True)
            samplers = []
            channels = []
            for j_idx, vals in clip.get("rot", {}).items():
                v_acc = add_accessor(np.ascontiguousarray(vals, dtype=np.float32), 5126, "VEC4")
                s_idx = len(samplers)
                samplers.append({"input": t_acc, "interpolation": "LINEAR", "output": v_acc})
                channels.append({"sampler": s_idx, "target": {"node": joint_node_indices[j_idx], "path": "rotation"}})
            for j_idx, vals in clip.get("trans", {}).items():
                v_acc = add_accessor(np.ascontiguousarray(vals, dtype=np.float32), 5126, "VEC3")
                s_idx = len(samplers)
                samplers.append({"input": t_acc, "interpolation": "LINEAR", "output": v_acc})
                channels.append({"sampler": s_idx, "target": {"node": joint_node_indices[j_idx], "path": "translation"}})
            for j_idx, vals in clip.get("scale", {}).items():
                v_acc = add_accessor(np.ascontiguousarray(vals, dtype=np.float32), 5126, "VEC3")
                s_idx = len(samplers)
                samplers.append({"input": t_acc, "interpolation": "LINEAR", "output": v_acc})
                channels.append({"sampler": s_idx, "target": {"node": joint_node_indices[j_idx], "path": "scale"}})
            out_anims.append({"name": clip["name"], "channels": channels, "samplers": samplers})

    pad = (4 - (bin_len % 4)) % 4
    if pad:
        bin_chunks.append(b"\x00" * pad)
        bin_len += pad
    bin_blob = b"".join(bin_chunks)

    gltf = {
        "asset": {"version": "2.0", "generator": "FrogDruid High-Detail Sculpt & PBR Pipeline"},
        "scene": 0,
        "scenes": [{"name": "Scene", "nodes": [0]}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_blob)}],
    }
    if images:
        gltf["images"] = images
        gltf["textures"] = textures
        gltf["samplers"] = samplers
    if skins:
        gltf["skins"] = skins
    if out_anims:
        gltf["animations"] = out_anims
    if extensions_used:
        gltf["extensionsUsed"] = sorted(extensions_used)

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    jpad = (4 - (len(json_bytes) % 4)) % 4
    if jpad:
        json_bytes += b" " * jpad

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    out = bytearray()
    out += struct.pack("<III", 0x46546C67, 2, total_len)
    out += struct.pack("<II", len(json_bytes), 0x4E4F534A)
    out += json_bytes
    out += struct.pack("<II", len(bin_blob), 0x004E4942)
    out += bin_blob

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_bytes(out)
    return len(out)
