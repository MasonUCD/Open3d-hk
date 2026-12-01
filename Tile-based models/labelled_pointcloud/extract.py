"""Extract dense, textured point samples from 3D Tiles b3dm payloads."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image

from .b3dm import TileLeaf, ecef_to_hk1980, enu_basis, glb_triangles, read_b3dm


@dataclass
class TilePoints:
    xyz: np.ndarray
    normals: np.ndarray
    rgb: np.ndarray
    tile_id: str
    triangle_count: int
    point_count: int


def _barycentric(rng: np.random.Generator, count: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r1 = np.sqrt(rng.random(count))
    r2 = rng.random(count)
    b1 = 1.0 - r1
    b2 = r1 * (1.0 - r2)
    b3 = r1 * r2
    return b1, b2, b3


def _sample_texture(image: Optional[Image.Image], factor: np.ndarray, uv: np.ndarray) -> np.ndarray:
    if image is None:
        return np.broadcast_to(np.clip(factor * 255.0, 0, 255).astype(np.uint8), (len(uv), 3)).copy()
    arr = np.asarray(image, dtype=np.uint8)
    h, w = arr.shape[:2]
    u = np.mod(uv[:, 0], 1.0)
    v = np.mod(uv[:, 1], 1.0)
    xi = np.clip((u * (w - 1)).astype(np.int64), 0, w - 1)
    yi = np.clip((v * (h - 1)).astype(np.int64), 0, h - 1)
    rgb = arr[yi, xi].astype(np.float32)
    rgb *= factor[None, :]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def extract_tile(leaf: TileLeaf, density: float = 0.3, vertical_offset: float = 0.0, seed: int = 0) -> TilePoints:
    payload = read_b3dm(leaf.path, leaf.transform)
    doc = payload.document
    rng = np.random.default_rng(seed)
    all_xyz: List[np.ndarray] = []
    all_norm: List[np.ndarray] = []
    all_rgb: List[np.ndarray] = []
    triangle_count = 0
    # Tile transform (tileset -> ECEF) rotation/translation.
    rot = payload.transform[:3, :3]
    trans = payload.transform[:3, 3]

    for pos_local, normals_local, uvs, primitive, material_index, indices in glb_triangles(doc):
        if len(indices) < 3:
            continue
        tri_pos = pos_local[indices.reshape(-1, 3)]
        tri_uv = uvs[indices.reshape(-1, 3)]
        tri_norm = normals_local[indices.reshape(-1, 3)]
        if len(tri_pos) == 0:
            continue
        if not np.any(np.abs(tri_norm) > 1e-6):
            face = np.cross(tri_pos[:, 1] - tri_pos[:, 0], tri_pos[:, 2] - tri_pos[:, 0])
            face = face / np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1e-12)
            tri_norm = np.repeat(face[:, None, :], 3, axis=1)
        areas = 0.5 * np.linalg.norm(
            np.cross(tri_pos[:, 1] - tri_pos[:, 0], tri_pos[:, 2] - tri_pos[:, 0]), axis=1
        )
        total_area = float(areas.sum())
        if not np.isfinite(total_area) or total_area <= 0:
            continue
        triangle_count += len(tri_pos)
        count = int(np.ceil(total_area * density))
        if count <= 0:
            continue
        count = min(count, 250_000)
        p = np.clip(areas / total_area, 0, None)
        p = p / p.sum()
        choices = rng.choice(len(tri_pos), size=count, p=p)
        b1, b2, b3 = _barycentric(rng, count)
        chosen_pos = tri_pos[choices]
        points = chosen_pos[:, 0] * b1[:, None] + chosen_pos[:, 1] * b2[:, None] + chosen_pos[:, 2] * b3[:, None]
        chosen_norm = tri_norm[choices]
        normals = chosen_norm[:, 0] * b1[:, None] + chosen_norm[:, 1] * b2[:, None] + chosen_norm[:, 2] * b3[:, None]
        length = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.maximum(length, 1e-9)
        chosen_uv = tri_uv[choices]
        uv = chosen_uv[:, 0] * b1[:, None] + chosen_uv[:, 1] * b2[:, None] + chosen_uv[:, 2] * b3[:, None]

        factor, image = doc.base_color(material_index)
        rgb = _sample_texture(image, factor, uv)

        # local -> ECEF -> HK1980
        ecef = points @ rot.T + trans
        en, h, lonlat = ecef_to_hk1980(ecef, vertical_offset)
        xyz = np.column_stack([en, h]).astype(np.float32)

        # Rotate normals into the local ENU frame at the tile centre.
        lon0 = float(np.mean(lonlat[:, 0]))
        lat0 = float(np.mean(lonlat[:, 1]))
        basis = enu_basis(lon0, lat0)
        n_ecef = normals @ rot.T
        n_enu = n_ecef @ basis.T
        n_enu = n_enu / np.maximum(np.linalg.norm(n_enu, axis=1, keepdims=True), 1e-9)

        all_xyz.append(xyz)
        all_norm.append(n_enu.astype(np.float32))
        all_rgb.append(rgb)

    if not all_xyz:
        return TilePoints(
            xyz=np.empty((0, 3), np.float32),
            normals=np.empty((0, 3), np.float32),
            rgb=np.empty((0, 3), np.uint8),
            tile_id=os.path.basename(leaf.path),
            triangle_count=triangle_count,
            point_count=0,
        )
    return TilePoints(
        xyz=np.concatenate(all_xyz, axis=0),
        normals=np.concatenate(all_norm, axis=0),
        rgb=np.concatenate(all_rgb, axis=0),
        tile_id=os.path.basename(leaf.path),
        triangle_count=triangle_count,
        point_count=int(sum(len(a) for a in all_xyz)),
    )


def cache_tile(leaf: TileLeaf, cache_dir: str, density: float, vertical_offset: float, seed: int = 0) -> str:
    rel = os.path.relpath(leaf.path, os.path.dirname(os.path.dirname(os.path.dirname(leaf.path))))
    out = os.path.join(cache_dir, rel.replace("\\", "__").replace("/", "__") + ".npz")
    if os.path.exists(out):
        return out
    tile = extract_tile(leaf, density=density, vertical_offset=vertical_offset, seed=seed)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp.npz"
    np.savez(
        tmp,
        xyz=tile.xyz,
        normals=tile.normals,
        rgb=tile.rgb,
        tile_id=np.array(tile.tile_id),
        triangle_count=np.array(tile.triangle_count),
        point_count=np.array(tile.point_count),
    )
    os.replace(tmp, out)
    return out


def load_cached(cache_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    files = sorted(f for f in os.listdir(cache_dir) if f.endswith(".npz"))
    xyzs, norms, rgbs, ids = [], [], [], []
    skipped = []
    for name in files:
        path = os.path.join(cache_dir, name)
        try:
            d = np.load(path, allow_pickle=False)
            if len(d["xyz"]) == 0:
                continue
            xyzs.append(d["xyz"])
            norms.append(d["normals"])
            rgbs.append(d["rgb"])
            ids.append(str(d["tile_id"]))
        except Exception as exc:
            skipped.append((name, repr(exc)))
    if skipped:
        print(f"warning: skipped {len(skipped)} unreadable cache files", flush=True)
        for name, exc in skipped[:5]:
            print("  ", name, exc, flush=True)
    if not xyzs:
        raise RuntimeError("no cached points")
    return (
        np.concatenate(xyzs, axis=0),
        np.concatenate(norms, axis=0),
        np.concatenate(rgbs, axis=0),
        ids,
    )


def cache_tile_worker(args):
    """Process-pool entry point (must live in an importable module)."""
    path, transform, cache_dir, density, vertical_offset, seed = args
    leaf = TileLeaf(path=path, transform=np.asarray(transform, dtype=np.float64), geometric_error=0.0)
    try:
        out = cache_tile(leaf, cache_dir, density=density, vertical_offset=vertical_offset, seed=seed)
        d = np.load(out, allow_pickle=False)
        return path, int(d["point_count"]), int(d["triangle_count"]), None
    except Exception as exc:
        return path, 0, 0, repr(exc)
