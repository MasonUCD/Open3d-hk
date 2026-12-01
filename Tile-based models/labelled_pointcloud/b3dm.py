"""3D Tiles / b3dm helpers, including ECEF to HK1980 conversion."""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from pyproj import Transformer

from .gltf_io import GltfDocument, load_glb_bytes

_ECEF_TO_GEO = Transformer.from_crs(4978, 4326, always_xy=True)
_GEO_TO_HK = Transformer.from_crs(4326, 2326, always_xy=True)


def ecef_to_hk1980(xyz: np.ndarray, vertical_offset: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert ECEF metres to HK1980 grid easting/northing and HKPD height."""
    xyz = np.asarray(xyz, dtype=np.float64)
    lon, lat, h = _ECEF_TO_GEO.transform(xyz[:, 0], xyz[:, 1], xyz[:, 2])
    e, n = _GEO_TO_HK.transform(lon, lat)
    return np.column_stack([e, n]), np.asarray(h) + float(vertical_offset), np.column_stack([lon, lat])


def enu_basis(lon: float, lat: float) -> np.ndarray:
    """Rows are east, north and up unit vectors expressed in ECEF."""
    lo, la = np.radians(lon), np.radians(lat)
    slo, clo, sla, cla = np.sin(lo), np.cos(lo), np.sin(la), np.cos(la)
    east = np.array([-slo, clo, 0.0])
    north = np.array([-sla * clo, -sla * slo, cla])
    up = np.array([cla * clo, cla * slo, sla])
    return np.vstack([east, north, up])


@dataclass
class TileLeaf:
    path: str
    transform: np.ndarray
    geometric_error: float
    box: Optional[List[float]] = None


def _node_transform(node: dict) -> np.ndarray:
    if "transform" in node:
        return np.asarray(node["transform"], dtype=np.float64).reshape(4, 4).T
    return np.eye(4, dtype=np.float64)


def _content_uri(node: dict) -> Optional[str]:
    content = node.get("content")
    if isinstance(content, dict):
        uri = content.get("uri") or content.get("url")
        if uri:
            return uri
    uri = node.get("uri") or node.get("url")
    return uri


def _load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def iter_tileset_leaves(tileset_path: str) -> Iterator[TileLeaf]:
    """Walk a tileset recursively and yield all leaf b3dm files."""
    root_dir = os.path.dirname(tileset_path)
    seen_tilesets = set()

    def walk(node: dict, parent_matrix: np.ndarray, base_dir: str, tileset_chain: Tuple[str, ...]):
        matrix = parent_matrix @ _node_transform(node)
        uri = _content_uri(node)
        if uri:
            path = os.path.normpath(os.path.join(base_dir, uri.split("?")[0]))
            lower = path.lower()
            if lower.endswith(".json") and os.path.exists(path):
                if path not in seen_tilesets:
                    seen_tilesets.add(path)
                    ts = _load_json(path)
                    ts_root = ts.get("root")
                    if ts_root:
                        yield from walk(ts_root, matrix, os.path.dirname(path), tileset_chain + (path,))
            elif lower.endswith(".b3dm") and os.path.exists(path) and not (node.get("children") or []):
                yield TileLeaf(
                    path=path,
                    transform=matrix,
                    geometric_error=float(node.get("geometricError", 0.0)),
                    box=node.get("boundingVolume", {}).get("box"),
                )
        for child in node.get("children", []) or []:
            yield from walk(child, matrix, base_dir, tileset_chain)

    ts = _load_json(tileset_path)
    root = ts.get("root")
    if root:
        yield from walk(root, np.eye(4, dtype=np.float64), root_dir, (tileset_path,))


@dataclass
class B3dmPayload:
    document: GltfDocument
    feature_table: dict
    batch_table: dict
    transform: np.ndarray


def read_b3dm(path: str, transform: Optional[np.ndarray] = None) -> B3dmPayload:
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"b3dm":
        raise ValueError(f"not a b3dm: {path}")
    version, byte_length, ft_json_len, ft_bin_len, bt_json_len, bt_bin_len = struct.unpack_from("<IIIIII", data, 4)
    offset = 28
    feature_table = {}
    if ft_json_len:
        raw = data[offset : offset + ft_json_len].decode("utf-8").rstrip("\x00 \t\r\n")
        feature_table = json.loads(raw) if raw else {}
        offset += ft_json_len
    offset += ft_bin_len
    batch_table = {}
    if bt_json_len:
        raw = data[offset : offset + bt_json_len].decode("utf-8").rstrip("\x00 \t\r\n")
        batch_table = json.loads(raw) if raw else {}
        offset += bt_json_len
    offset += bt_bin_len
    glb = data[offset:byte_length]
    doc = load_glb_bytes(glb, os.path.dirname(path))
    return B3dmPayload(
        document=doc,
        feature_table=feature_table,
        batch_table=batch_table,
        transform=np.eye(4) if transform is None else np.asarray(transform, dtype=np.float64),
    )


def glb_triangles(doc: GltfDocument) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray, dict, Optional[int]]]:
    """Yield world-space positions, normals, uvs, primitive, material for triangles."""
    for world, primitives, _node in doc.mesh_instances():
        rot = world[:3, :3]
        trans = world[:3, 3]
        for primitive in primitives:
            if primitive.get("mode", 4) != 4:
                continue
            geo = doc.primitive_geometry(primitive)
            pos = geo["POSITION"]
            if pos.size == 0:
                continue
            pos_w = pos @ rot.T + trans
            normals = geo.get("NORMAL")
            if normals is None:
                normals = np.zeros_like(pos)
            else:
                normals = normals @ np.linalg.inv(rot).T
                length = np.linalg.norm(normals, axis=1, keepdims=True)
                normals = normals / np.maximum(length, 1e-9)
            uvs = geo.get("TEXCOORD_0")
            if uvs is None:
                uvs = np.zeros((len(pos), 2), dtype=np.float32)
            indices = geo.get("indices")
            if indices is None:
                indices = np.arange(len(pos), dtype=np.int64)
            yield pos_w, normals, uvs, primitive, primitive.get("material"), indices
