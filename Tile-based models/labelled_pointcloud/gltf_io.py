"""Minimal, dependency-light glTF/GLB reader for the Hong Kong 3D map products.

Only the features used by the individualised models and 3D Tiles b3dm payloads
are implemented: node transforms, triangulated primitives, normals, UVs and
base-colour textures.
"""
from __future__ import annotations

import base64
import json
import os
import struct
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

_COMPONENT_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_SIZE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}

_IMAGE_CACHE: Dict[str, Optional[Image.Image]] = {}


def _as_matrix(values: Sequence[float]) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).reshape(4, 4).T


def _trs_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return _as_matrix(node["matrix"])
    m = np.eye(4, dtype=np.float64)
    scale = np.asarray(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    rot = np.asarray(node.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
    trans = np.asarray(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    x, y, z, w = rot
    r = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    m[:3, :3] = r @ np.diag(scale)
    m[:3, 3] = trans
    return m


def _data_uri(uri: str) -> bytes:
    header, payload = uri.split(",", 1)
    if ";base64" in header:
        return base64.b64decode(payload)
    return payload.encode("utf-8")


class GltfDocument:
    def __init__(self, gltf: dict, base_dir: str, binary_chunk: Optional[bytes] = None):
        self.gltf = gltf
        self.base_dir = base_dir
        self.binary_chunk = binary_chunk
        self._buffers: List[Optional[bytes]] = [None] * len(gltf.get("buffers", []))
        self._images: Dict[int, Optional[Image.Image]] = {}
        self._node_parent: Dict[int, int] = {}
        for parent, node in enumerate(gltf.get("nodes", [])):
            for child in node.get("children", []):
                self._node_parent[child] = parent

    # -- buffers ---------------------------------------------------------
    def buffer(self, index: int) -> bytes:
        if self._buffers[index] is not None:
            return self._buffers[index]  # type: ignore[return-value]
        buf = self.gltf["buffers"][index]
        uri = buf.get("uri")
        if uri is None:
            if self.binary_chunk is None:
                raise ValueError("buffer has no uri and no GLB binary chunk")
            data = self.binary_chunk
        elif uri.startswith("data:"):
            data = _data_uri(uri)
        else:
            path = os.path.join(self.base_dir, uri)
            with open(path, "rb") as f:
                data = f.read()
        if len(data) < int(buf.get("byteLength", 0)):
            raise ValueError(f"buffer {index} is shorter than declared")
        self._buffers[index] = data
        return data

    def accessor(self, index: int) -> np.ndarray:
        acc = self.gltf["accessors"][index]
        dtype = np.dtype(_COMPONENT_DTYPE[acc["componentType"]]).newbyteorder("<")
        comps = _TYPE_SIZE[acc["type"]]
        view = self.gltf["bufferViews"][acc["bufferView"]]
        data = self.buffer(view["buffer"])
        offset = int(view.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        stride = view.get("byteStride")
        count = int(acc["count"])
        if stride is not None and stride != comps * dtype.itemsize:
            out = np.empty((count, comps), dtype=dtype)
            for i in range(count):
                start = offset + i * int(stride)
                out[i] = np.frombuffer(data, dtype=dtype, count=comps, offset=start)
            arr = out
        else:
            arr = np.frombuffer(data, dtype=dtype, count=count * comps, offset=offset)
            arr = arr.reshape(count, comps) if comps > 1 else arr
        if acc.get("normalized"):
            arr = arr.astype(np.float32)
            if dtype.kind in "ui":
                arr /= float(np.iinfo(dtype).max)
        return arr

    # -- nodes / meshes --------------------------------------------------
    def node_matrix(self, index: int) -> np.ndarray:
        m = _trs_matrix(self.gltf["nodes"][index])
        parent = self._node_parent.get(index)
        while parent is not None:
            m = _trs_matrix(self.gltf["nodes"][parent]) @ m
            parent = self._node_parent.get(parent)
        return m

    def mesh_instances(self) -> Iterable[Tuple[np.ndarray, List[dict], dict]]:
        """Yield (world matrix, primitives, node) for every mesh-bearing node."""
        for index, node in enumerate(self.gltf.get("nodes", [])):
            if "mesh" not in node:
                continue
            mesh = self.gltf["meshes"][node["mesh"]]
            yield self.node_matrix(index), mesh.get("primitives", []), node

    def primitive_geometry(self, primitive: dict) -> Dict[str, np.ndarray]:
        attrs = primitive["attributes"]
        out: Dict[str, np.ndarray] = {"POSITION": self.accessor(attrs["POSITION"]).astype(np.float32)}
        if "NORMAL" in attrs:
            out["NORMAL"] = self.accessor(attrs["NORMAL"]).astype(np.float32)
        if "TEXCOORD_0" in attrs:
            out["TEXCOORD_0"] = self.accessor(attrs["TEXCOORD_0"]).astype(np.float32)
        if "indices" in primitive:
            out["indices"] = self.accessor(primitive["indices"]).reshape(-1).astype(np.int64)
        return out

    # -- materials / textures -------------------------------------------
    def material(self, index: Optional[int]) -> dict:
        if index is None:
            return {}
        mats = self.gltf.get("materials", [])
        return mats[index] if 0 <= index < len(mats) else {}

    def image_for_material(self, material_index: Optional[int]) -> Optional[Image.Image]:
        if material_index is None:
            return None
        key = f"{id(self.gltf)}:{material_index}"
        if key in _IMAGE_CACHE:
            return _IMAGE_CACHE[key]
        material = self.material(material_index)
        pbr = material.get("pbrMetallicRoughness", {})
        tex_info = pbr.get("baseColorTexture") or material.get("baseColorTexture")
        image = None
        if tex_info:
            tex_index = int(tex_info.get("index", 0))
            textures = self.gltf.get("textures", [])
            if 0 <= tex_index < len(textures):
                source = int(textures[tex_index].get("source", 0))
                images = self.gltf.get("images", [])
                if 0 <= source < len(images):
                    image = self._load_image(images[source])
        _IMAGE_CACHE[key] = image
        return image

    def _load_image(self, image: dict) -> Optional[Image.Image]:
        key = f"{id(self.gltf)}:{image.get('name', '')}:{image.get('uri', '')}:{image.get('bufferView', '')}"
        if key in _IMAGE_CACHE:
            return _IMAGE_CACHE[key]
        try:
            if "bufferView" in image:
                view = self.gltf["bufferViews"][image["bufferView"]]
                data = self.buffer(view["buffer"])
                start = int(view.get("byteOffset", 0))
                data = data[start : start + int(view["byteLength"])]
                img = Image.open(__import__("io").BytesIO(data))
            elif "uri" in image:
                uri = image["uri"]
                if uri.startswith("data:"):
                    img = Image.open(__import__("io").BytesIO(_data_uri(uri)))
                else:
                    img = Image.open(os.path.join(self.base_dir, uri))
            else:
                img = None
            if img is not None:
                img.load()
                img = img.convert("RGB")
        except Exception:
            img = None
        _IMAGE_CACHE[key] = img
        return img

    def base_color(self, material_index: Optional[int]) -> Tuple[np.ndarray, Optional[Image.Image]]:
        material = self.material(material_index)
        pbr = material.get("pbrMetallicRoughness", {})
        factor = np.asarray(pbr.get("baseColorFactor", material.get("baseColorFactor", [1, 1, 1, 1])), dtype=np.float32)[:3]
        return np.clip(factor, 0, 1), self.image_for_material(material_index)


def load_gltf(path: str) -> GltfDocument:
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] == b"glTF":
        return load_glb_bytes(data, os.path.dirname(path))
    gltf = json.loads(data.decode("utf-8"))
    return GltfDocument(gltf, os.path.dirname(path))


def load_glb_bytes(data: bytes, base_dir: str = "") -> GltfDocument:
    if data[:4] != b"glTF":
        raise ValueError("not a GLB")
    version, length = struct.unpack_from("<II", data, 4)
    if version != 2:
        raise ValueError(f"unsupported GLB version {version}")
    offset = 12
    gltf = None
    binary = None
    while offset < min(length, len(data)):
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        chunk = data[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == 0x4E4F534A:  # JSON
            gltf = json.loads(chunk.decode("utf-8").rstrip("\x00 \t\r\n"))
        elif chunk_type == 0x004E4942:  # BIN
            binary = chunk
    if gltf is None:
        raise ValueError("GLB has no JSON chunk")
    return GltfDocument(gltf, base_dir, binary)
