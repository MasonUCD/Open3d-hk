"""Load individualised model objects and turn them into labelled surface samples."""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import label as nd_label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError

from .classes import (
    FOLDER_TO_SEMANTIC,
    OBJECT_TYPE_ID,
    SEMANTIC_ID,
    infer_building_type,
    infer_infrastructure_type,
    infer_terrain_type,
    infer_vegetation_type,
    infer_water_type,
)
from .gltf_io import GltfDocument, load_gltf

try:
    from pyproj import Transformer

    _GEO_TO_HK = Transformer.from_crs(4326, 2326, always_xy=True)
except Exception:  # pragma: no cover
    _GEO_TO_HK = None


@dataclass
class ObjectRecord:
    key: int
    object_id: str
    semantic: str
    object_type: str
    layer: str
    source: str
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    centroid: np.ndarray
    footprint_area: float
    height: float
    aspect: float
    up_ratio: float
    vertical_ratio: float
    sample_count: int = 0
    parent_id: str = ""
    component_index: int = -1


@dataclass
class SampleSet:
    xyz: np.ndarray
    semantic: np.ndarray
    object_type: np.ndarray
    object_key: np.ndarray
    kind: np.ndarray
    priority: np.ndarray
    records: List[ObjectRecord] = field(default_factory=list)


def _individualised_to_world(xyz: np.ndarray, vertical_offset: float) -> np.ndarray:
    # Individualised glTF: X=easting, Y=height, Z=-northing.
    e = xyz[:, 0]
    n = -xyz[:, 2]
    h = xyz[:, 1] + float(vertical_offset)
    return np.column_stack([e, n, h]).astype(np.float32)


def _triangles(pos: np.ndarray, indices: np.ndarray) -> np.ndarray:
    if indices is None:
        indices = np.arange(len(pos), dtype=np.int64)
    if len(indices) % 3:
        indices = indices[: len(indices) // 3 * 3]
    return pos[indices.reshape(-1, 3)]


def _face_normals(tri: np.ndarray) -> np.ndarray:
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(length, 1e-12)


def _tri_areas(tri: np.ndarray) -> np.ndarray:
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return 0.5 * np.linalg.norm(n, axis=1)


def _sample_triangles(
    tri: np.ndarray,
    normals: Optional[np.ndarray],
    spacing: float,
    rng: np.random.Generator,
    max_points: int = 2_000_000,
) -> Tuple[np.ndarray, np.ndarray]:
    areas = _tri_areas(tri)
    total = float(areas.sum())
    if not np.isfinite(total) or total <= 0:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32)
    count = int(min(max_points, max(1, np.ceil(total / max(spacing * spacing, 1e-6)))))
    p = areas / total
    # Guard against tiny numerical negatives.
    p = np.clip(p, 0.0, None)
    p = p / p.sum()
    choices = rng.choice(len(tri), size=count, p=p)
    chosen = tri[choices]
    r1 = np.sqrt(rng.random(count))
    r2 = rng.random(count)
    b1 = 1.0 - r1
    b2 = r1 * (1.0 - r2)
    b3 = r1 * r2
    points = chosen[:, 0] * b1[:, None] + chosen[:, 1] * b2[:, None] + chosen[:, 2] * b3[:, None]
    if normals is not None:
        fns = _face_normals(chosen)
    else:
        fns = _face_normals(chosen)
    return points.astype(np.float32), fns.astype(np.float32)


def _hull_metrics(xy: np.ndarray) -> Tuple[float, float, float]:
    """Return hull area, perimeter and aspect ratio for a 2-D point set."""
    if len(xy) < 3:
        return 0.0, 0.0, 1.0
    try:
        hull = ConvexHull(xy)
    except (QhullError, ValueError):
        return 0.0, 0.0, 1.0
    pts = xy[hull.vertices]
    pts = pts - pts.mean(axis=0)
    x = pts[:, 0]
    y = pts[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    perimeter = float(np.sum(np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1)))
    dx = float(x.max() - x.min())
    dy = float(y.max() - y.min())
    aspect = max(dx, dy) / max(min(dx, dy), 1e-6)
    return float(area), perimeter, float(aspect)


def _component_labels(indices: np.ndarray, vertex_count: int) -> np.ndarray:
    if len(indices) == 0:
        return np.zeros(0, dtype=np.int32)
    tri = indices.reshape(-1, 3)
    rows = np.concatenate([tri[:, 0], tri[:, 1], tri[:, 2]])
    cols = np.concatenate([tri[:, 1], tri[:, 2], tri[:, 0]])
    graph = coo_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(vertex_count, vertex_count))
    _, labels = connected_components(graph, directed=False)
    return labels.astype(np.int32)


def _object_metrics(points: np.ndarray, normals: np.ndarray) -> dict:
    if len(points) == 0:
        return {}
    mn = points.min(axis=0)
    mx = points.max(axis=0)
    area, perimeter, aspect = _hull_metrics(points[:, :2])
    h = float(mx[2] - mn[2])
    up = float(np.mean(np.abs(normals[:, 2]) > 0.7)) if len(normals) else 0.0
    vert = float(np.mean(np.abs(normals[:, 2]) < 0.3)) if len(normals) else 0.0
    return {
        "bbox_min": mn,
        "bbox_max": mx,
        "centroid": points.mean(axis=0, dtype=np.float64),
        "footprint_area": area,
        "hull_perimeter": perimeter,
        "height": h,
        "aspect": aspect,
        "up_ratio": up,
        "vertical_ratio": vert,
    }


def _iter_gltf_triangles(doc: GltfDocument) -> Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    for world, primitives, _node in doc.mesh_instances():
        rot = world[:3, :3]
        trans = world[:3, 3]
        for primitive in primitives:
            if primitive.get("mode", 4) != 4:
                continue
            geo = doc.primitive_geometry(primitive)
            pos = geo["POSITION"]
            if len(pos) < 3:
                continue
            pos_w = pos @ rot.T + trans
            normals = geo.get("NORMAL")
            if normals is None:
                normals = np.zeros_like(pos_w)
            else:
                normals = normals @ np.linalg.inv(rot).T
                length = np.linalg.norm(normals, axis=1, keepdims=True)
                normals = normals / np.maximum(length, 1e-9)
            indices = geo.get("indices")
            if indices is None:
                indices = np.arange(len(pos), dtype=np.int64)
            yield pos_w.astype(np.float64), normals.astype(np.float32), indices.astype(np.int64)


def _classify_object(semantic: str, metrics: dict, layer: str) -> str:
    h = metrics.get("height", 0.0)
    area = metrics.get("footprint_area", 0.0)
    aspect = metrics.get("aspect", 1.0)
    up = metrics.get("up_ratio", 0.0)
    vert = metrics.get("vertical_ratio", 0.0)
    base = float(metrics.get("bbox_min", np.zeros(3))[2])
    if semantic == "building":
        compact = area / max(h * h, 1e-6)
        return infer_building_type(h, area, aspect, compact)
    if semantic == "infrastructure":
        return infer_infrastructure_type(h, base, area, vert, up, aspect, near_water=False)
    if semantic == "vegetation":
        return infer_vegetation_type(h, area, up)
    if semantic == "water":
        perimeter = metrics.get("hull_perimeter", 0.0)
        compact = 4.0 * np.pi * area / max(perimeter * perimeter, 1e-6)
        return infer_water_type(area, aspect, compact)
    if semantic == "terrain":
        slope = float(np.degrees(np.arctan2(np.sqrt(max(1.0 - up * up, 0.0)), max(up, 1e-6))))
        return infer_terrain_type(up, slope)
    if semantic == "generic":
        if up > 0.6:
            return "generic_ground"
        if vert > 0.5:
            return "generic_structure"
        if area < 5.0 and h < 3.0:
            return "generic_street_furniture"
        return "generic_object"
    return "unclassified"


def _sample_triangles_idx(
    tri: np.ndarray,
    spacing: float,
    rng: np.random.Generator,
    max_points: int = 2_000_000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    areas = _tri_areas(tri)
    total = float(areas.sum())
    if not np.isfinite(total) or total <= 0:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32), np.empty(0, np.int64)
    count = int(min(max_points, max(1, np.ceil(total / max(spacing * spacing, 1e-6)))))
    p = np.clip(areas / total, 0.0, None)
    p = p / p.sum()
    choices = rng.choice(len(tri), size=count, p=p)
    chosen = tri[choices]
    r1 = np.sqrt(rng.random(count))
    r2 = rng.random(count)
    b1 = 1.0 - r1
    b2 = r1 * (1.0 - r2)
    b3 = r1 * r2
    points = chosen[:, 0] * b1[:, None] + chosen[:, 1] * b2[:, None] + chosen[:, 2] * b3[:, None]
    return points.astype(np.float32), _face_normals(chosen).astype(np.float32), choices


def _load_single_object(
    gltf_path: str,
    object_id: str,
    semantic: str,
    layer: str,
    spacing: float,
    vertical_offset: float,
    rng: np.random.Generator,
    split_components: bool,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray, str, int, str]], List[dict]]:
    doc = load_gltf(gltf_path)
    tri_parts: List[np.ndarray] = []
    comp_parts: List[np.ndarray] = []
    vertex_offset = 0
    component_offset = 0
    for pos_w, _normals, indices in _iter_gltf_triangles(doc):
        pos_hk = _individualised_to_world(pos_w, vertical_offset)
        tri_idx = indices.reshape(-1, 3)
        if len(tri_idx) == 0:
            continue
        if split_components:
            comp_vertex = _component_labels(indices, len(pos_hk)) + component_offset
            component_offset = int(comp_vertex.max()) + 1 if len(comp_vertex) else component_offset
            tri_comp = comp_vertex[tri_idx[:, 0]]
        else:
            tri_comp = np.zeros(len(tri_idx), dtype=np.int32)
        tri_parts.append(pos_hk[tri_idx].astype(np.float32))
        comp_parts.append(tri_comp.astype(np.int32))
        vertex_offset += len(pos_hk)
    if not tri_parts:
        return [], []

    tri_all = np.concatenate(tri_parts, axis=0)
    comp_all = np.concatenate(comp_parts, axis=0)
    pts, nms, choices = _sample_triangles_idx(tri_all, spacing, rng)
    if len(pts) == 0:
        return [], []
    sample_comp = comp_all[choices]

    results: List[Tuple[np.ndarray, np.ndarray, str, int, str]] = []
    records: List[dict] = []
    groups = np.unique(sample_comp) if split_components else np.array([0], dtype=np.int32)
    for ci in groups:
        mask = sample_comp == ci
        if int(mask.sum()) < 2:
            continue
        sm_pts = pts[mask]
        sm_nms = nms[mask]
        metrics = _object_metrics(sm_pts, sm_nms)
        object_type = _classify_object(semantic, metrics, layer)
        suffix = "" if not split_components else f"__cc{int(ci):04d}"
        results.append((sm_pts, sm_nms, object_type, int(ci), object_id + suffix))
        rec = dict(metrics)
        rec.update({
            "object_id": object_id + suffix,
            "parent_id": object_id,
            "component_index": int(ci),
            "semantic": semantic,
            "object_type": object_type,
            "layer": layer,
            "source": os.path.basename(os.path.dirname(gltf_path)),
            "sample_count": int(len(sm_pts)),
        })
        records.append(rec)
    return results, records


def _spatial_components(xyz: np.ndarray, voxel: float = 1.0) -> np.ndarray:
    if len(xyz) == 0:
        return np.zeros(0, dtype=np.int32)
    mn = xyz.min(axis=0) - voxel
    mx = xyz.max(axis=0) + voxel
    dims = np.maximum(1, np.ceil((mx - mn) / voxel).astype(np.int64))
    while np.prod(dims.astype(np.float64)) > 50_000_000:
        voxel *= 1.25
        dims = np.maximum(1, np.ceil((mx - mn) / voxel).astype(np.int64))
    idx = np.clip(np.floor((xyz - mn) / voxel).astype(np.int64), 0, dims - 1)
    flat = np.ravel_multi_index(idx.T, tuple(dims))
    occ = np.zeros(tuple(dims), dtype=bool)
    occ.reshape(-1)[flat] = True
    grid, _ = nd_label(occ, structure=np.ones((3, 3, 3), dtype=np.uint8))
    return grid.reshape(-1)[flat].astype(np.int32)


def _looks_like_building(metrics: dict) -> bool:
    h = float(metrics.get("height", 0.0))
    area = float(metrics.get("footprint_area", 0.0))
    up = float(metrics.get("up_ratio", 0.0))
    vert = float(metrics.get("vertical_ratio", 0.0))
    return 2.0 <= h <= 250.0 and 5.0 <= area <= 15000.0 and vert >= 0.06 and up >= 0.10


def _split_spatial(piece, record, semantic: str, layer: str,
                   min_samples: int, voxel: float, prefix: str) -> Tuple[List, List[dict]]:
    pts, nms, _otype, _ci, oid = piece
    labels = _spatial_components(pts, voxel=voxel)
    groups = [c for c in np.unique(labels) if c > 0]
    results = []
    records = []
    small_mask = np.ones(len(pts), dtype=bool)
    idx = 0
    for c in groups:
        m = labels == c
        if int(m.sum()) < min_samples:
            continue
        small_mask[m] = False
        sm_pts = pts[m]
        sm_nms = nms[m]
        metrics = _object_metrics(sm_pts, sm_nms)
        piece_sem = semantic
        if semantic == "generic" and _looks_like_building(metrics):
            piece_sem = "building"
            otype = infer_building_type(
                metrics["height"], metrics["footprint_area"], metrics["aspect"]
            )
        else:
            otype = _classify_object(semantic, metrics, layer)
        suffix = f"__{prefix}{idx:05d}"
        idx += 1
        results.append((sm_pts, sm_nms, otype, int(c), oid + suffix))
        rec = dict(metrics)
        rec.update({
            "object_id": oid + suffix, "parent_id": oid, "component_index": int(c),
            "semantic": piece_sem, "object_type": otype, "layer": layer,
            "source": record.get("source", ""),
            "sample_count": int(len(sm_pts)),
        })
        records.append(rec)
    if small_mask.any():
        sm_pts = pts[small_mask]
        sm_nms = nms[small_mask]
        metrics = _object_metrics(sm_pts, sm_nms)
        piece_sem = semantic
        if semantic == "generic" and _looks_like_building(metrics):
            piece_sem = "building"
            otype = infer_building_type(
                metrics["height"], metrics["footprint_area"], metrics["aspect"]
            )
        else:
            otype = _classify_object(semantic, metrics, layer)
        oid2 = oid + f"__{prefix}_small"
        results.append((sm_pts, sm_nms, otype, -1, oid2))
        rec = dict(metrics)
        rec.update({
            "object_id": oid2, "parent_id": oid, "component_index": -1,
            "semantic": piece_sem, "object_type": otype, "layer": layer,
            "source": record.get("source", ""),
            "sample_count": int(len(sm_pts)),
        })
        records.append(rec)
    return results, records


def load_individualised_samples(
    root: str,
    vertical_offset: float = 0.0,
    spacing_object: float = 0.8,
    spacing_vegetation: float = 0.7,
    spacing_terrain: float = 1.2,
    spacing_aggregate: float = 0.8,
    max_objects: Optional[int] = None,
    classes: Optional[Sequence[str]] = None,
    seed: int = 20261115,
) -> SampleSet:
    """Load all individualised objects under *root* as labelled surface samples."""
    rng = np.random.default_rng(seed)
    all_xyz: List[np.ndarray] = []
    all_sem: List[np.ndarray] = []
    all_type: List[np.ndarray] = []
    all_key: List[np.ndarray] = []
    all_kind: List[np.ndarray] = []
    all_priority: List[np.ndarray] = []
    records: List[ObjectRecord] = []
    key = 0

    wanted = set(classes) if classes else None
    for folder in sorted(os.listdir(root)):
        folder_path = os.path.join(root, folder)
        if not os.path.isdir(folder_path):
            continue
        if wanted and folder not in wanted:
            continue
        semantic = FOLDER_TO_SEMANTIC.get(folder)
        if semantic is None:
            continue
        object_dirs = sorted(d for d in os.listdir(folder_path) if os.path.isdir(os.path.join(folder_path, d)))
        if max_objects is not None:
            object_dirs = object_dirs[:max_objects]
        aggregate = folder in {"GENERIC", "INFRASTRUCTURE(TB)", "TERRAIN(TB)", "VEGETATION(TB)"}
        for object_id in object_dirs:
            gltf_path = os.path.join(folder_path, object_id, object_id + ".gltf")
            if not os.path.exists(gltf_path):
                continue
            if aggregate:
                spacing = {
                    "TERRAIN(TB)": spacing_terrain,
                    "VEGETATION(TB)": spacing_vegetation,
                }.get(folder, spacing_aggregate)
                # Terrain/generic/aggregate-infrastructure are single source
                # objects.  Vegetation is split spatially below.
                split = False
            else:
                spacing = spacing_object
                split = False
            try:
                pieces, recs = _load_single_object(
                    gltf_path, object_id, semantic, folder, spacing, vertical_offset, rng, split
                )
            except Exception as exc:
                print(f"warning: failed {folder}/{object_id}: {exc}", flush=True)
                continue
            if pieces and recs:
                if folder == "VEGETATION(TB)":
                    pieces, recs = _split_spatial(pieces[0], recs[0], "vegetation", folder, 8, 1.0, "veg")
                elif folder == "GENERIC":
                    pieces, recs = _split_spatial(pieces[0], recs[0], "generic", folder, 200, 1.5, "gen")
                elif folder == "INFRASTRUCTURE(TB)":
                    pieces, recs = _split_spatial(pieces[0], recs[0], "infrastructure", folder, 40, 1.5, "inf")
            for (pts, nms, object_type, ci, oid), rec in zip(pieces, recs):
                piece_sem = rec.get("semantic", semantic)
                all_xyz.append(pts)
                all_sem.append(np.full(len(pts), SEMANTIC_ID[piece_sem], dtype=np.uint8))
                all_type.append(np.full(len(pts), OBJECT_TYPE_ID.get(object_type, 0), dtype=np.uint16))
                all_key.append(np.full(len(pts), key, dtype=np.int32))
                # kind: 0 object, 1 vegetation, 2 terrain, 3 generic
                kind = 0 if piece_sem in {"building", "infrastructure", "water"} else (
                    1 if piece_sem == "vegetation" else 2 if piece_sem == "terrain" else 3
                )
                all_kind.append(np.full(len(pts), kind, dtype=np.uint8))
                # Object samples win over broad aggregate layers.
                priority = 2 if not aggregate else 1
                all_priority.append(np.full(len(pts), priority, dtype=np.uint8))
                records.append(ObjectRecord(
                    key=key,
                    object_id=oid,
                    semantic=piece_sem,
                    object_type=object_type,
                    layer=folder,
                    source=os.path.basename(os.path.dirname(gltf_path)),
                    bbox_min=np.asarray(rec["bbox_min"], dtype=np.float32),
                    bbox_max=np.asarray(rec["bbox_max"], dtype=np.float32),
                    centroid=np.asarray(rec["centroid"], dtype=np.float32),
                    footprint_area=float(rec["footprint_area"]),
                    height=float(rec["height"]),
                    aspect=float(rec["aspect"]),
                    up_ratio=float(rec["up_ratio"]),
                    vertical_ratio=float(rec["vertical_ratio"]),
                    sample_count=int(rec["sample_count"]),
                    parent_id=object_id,
                    component_index=int(ci),
                ))
                key += 1

    if not all_xyz:
        raise RuntimeError(f"no individualised objects found under {root}")
    return SampleSet(
        xyz=np.concatenate(all_xyz, axis=0).astype(np.float32),
        semantic=np.concatenate(all_sem, axis=0),
        object_type=np.concatenate(all_type, axis=0),
        object_key=np.concatenate(all_key, axis=0),
        kind=np.concatenate(all_kind, axis=0),
        priority=np.concatenate(all_priority, axis=0),
        records=records,
    )
