"""Assign semantic and instance labels to an extracted tile point cloud."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import label as nd_label, minimum_filter
from scipy.spatial import cKDTree

from .classes import (
    OBJECT_TYPE_ID,
    OBJECT_TYPES,
    SEMANTIC_ID,
    SEMANTIC_NAMES,
    infer_building_type,
    infer_infrastructure_type,
    infer_terrain_type,
    infer_vegetation_type,
    infer_water_type,
)
from .sources import ObjectRecord, SampleSet


@dataclass
class SegmentResult:
    semantic: np.ndarray
    instance: np.ndarray
    object_type: np.ndarray
    confidence: np.ndarray
    source: np.ndarray
    records: List[dict]
    stats: dict
    sample_index: np.ndarray
    sample_distance: np.ndarray


def _color_features(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r = rgb[:, 0].astype(np.float32)
    g = rgb[:, 1].astype(np.float32)
    b = rgb[:, 2].astype(np.float32)
    lum = (r + g + b) / 3.0
    green = (g - 0.5 * (r + b)) / 255.0
    blue = (b - 0.5 * (r + g)) / 255.0
    chroma = (np.max(rgb, axis=1).astype(np.float32) - np.min(rgb, axis=1).astype(np.float32)) / 255.0
    return green, blue, chroma, lum / 255.0


def _candidate_scores(
    dist: np.ndarray,
    idx: np.ndarray,
    samples: SampleSet,
    green: np.ndarray,
    blue: np.ndarray,
    normals: np.ndarray,
) -> np.ndarray:
    n, k = dist.shape
    valid = np.isfinite(dist) & (idx < len(samples.xyz))
    safe_idx = np.where(valid, idx, 0)
    cand_sem = samples.semantic[safe_idx]
    cand_pri = samples.priority[safe_idx]
    score = np.where(valid, dist, np.inf).astype(np.float32)

    veg = cand_sem == SEMANTIC_ID["vegetation"]
    wat = cand_sem == SEMANTIC_ID["water"]
    bld = cand_sem == SEMANTIC_ID["building"]
    ter = cand_sem == SEMANTIC_ID["terrain"]
    inf = cand_sem == SEMANTIC_ID["infrastructure"]

    # Multi-angle evidence: colour and surface orientation decide between
    # spatially close candidates from different semantic layers.
    score = np.where(veg, score * np.where(green[:, None] > 0.025, 0.62, 1.45), score)
    score = np.where(wat, score * np.where(blue[:, None] > 0.018, 0.60, 1.30), score)
    up = np.abs(normals[:, 2])[:, None]
    score = np.where(bld, score * np.where(up > 0.45, 0.78, 1.05), score)
    score = np.where(ter, score * 1.00, score)
    score = np.where(inf, score * 0.92, score)
    score = np.where(cand_pri == 2, score, score * 1.10)

    limit = np.where(ter, 4.5, 3.2)
    score = np.where(valid & (dist <= limit), score, np.inf)
    return score


def assign_from_samples(
    xyz: np.ndarray,
    normals: np.ndarray,
    rgb: np.ndarray,
    samples: SampleSet,
    k: int = 6,
    chunk: int = 1_000_000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tree = cKDTree(samples.xyz)
    n = len(xyz)
    sample_index = np.full(n, -1, dtype=np.int64)
    sample_distance = np.full(n, np.inf, dtype=np.float32)
    object_key = np.full(n, -1, dtype=np.int32)
    confidence = np.zeros(n, dtype=np.float32)
    green, blue, chroma, lum = _color_features(rgb)

    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        dist, idx = tree.query(xyz[start:end], k=k, workers=-1, distance_upper_bound=6.0)
        if k == 1:
            dist = dist[:, None]
            idx = idx[:, None]
        score = _candidate_scores(
            dist, idx, samples, green[start:end], blue[start:end], normals[start:end]
        )
        best = np.argmin(score, axis=1)
        rows = np.arange(end - start)
        best_score = score[rows, best]
        ok = np.isfinite(best_score)
        best_idx = idx[rows, best]
        best_dist = dist[rows, best]
        sample_index[start:end] = np.where(ok, best_idx, -1)
        sample_distance[start:end] = np.where(ok, best_dist, np.inf)
        object_key[start:end] = np.where(ok, samples.object_key[np.where(ok, best_idx, 0)], -1)
        # Confidence combines metric proximity with the layer's prior.
        base = np.exp(-np.where(ok, best_dist, 0.0) / 1.4)
        pri = samples.priority[np.where(ok, best_idx, 0)]
        confidence[start:end] = np.where(ok, base * np.where(pri == 2, 1.0, 0.85), 0.0)
    return object_key, sample_index, sample_distance, confidence


def _voxel_components(xyz: np.ndarray, voxel: float = 0.8) -> np.ndarray:
    """26-connected components on an occupancy grid; returns point labels (0..C)."""
    if len(xyz) == 0:
        return np.zeros(0, dtype=np.int32)
    mn = xyz.min(axis=0) - voxel
    mx = xyz.max(axis=0) + voxel
    dims = np.maximum(1, np.ceil((mx - mn) / voxel).astype(np.int64))
    while np.prod(dims.astype(np.float64)) > 40_000_000:
        voxel *= 1.25
        dims = np.maximum(1, np.ceil((mx - mn) / voxel).astype(np.int64))
    idx = np.floor((xyz - mn) / voxel).astype(np.int64)
    idx = np.clip(idx, 0, dims - 1)
    flat = np.ravel_multi_index(idx.T, tuple(dims))
    occ = np.zeros(tuple(dims), dtype=bool)
    occ.reshape(-1)[flat] = True
    grid_labels, count = nd_label(occ, structure=np.ones((3, 3, 3), dtype=np.uint8))
    return grid_labels.reshape(-1)[flat].astype(np.int32)


def _xy_components(xyz: np.ndarray, cell: float = 1.0) -> np.ndarray:
    if len(xyz) == 0:
        return np.zeros(0, dtype=np.int32)
    mn = xyz[:, :2].min(axis=0) - cell
    mx = xyz[:, :2].max(axis=0) + cell
    dims = np.maximum(1, np.ceil((mx - mn) / cell).astype(np.int64))
    while np.prod(dims.astype(np.float64)) > 20_000_000:
        cell *= 1.25
        dims = np.maximum(1, np.ceil((mx - mn) / cell).astype(np.int64))
    idx = np.clip(np.floor((xyz[:, :2] - mn) / cell).astype(np.int64), 0, dims - 1)
    flat = np.ravel_multi_index(idx.T, tuple(dims))
    occ = np.zeros(tuple(dims), dtype=bool)
    occ.reshape(-1)[flat] = True
    grid, _ = nd_label(occ, structure=np.ones((3, 3), dtype=np.uint8))
    return grid.reshape(-1)[flat].astype(np.int32)


def _local_ground(xyz: np.ndarray, res: float = 1.0, size: int = 9) -> np.ndarray:
    """Local ground elevation from the lowest point in a 2-D neighbourhood."""
    mn = xyz[:, :2].min(axis=0) - res
    mx = xyz[:, :2].max(axis=0) + res
    dims = np.maximum(1, np.ceil((mx - mn) / res).astype(np.int64))
    while np.prod(dims.astype(np.float64)) > 20_000_000:
        res *= 1.25
        dims = np.maximum(1, np.ceil((mx - mn) / res).astype(np.int64))
    ix = np.clip(np.floor((xyz[:, 0] - mn[0]) / res).astype(np.int64), 0, dims[0] - 1)
    iy = np.clip(np.floor((xyz[:, 1] - mn[1]) / res).astype(np.int64), 0, dims[1] - 1)
    grid = np.full((dims[1], dims[0]), np.inf, dtype=np.float32)
    np.minimum.at(grid, (iy, ix), xyz[:, 2].astype(np.float32))
    grid = minimum_filter(grid, size=size, mode="nearest")
    out = grid[iy, ix]
    finite = np.isfinite(out)
    if not finite.all():
        out[~finite] = float(np.nanmin(xyz[:, 2]))
    return out


def _building_like(metrics: dict, green: float = 0.0, blue: float = 0.0) -> bool:
    h = float(metrics.get("height", 0.0))
    area = float(metrics.get("footprint_area", 0.0))
    up = float(metrics.get("up_ratio", 0.0))
    vert = float(metrics.get("vertical_ratio", 0.0))
    return (
        1.8 <= h <= 250.0
        and 4.0 <= area <= 15000.0
        and vert >= 0.05
        and up >= 0.08
        and green < 0.035
        and blue < 0.035
    )


def _point_metrics(xyz: np.ndarray, normals: np.ndarray) -> dict:
    if len(xyz) == 0:
        return {}
    mn = xyz.min(axis=0)
    mx = xyz.max(axis=0)
    h = float(mx[2] - mn[2])
    up = float(np.mean(np.abs(normals[:, 2]) > 0.7))
    vert = float(np.mean(np.abs(normals[:, 2]) < 0.3))
    area_xy = float((mx[0] - mn[0]) * (mx[1] - mn[1]))
    aspect = max(mx[0] - mn[0], mx[1] - mn[1]) / max(min(mx[0] - mn[0], mx[1] - mn[1]), 1e-6)
    return {
        "bbox_min": mn,
        "bbox_max": mx,
        "centroid": xyz.mean(axis=0, dtype=np.float64),
        "height": h,
        "up_ratio": up,
        "vertical_ratio": vert,
        "footprint_area": area_xy,
        "aspect": aspect,
    }


def _fallback_semantics(
    xyz: np.ndarray,
    normals: np.ndarray,
    rgb: np.ndarray,
    ground_z: np.ndarray,
) -> np.ndarray:
    green, blue, chroma, lum = _color_features(rgb)
    nz = np.abs(normals[:, 2])
    sem = np.full(len(xyz), SEMANTIC_ID["generic"], dtype=np.uint8)
    sem[green > 0.035] = SEMANTIC_ID["vegetation"]
    sem[(blue > 0.025) & (nz > 0.45)] = SEMANTIC_ID["water"]
    low = xyz[:, 2] < ground_z + 2.0
    flat = nz > 0.62
    grey = chroma < 0.18
    sem[low & flat & grey] = SEMANTIC_ID["infrastructure"]
    sem[low & flat & ~grey] = SEMANTIC_ID["terrain"]
    sem[(~low) & (nz < 0.40)] = SEMANTIC_ID["building"]
    return sem


def _build_instance_records(
    xyz: np.ndarray,
    normals: np.ndarray,
    rgb: np.ndarray,
    semantic: np.ndarray,
    instance: np.ndarray,
    object_type: np.ndarray,
    source: np.ndarray,
    confidence: np.ndarray,
    samples: SampleSet,
    object_key_to_instance: Dict[int, int],
    extra_records: Dict[int, dict],
) -> List[dict]:
    records: List[dict] = []
    for iid in range(1, int(instance.max()) + 1 if len(instance) else 1):
        mask = instance == iid
        count = int(mask.sum())
        if count == 0:
            continue
        sem_id = int(np.bincount(semantic[mask], minlength=len(SEMANTIC_NAMES)).argmax())
        mn = xyz[mask].min(axis=0)
        mx = xyz[mask].max(axis=0)
        extra = extra_records.get(iid, {})
        records.append({
            "instance_id": iid,
            "object_id": extra.get("object_id", f"instance_{iid:05d}"),
            "parent_object_id": extra.get("parent_object_id", ""),
            "semantic": SEMANTIC_NAMES[sem_id],
            "semantic_id": sem_id,
            "object_type": extra.get("object_type", "unclassified"),
            "source": extra.get("source", "fallback"),
            "point_count": count,
            "bbox_min": mn.tolist(),
            "bbox_max": mx.tolist(),
            "centroid": xyz[mask].mean(axis=0, dtype=np.float64).tolist(),
            "mean_confidence": float(confidence[mask].mean()),
            "sample_key": extra.get("sample_key", -1),
        })
    return records


def build_building_grid(samples: SampleSet, resolution: float = 0.5):
    """Rasterise every individualised building footprint and keep its vertical
    envelope.  The resulting grid is used for footprint-volume assignment."""
    bmask = samples.semantic == SEMANTIC_ID["building"]
    if not bmask.any():
        return None
    bxyz = samples.xyz[bmask]
    bkeys = samples.object_key[bmask]
    rec_map = {r.key: r for r in samples.records if r.semantic == "building"}
    mn = bxyz[:, :2].min(axis=0) - 3.0
    mx = bxyz[:, :2].max(axis=0) + 3.0
    dims = np.maximum(1, np.ceil((mx - mn) / resolution).astype(np.int64))
    gkey = np.zeros((dims[1], dims[0]), dtype=np.int32)
    gzmin = np.zeros((dims[1], dims[0]), dtype=np.float32)
    gzmax = np.zeros((dims[1], dims[0]), dtype=np.float32)
    gcount = np.zeros((dims[1], dims[0]), dtype=np.int32)
    order = np.argsort(bkeys, kind="stable")
    bkeys_s = bkeys[order]
    bxyz_s = bxyz[order]
    uniq, starts = np.unique(bkeys_s, return_index=True)
    ends = np.r_[starts[1:], len(bkeys_s)]
    from scipy.ndimage import binary_dilation, binary_fill_holes
    for key, a, b in zip(uniq, starts, ends):
        rec = rec_map.get(int(key))
        if rec is None:
            continue
        pts = bxyz_s[a:b]
        x0 = mn[0] + np.floor((pts[:, 0].min() - 1.0 - mn[0]) / resolution) * resolution
        y0 = mn[1] + np.floor((pts[:, 1].min() - 1.0 - mn[1]) / resolution) * resolution
        x1 = x0 + (np.ceil((pts[:, 0].max() + 1.0 - x0) / resolution) + 1) * resolution
        y1 = y0 + (np.ceil((pts[:, 1].max() + 1.0 - y0) / resolution) + 1) * resolution
        ix0 = max(0, int(np.floor((x0 - mn[0]) / resolution)))
        iy0 = max(0, int(np.floor((y0 - mn[1]) / resolution)))
        ix1 = min(dims[0], int(np.ceil((x1 - mn[0]) / resolution)))
        iy1 = min(dims[1], int(np.ceil((y1 - mn[1]) / resolution)))
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        lx = np.clip(((pts[:, 0] - mn[0]) / resolution).astype(np.int64) - ix0, 0, ix1 - ix0 - 1)
        ly = np.clip(((pts[:, 1] - mn[1]) / resolution).astype(np.int64) - iy0, 0, iy1 - iy0 - 1)
        local = np.zeros((iy1 - iy0, ix1 - ix0), dtype=np.uint8)
        np.add.at(local, (ly, lx), 1)
        local = binary_dilation(local > 0, structure=np.ones((3, 3), dtype=bool))
        local = binary_fill_holes(local)
        sub_key = gkey[iy0:iy1, ix0:ix1]
        sub_count = gcount[iy0:iy1, ix0:ix1]
        take = local & (sub_count == 0)
        sub_key[take] = int(key)
        sub_count[take] = 1
        gzmin[iy0:iy1, ix0:ix1][take] = rec.bbox_min[2]
        gzmax[iy0:iy1, ix0:ix1][take] = rec.bbox_max[2]
    return mn, resolution, gkey, gzmin, gzmax


def merge_building_instances(xyz: np.ndarray, semantic: np.ndarray, instance: np.ndarray, extra: Dict[int, dict]):
    """Merge building instances that physically overlap in plan and in height.

    Individualised objects sometimes model a podium, tower or roof structure
    separately.  Sharing the same 0.5 m plan cell with a touching vertical range
    is strong evidence that they are one building.  Merely overlapping bounding
    boxes (common for adjacent buildings) is not enough, which avoids merging a
    whole street block into one instance.
    """
    bmask = (semantic == SEMANTIC_ID["building"]) & (instance > 0)
    if bmask.sum() < 10:
        return instance, extra
    bids = np.unique(instance[bmask])
    if len(bids) < 2:
        return instance, extra
    max_id = int(bids.max())
    zmin = np.full(max_id + 1, np.inf, dtype=np.float32)
    zmax = np.full(max_id + 1, -np.inf, dtype=np.float32)
    pts = xyz[bmask]
    iids = instance[bmask]
    for iid in bids:
        p = pts[iids == iid]
        zmin[int(iid)] = p[:, 2].min()
        zmax[int(iid)] = p[:, 2].max()
    counts = {int(i): int((iids == i).sum()) for i in bids}

    res = 0.5
    origin = pts[:, :2].min(axis=0) - 1.0
    ix = np.floor((pts[:, 0] - origin[0]) / res).astype(np.int64)
    iy = np.floor((pts[:, 1] - origin[1]) / res).astype(np.int64)
    width = int(ix.max()) + 1
    flat = iy * width + ix
    order = np.lexsort((iids, flat))
    fs = flat[order]
    is_ = iids[order]
    # Unique (cell, instance) pairs.
    change = np.r_[True, (fs[1:] != fs[:-1]) | (is_[1:] != is_[:-1])]
    starts = np.flatnonzero(change)
    ucell = fs[starts]
    uiid = is_[starts]
    # Group unique instance IDs by cell.
    cchange = np.r_[True, ucell[1:] != ucell[:-1]]
    cstart = np.flatnonzero(cchange)
    cend = np.r_[cstart[1:], len(ucell)]
    parent = {int(i): int(i) for i in bids}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra

    pair_shared = {}
    for a, b in zip(cstart, cend):
        if b - a < 2:
            continue
        ids = uiid[a:b]
        for ii in range(len(ids)):
            ai = int(ids[ii])
            for jj in range(ii + 1, len(ids)):
                bj = int(ids[jj])
                key = (min(ai, bj), max(ai, bj))
                pair_shared[key] = pair_shared.get(key, 0) + 1
    cell_count = np.bincount(uiid, minlength=max_id + 1)
    merged_pairs = 0
    for (ai, bj), shared in pair_shared.items():
        small_cells = min(int(cell_count[ai]), int(cell_count[bj]))
        if small_cells <= 0:
            continue
        frac = shared / small_cells
        z_overlap = min(zmax[ai], zmax[bj]) - max(zmin[ai], zmin[bj])
        z_gap = max(zmin[ai], zmin[bj]) - min(zmax[ai], zmax[bj])
        if small_cells <= 3 and z_gap < 2.0:
            union(ai, bj)
            merged_pairs += 1
            continue
        hmin = max(min(zmax[ai] - zmin[ai], zmax[bj] - zmin[bj]), 1e-3)
        stacked = (z_gap > -2.0) and (z_gap < 3.0) and (z_overlap <= 0.25 * hmin)
        threshold = 0.50 if stacked else 0.80
        if frac >= threshold:
            union(ai, bj)
            merged_pairs += 1
    if merged_pairs == 0:
        return instance, extra

    roots = {}
    for iid in bids:
        roots.setdefault(find(int(iid)), []).append(int(iid))
    main_of = {}
    for root, members in roots.items():
        main = max(members, key=lambda x: counts[x])
        main_of[root] = main
        if len(members) > 1:
            names = []
            for m in members:
                d = extra.get(m, {})
                if d.get("object_id"):
                    names.append(d["object_id"])
            extra.setdefault(main, {})
            extra[main]["object_id"] = "|".join(sorted(set(names))) if names else f"BUILDING_{main:05d}"
            for m in members:
                if m != main:
                    extra.pop(m, None)
    for iid in bids:
        main = main_of[find(int(iid))]
        if main != int(iid):
            instance[instance == int(iid)] = main
    # Renumber contiguously.
    used = sorted(int(x) for x in np.unique(instance) if x > 0)
    remap = {old: new for new, old in enumerate(used, 1)}
    new_instance = np.zeros_like(instance)
    new_extra = {}
    for old, new in remap.items():
        new_instance[instance == old] = new
        if old in extra:
            new_extra[new] = extra[old]
    return new_instance, new_extra


def segment_cloud(
    xyz: np.ndarray,
    normals: np.ndarray,
    rgb: np.ndarray,
    samples: SampleSet,
    building_merge_iou: float = 0.72,
) -> SegmentResult:
    n = len(xyz)
    object_key, sample_index, sample_distance, confidence = assign_from_samples(xyz, normals, rgb, samples)
    semantic = np.full(n, SEMANTIC_ID["unclassified"], dtype=np.uint8)
    object_type = np.zeros(n, dtype=np.uint16)
    source = np.full(n, 4, dtype=np.uint8)  # 0 object, 1 aggregate, 2 fallback, 3 road

    assigned = object_key >= 0
    if assigned.any():
        keys = object_key[assigned]
        # Build a key -> record lookup once.
        rec_map = {r.key: r for r in samples.records}
        sem = np.fromiter((SEMANTIC_ID[rec_map[int(k)].semantic] for k in keys), dtype=np.uint8, count=len(keys))
        typ = np.fromiter((OBJECT_TYPE_ID.get(rec_map[int(k)].object_type, 0) for k in keys), dtype=np.uint16, count=len(keys))
        semantic[assigned] = sem
        object_type[assigned] = typ
        aggregate_layers = {"GENERIC", "INFRASTRUCTURE(TB)", "TERRAIN(TB)", "VEGETATION(TB)"}
        src = np.fromiter((1 if rec_map[int(k)].layer in aggregate_layers else 0 for k in keys), dtype=np.uint8, count=len(keys))
        source[assigned] = src

    # ------------------------------------------------------------------
    # Footprint-volume assignment for the individualised buildings.  Every
    # point inside a building footprint and its vertical envelope belongs to
    # that building, which prevents roofs and upper structures from keeping a
    # different semantic colour.
    # ------------------------------------------------------------------
    bgrid = build_building_grid(samples)
    if bgrid is not None:
        origin, res, gkey, gzmin, gzmax = bgrid
        ix = np.floor((xyz[:, 0] - origin[0]) / res).astype(np.int64)
        iy = np.floor((xyz[:, 1] - origin[1]) / res).astype(np.int64)
        inside = (ix >= 0) & (iy >= 0) & (ix < gkey.shape[1]) & (iy < gkey.shape[0])
        bk = np.zeros(n, dtype=np.int32)
        zmn = np.zeros(n, dtype=np.float32)
        zmx = np.zeros(n, dtype=np.float32)
        bk[inside] = gkey[iy[inside], ix[inside]]
        zmn[inside] = gzmin[iy[inside], ix[inside]]
        zmx[inside] = gzmax[iy[inside], ix[inside]]
        flat = np.abs(normals[:, 2]) > 0.70
        hgt = np.maximum(zmx - zmn, 1e-3)
        exclude_flat = flat & (xyz[:, 2] < zmn + np.minimum(2.5, 0.5 * hgt + 1.0))
        take = (
            (bk > 0)
            & (semantic != SEMANTIC_ID["vegetation"])
            & (semantic != SEMANTIC_ID["water"])
            & (xyz[:, 2] > zmn + 1.0)
            & (xyz[:, 2] < zmx + 25.0)
            & ~exclude_flat
        )
        if take.any():
            semantic[take] = SEMANTIC_ID["building"]
            object_key[take] = bk[take]
            source[take] = 0
            confidence[take] = np.maximum(confidence[take], 0.65)

    # ------------------------------------------------------------------
    # Fallback: classify remaining points and split them into instances.
    # ------------------------------------------------------------------
    fallback = object_key < 0
    ground_z = np.zeros(n, dtype=np.float32)
    terrain_mask = samples.semantic == SEMANTIC_ID["terrain"]
    if terrain_mask.any():
        terrain_tree = cKDTree(samples.xyz[terrain_mask])
        _, ti = terrain_tree.query(xyz, k=1, workers=-1)
        ground_z = samples.xyz[terrain_mask][ti, 2]
    else:
        ground_z[:] = np.percentile(xyz[:, 2], 5.0)

    fallback_components = np.zeros(n, dtype=np.int32)
    fallback_sem = np.full(n, SEMANTIC_ID["unclassified"], dtype=np.uint8)
    fallback_type = np.zeros(n, dtype=np.uint16)
    fb_idx = np.flatnonzero(fallback)
    if len(fb_idx):
        fb_xyz = xyz[fb_idx]
        fb_norm = normals[fb_idx]
        fb_rgb = rgb[fb_idx]
        fb_sem = _fallback_semantics(fb_xyz, fb_norm, fb_rgb, ground_z[fb_idx])
        comp = _voxel_components(fb_xyz, voxel=0.8)
        # One semantic per component: majority vote.
        for c in range(1, int(comp.max()) + 1):
            m = comp == c
            if not m.any():
                continue
            sid = int(np.bincount(fb_sem[m], minlength=len(SEMANTIC_NAMES)).argmax())
            met = _point_metrics(fb_xyz[m], fb_norm[m])
            if sid == SEMANTIC_ID["building"]:
                otype = infer_building_type(met["height"], met["footprint_area"], met["aspect"])
            elif sid == SEMANTIC_ID["infrastructure"]:
                otype = infer_infrastructure_type(
                    met["height"], met["bbox_min"][2], met["footprint_area"],
                    met["vertical_ratio"], met["up_ratio"], met["aspect"],
                )
            elif sid == SEMANTIC_ID["vegetation"]:
                otype = infer_vegetation_type(met["height"], met["footprint_area"], met["up_ratio"])
            elif sid == SEMANTIC_ID["water"]:
                otype = infer_water_type(met["footprint_area"], met["aspect"], 0.6)
            elif sid == SEMANTIC_ID["terrain"]:
                otype = infer_terrain_type(met["up_ratio"], 0.0)
            else:
                otype = "generic_object"
            fallback_sem[fb_idx[m]] = sid
            fallback_type[fb_idx[m]] = OBJECT_TYPE_ID.get(otype, 0)
            fallback_components[fb_idx[m]] = c
    semantic[fb_idx] = fallback_sem[fb_idx]
    object_type[fb_idx] = fallback_type[fb_idx]
    source[fb_idx] = 2
    # Very low confidence for unassigned points.
    confidence[fb_idx] = np.minimum(confidence[fb_idx], 0.35)

    # ------------------------------------------------------------------
    # Terrain -> road/pavement reclassification using colour, orientation and
    # height, clustered so that a continuous road remains a single instance.
    # ------------------------------------------------------------------
    green, blue, chroma, lum = _color_features(rgb)
    road_candidate = (
        (semantic == SEMANTIC_ID["terrain"])
        & (np.abs(normals[:, 2]) > 0.70)
        & (chroma < 0.16)
        & (lum < 0.62)
        & (green < 0.025)
        & (blue < 0.025)
    )
    road_components = np.zeros(n, dtype=np.int32)
    road_type = np.zeros(n, dtype=np.uint16)
    rc_idx = np.flatnonzero(road_candidate)
    if len(rc_idx):
        comp = _voxel_components(xyz[rc_idx], voxel=1.0)
        for c in range(1, int(comp.max()) + 1):
            m = comp == c
            if m.sum() < 120:
                continue
            idxs = rc_idx[m]
            met = _point_metrics(xyz[idxs], normals[idxs])
            area = max(met["footprint_area"], float(len(idxs)) / 4.0)
            if area < 80.0:
                continue
            if area > 1500.0 and met["aspect"] > 2.0:
                otype = "infrastructure_road"
            elif area > 1200.0:
                otype = "infrastructure_plaza"
            else:
                otype = "infrastructure_pavement"
            road_components[idxs] = c
            road_type[idxs] = OBJECT_TYPE_ID.get(otype, 0)
            semantic[idxs] = SEMANTIC_ID["infrastructure"]
            object_type[idxs] = OBJECT_TYPE_ID.get(otype, 0)
            source[idxs] = 3
            fallback_components[idxs] = 0

    # ------------------------------------------------------------------
    # Roof / upper-structure completion and detection of buildings that are
    # absent from the individualised layer.
    # ------------------------------------------------------------------
    detected_buildings = np.zeros(n, dtype=np.int32)
    rec_map = {r.key: r for r in samples.records}
    building_mask = samples.semantic == SEMANTIC_ID["building"]
    if building_mask.any():
        btree2 = cKDTree(samples.xyz[building_mask][:, :2])
        bkeys = samples.object_key[building_mask]
        bzmin = np.array([rec_map[int(k)].bbox_min[2] for k in bkeys], dtype=np.float32)
        bzmax = np.array([rec_map[int(k)].bbox_max[2] for k in bkeys], dtype=np.float32)
        candidate = (
            (semantic != SEMANTIC_ID["building"])
            & (semantic != SEMANTIC_ID["vegetation"])
            & (semantic != SEMANTIC_ID["water"])
        )
        ci = np.flatnonzero(candidate)
        if len(ci):
            d, bi = btree2.query(xyz[ci, :2], k=4, workers=-1, distance_upper_bound=2.5)
            if d.ndim == 1:
                d = d[:, None]
                bi = bi[:, None]
            safe_bi = np.clip(bi, 0, len(bkeys) - 1)
            zz = xyz[ci, 2][:, None]
            valid = (
                np.isfinite(d)
                & (bi < len(bkeys))
                & (zz > bzmin[safe_bi] + 2.0)
                & (zz < bzmax[safe_bi] + 25.0)
            )
            score = np.where(valid, d, np.inf)
            rows = np.arange(len(ci))
            best = np.argmin(score, axis=1)
            ok = np.isfinite(score[rows, best])
            if ok.any():
                take = ci[ok]
                bkey = bkeys[safe_bi[rows[ok], best[ok]]]
                semantic[take] = SEMANTIC_ID["building"]
                object_key[take] = bkey
                source[take] = 0
                road_components[take] = 0
                fallback_components[take] = 0
                confidence[take] = np.maximum(confidence[take], np.exp(-d[rows[ok], best[ok]] / 1.8))

    # Structure components that are still not buildings: detect complete
    # buildings whose individualised object is missing or incomplete.
    structure_mask = (
        (semantic != SEMANTIC_ID["building"])
        & (semantic != SEMANTIC_ID["vegetation"])
        & (semantic != SEMANTIC_ID["water"])
        & (xyz[:, 2] > ground_z + 2.5)
    )
    si = np.flatnonzero(structure_mask)
    if len(si):
        green, blue, chroma, lum = _color_features(rgb)
        comp = _xy_components(xyz[si], cell=0.9)
        next_det = 1
        if building_mask.any():
            btree2 = cKDTree(samples.xyz[building_mask][:, :2])
            bkeys = samples.object_key[building_mask]
            bzmin = np.array([rec_map[int(k)].bbox_min[2] for k in bkeys], dtype=np.float32)
            bzmax = np.array([rec_map[int(k)].bbox_max[2] for k in bkeys], dtype=np.float32)
        for c in range(1, int(comp.max()) + 1):
            idxs = si[comp == c]
            if len(idxs) < 25:
                continue
            met = _point_metrics(xyz[idxs], normals[idxs])
            if met["height"] < 2.5 or met["footprint_area"] < 8.0:
                continue
            if met["vertical_ratio"] < 0.10 or met["up_ratio"] < 0.12:
                continue
            if met["footprint_area"] > 20000.0:
                continue
            if float(np.mean(green[idxs])) > 0.02:
                continue
            assigned_existing = False
            if building_mask.any():
                d2, bi2 = btree2.query(xyz[idxs, :2], k=1, workers=-1, distance_upper_bound=1.4)
                ok2 = np.isfinite(d2)
                if ok2.any():
                    # Use the component centroid's nearest building; all points
                    # must be within its vertical envelope.
                    cen = xyz[idxs].mean(axis=0)
                    dc, ic = btree2.query(cen[:2], k=1)
                    if np.isfinite(dc) and dc < 1.4:
                        bk = int(bkeys[int(ic)])
                        br = rec_map[bk]
                        if (cen[2] > br.bbox_min[2] - 1.0) and (cen[2] < br.bbox_max[2] + 25.0):
                            semantic[idxs] = SEMANTIC_ID["building"]
                            object_key[idxs] = bk
                            source[idxs] = 0
                            road_components[idxs] = 0
                            fallback_components[idxs] = 0
                            confidence[idxs] = np.maximum(confidence[idxs], 0.55)
                            assigned_existing = True
            if assigned_existing:
                continue
            otype = infer_building_type(met["height"], met["footprint_area"], met["aspect"])
            semantic[idxs] = SEMANTIC_ID["building"]
            object_type[idxs] = OBJECT_TYPE_ID.get(otype, 0)
            source[idxs] = 5
            object_key[idxs] = -1
            road_components[idxs] = 0
            fallback_components[idxs] = 0
            detected_buildings[idxs] = next_det
            confidence[idxs] = np.maximum(confidence[idxs], 0.50)
            next_det += 1

    # ------------------------------------------------------------------
    # Final 3-D roof cleanup.  A few roof structures sit just outside the
    # plan-cell footprint or the 2-D search radius; the nearest building
    # surface in 3-D is still unambiguous.
    # ------------------------------------------------------------------
    if building_mask.any():
        btree3 = cKDTree(samples.xyz[building_mask])
        bkeys3 = samples.object_key[building_mask]
        bzmin3 = np.array([rec_map[int(k)].bbox_min[2] for k in bkeys3], dtype=np.float32)
        bzmax3 = np.array([rec_map[int(k)].bbox_max[2] for k in bkeys3], dtype=np.float32)
        cand3 = (
            (semantic != SEMANTIC_ID["building"])
            & (semantic != SEMANTIC_ID["vegetation"])
            & (semantic != SEMANTIC_ID["water"])
        )
        ci3 = np.flatnonzero(cand3)
        if len(ci3):
            d3, bi3 = btree3.query(xyz[ci3], k=1, workers=-1, distance_upper_bound=2.5)
            safe3 = np.clip(bi3, 0, len(bkeys3) - 1)
            zz = xyz[ci3, 2]
            valid3 = (
                np.isfinite(d3)
                & (bi3 < len(bkeys3))
                & (zz > bzmin3[safe3] + 1.5)
                & (zz < bzmax3[safe3] + 25.0)
                & (np.abs(normals[ci3, 2]) > 0.5)
                & (zz > bzmax3[safe3] - 10.0)
            )
            if valid3.any():
                take3 = ci3[valid3]
                semantic[take3] = SEMANTIC_ID["building"]
                object_key[take3] = bkeys3[safe3[valid3]]
                source[take3] = 0
                road_components[take3] = 0
                fallback_components[take3] = 0
                confidence[take3] = np.maximum(
                    confidence[take3], np.exp(-d3[valid3] / 2.0)
                )

    # ------------------------------------------------------------------
    # Recover buildings that were still painted generic.  The individualised
    # model does not contain every building; the aggregate GENERIC layer can
    # otherwise leave a few whole buildings grey.  Only generic points are
    # reconsidered, so roads, terrain and infrastructure are unaffected.
    # ------------------------------------------------------------------
    generic_mask = semantic == SEMANTIC_ID["generic"]
    if int(generic_mask.sum()) >= 20:
        local = _local_ground(xyz)
        target = generic_mask & (xyz[:, 2] > local + 1.5)
        gi = np.flatnonzero(target)
        if len(gi):
            green, blue, _chroma, _lum = _color_features(rgb)
            comp = _xy_components(xyz[gi], cell=1.0)
            next_det = int(detected_buildings.max()) + 1
            for c in range(1, int(comp.max()) + 1):
                idxs = gi[comp == c]
                if len(idxs) < 20:
                    continue
                met = _point_metrics(xyz[idxs], normals[idxs])
                gmean = float(np.mean(green[idxs]))
                bmean = float(np.mean(blue[idxs]))
                if not _building_like(met, gmean, bmean):
                    continue
                # If the component is inside an existing building envelope,
                # attach it to that building instead of creating a duplicate.
                cen = xyz[idxs].mean(axis=0)
                assigned_existing = False
                if building_mask.any():
                    dc, ic = btree3.query(cen[None, :], k=1)
                    if np.isfinite(dc[0]) and dc[0] < 2.5:
                        bk = int(bkeys3[int(ic[0])])
                        if bzmin3[int(ic[0])] - 1.0 <= cen[2] <= bzmax3[int(ic[0])] + 25.0:
                            semantic[idxs] = SEMANTIC_ID["building"]
                            object_key[idxs] = bk
                            source[idxs] = 0
                            road_components[idxs] = 0
                            fallback_components[idxs] = 0
                            confidence[idxs] = np.maximum(confidence[idxs], 0.50)
                            assigned_existing = True
                if assigned_existing:
                    continue
                otype = infer_building_type(met["height"], met["footprint_area"], met["aspect"])
                semantic[idxs] = SEMANTIC_ID["building"]
                object_type[idxs] = OBJECT_TYPE_ID.get(otype, 0)
                source[idxs] = 5
                object_key[idxs] = -1
                road_components[idxs] = 0
                fallback_components[idxs] = 0
                detected_buildings[idxs] = next_det
                confidence[idxs] = np.maximum(confidence[idxs], 0.45)
                next_det += 1

    # ------------------------------------------------------------------
    # Instance IDs: source object keys (with conservative building merges),
    # road components, fallback components, then unclassified.
    # ------------------------------------------------------------------
    rec_map = {r.key: r for r in samples.records}
    building_recs = [r for r in samples.records if r.semantic == "building"]
    parent = {r.key: r.key for r in samples.records}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Conservative merge of building objects whose footprints clearly overlap.
    if len(building_recs) > 1:
        recs = building_recs
        for i in range(len(recs)):
            ri = recs[i]
            for j in range(i + 1, len(recs)):
                rj = recs[j]
                ix = max(0.0, min(ri.bbox_max[0], rj.bbox_max[0]) - max(ri.bbox_min[0], rj.bbox_min[0]))
                iy = max(0.0, min(ri.bbox_max[1], rj.bbox_max[1]) - max(ri.bbox_min[1], rj.bbox_min[1]))
                if ix <= 0 or iy <= 0:
                    continue
                inter = ix * iy
                ai = max((ri.bbox_max[0] - ri.bbox_min[0]) * (ri.bbox_max[1] - ri.bbox_min[1]), 1e-6)
                aj = max((rj.bbox_max[0] - rj.bbox_min[0]) * (rj.bbox_max[1] - rj.bbox_min[1]), 1e-6)
                iou = inter / (ai + aj - inter)
                z_overlap = min(ri.bbox_max[2], rj.bbox_max[2]) - max(ri.bbox_min[2], rj.bbox_min[2])
                z_span = min(ri.bbox_max[2] - ri.bbox_min[2], rj.bbox_max[2] - rj.bbox_min[2])
                if iou >= building_merge_iou and z_overlap > 0.5 * max(z_span, 1e-6):
                    union(ri.key, rj.key)

    # Count points per root key so the largest fragment becomes the instance id.
    root_counts: Dict[int, int] = {}
    for k in np.unique(object_key[object_key >= 0]):
        root_counts[find(int(k))] = root_counts.get(find(int(k)), 0) + int((object_key == k).sum())
    roots = sorted(root_counts, key=lambda k: (-root_counts[k], k))
    key_to_instance: Dict[int, int] = {}
    next_id = 1
    for root in roots:
        key_to_instance[root] = next_id
        next_id += 1

    instance = np.zeros(n, dtype=np.int32)
    extra: Dict[int, dict] = {}
    # Source object instances.
    for k in np.unique(object_key[object_key >= 0]):
        r = rec_map[int(k)]
        iid = key_to_instance[find(int(k))]
        mask = object_key == k
        instance[mask] = iid
        if iid not in extra:
            extra[iid] = {
                "object_id": r.object_id,
                "parent_object_id": r.parent_id,
                "object_type": r.object_type,
                "source": r.layer,
                "sample_key": int(k),
            }
        else:
            extra[iid]["object_id"] = extra[iid]["object_id"] + "|" + r.object_id
    # Road components.
    road_ids = np.unique(road_components[road_components > 0])
    road_map: Dict[int, int] = {}
    for c in road_ids:
        road_map[int(c)] = next_id
        next_id += 1
    if len(road_ids):
        for c in road_ids:
            idxs = np.flatnonzero(road_components == c)
            if len(idxs) == 0:
                continue
            iid = road_map[int(c)]
            instance[idxs] = iid
            type_id = int(np.bincount(road_type[idxs]).argmax())
            extra[iid] = {
                "object_id": f"ROAD_{c:05d}",
                "parent_object_id": "",
                "object_type": "infrastructure_road" if type_id == OBJECT_TYPE_ID["infrastructure_road"] else (
                    "infrastructure_pavement" if type_id == OBJECT_TYPE_ID["infrastructure_pavement"] else "infrastructure_plaza"
                ),
                "source": "road_surface",
                "sample_key": -1,
            }
    # Fallback components.
    fb_ids = np.unique(fallback_components[fallback_components > 0])
    fb_map: Dict[int, int] = {}
    for c in fb_ids:
        fb_map[int(c)] = next_id
        next_id += 1
    if len(fb_ids):
        for c in fb_ids:
            idxs = np.flatnonzero(fallback_components == c)
            if len(idxs) == 0:
                continue
            iid = fb_map[int(c)]
            instance[idxs] = iid
            type_id = int(np.bincount(object_type[idxs]).argmax())
            sid = int(np.bincount(semantic[idxs], minlength=len(SEMANTIC_NAMES)).argmax())
            extra[iid] = {
                "object_id": f"FALLBACK_{sid}_{c:05d}",
                "parent_object_id": "",
                "object_type": "unclassified",
                "source": "fallback",
                "sample_key": -1,
            }
    # Buildings detected from the tile geometry but absent from the
    # individualised layer.
    det_ids = np.unique(detected_buildings[detected_buildings > 0])
    for c in det_ids:
        idxs = np.flatnonzero(detected_buildings == c)
        if len(idxs) == 0:
            continue
        iid = next_id
        next_id += 1
        instance[idxs] = iid
        type_id = int(np.bincount(object_type[idxs], minlength=len(OBJECT_TYPES)).argmax())
        extra[iid] = {
            "object_id": f"DETECTED_BUILDING_{int(c):05d}",
            "parent_object_id": "",
            "object_type": OBJECT_TYPES[type_id] if type_id < len(OBJECT_TYPES) else "building_unknown",
            "source": "detected_building",
            "sample_key": -1,
        }
    # Anything still unlabeled.
    rest = instance == 0
    if rest.any():
        instance[rest] = next_id
        semantic[rest] = SEMANTIC_ID["unclassified"]
        object_type[rest] = 0
        extra[next_id] = {
            "object_id": "UNCLASSIFIED",
            "parent_object_id": "",
            "object_type": "unclassified",
            "source": "unclassified",
            "sample_key": -1,
        }
        next_id += 1

    instance, extra = merge_building_instances(xyz, semantic, instance, extra)

    # Enforce one semantic per instance (majority) and rebuild object types.
    for iid in np.unique(instance):
        mask = instance == iid
        sid = int(np.bincount(semantic[mask], minlength=len(SEMANTIC_NAMES)).argmax())
        semantic[mask] = sid
        # Keep the detailed type already stored, but make sure it belongs to the
        # same top-level semantic family.
        if iid in extra and extra[iid].get("object_type") == "unclassified":
            met = _point_metrics(xyz[mask], normals[mask])
            if sid == SEMANTIC_ID["building"]:
                extra[iid]["object_type"] = infer_building_type(met["height"], met["footprint_area"], met["aspect"])
            elif sid == SEMANTIC_ID["infrastructure"]:
                extra[iid]["object_type"] = infer_infrastructure_type(
                    met["height"], met["bbox_min"][2], met["footprint_area"],
                    met["vertical_ratio"], met["up_ratio"], met["aspect"],
                )
            elif sid == SEMANTIC_ID["vegetation"]:
                extra[iid]["object_type"] = infer_vegetation_type(met["height"], met["footprint_area"], met["up_ratio"])
            elif sid == SEMANTIC_ID["water"]:
                extra[iid]["object_type"] = infer_water_type(met["footprint_area"], met["aspect"], 0.6)
            elif sid == SEMANTIC_ID["terrain"]:
                extra[iid]["object_type"] = infer_terrain_type(met["up_ratio"], 0.0)
            else:
                extra[iid]["object_type"] = "generic_object"

    # ------------------------------------------------------------------
    # Post-assignment generic recovery.  A few generic components can be
    # reverted to their instance majority by the enforcement step above; this
    # final pass operates on the finished instance map and cannot be undone.
    # ------------------------------------------------------------------
    generic_mask = semantic == SEMANTIC_ID["generic"]
    if int(generic_mask.sum()) >= 20:
        local = _local_ground(xyz)
        target = generic_mask & (xyz[:, 2] > local + 1.5)
        gi = np.flatnonzero(target)
        if len(gi):
            green, blue, _chroma, _lum = _color_features(rgb)
            comp = _xy_components(xyz[gi], cell=1.0)
            bmask = semantic == SEMANTIC_ID["building"]
            btree_b = cKDTree(xyz[bmask]) if bmask.any() else None
            binst = instance[bmask] if bmask.any() else None
            for c in range(1, int(comp.max()) + 1):
                idxs = gi[comp == c]
                if len(idxs) < 20:
                    continue
                met = _point_metrics(xyz[idxs], normals[idxs])
                if not _building_like(met, float(np.mean(green[idxs])), float(np.mean(blue[idxs]))):
                    continue
                otype = infer_building_type(met["height"], met["footprint_area"], met["aspect"])
                cen = xyz[idxs].mean(axis=0)
                assigned_existing = False
                if btree_b is not None:
                    dc, ic = btree_b.query(cen[None, :], k=1)
                    if np.isfinite(dc[0]) and dc[0] < 2.0:
                        iid = int(binst[int(ic[0])])
                        if iid > 0:
                            instance[idxs] = iid
                            semantic[idxs] = SEMANTIC_ID["building"]
                            object_type[idxs] = OBJECT_TYPE_ID.get(
                                extra.get(iid, {}).get("object_type", otype), OBJECT_TYPE_ID.get(otype, 0)
                            )
                            source[idxs] = 0
                            confidence[idxs] = np.maximum(confidence[idxs], 0.50)
                            assigned_existing = True
                if assigned_existing:
                    continue
                new_id = int(instance.max()) + 1
                instance[idxs] = new_id
                semantic[idxs] = SEMANTIC_ID["building"]
                object_type[idxs] = OBJECT_TYPE_ID.get(otype, 0)
                source[idxs] = 5
                confidence[idxs] = np.maximum(confidence[idxs], 0.45)
                extra[new_id] = {
                    "object_id": f"RECOVERED_BUILDING_{new_id:05d}",
                    "parent_object_id": "",
                    "object_type": otype,
                    "source": "generic_recovery",
                    "sample_key": -1,
                }

    # Re-merge and re-enforce after the final recovery.
    instance, extra = merge_building_instances(xyz, semantic, instance, extra)
    for iid in np.unique(instance):
        mask = instance == iid
        if not mask.any():
            continue
        sid = int(np.bincount(semantic[mask], minlength=len(SEMANTIC_NAMES)).argmax())
        semantic[mask] = sid

    records = _build_instance_records(
        xyz, normals, rgb, semantic, instance, object_type, source, confidence,
        samples, key_to_instance, extra,
    )
    # Add fine object type to each record from the per-point type majority.
    for rec in records:
        iid = rec["instance_id"]
        mask = instance == iid
        # Prefer the explicit extra record type.
        rec["object_type"] = extra.get(iid, {}).get("object_type", "unclassified")

    stats = {
        "point_count": int(n),
        "instance_count": int(instance.max()),
        "semantic_counts": {SEMANTIC_NAMES[i]: int((semantic == i).sum()) for i in range(len(SEMANTIC_NAMES))},
        "source_counts": {
            "individualised_object": int((source == 0).sum()),
            "aggregate_layer": int((source == 1).sum()),
            "fallback": int((source == 2).sum()),
            "road_surface": int((source == 3).sum()),
            "detected_building": int((source == 5).sum()),
            "unclassified": int((source == 4).sum()),
        },
    }
    return SegmentResult(
        semantic=semantic,
        instance=instance,
        object_type=object_type,
        confidence=confidence.astype(np.float32),
        source=source,
        records=records,
        stats=stats,
        sample_index=sample_index,
        sample_distance=sample_distance,
    )
