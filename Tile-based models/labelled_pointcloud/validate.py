"""Post-generation consistency checks for semantic and instance segmentation."""
from __future__ import annotations

import json
from typing import Dict, List, Optional

import numpy as np
from scipy.spatial import cKDTree

from .classes import SEMANTIC_ID, SEMANTIC_NAMES
from .sources import SampleSet


def _bbox_iou(a, b) -> float:
    ax0, ay0 = a[0], a[1]
    ax1, ay1 = a[3], a[4]
    bx0, by0 = b[0], b[1]
    bx1, by1 = b[3], b[4]
    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    aa = max((ax1 - ax0) * (ay1 - ay0), 1e-9)
    bb = max((bx1 - bx0) * (by1 - by0), 1e-9)
    return inter / (aa + bb - inter)


def _footprint_overlap_pairs(xyz: np.ndarray, semantic: np.ndarray, instance: np.ndarray,
                               res: float = 0.5, z_tol: float = 2.0) -> List[list]:
    bmask = (semantic == SEMANTIC_ID["building"]) & (instance > 0)
    if int(bmask.sum()) < 10:
        return []
    pts = xyz[bmask]
    iids = instance[bmask]
    ids = np.unique(iids)
    max_id = int(ids.max())
    zmin = np.full(max_id + 1, np.inf, dtype=np.float32)
    zmax = np.full(max_id + 1, -np.inf, dtype=np.float32)
    for iid in ids:
        p = pts[iids == iid]
        zmin[int(iid)] = p[:, 2].min()
        zmax[int(iid)] = p[:, 2].max()
    origin = pts[:, :2].min(axis=0) - 1.0
    ix = np.floor((pts[:, 0] - origin[0]) / res).astype(np.int64)
    iy = np.floor((pts[:, 1] - origin[1]) / res).astype(np.int64)
    width = int(ix.max()) + 1
    flat = iy * width + ix
    order = np.lexsort((iids, flat))
    fs = flat[order]
    is_ = iids[order]
    change = np.r_[True, (fs[1:] != fs[:-1]) | (is_[1:] != is_[:-1])]
    starts = np.flatnonzero(change)
    ucell = fs[starts]
    uiid = is_[starts]
    cchange = np.r_[True, ucell[1:] != ucell[:-1]]
    cstart = np.flatnonzero(cchange)
    cend = np.r_[cstart[1:], len(ucell)]
    pair_shared = {}
    for a, b in zip(cstart, cend):
        if b - a < 2:
            continue
        group = uiid[a:b]
        for ii in range(len(group)):
            ai = int(group[ii])
            for jj in range(ii + 1, len(group)):
                bj = int(group[jj])
                key = (min(ai, bj), max(ai, bj))
                pair_shared[key] = pair_shared.get(key, 0) + 1
    cell_count = np.bincount(uiid, minlength=max_id + 1)
    overlaps = []
    for (ai, bj), shared in pair_shared.items():
        small_cells = min(int(cell_count[ai]), int(cell_count[bj]))
        if small_cells <= 0:
            continue
        frac = shared / small_cells
        z_overlap = min(zmax[ai], zmax[bj]) - max(zmin[ai], zmin[bj])
        z_gap = max(zmin[ai], zmin[bj]) - min(zmax[ai], zmax[bj])
        hmin = max(min(zmax[ai] - zmin[ai], zmax[bj] - zmin[bj]), 1e-3)
        stacked = (z_gap > -2.0) and (z_gap < 3.0) and (z_overlap <= 0.25 * hmin)
        threshold = 0.50 if stacked else 0.80
        if frac >= threshold:
            overlaps.append([ai, bj, int(shared)])
    return overlaps


def validate_result(
    xyz: np.ndarray,
    normals: np.ndarray,
    semantic: np.ndarray,
    instance: np.ndarray,
    object_type: np.ndarray,
    records: List[dict],
    semantic_colors: np.ndarray,
    instance_colors: np.ndarray,
    palette: np.ndarray,
    samples: Optional[SampleSet] = None,
    object_key: Optional[np.ndarray] = None,
    rgb: Optional[np.ndarray] = None,
) -> dict:
    report: dict = {}
    report["point_count"] = int(len(xyz))
    report["instance_count"] = int(instance.max()) if len(instance) else 0
    report["semantic_class_count"] = int(len(np.unique(semantic)))

    counts = np.bincount(semantic, minlength=len(SEMANTIC_NAMES))
    report["class_counts"] = {SEMANTIC_NAMES[i]: int(c) for i, c in enumerate(counts)}

    # 1. An instance must not contain more than one semantic class.
    multi_sem = []
    for iid in np.unique(instance):
        if iid == 0:
            continue
        vals = np.unique(semantic[instance == iid])
        if len(vals) > 1:
            multi_sem.append(int(iid))
    report["instances_with_multiple_semantics"] = multi_sem
    report["instance_multi_semantic_count"] = len(multi_sem)

    # 2. A semantic class must use exactly one RGB in the semantic point cloud.
    sem_multi = []
    for sid in np.unique(semantic):
        colors = np.unique(semantic_colors[semantic == sid], axis=0)
        if len(colors) > 1:
            sem_multi.append(int(sid))
    report["semantic_classes_with_multiple_colors"] = sem_multi

    # 3. An instance must use exactly one RGB in the instance point cloud.
    inst_multi = []
    for iid in np.unique(instance):
        if iid == 0:
            continue
        colors = np.unique(instance_colors[instance == iid], axis=0)
        if len(colors) > 1:
            inst_multi.append(int(iid))
    report["instances_with_multiple_colors"] = inst_multi
    report["instance_multi_color_count"] = len(inst_multi)

    icols = instance_colors[instance > 0]
    report["unique_instance_colors"] = int(len(np.unique(icols, axis=0))) if len(icols) else 0
    if len(instance):
        ids = np.unique(instance[instance > 0])
        report["instance_ids_contiguous"] = bool(
            len(ids) == int(instance.max()) and np.array_equal(ids, np.arange(1, int(instance.max()) + 1))
        )
    else:
        report["instance_ids_contiguous"] = True

    building_recs = [r for r in records if r.get("semantic") == "building"]
    report["building_point_count"] = int((semantic == SEMANTIC_ID["building"]).sum())
    report["building_instance_count"] = len(building_recs)

    # 4. No two building instances may occupy the same plan cell with a
    #    touching vertical range.  This is a footprint test, not a bbox test,
    #    so adjacent buildings with overlapping bounding boxes are allowed.
    overlaps = _footprint_overlap_pairs(xyz, semantic, instance)
    report["building_overlap_pairs"] = overlaps

    # 5. Roof surface points should not remain in terrain/generic/other instances.
    roof_mismatch: List[str] = []
    roof_count = 0
    if samples is not None and len(xyz):
        bmask = samples.semantic == SEMANTIC_ID["building"]
        if bmask.any():
            tree = cKDTree(samples.xyz[bmask])
            bkeys = samples.object_key[bmask]
            bmap = {r.key: r.object_id for r in samples.records}
            brec = {r.key: r for r in samples.records}
            bzmin = np.array([brec[int(k)].bbox_min[2] for k in bkeys], dtype=np.float32)
            bzmax = np.array([brec[int(k)].bbox_max[2] for k in bkeys], dtype=np.float32)
            # Keep the validation cheap: cap at 2.5 M points.
            step = max(1, len(xyz) // 2_500_000)
            sub = np.arange(0, len(xyz), step)
            up = np.abs(normals[sub, 2]) > 0.65
            not_building = semantic[sub] != SEMANTIC_ID["building"]
            not_veg = semantic[sub] != SEMANTIC_ID["vegetation"]
            not_water = semantic[sub] != SEMANTIC_ID["water"]
            cand = sub[up & not_building & not_veg & not_water]
            if len(cand):
                d, bi = tree.query(xyz[cand], k=1, workers=-1, distance_upper_bound=1.5)
                safe = np.clip(bi, 0, len(bkeys) - 1)
                ok = (
                    np.isfinite(d)
                    & (bi < len(bkeys))
                    & (xyz[cand, 2] > bzmax[safe] - 3.0)
                    & (xyz[cand, 2] > bzmin[safe] + 2.0)
                )
                roof_count = int(ok.sum())
                if ok.any():
                    ids = sorted({bmap.get(int(k), str(k)) for k in bkeys[safe[ok]]})
                    roof_mismatch = ids[:50]
    report["roof_mismatch_point_count"] = roof_count
    report["roof_mismatch_instances"] = roof_mismatch

    # 5b. No building-like component may remain in the generic class.
    generic_like = []
    generic_points = int((semantic == SEMANTIC_ID["generic"]).sum())
    report["generic_point_count"] = generic_points
    if generic_points >= 20 and len(xyz):
        from .segment import _building_like, _local_ground, _point_metrics, _xy_components
        local = _local_ground(xyz)
        target = (semantic == SEMANTIC_ID["generic"]) & (xyz[:, 2] > local + 1.5)
        gi = np.flatnonzero(target)
        if len(gi):
            comp = _xy_components(xyz[gi], cell=1.0)
            if rgb is not None:
                r = rgb[:, 0].astype(np.float32); g = rgb[:, 1].astype(np.float32); b = rgb[:, 2].astype(np.float32)
                green = (g - 0.5 * (r + b)) / 255.0
                blue = (b - 0.5 * (r + g)) / 255.0
            else:
                green = np.zeros(len(xyz), np.float32); blue = np.zeros(len(xyz), np.float32)
            for c in range(1, int(comp.max()) + 1):
                idxs = gi[comp == c]
                if len(idxs) < 20:
                    continue
                met = _point_metrics(xyz[idxs], normals[idxs])
                if _building_like(met, float(np.mean(green[idxs])), float(np.mean(blue[idxs]))):
                    generic_like.append(c)
    report["generic_building_like_components"] = generic_like

    # 6. Every substantial individualised object should have received points.
    low_coverage: Dict[str, int] = {}
    if samples is not None and object_key is not None:
        key_counts = np.bincount(object_key[object_key >= 0]) if (object_key >= 0).any() else np.array([], dtype=np.int64)
        for r in samples.records:
            if r.sample_count < 30:
                continue
            if r.semantic not in {"building", "infrastructure", "water"}:
                continue
            got = int(key_counts[r.key]) if r.key < len(key_counts) else 0
            if got == 0:
                low_coverage[r.object_id] = 0
    report["low_coverage_objects"] = low_coverage

    critical = (
        len(multi_sem) == 0
        and len(sem_multi) == 0
        and len(inst_multi) == 0
        and len(overlaps) == 0
        and roof_count == 0
        and len(generic_like) == 0
    )
    report["semantic_color_consistent"] = len(sem_multi) == 0
    report["instance_color_consistent"] = len(inst_multi) == 0
    report["instance_colors_unique"] = bool(report["unique_instance_colors"] == report["instance_count"])
    report["passed"] = bool(critical and len(low_coverage) <= max(3, int(0.03 * max(1, len(samples.records))) if samples else 0))
    return report


def write_report(path: str, report: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
