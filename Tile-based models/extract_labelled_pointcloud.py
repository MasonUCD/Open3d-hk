"""Extract a coloured point cloud with semantic and instance labels from a
Tile-based 3D Tiles sheet, using the Individualised models as the label source.

Example:
    python "Tile-based models/extract_labelled_pointcloud.py" --workers 4
    python "Tile-based models/extract_labelled_pointcloud.py" --sheet 11-NW-19B --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np
from scipy.spatial import cKDTree

from labelled_pointcloud.b3dm import TileLeaf, iter_tileset_leaves
from labelled_pointcloud.classes import OBJECT_TYPES, SEMANTIC_COLORS, SEMANTIC_ID, SEMANTIC_NAMES
from labelled_pointcloud.extract import cache_tile_worker as _cache_worker, extract_tile, load_cached
from labelled_pointcloud.output import (
    instance_palette,
    write_colored_ply,
    write_instances_csv,
    write_labels_json,
    write_points_ply,
    write_previews,
)
from labelled_pointcloud.segment import segment_cloud
from labelled_pointcloud.sources import load_individualised_samples
from labelled_pointcloud.validate import validate_result, write_report

DEFAULT_TILESET = r"Tile-based models\download\11-SW-8D\3dtiles\tileset.json"
DEFAULT_LABELS = r"Individualised models\download\11-SW-8D_GLTF"
DEFAULT_OUT = r"Tile-based models\download\11-SW-8D_pointcloud"


def _even_subset(items, count):
    if count is None or count >= len(items):
        return items
    idx = np.linspace(0, len(items) - 1, count).astype(int)
    return [items[i] for i in idx]


def calibrate_offset_from_cloud(xyz: np.ndarray, normals: np.ndarray, samples, cell: float = 2.0) -> float:
    """Estimate the ellipsoidal-to-HKPD offset from the full extracted cloud.

    The lowest flat surface in each 2 m cell is treated as ground and matched to
    the nearest individualised terrain sample.  The mode of the differences is
    robust against roofs and vegetation.
    """
    terrain = samples.xyz[samples.semantic == SEMANTIC_ID["terrain"]]
    if len(xyz) < 1000 or len(terrain) < 100:
        return 0.0
    tree = cKDTree(terrain[:, :2])
    key = np.floor(xyz[:, :2] / cell).astype(np.int64)
    order = np.lexsort((xyz[:, 2], key[:, 0], key[:, 1]))
    k = key[order]
    z = xyz[order, 2]
    starts = np.r_[0, np.where((k[1:] != k[:-1]).any(axis=1))[0] + 1]
    ends = np.r_[starts[1:], len(k)]
    nz = np.abs(normals[order, 2])
    mins = []
    centers = []
    for a, b in zip(starts, ends):
        zz = z[a:b]
        nn = nz[a:b]
        if len(zz) < 3:
            continue
        flat = nn > 0.6
        if flat.any():
            mins.append(float(zz[flat].min()))
        else:
            mins.append(float(np.percentile(zz, 20)))
        centers.append(k[a] * cell + cell / 2.0)
    if not mins:
        return 0.0
    mins = np.asarray(mins)
    centers = np.asarray(centers)
    d, idx = tree.query(centers, k=1, workers=-1)
    diff = terrain[idx, 2] - mins
    good = (d < 1.5) & (diff > -5.0) & (diff < 5.0)
    if good.sum() < 20:
        return 0.0
    vals = diff[good]
    hist, edges = np.histogram(vals, bins=np.arange(-5.0, 5.25, 0.25))
    offset = float(edges[int(np.argmax(hist))] + 0.125)
    if abs(offset) > 8.0:
        return 0.0
    return offset


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheet", default=None, help="sheet code, e.g. 11-NW-19B; derives default paths")
    parser.add_argument("--tileset", default=None)
    parser.add_argument("--labels-root", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--cache", default="")
    parser.add_argument("--density", type=float, default=2.5, help="points per square metre of surface")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit-tiles", type=int, default=None)
    parser.add_argument("--limit-objects", type=int, default=None, help="limit objects per class folder (debug)")
    parser.add_argument("--vertical-offset", default="auto", help="'auto' or a number in metres")
    parser.add_argument("--max-points", type=int, default=16_000_000)
    parser.add_argument("--seed", type=int, default=20261115)
    args = parser.parse_args(argv)

    sheet = args.sheet
    if args.tileset is None:
        args.tileset = (
            rf"Tile-based models\download\{sheet}\3dtiles\tileset.json"
            if sheet else DEFAULT_TILESET
        )
    if args.labels_root is None:
        args.labels_root = (
            rf"Individualised models\download\{sheet}_GLTF" if sheet else DEFAULT_LABELS
        )
    if args.out is None:
        args.out = (
            rf"Tile-based models\download\{sheet}_pointcloud" if sheet else DEFAULT_OUT
        )

    t0 = time.time()
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tileset = args.tileset if os.path.isabs(args.tileset) else os.path.join(base, args.tileset)
    labels_root = args.labels_root if os.path.isabs(args.labels_root) else os.path.join(base, args.labels_root)
    out_dir = args.out if os.path.isabs(args.out) else os.path.join(base, args.out)
    cache_dir = args.cache or os.path.join(out_dir, "cache")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    if not os.path.exists(tileset):
        print(f"tileset not found: {tileset}", file=sys.stderr)
        return 2
    if not os.path.isdir(labels_root):
        print(f"individualised model folder not found: {labels_root}", file=sys.stderr)
        print("Download the matching Format_glTF ZIP from the Individualised models GeoJSON first.", file=sys.stderr)
        return 2

    print("loading individualised models ...", flush=True)
    samples = load_individualised_samples(
        labels_root,
        vertical_offset=0.0,
        max_objects=args.limit_objects,
        seed=args.seed,
    )
    print(
        f"  objects/parts: {len(samples.records)}, surface samples: {len(samples.xyz):,}",
        flush=True,
    )

    leaves = list(iter_tileset_leaves(tileset))
    leaves = _even_subset(leaves, args.limit_tiles)
    print(f"tiles: {len(leaves):,}", flush=True)

    tasks = [
        (leaf.path, leaf.transform.tolist(), cache_dir, args.density, 0.0, args.seed + i)
        for i, leaf in enumerate(leaves)
    ]
    print(f"extracting {len(tasks):,} tiles with {args.workers} workers ...", flush=True)
    total_points = 0
    failed = []
    completed = 0
    max_workers = max(1, args.workers)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        pending = {}
        it = iter(tasks)
        for _ in range(max_workers * 2):
            try:
                t = next(it)
            except StopIteration:
                break
            pending[ex.submit(_cache_worker, t)] = t
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                pending.pop(fut, None)
                path, npoints, ntris, err = fut.result()
                completed += 1
                total_points += npoints
                if err:
                    failed.append((path, err))
                if completed % 200 == 0 or completed == len(tasks):
                    print(
                        f"  {completed}/{len(tasks)} tiles, {total_points:,} points, "
                        f"{time.time()-t0:.0f}s",
                        flush=True,
                    )
                try:
                    nt = next(it)
                except StopIteration:
                    nt = None
                if nt is not None:
                    pending[ex.submit(_cache_worker, nt)] = nt
    if failed:
        print(f"warning: {len(failed)} tiles failed", flush=True)
        for p, e in failed[:10]:
            print("  ", p, e, flush=True)
    if total_points == 0:
        print("no points extracted", file=sys.stderr)
        return 3

    print("loading cached points ...", flush=True)
    xyz, normals, rgb, tile_ids = load_cached(cache_dir)
    print(f"  {len(xyz):,} points", flush=True)
    if len(xyz) > args.max_points:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(xyz), size=args.max_points, replace=False)
        idx.sort()
        xyz, normals, rgb = xyz[idx], normals[idx], rgb[idx]
        print(f"  downsampled to {len(xyz):,} points", flush=True)

    if args.vertical_offset == "auto":
        offset = calibrate_offset_from_cloud(xyz, normals, samples)
    else:
        offset = float(args.vertical_offset)
    xyz = xyz.copy()
    xyz[:, 2] += offset
    print(f"vertical offset (ellipsoidal -> HKPD): {offset:+.3f} m", flush=True)

    print("assigning semantic and instance labels ...", flush=True)
    result = segment_cloud(xyz, normals, rgb, samples)

    print("writing point clouds ...", flush=True)
    palette = instance_palette(int(result.instance.max()))
    semantic_colors = SEMANTIC_COLORS[result.semantic]
    instance_colors = palette[np.clip(result.instance, 0, len(palette) - 1)]
    write_points_ply(
        os.path.join(out_dir, "points.ply"),
        xyz, normals, rgb, result.semantic, result.instance,
        result.object_type, result.confidence, result.source,
    )
    write_colored_ply(os.path.join(out_dir, "semantic_colors.ply"), xyz, semantic_colors)
    write_colored_ply(os.path.join(out_dir, "instance_colors.ply"), xyz, instance_colors)

    print("validating ...", flush=True)
    report = validate_result(
        xyz, normals, result.semantic, result.instance, result.object_type,
        result.records, semantic_colors, instance_colors, palette,
        samples=samples, object_key=None, rgb=rgb,
    )
    # Coverage check needs the per-point source key; recompute it cheaply from
    # the stored sample index.
    if len(result.sample_index):
        key = np.where(result.sample_index >= 0, samples.object_key[np.clip(result.sample_index, 0, len(samples.object_key) - 1)], -1)
        key_counts = np.bincount(key[key >= 0]) if (key >= 0).any() else np.array([], dtype=np.int64)
        low = {}
        for r in samples.records:
            if r.sample_count >= 30 and r.semantic in {"building", "infrastructure", "water"}:
                got = int(key_counts[r.key]) if r.key < len(key_counts) else 0
                if got == 0:
                    low[r.object_id] = 0
        report["low_coverage_objects"] = low
        report["passed"] = bool(
            report["passed"]
            and len(report["instances_with_multiple_semantics"]) == 0
            and len(report["semantic_classes_with_multiple_colors"]) == 0
            and len(report["instances_with_multiple_colors"]) == 0
            and len(report["building_overlap_pairs"]) == 0
            and len(low) <= max(3, int(0.03 * max(1, len(samples.records))))
        )

    meta = {
        "dataset": "Hong Kong 3D Visualisation Map",
        "product": "Tile-based models",
        "sheet": sheet or os.path.basename(labels_root).replace("_GLTF", ""),
        "crs": "EPSG:2326 (HK1980 grid, HKPD height)",
        "vertical_offset_m": offset,
        "density_points_per_m2": args.density,
        "point_count": int(len(xyz)),
        "tile_count": len(leaves),
        "semantic_counts": result.stats["semantic_counts"],
        "source_counts": result.stats["source_counts"],
        "instance_count": int(result.instance.max()),
        "notes": [
            "points.ply stores the source texture RGB and all label fields.",
            "semantic_colors.ply paints exactly one fixed colour per semantic class.",
            "instance_colors.ply paints exactly one unique colour per instance.",
            "Detailed object_type_id is stored in points.ply and instances.csv; the semantic colour layer intentionally uses the seven top-level classes so that one class can never have two colours.",
        ],
    }
    write_previews(out_dir, xyz, result.semantic, result.instance, palette)
    write_labels_json(os.path.join(out_dir, "labels.json"), meta, result.records, palette)
    write_instances_csv(os.path.join(out_dir, "instances.csv"), result.records)
    write_report(os.path.join(out_dir, "validation_report.json"), report)

    print("\n=== summary ===")
    print(json.dumps({
        "points": int(len(xyz)),
        "instances": int(result.instance.max()),
        "classes": result.stats["semantic_counts"],
        "validation_passed": report["passed"],
        "instance_multi_semantic": report["instance_multi_semantic_count"],
        "semantic_multi_color": len(report["semantic_classes_with_multiple_colors"]),
        "instance_multi_color": report["instance_multi_color_count"],
        "unique_instance_colors": report["unique_instance_colors"],
        "building_overlap_pairs": len(report["building_overlap_pairs"]),
        "roof_mismatch_points": report["roof_mismatch_point_count"],
        "low_coverage_objects": len(report["low_coverage_objects"]),
        "elapsed_s": round(time.time() - t0, 1),
    }, ensure_ascii=False, indent=1))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
