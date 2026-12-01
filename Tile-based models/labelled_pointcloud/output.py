"""Write point clouds, previews, tables and metadata."""
from __future__ import annotations

import colorsys
import csv
import json
import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .classes import OBJECT_TYPES, SEMANTIC_COLORS, SEMANTIC_NAMES


PLY_DTYPE = np.dtype([
    ("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
    ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
    ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ("semantic_id", "u1"), ("instance_id", "<u4"),
    ("object_type_id", "<u2"), ("confidence", "<f4"), ("source", "u1"),
])


def _ply_header(count: int, props: Sequence[str]) -> bytes:
    lines = ["ply", "format binary_little_endian 1.0", f"element vertex {count}"]
    for p in props:
        lines.append(p)
    lines.append("end_header")
    return ("\n".join(lines) + "\n").encode("ascii")


def write_points_ply(path: str, xyz: np.ndarray, normals: np.ndarray, rgb: np.ndarray,
                     semantic: np.ndarray, instance: np.ndarray, object_type: np.ndarray,
                     confidence: np.ndarray, source: np.ndarray) -> None:
    props = [
        "property double x", "property double y", "property double z",
        "property float nx", "property float ny", "property float nz",
        "property uchar red", "property uchar green", "property uchar blue",
        "property uchar semantic_id", "property uint instance_id",
        "property ushort object_type_id", "property float confidence",
        "property uchar source",
    ]
    n = len(xyz)
    with open(path, "wb") as f:
        f.write(_ply_header(n, props))
        step = 500_000
        for start in range(0, n, step):
            end = min(n, start + step)
            arr = np.empty(end - start, dtype=PLY_DTYPE)
            arr["x"] = xyz[start:end, 0]
            arr["y"] = xyz[start:end, 1]
            arr["z"] = xyz[start:end, 2]
            arr["nx"] = normals[start:end, 0]
            arr["ny"] = normals[start:end, 1]
            arr["nz"] = normals[start:end, 2]
            arr["red"] = rgb[start:end, 0]
            arr["green"] = rgb[start:end, 1]
            arr["blue"] = rgb[start:end, 2]
            arr["semantic_id"] = semantic[start:end]
            arr["instance_id"] = instance[start:end]
            arr["object_type_id"] = object_type[start:end]
            arr["confidence"] = confidence[start:end]
            arr["source"] = source[start:end]
            f.write(arr.tobytes(order="C"))


def write_colored_ply(path: str, xyz: np.ndarray, colors: np.ndarray) -> None:
    props = [
        "property double x", "property double y", "property double z",
        "property uchar red", "property uchar green", "property uchar blue",
    ]
    n = len(xyz)
    dtype = np.dtype([
        ("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    with open(path, "wb") as f:
        f.write(_ply_header(n, props))
        step = 500_000
        for start in range(0, n, step):
            end = min(n, start + step)
            arr = np.empty(end - start, dtype=dtype)
            arr["x"] = xyz[start:end, 0]
            arr["y"] = xyz[start:end, 1]
            arr["z"] = xyz[start:end, 2]
            arr["red"] = colors[start:end, 0]
            arr["green"] = colors[start:end, 1]
            arr["blue"] = colors[start:end, 2]
            f.write(arr.tobytes(order="C"))


def instance_palette(count: int) -> np.ndarray:
    """Deterministic, collision-free RGB palette for instance IDs 1..count."""
    palette = np.zeros((count + 1, 3), dtype=np.uint8)
    used = set()
    golden = 0.6180339887498949
    for i in range(1, count + 1):
        h = (i * golden) % 1.0
        s = 0.62 + 0.28 * ((i * 0.371) % 1.0)
        v = 0.68 + 0.30 * ((i * 0.733) % 1.0)
        for attempt in range(4096):
            rgb = colorsys.hsv_to_rgb((h + attempt * 0.000173) % 1.0, s, v)
            key = (int(round(rgb[0] * 255)), int(round(rgb[1] * 255)), int(round(rgb[2] * 255)))
            if key not in used:
                used.add(key)
                palette[i] = key
                break
        else:
            # Extremely unlikely; use a deterministic fallback.
            key = (i & 255, (i >> 8) & 255, (i >> 16) & 255)
            while key in used:
                key = ((key[0] + 1) & 255, key[1], key[2])
            used.add(key)
            palette[i] = key
    return palette


def _top_down(xyz: np.ndarray, colors: np.ndarray, max_pixels: int = 3000) -> Image.Image:
    mn = xyz[:, :2].min(axis=0)
    mx = xyz[:, :2].max(axis=0)
    extent = np.maximum(mx - mn, 1e-6)
    pixel = max(0.15, float(extent.max()) / max_pixels)
    w = int(np.ceil(extent[0] / pixel)) + 1
    h = int(np.ceil(extent[1] / pixel)) + 1
    xi = np.clip(((xyz[:, 0] - mn[0]) / pixel).astype(np.int64), 0, w - 1)
    yi = np.clip(((mx[1] - xyz[:, 1]) / pixel).astype(np.int64), 0, h - 1)
    img = np.full((h, w, 3), 245, dtype=np.uint8)
    img[yi, xi] = colors
    return Image.fromarray(img)


def _legend(classes: Sequence[str], colors: np.ndarray, path: str) -> None:
    row = 34
    img = Image.new("RGB", (460, row * len(classes) + 20), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    for i, name in enumerate(classes):
        y = 10 + i * row
        c = tuple(int(v) for v in colors[i])
        draw.rectangle([12, y + 4, 42, y + 28], fill=c, outline=(30, 30, 30))
        draw.text((54, y + 6), f"{i}: {name}", fill=(20, 20, 20), font=font)
    img.save(path)


def write_previews(out_dir: str, xyz: np.ndarray, semantic: np.ndarray, instance: np.ndarray,
                   palette: np.ndarray) -> None:
    sem_colors = SEMANTIC_COLORS[semantic]
    inst_colors = palette[np.clip(instance, 0, len(palette) - 1)]
    _top_down(xyz, sem_colors).save(os.path.join(out_dir, "preview_semantic.png"))
    _top_down(xyz, inst_colors).save(os.path.join(out_dir, "preview_instance.png"))
    _legend(SEMANTIC_NAMES, SEMANTIC_COLORS, os.path.join(out_dir, "legend_semantic.png"))


def write_labels_json(path: str, meta: dict, records: List[dict], palette: np.ndarray) -> None:
    classes = [
        {"id": i, "name": name, "color": [int(v) for v in SEMANTIC_COLORS[i]]}
        for i, name in enumerate(SEMANTIC_NAMES)
    ]
    data = dict(meta)
    data["classes"] = classes
    data["object_types"] = [{"id": i, "name": n} for i, n in enumerate(OBJECT_TYPES)]
    data["instances"] = records
    data["instance_colors"] = {
        str(r["instance_id"]): [int(v) for v in palette[r["instance_id"]]]
        for r in records
        if 0 <= r["instance_id"] < len(palette)
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)


def write_instances_csv(path: str, records: List[dict]) -> None:
    fields = [
        "instance_id", "object_id", "parent_object_id", "semantic", "semantic_id",
        "object_type", "source", "point_count", "mean_confidence",
        "bbox_min_x", "bbox_min_y", "bbox_min_z", "bbox_max_x", "bbox_max_y", "bbox_max_z",
        "centroid_x", "centroid_y", "centroid_z",
    ]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            row = {k: r.get(k, "") for k in fields}
            bmin, bmax, cen = r.get("bbox_min", [0, 0, 0]), r.get("bbox_max", [0, 0, 0]), r.get("centroid", [0, 0, 0])
            row["bbox_min_x"], row["bbox_min_y"], row["bbox_min_z"] = bmin
            row["bbox_max_x"], row["bbox_max_y"], row["bbox_max_z"] = bmax
            row["centroid_x"], row["centroid_y"], row["centroid_z"] = cen
            w.writerow({k: row[k] for k in fields})
