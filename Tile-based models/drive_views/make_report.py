"""Verify a tile's four originals, build the contact and timeline sheets."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from tile import load_tile

LABELS = {
    "01_front.mp4": "1  FRONT - through the windscreen",
    "02_rear.mp4": "2  REAR - rear window",
    "03_left.mp4": "3  LEFT - left window (65 deg forward-left)",
    "04_right.mp4": "4  RIGHT - right window (65 deg forward-right)",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def timeline(video: Path, columns: int = 6) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for t in np.linspace(0.0, 1.0, columns):
        index = int(round(t * (count - 1)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = cap.read()
        if not ok:
            continue
        image = cv2.resize(image, (480, 270), interpolation=cv2.INTER_AREA)
        cv2.rectangle(image, (0, 0), (70, 28), (0, 0, 0), -1)
        cv2.putText(
            image, str(index), (7, 21), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (255, 255, 255), 1, cv2.LINE_AA,
        )
        frames.append(image)
    cap.release()
    return np.hstack(frames)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile", default="11-SW-8D")
    args = parser.parse_args()

    tile = load_tile(args.tile)
    out = tile.out_dir
    original = out / "original"
    meta = out / "metadata"
    report = json.loads((meta / "capture_report.json").read_text(encoding="utf-8"))

    results = []
    tiles = []
    thumbs: dict[str, np.ndarray] = {}
    timeline_rows = []

    for item in report["originals"]:
        name = Path(item["file"]).name
        path = original / name
        cap = cv2.VideoCapture(str(path))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok_first, first = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frames // 2))
        ok_mid, mid = cap.read()
        cap.release()

        results.append(
            {
                "file": f"original/{name}",
                "view": item.get("view"),
                "frames": frames,
                "fps": round(fps, 3),
                "width": width,
                "height": height,
                "duration_s": round(frames / fps, 2) if fps else None,
                "size_mb": round(path.stat().st_size / 1e6, 2),
                "sha256": sha256(path),
                "first_frame_ok": bool(ok_first),
                "mid_frame_ok": bool(ok_mid),
            }
        )

        apex = cv2.imread(str(meta / f"{name[:-4]}_apex.jpg"), cv2.IMREAD_COLOR)
        if apex is None and ok_mid:
            apex = mid
        if apex is not None:
            thumb = cv2.resize(apex, (960, 540), interpolation=cv2.INTER_AREA)
            thumbs[name] = thumb
            tile_image = thumb.copy()
            cv2.rectangle(tile_image, (0, 492), (960, 540), (0, 0, 0), -1)
            cv2.putText(
                tile_image, LABELS.get(name, name), (14, 527),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 1, cv2.LINE_AA,
            )
            tiles.append(tile_image)
        timeline_rows.append(timeline(path))

    if len(tiles) == 4:
        sheet = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        cv2.imwrite(
            str(out / "contact_sheet.jpg"), sheet,
            [cv2.IMWRITE_JPEG_QUALITY, 92],
        )
    if timeline_rows:
        cv2.imwrite(
            str(meta / "timeline_sheet.jpg"), np.vstack(timeline_rows),
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )

    differences = []
    names = list(thumbs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = thumbs[names[i]].astype(np.float32)
            b = thumbs[names[j]].astype(np.float32)
            differences.append(
                {
                    "a": names[i],
                    "b": names[j],
                    "mean_abs_diff": round(float(np.abs(a - b).mean()), 2),
                }
            )

    (meta / "verification.json").write_text(
        json.dumps(
            {
                "tile": tile.name,
                "videos": results,
                "pairwise_apex_difference": differences,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    for r in results:
        print(
            f'{r["file"]}: {r["width"]}x{r["height"]} {r["fps"]} fps '
            f'{r["frames"]} frames {r["duration_s"]} s {r["size_mb"]} MB'
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
