"""Resolve every tile-specific path and extent from the downloaded block.

The driver-seat pipeline is tile-agnostic: a block name is enough to locate the
Cesium tiles, the labelled point cloud, the semantic/depth maps and the working
folders. Tile bounds are read from the map georeference instead of being typed
in, so the same code runs on any block that was downloaded the same way.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
TILE_ROOT = HERE.parent
DOWNLOAD = TILE_ROOT / "download"


@dataclass(frozen=True)
class Tile:
    name: str
    dir: Path
    maps: Path
    cloud: Path

    @property
    def tileset(self) -> Path:
        return self.dir / "3dtiles" / "tileset.json"

    @property
    def page(self) -> Path:
        return HERE / "capture_views.html"

    @property
    def data_dir(self) -> Path:
        path = HERE / "data" / self.name
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def out_dir(self) -> Path:
        path = HERE / "output" / self.name
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(west, south, east, north) in EPSG:2326 metres."""
        return tile_bounds(self.name)


@lru_cache(maxsize=None)
def tile_bounds(name: str) -> tuple[float, float, float, float]:
    maps = DOWNLOAD / f"{name}_maps"
    world = maps / "semantic.pgw"
    image = maps / "semantic.png"
    if not world.exists() or not image.exists():
        raise FileNotFoundError(f"missing map georeference for tile {name}: {maps}")
    pixel_x, rot_x, rot_y, pixel_y, origin_x, origin_y = (
        float(value) for value in world.read_text(encoding="utf-8").split()[:6]
    )
    width, height = Image.open(image).size
    x0, x1 = origin_x, origin_x + pixel_x * width
    y0, y1 = origin_y, origin_y + pixel_y * height
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


@lru_cache(maxsize=None)
def load_tile(name: str) -> Tile:
    tile = Tile(
        name=name,
        dir=DOWNLOAD / name,
        maps=DOWNLOAD / f"{name}_maps",
        cloud=DOWNLOAD / f"{name}_pointcloud" / "points.ply",
    )
    missing = [
        str(path)
        for path in (tile.dir / "3dtiles", tile.dir / "vendor", tile.maps, tile.cloud)
        if not path.exists()
    ]
    if missing:
        available = sorted(
            path.name[: -len("_maps")]
            for path in DOWNLOAD.glob("*_maps")
            if (DOWNLOAD / path.name[: -len("_maps")] / "3dtiles").exists()
        )
        raise FileNotFoundError(
            f"tile {name} is incomplete, missing: {', '.join(missing)}\n"
            f"available tiles: {', '.join(available)}"
        )
    return tile
