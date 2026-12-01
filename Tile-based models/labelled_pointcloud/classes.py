"""Semantic and fine-grained object taxonomy shared by the pipeline."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

SEMANTIC_NAMES: List[str] = [
    "building",
    "infrastructure",
    "vegetation",
    "terrain",
    "water",
    "generic",
    "unclassified",
]

# Exactly one colour per semantic class.  The semantic point cloud is painted
# from this table, so a class can never appear in two different colours.
SEMANTIC_COLORS: np.ndarray = np.array(
    [
        [205, 80, 65],    # building - brick red
        [232, 149, 55],   # infrastructure - amber
        [61, 148, 74],    # vegetation - green
        [153, 122, 92],   # terrain - earthy brown
        [48, 110, 201],   # water - blue
        [128, 128, 142],  # generic - neutral grey
        [90, 90, 90],     # unclassified - dark grey
    ],
    dtype=np.uint8,
)

SEMANTIC_ID: Dict[str, int] = {name: i for i, name in enumerate(SEMANTIC_NAMES)}

FOLDER_TO_SEMANTIC: Dict[str, str] = {
    "BUILDING": "building",
    "INFRASTRUCTURE": "infrastructure",
    "INFRASTRUCTURE(TB)": "infrastructure",
    "VEGETATION(TB)": "vegetation",
    "TERRAIN(TB)": "terrain",
    "WATERBODY": "water",
    "GENERIC": "generic",
}

OBJECT_TYPES: List[str] = [
    "unclassified",
    # buildings
    "building_supertall",
    "building_highrise",
    "building_midrise",
    "building_lowrise",
    "building_complex",
    "building_tower",
    "building_small_structure",
    "building_unknown",
    # infrastructure
    "infrastructure_elevated_road",
    "infrastructure_footbridge",
    "infrastructure_stairs",
    "infrastructure_lift",
    "infrastructure_pier",
    "infrastructure_road",
    "infrastructure_pavement",
    "infrastructure_plaza",
    "infrastructure_retaining_wall",
    "infrastructure_railing",
    "infrastructure_pole",
    "infrastructure_other",
    # vegetation
    "vegetation_tree",
    "vegetation_shrub",
    "vegetation_grass",
    # terrain
    "terrain_ground",
    "terrain_slope",
    "terrain_rock",
    # water
    "water_sea",
    "water_pool",
    "water_pond",
    "water_fountain",
    "water_feature",
    # generic
    "generic_ground",
    "generic_structure",
    "generic_street_furniture",
    "generic_fence",
    "generic_object",
]
OBJECT_TYPE_ID: Dict[str, int] = {name: i for i, name in enumerate(OBJECT_TYPES)}


def infer_building_type(height: float, footprint_area: float, aspect: float = 1.0, compactness: float = 1.0) -> str:
    if footprint_area < 25.0 and height < 8.0:
        return "building_small_structure"
    if footprint_area < 40.0 and height > 6.0:
        return "building_tower"
    if footprint_area > 5000.0:
        return "building_complex"
    if height >= 100.0:
        return "building_supertall"
    if height >= 60.0:
        return "building_highrise"
    if height >= 25.0:
        return "building_midrise"
    if height > 0.0:
        return "building_lowrise"
    return "building_unknown"


def infer_infrastructure_type(
    height: float,
    base_height: float,
    footprint_area: float,
    vertical_ratio: float,
    horizontal_ratio: float,
    aspect: float,
    near_water: bool = False,
) -> str:
    if near_water and height < 8.0 and horizontal_ratio > 0.5:
        return "infrastructure_pier"
    if base_height > 3.0 and footprint_area > 800.0 and aspect > 2.0:
        return "infrastructure_elevated_road"
    if base_height > 3.0 and aspect > 3.0 and footprint_area < 800.0:
        return "infrastructure_footbridge"
    if vertical_ratio > 0.55 and footprint_area < 150.0:
        return "infrastructure_retaining_wall"
    if vertical_ratio > 0.5 and aspect > 4.0 and footprint_area < 80.0:
        return "infrastructure_railing"
    if footprint_area < 4.0 and height > 2.0:
        return "infrastructure_pole"
    if footprint_area < 30.0 and height > 3.0 and vertical_ratio > 0.4:
        return "infrastructure_lift"
    if horizontal_ratio > 0.6 and footprint_area > 4000.0:
        return "infrastructure_road"
    if horizontal_ratio > 0.6 and footprint_area > 200.0:
        return "infrastructure_pavement"
    if horizontal_ratio > 0.55:
        return "infrastructure_plaza"
    return "infrastructure_other"


def infer_vegetation_type(height: float, footprint_area: float, horizontal_ratio: float) -> str:
    if height < 1.2 and horizontal_ratio > 0.55:
        return "vegetation_grass"
    if height < 3.0:
        return "vegetation_shrub"
    return "vegetation_tree"


def infer_water_type(area: float, aspect: float, perimeter_ratio: float) -> str:
    if area > 2000.0:
        return "water_sea"
    if area < 20.0:
        return "water_fountain"
    if aspect > 1.8 and perimeter_ratio > 0.75:
        return "water_pool"
    if area > 200.0:
        return "water_pond"
    return "water_feature"


def infer_terrain_type(up_ratio: float, slope_deg: float) -> str:
    if slope_deg > 35.0:
        return "terrain_rock"
    if slope_deg > 12.0:
        return "terrain_slope"
    return "terrain_ground"
