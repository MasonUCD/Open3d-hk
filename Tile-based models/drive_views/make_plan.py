"""Plan view of a tile's bend with the four car-mounted camera headings."""
from __future__ import annotations

import argparse
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tile import load_tile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile", default="11-SW-8D")
    args = parser.parse_args()

    tile = load_tile(args.tile)
    out = tile.out_dir
    route = json.loads((tile.data_dir / "drive_route.json").read_text(encoding="utf-8"))
    pts = route["points"]
    east = np.array([p["east"] for p in pts])
    north = np.array([p["north"] for p in pts])
    apex = route["apex"]
    h = math.radians(apex["heading"])
    forward = np.array([math.sin(h), math.cos(h)])
    left = np.array([-math.cos(h), math.sin(h)])
    a = np.array([apex["east"], apex["north"]])

    fig, ax = plt.subplots(figsize=(12, 7.5), dpi=160)
    ax.plot(east, north, color="#1f4e79", lw=3.2, label="drive route")
    ax.plot(east, north, color="#7fb3d5", lw=1.0, ls="--")
    ax.scatter([east[0]], [north[0]], s=90, color="#2e7d32", zorder=5, label="start")
    ax.scatter([east[-1]], [north[-1]], s=90, color="#c62828", zorder=5, label="end")
    ax.scatter([a[0]], [a[1]], s=180, marker="*", color="#f9a825",
               edgecolor="#3e2723", zorder=6, label="bend apex")

    length = 18.0
    arrows = {
        "FRONT": forward,
        "REAR": -forward,
        "LEFT": left,
        "RIGHT": -left,
    }
    colors = {
        "FRONT": "#1565c0",
        "REAR": "#6a1b9a",
        "LEFT": "#2e7d32",
        "RIGHT": "#c62828",
    }
    for label, vec in arrows.items():
        tip = a + vec * length
        ax.annotate(
            "",
            xy=(tip[0], tip[1]),
            xytext=(a[0], a[1]),
            arrowprops={"arrowstyle": "-|>", "lw": 2.0, "color": colors[label]},
            zorder=7,
        )
        text = a + vec * (length + 5.0)
        ax.text(
            text[0], text[1], label, fontsize=9, color=colors[label],
            ha="center", va="center", zorder=8,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.8},
        )

    ax.annotate(
        f'apex  E {apex["east"]:.1f}  N {apex["north"]:.1f}\n'
        f'radius ~{apex["radius_m"]:.0f} m',
        xy=(a[0], a[1]),
        xytext=(a[0] - 42, a[1] + 32),
        fontsize=9,
        arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 1.2},
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#bbbbbb"},
    )
    ax.set_aspect("equal")
    ax.set_xlim(float(east.min()) - 20.0, float(east.max()) + 20.0)
    ax.set_ylim(float(north.min()) - 38.0, float(north.max()) + 18.0)
    ax.set_xlabel("Easting (m, EPSG:2326)")
    ax.set_ylabel("Northing (m, EPSG:2326)")
    ax.set_title(
        f'{route["tile"]}  |  {route["road"]}  |  '
        "four driver-seat camera headings"
    )
    ax.grid(True, ls=":", color="#cccccc")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.95)
    fig.tight_layout()
    path = out / "route_plan.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
