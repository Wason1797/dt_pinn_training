"""Render the room, the voxel fluid field and the wall mask for docs/summary/equation_catalog.tex.

Run from the repo root:

    PYTHONPATH= .venv/bin/python docs/summary/make_figures.py --grid-cache <path.npz>

Writes three PNGs into docs/summary/figures/. The geometry is read from geometries/*.stl; the
grid is built from the geometry unless --grid-cache names a saved ``distance_grids_*.npz``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch as MplPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"


def _rect_points(patch) -> np.ndarray:
    low = np.asarray(patch.aperture_low, dtype=np.float64)
    high = np.asarray(patch.aperture_high, dtype=np.float64)
    axes = [axis for axis in range(3) if axis != patch.axis]
    corners = []
    for first in (low, high):
        for second in (0.0, 1.0):
            corner = np.asarray(patch.centre, dtype=np.float64)
            corner[axes[0]] = first[axes[0]]
            corner[axes[1]] = low[axes[1]] + second * (high[axes[1]] - low[axes[1]])
            corners.append(corner)
    return np.array([corners[0], corners[1], corners[3], corners[2]])


def figure_room(geometry, scales) -> Path:
    bounds = np.asarray(geometry.room.bounds, dtype=np.float64)
    low = bounds[0::2]
    high = bounds[1::2]
    windows = list(geometry.inlets)
    closed = list(geometry.closed_windows)
    doors = list(geometry.doors)

    fig = plt.figure(figsize=(11.0, 4.6))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    c = np.array(
        [
            [low[0], low[1], low[2]],
            [high[0], low[1], low[2]],
            [low[0], high[1], low[2]],
            [high[0], high[1], low[2]],
            [low[0], low[1], high[2]],
            [high[0], low[1], high[2]],
            [low[0], high[1], high[2]],
            [high[0], high[1], high[2]],
        ]
    )
    for i, j in (
        (0, 1),
        (0, 2),
        (0, 4),
        (1, 3),
        (1, 5),
        (2, 3),
        (2, 6),
        (3, 7),
        (4, 5),
        (4, 6),
        (5, 7),
        (6, 7),
    ):
        ax.plot(
            [c[i, 0], c[j, 0]],
            [c[i, 1], c[j, 1]],
            [c[i, 2], c[j, 2]],
            color="0.45",
            lw=0.8,
        )

    for patch, colour, alpha in (
        [(p, "#d95f02", 0.95) for p in windows]
        + [(p, "0.55", 0.95) for p in closed]
        + [(p, "#1f77b4", 0.95) for p in doors]
    ):
        quad = _rect_points(patch)
        ax.add_collection3d(
            Poly3DCollection([quad], color=colour, alpha=alpha, edgecolor="k", lw=0.4)
        )
    spots = np.array(
        [
            [x, y, 1.2]
            for y in np.linspace(1.5, 7.5, 5)
            for x in np.linspace(1.5, 13.5, 8)
        ]
    )
    ax.scatter(spots[:, 0], spots[:, 1], spots[:, 2], s=1.5, color="k")
    ax.legend(
        handles=[
            MplPatch(color="#d95f02", label="inlet (window_1..6)"),
            MplPatch(color="0.55", label="sealed pane (window_0, _7)"),
            MplPatch(color="#1f77b4", label="door (door_0, _1)"),
        ],
        loc="upper left",
        fontsize=6,
        framealpha=0.9,
    )
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_box_aspect(tuple(high - low))
    ax.view_init(elev=18, azim=-62)
    ax.set_title("room box, openings and the 40 occupancy spots", fontsize=9)

    ax2 = fig.add_subplot(1, 2, 2)
    for patch, colour in (
        [(p, "#d95f02") for p in windows]
        + [(p, "0.55") for p in closed]
        + [(p, "#1f77b4") for p in doors]
    ):
        quad = _rect_points(patch)
        ax2.fill(
            quad[:, 0], quad[:, 1], color=colour, edgecolor="k", lw=0.4, alpha=0.85
        )
        is_door = patch.name.startswith("door")
        ax2.text(
            quad[:, 0].mean(),
            (low[1] - 0.55) if is_door else (high[1] + 0.15),
            patch.name.replace("window_", "w").replace("door_", "d"),
            ha="center",
            va="top" if is_door else "bottom",
            rotation=0 if is_door else 90,
            fontsize=7,
        )
    ax2.scatter(spots[:, 0], spots[:, 1], s=2, color="k")
    ax2.set_xlim(low[0] - 0.6, high[0] + 0.6)
    ax2.set_ylim(low[1] - 0.9, high[1] + 1.5)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x [m]")
    ax2.set_ylabel("y [m]")
    ax2.set_title("plan view: openings and occupancy spots", fontsize=9)
    ax2.annotate(
        "flow -y",
        xy=(high[0] * 0.5, 5.0),
        xytext=(high[0] * 0.5, 6.2),
        arrowprops={"arrowstyle": "->", "lw": 1.2},
        ha="center",
        fontsize=8,
    )
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "room.png"
    fig.savefig(path, dpi=190)
    plt.close(fig)
    return path


def figure_voxels(geometry, grids, fluid) -> Path:
    origin = np.asarray(grids.domain.origin, dtype=np.float64)
    spacing = np.asarray(grids.domain.spacing, dtype=np.float64)
    nx, ny, nz = fluid.shape
    xs = origin[0] + np.arange(nx) * spacing[0]
    ys = origin[1] + np.arange(ny) * spacing[1]
    zs = origin[2] + np.arange(nz) * spacing[2]
    kz = int(np.argmin(np.abs(zs - 1.56)))
    jy = int(np.argmin(np.abs(ys - 4.57)))

    fig = plt.figure(figsize=(13.6, 4.2), layout="constrained")
    grid = fig.add_gridspec(1, 3, width_ratios=[1.5, 1.0, 1.35])
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
    axes[0].imshow(
        fluid[:, :, kz].T,
        origin="lower",
        extent=[xs[0], xs[-1], ys[0], ys[-1]],
        cmap="Blues",
        vmin=0,
        vmax=1.4,
        aspect="equal",
    )
    axes[0].set_title(f"fluid mask, z = {zs[kz]:.2f} m", fontsize=9)
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    axes[1].imshow(
        fluid[:, jy, :].T,
        origin="lower",
        extent=[xs[0], xs[-1], zs[0], zs[-1]],
        cmap="Blues",
        vmin=0,
        vmax=1.4,
        aspect="equal",
    )
    axes[1].set_title(f"fluid mask, y = {ys[jy]:.2f} m", fontsize=9)
    axes[1].set_xlabel("x [m]")
    axes[1].set_ylabel("z [m]")

    ax3 = fig.add_subplot(grid[0, 2], projection="3d")
    step = 3
    idx = np.argwhere(fluid[::step, ::step, ::step])
    centres = origin + idx * np.array([step, step, step]) * spacing
    ax3.scatter(
        centres[:, 0],
        centres[:, 1],
        centres[:, 2],
        s=0.3,
        c=centres[:, 2],
        cmap="viridis",
    )
    ax3.set_xlim(xs[0], xs[-1])
    ax3.set_ylim(ys[0], ys[-1])
    ax3.set_zlim(zs[0], zs[-1])
    ax3.set_xlabel("x [m]", labelpad=-4)
    ax3.set_ylabel("y [m]", labelpad=-4)
    ax3.set_zlabel("z [m]", labelpad=-6)
    ax3.tick_params(labelsize=6)
    ax3.set_box_aspect((xs[-1] - xs[0], ys[-1] - ys[0], zs[-1] - zs[0]))
    ax3.view_init(elev=22, azim=-64)
    ax3.set_title("fluid voxel centres, every 3rd node, coloured by z", fontsize=9)
    path = OUT / "voxel_fluid.png"
    fig.savefig(path, dpi=190)
    plt.close(fig)
    return path


def figure_mask(grids, fluid, delta_wall: float) -> Path:
    origin = np.asarray(grids.domain.origin, dtype=np.float64)
    spacing = np.asarray(grids.domain.spacing, dtype=np.float64)
    values = np.asarray(grids.mask.values, dtype=np.float64)
    nx, ny, nz = values.shape
    xs = origin[0] + np.arange(nx) * spacing[0]
    ys = origin[1] + np.arange(ny) * spacing[1]
    zs = origin[2] + np.arange(nz) * spacing[2]
    kz = int(np.argmin(np.abs(zs - 1.56)))
    ell = np.tanh(np.clip(values[:, :, kz], 0.0, None) / delta_wall)
    ell = np.where(fluid[:, :, kz], ell, np.nan)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.6))
    image = axes[0].imshow(
        ell.T,
        origin="lower",
        extent=[xs[0], xs[-1], ys[0], ys[-1]],
        cmap="magma",
        vmin=0,
        vmax=1,
        aspect="equal",
    )
    axes[0].set_title(
        rf"wall mask $\ell(x) = \tanh(d_{{\rm wall}}/\delta_{{\rm wall}})$ at z = {zs[kz]:.2f} m"
    )
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    fig.colorbar(image, ax=axes[0], fraction=0.035, pad=0.02)

    d = np.linspace(0.0, 1.0, 400)
    axes[1].plot(
        d,
        np.tanh(d / delta_wall),
        lw=1.6,
        label=rf"$\ell$, $\delta_{{\rm wall}}$ = {delta_wall} m",
    )
    axes[1].plot(
        d,
        np.tanh(d / 0.05),
        lw=1.2,
        ls="--",
        label=r"frame taper $\delta_{\rm frame}$ = 0.05 m",
    )
    h_ten = 3.136 / 10.0
    axes[1].plot(
        d,
        h_ten * np.tanh(0.41 * d / h_ten) / 1.0,
        lw=1.2,
        ls=":",
        label=r"$l_m = (H/10)\tanh(0.41 d/(H/10))$",
    )
    axes[1].set_xlabel("distance to the wall, d [m]")
    axes[1].set_ylabel("value")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    axes[1].set_title("the mask, the frame taper and the mixing length")
    fig.tight_layout()
    path = OUT / "wall_mask.png"
    fig.savefig(path, dpi=190)
    plt.close(fig)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-cache", type=Path, default=None)
    args = parser.parse_args()
    sys.path.insert(0, str(REPO))
    from training.rans_train import (
        build_grids,
        fluid_seeds,
        fluid_voxels,
        load_geometry,
        load_grids,
    )
    from training.train_rans_temperature import reference_scales

    geometry = load_geometry(REPO / "geometries")
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    if args.grid_cache is not None and args.grid_cache.exists():
        grids = load_grids(args.grid_cache)
    else:
        grids = build_grids(geometry)
    fluid = fluid_voxels(grids.domain, fluid_seeds(geometry))
    print("fluid voxels:", int(fluid.sum()), "of", int(fluid.size))
    print(figure_room(geometry, scales))
    print(figure_voxels(geometry, grids, fluid))
    print(figure_mask(grids, fluid, 0.12))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
