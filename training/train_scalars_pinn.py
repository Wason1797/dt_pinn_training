"""Coupled CO2, moisture and temperature PINN on a frozen airflow backbone.

The airflow velocity and eddy viscosity come from a frozen
``training/train_rans_temperature.py`` checkpoint. The scalar network re-solves
dry CO2, water-vapour mole fraction and temperature over a 300 s horizon from a
9-sensor initial field, a spot-based occupancy source and per-window ventilation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import signal
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from training.train_rans_temperature import (
    AIRFLOW_PARAM_DIMS,
    GEOMETRY_DIR,
    MU_GATE_DIMS,
    OUTPUT_ROOT,
    QUIESCENT_DELTA,
    DistanceGrid,
    FluidMask,
    Geometry,
    Grids,
    LossBalancer,
    Scales,
    assert_patch_is_open,
    build_grids,
    dtype_for,
    eddy_viscosity,
    fluid_seeds,
    fluid_voxels,
    load_checkpoint,
    load_geometry,
    load_grids,
    plan_slice,
    reference_scales,
    resolve_device,
    sample_interior,
    sample_parameters,
    sample_patch,
    save_grids,
    show_image,
    thermal_mixing_fraction,
    wall_surface_pool,
)
from training.train_rans_temperature import evaluate as evaluate_flow

HORIZON_S = 300.0
WINDOW_STARTUP_TAU = 0.02
N_MAX = 40
P_ATM_HPA = 1013.25
P_ATM_PA = 101325.0
RHO_AIR = 1.204
CP_AIR = 1005.0
C_REF_PPM = 420.0
DELTA_C_PPM = 1000.0
X_REF = 0.010
DELTA_X = 0.015
T_MIN_C = 10.0
DELTA_T_C = 30.0
D_CO2_M2_S = 1.60e-5
D_H2O_M2_S = 2.42e-5
NU_AIR = 1.51e-5
PR_LAMINAR = 0.71
PR_TURBULENT = 0.85
SC_TURBULENT = 0.70
ALPHA_M = NU_AIR / PR_LAMINAR
Q_CO2_PPM_M3_S = 5.5
Q_HEAT_W = 70.0
Q_H2O_G_H = 50.0
H_WALL_W_M2_K = 4.0
M_H2O_KG_MOL = 0.018015
R_GAS = 8.314462618
T_REF_KELVIN = 298.15
SOURCE_CO2 = Q_CO2_PPM_M3_S
SOURCE_HEAT = Q_HEAT_W / (RHO_AIR * CP_AIR)
# Q_H2O_G_H is grams per hour; 1e-3 converts to kg/s before the molar volume factor
SOURCE_H2O = (
    (Q_H2O_G_H / 3600.0 / 1000.0) / M_H2O_KG_MOL * (R_GAS * T_REF_KELVIN / P_ATM_PA)
)
GAMMA_WALL = H_WALL_W_M2_K / (RHO_AIR * CP_AIR)
GRAVITY = 9.81
C_BUOYANCY = 0.35
L_BUOYANCY = 0.5
D_OCC_MAX = 0.008
SIGMA_SPOT_XY = 0.35
SIGMA_SPOT_Z = 0.30
SIGMA_BLOB_M = 0.6
FIELD_SCALE = (DELTA_C_PPM, DELTA_X, DELTA_T_C)


def magnus_psat_hpa(temp_c: torch.Tensor) -> torch.Tensor:
    """Saturation vapour pressure (hPa) from Magnus-Tetens."""
    return 6.1094 * torch.exp((17.625 * temp_c) / (temp_c + 243.04))


def rh_to_xh2o(
    temp_c: torch.Tensor, rh_pct: torch.Tensor, p_atm_hpa: float = P_ATM_HPA
) -> torch.Tensor:
    """Relative humidity (%) -> water-vapour mole fraction."""
    return (rh_pct / 100.0) * magnus_psat_hpa(temp_c) / float(p_atm_hpa)


def rh_percent(
    temp_c: torch.Tensor, x_h2o: torch.Tensor, p_atm_hpa: float = P_ATM_HPA
) -> torch.Tensor:
    """Water-vapour mole fraction -> relative humidity (%), unclamped."""
    return 100.0 * x_h2o * float(p_atm_hpa) / magnus_psat_hpa(temp_c)


def xh2o_to_rh(
    temp_c: torch.Tensor, x_h2o: torch.Tensor, p_atm_hpa: float = P_ATM_HPA
) -> torch.Tensor:
    """Relative humidity (%), clamped to the physical range [0, 100]."""
    return rh_percent(temp_c, x_h2o, p_atm_hpa).clamp(0.0, 100.0)


def virtual_temp_kelvin(temp_c: torch.Tensor, x_h2o: torch.Tensor) -> torch.Tensor:
    """Virtual temperature (K) from temperature (C) and moisture mole fraction."""
    return (temp_c + 273.15) * (1.0 + 0.378 * x_h2o)


def co2_dry_from_wet(co2_wet: torch.Tensor, x_h2o: torch.Tensor) -> torch.Tensor:
    """Wet CO2 mole fraction (ppm) -> dry-air CO2 mole fraction (ppm)."""
    return co2_wet / (1.0 - x_h2o)


def co2_wet_from_dry(co2_dry: torch.Tensor, x_h2o: torch.Tensor) -> torch.Tensor:
    """Dry-air CO2 mole fraction (ppm) -> wet CO2 mole fraction (ppm)."""
    return co2_dry * (1.0 - x_h2o)


SPOT_Z_M = 1.2


def spot_coords_m() -> np.ndarray:
    """40 fixed seating/standing spots (x, y, z) metres, row-major in y then x.

    Measured on the 192x128x64 and 96x64x32 grids: all 40 are in fluid and the
    minimum wall-mask distance is 0.7446 m / 0.7342 m (>= 0.45 m).
    """
    xs = np.linspace(1.5, 13.5, 8)
    ys = np.linspace(1.5, 7.5, 5)
    return np.array([[x, y, SPOT_Z_M] for y in ys for x in xs], dtype=np.float64)


class OccupancySpotField(nn.Module):
    """Static 40-spot occupant source field with exact fluid-volume normalisation.

    ``grid`` and ``fluid`` are the *physical* ``(nx, ny, nz)`` domain grid and the
    boolean fluid mask returned by ``fluid_voxels`` -- not the transposed buffer
    inside ``FluidMask``. Each spot's Gaussian integrates to 1 m^3 over the fluid
    voxels, so ``density(x, mask).sum() * cell_volume == number of active spots``.
    """

    def __init__(
        self,
        spots_m: np.ndarray,
        grid: DistanceGrid,
        fluid: np.ndarray,
        sigma_xy: float = SIGMA_SPOT_XY,
        sigma_z: float = SIGMA_SPOT_Z,
    ) -> None:
        super().__init__()
        spots = np.asarray(spots_m, dtype=np.float64)
        if spots.shape != (N_MAX, 3):
            raise ValueError(f"Expected ({N_MAX}, 3) spots, got {spots.shape}")
        voxels = np.argwhere(fluid)
        if len(voxels) == 0:
            raise ValueError("fluid mask is empty; cannot normalise spots")
        centres = np.asarray(grid.origin, dtype=np.float64) + voxels * np.asarray(
            grid.spacing, dtype=np.float64
        )
        cell_vol = float(np.prod(grid.spacing))
        diff = centres[:, None, :] - spots[None, :, :]
        kernels = np.exp(
            -0.5 * (diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2) / sigma_xy**2
            - 0.5 * diff[:, :, 2] ** 2 / sigma_z**2
        )
        norm_volumes = kernels.sum(axis=0) * cell_vol
        if np.any(norm_volumes <= 0.0):
            bad = np.where(norm_volumes <= 0.0)[0].tolist()
            raise ValueError(f"spots {bad} have no support on the fluid grid")
        self.register_buffer("spots", torch.as_tensor(spots, dtype=torch.float32))
        self.register_buffer(
            "inv_norm_vol", torch.as_tensor(1.0 / norm_volumes, dtype=torch.float32)
        )
        self.inv_2sig_xy2 = 0.5 / sigma_xy**2
        self.inv_2sig_z2 = 0.5 / sigma_z**2

    def density(
        self, coords_m: torch.Tensor, active_mask: torch.Tensor
    ) -> torch.Tensor:
        """(N, 3) metres + (N, 40) {0,1} mask -> (N, 1) density in m^-3."""
        dtype, device = coords_m.dtype, coords_m.device
        diff = coords_m.unsqueeze(1) - self.spots.to(
            device=device, dtype=dtype
        ).unsqueeze(0)
        g = torch.exp(
            -(diff[..., 0] ** 2 + diff[..., 1] ** 2) * self.inv_2sig_xy2
            - (diff[..., 2] ** 2) * self.inv_2sig_z2
        )
        weights = self.inv_norm_vol.to(device=device, dtype=dtype).unsqueeze(0)
        return (g * weights * active_mask.to(device=device, dtype=dtype)).sum(
            dim=1, keepdim=True
        )


def magnus_psat_hpa_np(temp_c: np.ndarray) -> np.ndarray:
    """NumPy Magnus-Tetens saturation pressure (hPa) for preprocessing."""
    return 6.1094 * np.exp(17.625 * np.asarray(temp_c) / (np.asarray(temp_c) + 243.04))


def rh_to_xh2o_np(
    temp_c: np.ndarray, rh_pct: np.ndarray, p_atm_hpa: float = P_ATM_HPA
) -> np.ndarray:
    """NumPy relative humidity (%) -> water-vapour mole fraction."""
    return (np.asarray(rh_pct) / 100.0) * magnus_psat_hpa_np(temp_c) / float(p_atm_hpa)


def xh2o_to_rh_np(
    temp_c: np.ndarray, x_h2o: np.ndarray, p_atm_hpa: float = P_ATM_HPA
) -> np.ndarray:
    """NumPy water-vapour mole fraction -> relative humidity (%), unclamped."""
    return 100.0 * np.asarray(x_h2o) * float(p_atm_hpa) / magnus_psat_hpa_np(temp_c)


SENSOR_NAMES: tuple[str, ...] = (
    "probe_0",
    "probe_window_1",
    "probe_window_2",
    "probe_window_3",
    "probe_window_4",
    "probe_window_5",
    "probe_window_6",
    "probe_door_1",
    "probe_door_2",
)

SENSOR_COORDS_M = np.array(
    [
        [7.793481759727001, 4.57114402204752, 2.801103992462158],
        [4.411554574966431, 8.136043357849122, 2.801103992462158],
        [5.095104217529297, 8.136043357849122, 2.801103992462158],
        [7.793326139450073, 8.136043357849122, 2.801103992462158],
        [9.807997703552246, 8.136043357849122, 2.801103992462158],
        [10.49874210357666, 8.136043357849122, 2.801103992462158],
        [13.1969633102417, 8.136043357849122, 2.801103992462158],
        [2.1228020191192627, 0.7945998430252075, 2.801103992462158],
        [12.851351261138916, 0.7945998430252075, 2.801103992462158],
    ],
    dtype=np.float64,
)

ANCHOR_COORDS_M = np.array(
    [
        [x, y, z]
        for (y, z) in (
            (1.5, 0.35),
            (1.5, 2.75),
            (7.5, 0.35),
            (7.5, 2.75),
            (4.5, 1.55),
        )
        for x in np.linspace(2.0, 14.0, 5)
    ],
    dtype=np.float64,
)

RIDGE_LAMBDA = 1e-6
BASIS_WINDOW_WIDTH_M = 0.6


@dataclass(frozen=True)
class InitialFieldBasis:
    """The 12-term analytical t=0 family Phi_0 (12 coefficients per field)."""

    centre: np.ndarray
    l_ref: float
    x_win_m: np.ndarray
    y_win_m: float
    y_door_m: float
    z_min_m: float
    z_max_m: float
    z_win_m: float
    l_x_m: float = BASIS_WINDOW_WIDTH_M

    @classmethod
    def from_geometry(cls, geometry: Geometry, scales: Scales) -> InitialFieldBasis:
        x_win = np.array(
            [float(patch.centre[0]) for patch in geometry.inlets], dtype=np.float64
        )
        if len(x_win) != 6:
            raise ValueError(f"expected 6 inlets, got {len(x_win)}")
        planes = [float(patch.plane) for patch in geometry.inlets]
        if max(planes) - min(planes) > 1e-6:
            raise ValueError("inlet planes are not coplanar")
        if len(geometry.doors) != 2:
            raise ValueError(f"expected 2 doors, got {len(geometry.doors)}")
        bounds = geometry.bounds
        return cls(
            centre=np.asarray(scales.centre, dtype=np.float64),
            l_ref=float(scales.l_ref),
            x_win_m=x_win,
            y_win_m=float(planes[0]),
            y_door_m=float(geometry.doors[0].plane),
            z_min_m=float(bounds[4]),
            z_max_m=float(bounds[5]),
            z_win_m=float(np.mean([patch.centre[2] for patch in geometry.inlets])),
        )


def basis_matrix_np(points_m: np.ndarray, basis: InitialFieldBasis) -> np.ndarray:
    """(N, 3) physical metres -> (N, 12) Phi_0 basis columns, in documented order."""
    pts = np.asarray(points_m, dtype=np.float64).reshape(-1, 3)
    x_t = (pts[:, 0] - basis.centre[0]) / basis.l_ref
    y_t = (pts[:, 1] - basis.centre[1]) / basis.l_ref
    z_t = (pts[:, 2] - basis.centre[2]) / basis.l_ref
    y_win_t = (basis.y_win_m - basis.centre[1]) / basis.l_ref
    y_door_t = (basis.y_door_m - basis.centre[1]) / basis.l_ref
    ly_t = y_win_t - y_door_t
    l_mix_t = 0.4 * ly_t
    lx_t = basis.l_x_m / basis.l_ref
    height = basis.z_max_m - basis.z_min_m
    z_off = (basis.centre[2] - basis.z_min_m) / height
    l_over_h = basis.l_ref / height
    z_w = (basis.z_win_m - basis.z_min_m) / height
    yd = y_win_t - y_t
    phi_y = 0.5 * (1.0 - np.cos(np.pi * yd / ly_t))
    cols = [np.ones_like(x_t), x_t]
    for xw in basis.x_win_m:
        xw_t = (float(xw) - basis.centre[0]) / basis.l_ref
        cols.append(np.exp(-0.5 * ((x_t - xw_t) / lx_t) ** 2) * np.exp(-yd / l_mix_t))
    cols.append(phi_y)
    cols.append(phi_y * x_t)
    cols.append(np.sin(np.pi * yd / ly_t))
    cols.append(np.cos(np.pi * z_w) - np.cos(np.pi * (z_off + l_over_h * z_t)))
    return np.stack(cols, axis=1)


def _basis_columns_torch(
    x_tilde: torch.Tensor, basis: InitialFieldBasis
) -> torch.Tensor:
    """(N, 3) dimensionless coordinates -> (N, 12) differentiable basis columns."""
    y_win_t = (basis.y_win_m - basis.centre[1]) / basis.l_ref
    y_door_t = (basis.y_door_m - basis.centre[1]) / basis.l_ref
    ly_t = y_win_t - y_door_t
    l_mix_t = 0.4 * ly_t
    lx_t = basis.l_x_m / basis.l_ref
    height = basis.z_max_m - basis.z_min_m
    z_off = (basis.centre[2] - basis.z_min_m) / height
    l_over_h = basis.l_ref / height
    z_w = (basis.z_win_m - basis.z_min_m) / height
    x = x_tilde[:, 0:1]
    z = x_tilde[:, 2:3]
    yd = y_win_t - x_tilde[:, 1:2]
    phi_y = 0.5 * (1.0 - torch.cos(math.pi * yd / ly_t))
    cols = [torch.ones_like(x), x]
    for xw in basis.x_win_m:
        xw_t = (float(xw) - basis.centre[0]) / basis.l_ref
        cols.append(
            torch.exp(-0.5 * ((x - xw_t) / lx_t) ** 2) * torch.exp(-yd / l_mix_t)
        )
    cols.append(phi_y)
    cols.append(phi_y * x)
    cols.append(torch.sin(math.pi * yd / ly_t))
    cols.append(math.cos(math.pi * z_w) - torch.cos(math.pi * (z_off + l_over_h * z)))
    return torch.cat(cols, dim=1)


def evaluate_initial_field(
    x_tilde: torch.Tensor,
    coefficients: torch.Tensor,
    basis: InitialFieldBasis,
    blob_centres_m: torch.Tensor | None = None,
    blob_amplitudes: torch.Tensor | None = None,
    blob_sigma_m: float = SIGMA_BLOB_M,
) -> torch.Tensor:
    """(N, 3) coordinates -> (N, 3) physical [C_dry ppm, x_H2O, T C] initial field.

    ``coefficients`` is (3, 12); when ``blob_centres_m`` (K, 3, metres) and
    ``blob_amplitudes`` (3, K) are given, smooth 3-D Gaussian blobs are added.
    """
    dtype, device = x_tilde.dtype, x_tilde.device
    cols = _basis_columns_torch(x_tilde, basis)
    values = torch.einsum(
        "nc,fc->nf", cols, coefficients.to(device=device, dtype=dtype)
    )
    if blob_centres_m is not None and blob_amplitudes is not None:
        centre = torch.as_tensor(basis.centre, dtype=dtype, device=device)
        coords_m = x_tilde * float(basis.l_ref) + centre
        amplitudes = blob_amplitudes.to(device=device, dtype=dtype)
        for k in range(blob_centres_m.shape[0]):
            centre_k = blob_centres_m[k].to(device=device, dtype=dtype)
            exponent = (
                -0.5
                * ((coords_m - centre_k) ** 2).sum(dim=1, keepdim=True)
                / blob_sigma_m**2
            )
            values = values + torch.exp(exponent) * amplitudes[:, k].unsqueeze(0)
    return values


class ModuleAReconstructor:
    """Fit the 12-term Phi_0 family to M station readings by ridge regression.

    M readings give M equations for twelve coefficients; the ridge term selects the
    minimum-norm interpolant when M < 12 and a smoothed fit when M > 12. The sensor layout
    is arbitrary (M >= 1): add breathing-height probes and the fit recovers the vertical
    stratification coefficient alpha_z the nine ceiling probes cannot see at t = 0.
    """

    def __init__(
        self,
        basis: InitialFieldBasis,
        sensor_coords_m: np.ndarray = SENSOR_COORDS_M,
        sensor_names: Sequence[str] | None = None,
    ) -> None:
        self.basis = basis
        self.sensor_coords_m = np.asarray(sensor_coords_m, dtype=np.float64)
        if self.sensor_coords_m.ndim != 2 or self.sensor_coords_m.shape[1] != 3:
            raise ValueError(
                f"sensor_coords_m must be (M, 3), got {self.sensor_coords_m.shape}"
            )
        if self.sensor_coords_m.shape[0] < 1:
            raise ValueError("sensor_coords_m needs at least one sensor")
        if sensor_names is not None:
            names = tuple(str(name) for name in sensor_names)
            if len(names) != self.sensor_coords_m.shape[0]:
                raise ValueError(
                    f"expected {self.sensor_coords_m.shape[0]} sensor_names, got {len(names)}"
                )
            self.sensor_names: tuple[str, ...] = names
        elif self.sensor_coords_m.shape[0] == len(SENSOR_NAMES):
            self.sensor_names = SENSOR_NAMES
        else:
            self.sensor_names = tuple(
                f"probe_{i}" for i in range(self.sensor_coords_m.shape[0])
            )
        self._a = basis_matrix_np(self.sensor_coords_m, basis)
        gram = self._a.T @ self._a
        lam = RIDGE_LAMBDA * float(np.trace(gram)) / gram.shape[0]
        self._solver = gram + lam * np.eye(gram.shape[0])

    def _solve(self, targets: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
        """(M, 3) targets -> (3, 12) coefficients; optional (M,) or (M, 3) inverse variances."""
        if weights is None:
            return np.linalg.solve(self._solver, self._a.T @ targets).T
        w = np.asarray(weights, dtype=np.float64)
        if w.ndim == 1:
            w = np.repeat(w[:, None], 3, axis=1)
        if w.shape != targets.shape:
            raise ValueError(
                f"weights must be (M,) or (M, 3) matching {targets.shape}, got {w.shape}"
            )
        if np.any(w <= 0.0):
            raise ValueError("weights must be positive inverse variances")
        theta = np.empty((self._a.shape[1], 3), dtype=np.float64)
        for field in range(3):
            # unit-mean per field, so a field's weight scale cannot bias the ridge term
            wf = w[:, field] / float(w[:, field].mean())
            weighted = self._a * wf[:, None]
            gram = self._a.T @ weighted
            lam = RIDGE_LAMBDA * float(np.trace(gram)) / gram.shape[0]
            theta[:, field] = np.linalg.solve(
                gram + lam * np.eye(gram.shape[0]), weighted.T @ targets[:, field]
            )
        return theta.T

    def fit_arrays(
        self,
        co2_wet_ppm: np.ndarray,
        temp_c: np.ndarray,
        rh_pct: np.ndarray,
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        co2 = np.asarray(co2_wet_ppm, dtype=np.float64)
        temp = np.asarray(temp_c, dtype=np.float64)
        rh = np.asarray(rh_pct, dtype=np.float64)
        expected = self.sensor_coords_m.shape[0]
        if not (len(co2) == len(temp) == len(rh) == expected):
            raise ValueError(
                f"expected {expected} readings per field, got "
                f"{(len(co2), len(temp), len(rh))}"
            )
        x_h2o = rh_to_xh2o_np(temp, rh)
        co2_dry = co2 / (1.0 - x_h2o)
        targets = np.stack([co2_dry, x_h2o, temp], axis=1)  # (M, 3)
        return self._solve(targets, weights)

    def fit(
        self,
        readings: Mapping[str, Mapping[str, float]],
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        rows = [readings[name] for name in self.sensor_names]
        return self.fit_arrays(
            np.array([row["co2_ppm"] for row in rows], dtype=np.float64),
            np.array([row["temp_c"] for row in rows], dtype=np.float64),
            np.array([row["rh_pct"] for row in rows], dtype=np.float64),
            weights=weights,
        )

    def evaluate(
        self, coefficients: np.ndarray, query_coords_m: np.ndarray
    ) -> np.ndarray:
        basis_rows = basis_matrix_np(query_coords_m, self.basis)
        return basis_rows @ np.asarray(coefficients, dtype=np.float64).T

    def reconstruct(
        self,
        readings: Mapping[str, Mapping[str, float]],
        query_coords_m: np.ndarray,
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        return self.evaluate(self.fit(readings, weights=weights), query_coords_m)


def filter_sensor_outliers(values: np.ndarray, z_thresh: float = 3.5) -> np.ndarray:
    """(M, F) raw sensor readings -> (M, F) boolean inlier mask.

    Tukey IQR fence (1.5 IQR) intersected with a MAD Z-score (|z| <= z_thresh, 1.4826
    scaling). A column with zero spread has no outliers by this test and stays all-True.
    """
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"values must be (M, F), got {array.shape}")
    q1, q3 = np.percentile(array, [25.0, 75.0], axis=0)
    iqr = q3 - q1
    spread = np.where(iqr > 0.0, 1.5 * iqr, np.inf)
    tukey = (array >= q1 - spread) & (array <= q3 + spread)
    median = np.median(array, axis=0)
    mad = np.median(np.abs(array - median), axis=0)
    scale = np.where(mad > 0.0, 1.4826 * mad, np.inf)
    z = np.abs(array - median) / scale
    return tukey & (z <= float(z_thresh))


SCENARIO_CO2_WET_PPM_RANGE = (400.0, 2000.0)
SCENARIO_RH_PCT_RANGE = (25.0, 80.0)
SCENARIO_TEMP_C_RANGE = (16.0, 30.0)
# per field: (beta1_abs, w_abs, alpha0_abs, alpha1_abs, alpha2_abs, az_abs)
SCENARIO_PERTURBATION_RANGES = (
    (25.0, 35.0, 15.0, 15.0, 15.0, 30.0),
    (5e-4, 4e-4, 3e-4, 3e-4, 3e-4, 4e-4),
    (0.5, 0.8, 0.4, 0.4, 0.4, 1.0),
)


def sample_scenario_coefficients(rng: np.random.Generator, count: int) -> np.ndarray:
    """(count, 3, 12) physical Phi_0 coefficients across the indoor envelope.

    Wet CO2 400..2000 ppm, RH 25..80 %, temperature 16..30 C; x_H2O is derived from
    temperature and RH with the Magnus relation, and C_dry = C_wet / (1 - x_H2O).
    Column order per field: beta0, beta1, w_1..w_6, alpha0, alpha1, alpha2, alpha_z.
    """
    out = np.zeros((count, 3, 12), dtype=np.float64)
    t_mean = rng.uniform(*SCENARIO_TEMP_C_RANGE, count)
    rh_mean = rng.uniform(*SCENARIO_RH_PCT_RANGE, count)
    x_mean = rh_to_xh2o_np(t_mean, rh_mean)
    c_wet_mean = rng.uniform(*SCENARIO_CO2_WET_PPM_RANGE, count)
    c_dry_mean = c_wet_mean / (1.0 - x_mean)
    means = (c_dry_mean, x_mean, t_mean)
    for field, (b1, w, a0, a1, a2, az) in enumerate(SCENARIO_PERTURBATION_RANGES):
        out[:, field, 0] = means[field]
        out[:, field, 1] = rng.uniform(-b1, b1, count)
        out[:, field, 2:8] = rng.uniform(-w, w, (count, 6))
        out[:, field, 8] = rng.uniform(-a0, a0, count)
        out[:, field, 9] = rng.uniform(-a1, a1, count)
        out[:, field, 10] = rng.uniform(-a2, a2, count)
        out[:, field, 11] = rng.uniform(-az, az, count)
    return out


SCALAR_COND_DIM = 89
SCALAR_RFF = 48
SCALAR_WIDTH = 256
SCALAR_LAYERS = 4
SCALAR_SEED = 0
TIME_GATE_BASE_RATE = 2.0
TIME_GATE_FLOW_GAIN = 30.0
# The frozen v12 prior decays out of the late-time field after its early-transient handoff:
# g_prior(tau) = g(tau) * exp(-k_h Q* tau). 3.0 gives 0.95 g at t = 10 s (Q* = 0.5), 0.67 at
# t = 300 s for one open window (Q* = 0.133) and 0.22 at t = 300 s for a six-window flush
# (Q* = 0.5), so the prior carries the first tens of seconds and the trained branch owns the rest.
PRIOR_HANDOFF_GAIN = 3.0


def prior_time_gate(
    tau: torch.Tensor,
    q_star: torch.Tensor,
    handoff_gain: float = PRIOR_HANDOFF_GAIN,
) -> torch.Tensor:
    """(N, 1) tau, (N, 1) Q* -> (N, 1) early-transient prior gate g_prior(tau).

    ``g_prior(tau) = exp(-k_h Q* tau) - exp(-(r + k_h Q*) tau)`` with ``r = 2 + 30 Q*``.
    Exactly 0 at tau = 0 (so the hard t = 0 field is unchanged at any Q*). Differentiable in
    tau: ``scalar_field_with_prior`` leaves the gate in the tau graph, so ``d_tau`` picks up
    the prior's tau derivative by autograd — there is no analytic ``g'`` to keep in sync.
    """
    rate = TIME_GATE_BASE_RATE + TIME_GATE_FLOW_GAIN * q_star
    decay = float(handoff_gain) * q_star
    return torch.exp(-decay * tau) - torch.exp(-(rate + decay) * tau)


# The progress figure draws each field on a colour window of fixed WIDTH centred on that field's
# mean. Fixed absolute ranges (2026-12-18 P4: 380-1500 ppm, 10-35 C) are 7-8x wider than the
# flushed field (dry CO2 389-538 ppm, T 14.8-18.0 C at step 1000), so the plume used only 13 % of
# the map and the figure looked flat. A fixed width keeps iterations comparable by eye; the
# absolute level is the mean printed in the panel title.
PROGRESS_CO2_HALF_RANGE = 150.0
PROGRESS_RH_HALF_RANGE = 10.0
PROGRESS_TEMP_HALF_RANGE = 2.5


VENT_PRIOR_N_F = 128
VENT_PRIOR_HEAD_WIDTH = 128


class FrozenVentilationPrior(nn.Module):
    """The frozen v12 thermal mixing fraction ``m_v12(x_tilde)``, detached.

    Holds the v12 Fourier lift and the decoupled six-channel ``temperature`` head copied from
    the frozen flow model. ``has_prior`` is a bool buffer: an unattached model answers zeros,
    so the prior contributes exactly nothing until ``attach_flow_prior`` fills it.

    m = q_gate(mu) * (1 - prod_k (1 - mu_gate_k * sigmoid(z_k))) in [0, 1], the same
    ``thermal_mixing_fraction`` the v12 flow uses; a shut window (mu_k = 0) contributes 0 and
    a shut room sits at m = 0.
    """

    def __init__(
        self, n_f: int = VENT_PRIOR_N_F, head_width: int = VENT_PRIOR_HEAD_WIDTH
    ):
        super().__init__()
        self.n_f = int(n_f)
        self.head_width = int(head_width)
        self.register_buffer(
            "frequencies", torch.zeros((3, self.n_f), dtype=torch.float32)
        )
        self.temperature = nn.Sequential(
            nn.Linear(
                2 * self.n_f + AIRFLOW_PARAM_DIMS + 2 + MU_GATE_DIMS, self.head_width
            ),
            nn.SiLU(),
            nn.Linear(self.head_width, self.head_width),
            nn.SiLU(),
            nn.Linear(self.head_width, MU_GATE_DIMS),
        )
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.register_buffer("has_prior", torch.zeros(1, dtype=torch.bool))

    def _mixing_fraction(
        self,
        x_tilde: torch.Tensor,
        mu: torch.Tensor,
        mu_gate: torch.Tensor,
        q_gate: torch.Tensor,
        theta_in: torch.Tensor,
        theta_room: torch.Tensor,
    ) -> torch.Tensor:
        angle = 2.0 * math.pi * (x_tilde @ self.frequencies.to(dtype=x_tilde.dtype))
        encoded = torch.cat([torch.sin(angle), torch.cos(angle), mu], dim=-1)
        thermal_input = torch.cat([encoded, theta_in, theta_room, mu_gate], dim=-1)
        logits = self.temperature(thermal_input)
        return thermal_mixing_fraction(logits, mu_gate, q_gate)

    def query(
        self,
        x_tilde: torch.Tensor,
        mu: torch.Tensor,
        theta_in: torch.Tensor,
        theta_room: torch.Tensor,
        order: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """(N, 1) mixing fraction and its detached spatial derivatives.

        order 0 -> (m, None, None); 1 -> (m, grad_m (N, 3), None);
        2 -> (m, grad_m (N, 3), hess_diag_m (N, 3)). All returns are detached.
        ``theta_in``/``theta_room`` are clamped to [0, 1] (= the v12 10-40 C box).
        """
        dtype, device = x_tilde.dtype, x_tilde.device
        n = x_tilde.shape[0]
        if not bool(self.has_prior.item()):
            zeros = torch.zeros((n, 1), dtype=dtype, device=device)
            if order == 0:
                return zeros, None, None
            grad = torch.zeros((n, 3), dtype=dtype, device=device)
            if order == 1:
                return zeros, grad, None
            return zeros, grad, torch.zeros((n, 3), dtype=dtype, device=device)
        mu = mu.to(device=device, dtype=dtype)
        theta_in = theta_in.to(device=device, dtype=dtype).clamp(0.0, 1.0)
        theta_room = theta_room.to(device=device, dtype=dtype).clamp(0.0, 1.0)
        mu_gate = torch.tanh(mu / float(QUIESCENT_DELTA))
        q_gate = torch.tanh(mu.sum(dim=1, keepdim=True) / float(QUIESCENT_DELTA))
        if order == 0:
            with torch.no_grad():
                m = self._mixing_fraction(
                    x_tilde.detach(), mu, mu_gate, q_gate, theta_in, theta_room
                )
            return m.detach(), None, None
        with torch.enable_grad():
            x_leaf = x_tilde.detach().clone().requires_grad_(True)
            m = self._mixing_fraction(x_leaf, mu, mu_gate, q_gate, theta_in, theta_room)
            grad_m = torch.autograd.grad(
                m.sum(), x_leaf, create_graph=order >= 2, retain_graph=order >= 2
            )[0]
            if order == 1:
                return m.detach(), grad_m.detach(), None
            # torch.cat, not torch.stack: each slice is (N, 1), so stack(dim=1) would give
            # (N, 3, 1) and break the (N, 3) contract the assembly and the tests rely on.
            hess = torch.cat(
                [
                    torch.autograd.grad(
                        grad_m[:, axis].sum(),
                        x_leaf,
                        create_graph=False,
                        retain_graph=True,
                    )[0][:, axis : axis + 1]
                    for axis in range(3)
                ],
                dim=1,
            )
        return m.detach(), grad_m.detach(), hess.detach()


class ConditionedScalarsRFFMLP(nn.Module):
    """Modified MLP with anisotropic RFF and three hard-constrained scalar heads.

    Input width 186 = 2 * 48 RFF + 1 time + 89 conditioning features. Outputs physical
    [C_dry ppm, x_H2O, T C]; the time gate ``1 - exp(-(2 + 30 * Q*) * tau)`` makes the
    output identically ``phi0`` at tau=0 and opens at the room's flush rate when windows
    are open (rate 2 in a shut room, 17.0 at Q* = 0.5, matching 300 s / (V/Q_in) = 16.7).
    The skip gate is ``sigmoid`` so it interpolates inside [u_gate, v_gate].
    ``vent_prior`` is the frozen v12 ventilation prior; ``attach_flow_prior`` fills it and
    ``forward`` stays prior-free (the prior is added by ``scalar_field_with_prior``).
    """

    def __init__(
        self,
        cond_dim: int = SCALAR_COND_DIM,
        n_rff: int = SCALAR_RFF,
        width: int = SCALAR_WIDTH,
        layers: int = SCALAR_LAYERS,
        seed: int = SCALAR_SEED,
        vent_prior_n_f: int = VENT_PRIOR_N_F,
        vent_prior_head_width: int = VENT_PRIOR_HEAD_WIDTH,
    ) -> None:
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.vent_prior = FrozenVentilationPrior(
            n_f=vent_prior_n_f, head_width=vent_prior_head_width
        )
        self.n_rff = int(n_rff)
        self.width = int(width)
        self.layers = int(layers)
        gen = torch.Generator().manual_seed(int(seed))
        stds = torch.tensor([[1.5], [1.5], [0.5]], dtype=torch.float32)
        self.register_buffer(
            "frequencies", torch.randn((3, self.n_rff), generator=gen) * stds
        )
        self.register_buffer(
            "phi_scale", torch.tensor(FIELD_SCALE, dtype=torch.float32)
        )
        self.in_dim = 2 * self.n_rff + 1 + self.cond_dim
        self.u_proj = nn.Linear(self.in_dim, self.width)
        self.v_proj = nn.Linear(self.in_dim, self.width)
        self.first = nn.Linear(self.in_dim, self.width)
        self.gates = nn.ModuleList(
            nn.Linear(self.width, self.width) for _ in range(self.layers - 1)
        )
        self.head_co2 = nn.Sequential(
            nn.Linear(self.width, 64), nn.SiLU(), nn.Linear(64, 1)
        )
        self.head_h2o = nn.Sequential(
            nn.Linear(self.width, 64), nn.SiLU(), nn.Linear(64, 1)
        )
        self.head_temp = nn.Sequential(
            nn.Linear(self.width, 64), nn.SiLU(), nn.Linear(64, 1)
        )

    def forward(
        self,
        x_tilde: torch.Tensor,
        tau_tilde: torch.Tensor,
        cond: torch.Tensor,
        phi0_phys: torch.Tensor,
    ) -> torch.Tensor:
        """(N,3) coords, (N,1) time in [0,1], (N,89) cond, (N,3) physical phi0 -> (N,3)."""
        if cond.shape[-1] != self.cond_dim:
            raise ValueError(
                f"conditioning must have {self.cond_dim} columns, got {cond.shape[-1]}"
            )
        angle = 2.0 * math.pi * (x_tilde @ self.frequencies.to(dtype=x_tilde.dtype))
        z_in = torch.cat(
            [
                torch.sin(angle),
                torch.cos(angle),
                tau_tilde.to(dtype=x_tilde.dtype),
                cond,
            ],
            dim=-1,
        )
        u_gate = F.silu(self.u_proj(z_in))
        v_gate = F.silu(self.v_proj(z_in))
        h = F.silu(self.first(z_in))
        for gate_layer in self.gates:
            g = torch.sigmoid(gate_layer(h))
            h = (1.0 - g) * u_gate + g * v_gate
        delta_net = torch.cat(
            [self.head_co2(h), self.head_h2o(h), self.head_temp(h)], dim=-1
        )
        q_star = cond[:, 7:8].to(dtype=x_tilde.dtype).clamp(min=0.0)
        decay_rate = TIME_GATE_BASE_RATE + TIME_GATE_FLOW_GAIN * q_star
        time_gate = 1.0 - torch.exp(-decay_rate * tau_tilde.to(dtype=x_tilde.dtype))
        scale = self.phi_scale.to(device=x_tilde.device, dtype=x_tilde.dtype)
        return phi0_phys + time_gate * scale * delta_net

    def attach_flow_prior(self, flow_model: nn.Module, flow_arch: str) -> bool:
        """Copy the frozen v12 temperature head into ``self.vent_prior``.

        Only ``fourier_mlp_v12_steady_msrff`` carries the decoupled six-channel thermal head.
        Derived dimensions come from the flow model itself, so a tiny test flow works too.
        The three trainable heads are zero-initialised so step 0 starts on ``phi0 + prior``
        instead of on a random residual on top of it.
        """
        if flow_arch != "fourier_mlp_v12_steady_msrff" or not hasattr(
            flow_model, "temperature"
        ):
            return False
        prior = FrozenVentilationPrior(
            n_f=int(flow_model.frequencies.shape[1]),
            head_width=int(flow_model.temperature[0].out_features),
        ).to(device=self.frequencies.device, dtype=self.frequencies.dtype)
        with torch.no_grad():
            prior.frequencies.copy_(flow_model.frequencies)
        prior.temperature.load_state_dict(flow_model.temperature.state_dict())
        for parameter in prior.parameters():
            parameter.requires_grad_(False)
        prior.has_prior.fill_(True)
        self.vent_prior = prior
        with torch.no_grad():
            for head in (self.head_co2, self.head_h2o, self.head_temp):
                last = head[-1]
                if isinstance(last, nn.Linear):
                    nn.init.zeros_(last.weight)
                    nn.init.zeros_(last.bias)
        return True


ANCHOR_TOP_INDEX = np.where(ANCHOR_COORDS_M[:, 2] > 2.5)[0]
ANCHOR_BOTTOM_INDEX = np.where(ANCHOR_COORDS_M[:, 2] < 0.5)[0]


def build_conditioning_vectors(
    n_people: torch.Tensor,
    window_mus: torch.Tensor,
    c_amb_ppm: torch.Tensor,
    t_in_c: torch.Tensor,
    x_in: torch.Tensor,
    phi0_anchors_phys: torch.Tensor,
    window_areas_m2: torch.Tensor,
) -> torch.Tensor:
    """(B,) tensors + (B, 25, 3) anchor fields -> (B, 89) conditioning.

    Column map: 0 N/40; 1..6 mu; 7 Q*; 8 mean(mu); 9 C_in_eff*; 10 x_in_eff*;
    11 T_in_eff*; 12 (Tv_top-Tv_bot)/10; 13 (mean Tv-293.15)/15; 14..38 C_anchor*;
    39..63 x_anchor*; 64..88 T_anchor*. Columns 9-11 blend the anchor-mean initial
    state towards the outdoor value by q_gate = tanh(sum(mu) / QUIESCENT_DELTA),
    so a room with every window shut cannot see any outdoor air.
    """
    dtype = phi0_anchors_phys.dtype
    device = phi0_anchors_phys.device
    n_people = n_people.to(device=device, dtype=dtype)
    window_mus = window_mus.to(device=device, dtype=dtype)
    c_amb_ppm = c_amb_ppm.to(device=device, dtype=dtype)
    t_in_c = t_in_c.to(device=device, dtype=dtype)
    x_in = x_in.to(device=device, dtype=dtype)
    areas = window_areas_m2.to(device=device, dtype=dtype)
    area_fraction = areas / areas.sum()
    q_star = (window_mus * area_fraction.unsqueeze(0)).sum(dim=1)
    mean_mu = window_mus.mean(dim=1)
    q_gate = torch.tanh(window_mus.sum(dim=1) / float(QUIESCENT_DELTA))
    c_mean = phi0_anchors_phys[..., 0].mean(dim=1)
    x_mean = phi0_anchors_phys[..., 1].mean(dim=1)
    t_mean = phi0_anchors_phys[..., 2].mean(dim=1)
    c_in_eff = c_mean + q_gate * (c_amb_ppm - c_mean)
    x_in_eff = x_mean + q_gate * (x_in - x_mean)
    t_in_eff = t_mean + q_gate * (t_in_c - t_mean)
    tv = virtual_temp_kelvin(
        phi0_anchors_phys[..., 2], phi0_anchors_phys[..., 1]
    )  # (B, 25), K
    top = tv[:, torch.as_tensor(ANCHOR_TOP_INDEX, device=device)].mean(dim=1)
    bottom = tv[:, torch.as_tensor(ANCHOR_BOTTOM_INDEX, device=device)].mean(dim=1)
    strat = (top - bottom) / 10.0
    mean_tv = (tv.mean(dim=1) - 293.15) / 15.0
    anchor_c = (phi0_anchors_phys[..., 0] - C_REF_PPM) / DELTA_C_PPM
    anchor_x = (phi0_anchors_phys[..., 1] - X_REF) / DELTA_X
    anchor_t = (phi0_anchors_phys[..., 2] - T_MIN_C) / DELTA_T_C
    return torch.cat(
        [
            (n_people / float(N_MAX)).unsqueeze(1),
            window_mus,
            q_star.unsqueeze(1),
            mean_mu.unsqueeze(1),
            ((c_in_eff - C_REF_PPM) / DELTA_C_PPM).unsqueeze(1),
            ((x_in_eff - X_REF) / DELTA_X).unsqueeze(1),
            ((t_in_eff - T_MIN_C) / DELTA_T_C).unsqueeze(1),
            strat.unsqueeze(1),
            mean_tv.unsqueeze(1),
            anchor_c,
            anchor_x,
            anchor_t,
        ],
        dim=1,
    )


def file_sha256(path: Path) -> str:
    """SHA-256 of a checkpoint file, to tie a scalar model to its flow backbone."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scales_from_payload(payload: Mapping[str, object]) -> Scales:
    """Rebuild the flow run's Scales from a train_rans_temperature checkpoint."""
    saved = payload["scales"]
    if not isinstance(saved, Mapping):
        raise TypeError("checkpoint has no scales block")
    return Scales(
        centre=np.asarray(saved["centre"], dtype=np.float64),
        l_ref=float(saved["l_ref"]),
        u_ref=float(saved["u_ref"]),
        re_0=float(saved["re_0"]),
        u_max=float(saved["u_max"]),
        window_edges=tuple(float(value) for value in saved["window_edges"]),
        h_room=float(saved["h_room"]),
        delta_wall=float(saved["delta_wall"]),
        delta_frame=float(saved["delta_frame"]),
        t_min=float(saved["t_min"]),
        t_span=float(saved["t_span"]),
        ri_0=float(saved["ri_0"]),
        pr_laminar=float(saved["pr_laminar"]),
        pr_turbulent=float(saved["pr_turbulent"]),
    )


def assert_compatible_geometry(flow_scales: Scales, scalar_scales: Scales) -> None:
    """Refuse a flow checkpoint trained on a different room frame."""
    if not np.allclose(
        np.asarray(flow_scales.centre), np.asarray(scalar_scales.centre), atol=1e-6
    ):
        raise ValueError("flow and scalar checkpoints have different room centres")
    if abs(float(flow_scales.l_ref) - float(scalar_scales.l_ref)) > 1e-6:
        raise ValueError("flow and scalar checkpoints use different L_ref")


class FrozenFlowBackbone:
    """The frozen steady thermal airflow backbone (a Fourier-MLP flow checkpoint).

    The flow model is steady, so it has no time column and the scalar model alone owns
    time; the thermal inputs are clamped to the v12 [10, 40] C box in ``query``.
    """

    def __init__(self, checkpoint_path: Path | str, device: str = "cpu") -> None:
        self.path = Path(checkpoint_path)
        model, mask_module, config, payload = load_checkpoint(self.path, device=device)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self.model = model
        self.mask_module = mask_module
        self.config = config
        self.payload = payload
        self.scales = scales_from_payload(payload)
        self.device = device
        self.dtype = dtype_for(device)
        self.fingerprint = file_sha256(self.path)

    def query(
        self,
        x_tilde: torch.Tensor,
        mu: torch.Tensor,
        theta_in: torch.Tensor,
        theta_room: torch.Tensor,
        *,
        need_shear: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(N,3) x-tilde + (N,6) mu + (N,1) theta_in + (N,1) theta_room ->

        detached ``(u_flow_ms (N,3), nu_t_m2s (N,1), shear_z2 (N,1))``. The flow model is steady:
        the scalar model alone owns time.

        The thermal inputs are clamped to [0, 1] (= the v12 10-40 C training box) before the
        flow features are built, so neither the temperature head nor the buoyancy branch can
        extrapolate on a winter or summer extreme. ``need_shear=False`` skips every backward
        pass (boundary and global-conservation sites) and returns a zero shear.
        """
        dtype, device = x_tilde.dtype, x_tilde.device
        mu = mu.to(device=device, dtype=dtype)
        theta_in = theta_in.to(device=device, dtype=dtype).clamp(0.0, 1.0)
        theta_room = theta_room.to(device=device, dtype=dtype).clamp(0.0, 1.0)
        features = torch.cat([x_tilde.detach(), mu, theta_in, theta_room], dim=-1)
        if not need_shear:
            with torch.no_grad():
                field = evaluate_flow(
                    self.model,
                    self.mask_module,
                    features,
                    self.scales,
                    need_jacobian=False,
                    need_laplacian=False,
                )
                u_flow_ms = field.uvw * float(self.scales.u_ref)
                nu_t = eddy_viscosity(
                    field.uvw,
                    field.wall_distance,
                    self.scales.h_room,
                    self.scales.l_ref,
                ) * float(self.scales.u_ref * self.scales.l_ref)
            return u_flow_ms.detach(), nu_t.detach(), torch.zeros_like(nu_t)
        with torch.enable_grad():
            field = evaluate_flow(
                self.model,
                self.mask_module,
                features,
                self.scales,
                need_jacobian=True,
                need_laplacian=False,
            )
            u_flow_ms = field.uvw * float(self.scales.u_ref)
            nu_t = eddy_viscosity(
                field.uvw,
                field.wall_distance,
                self.scales.h_room,
                self.scales.l_ref,
            ) * float(self.scales.u_ref * self.scales.l_ref)
            scale_uz = float(self.scales.u_ref / self.scales.l_ref)
            du_dz = field.jacobian[:, 0, 2:3] * scale_uz
            dv_dz = field.jacobian[:, 1, 2:3] * scale_uz
            shear_z2 = du_dz**2 + dv_dz**2
        return u_flow_ms.detach(), nu_t.detach(), shear_z2.detach()

    def query_interior(
        self,
        x_tilde: torch.Tensor,
        mu: torch.Tensor,
        theta_in: torch.Tensor,
        theta_room: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Detached ``(u_flow_ms (N,3), nu_t_m2s (N,1), shear_z2 (N,1), grad_nu_t (N,3))``.

        Three first-order ``create_graph=False`` passes on ``field.coords`` (the leaf
        ``evaluate`` makes; a caller-created leaf is not an ancestor of ``field.uvw``) replace
        ``evaluate_flow(need_jacobian=True)``'s retained second-order graph and its unused
        ``grad_theta`` pass. ``grad_nu_t`` is the physical gradient d nu_t / d x in m/s.
        """
        dtype, device = x_tilde.dtype, x_tilde.device
        mu = mu.to(device=device, dtype=dtype)
        theta_in = theta_in.to(device=device, dtype=dtype).clamp(0.0, 1.0)
        theta_room = theta_room.to(device=device, dtype=dtype).clamp(0.0, 1.0)
        features = torch.cat([x_tilde.detach(), mu, theta_in, theta_room], dim=-1)
        with torch.enable_grad():
            field = evaluate_flow(
                self.model,
                self.mask_module,
                features,
                self.scales,
                need_jacobian=False,
                need_laplacian=False,
            )
            coords = field.coords
            u_flow_ms = field.uvw * float(self.scales.u_ref)
            nu_t = eddy_viscosity(
                field.uvw,
                field.wall_distance,
                self.scales.h_room,
                self.scales.l_ref,
            ) * float(self.scales.u_ref * self.scales.l_ref)
            scale_uz = float(self.scales.u_ref / self.scales.l_ref)
            du_dz = (
                torch.autograd.grad(
                    field.uvw[:, 0].sum(), coords, create_graph=False, retain_graph=True
                )[0][:, 2:3]
                * scale_uz
            )
            dv_dz = (
                torch.autograd.grad(
                    field.uvw[:, 1].sum(), coords, create_graph=False, retain_graph=True
                )[0][:, 2:3]
                * scale_uz
            )
            grad_nu_t = torch.autograd.grad(
                nu_t.sum(), coords, create_graph=False, retain_graph=False
            )[0] / float(self.scales.l_ref)
            shear_z2 = du_dz**2 + dv_dz**2
        return (
            u_flow_ms.detach(),
            nu_t.detach(),
            shear_z2.detach(),
            grad_nu_t.detach(),
        )


def d_occ(n_people: torch.Tensor) -> torch.Tensor:
    """Plume-mixing diffusivity floor (m^2/s): 0.008 * (N/40)^(1/3)."""
    return D_OCC_MAX * (n_people / float(N_MAX)).clamp(min=0.0).pow(1.0 / 3.0)


def effective_diffusivity_parallel(
    nu_t: torch.Tensor, n_people: torch.Tensor
) -> torch.Tensor:
    """(N, 3) parallel diffusivities [C, x, T] in m^2/s: molecular + turbulent + floor."""
    floor = d_occ(n_people)
    return torch.cat(
        [
            D_CO2_M2_S + nu_t / SC_TURBULENT + floor,
            D_H2O_M2_S + nu_t / SC_TURBULENT + floor,
            ALPHA_M + nu_t / PR_TURBULENT + floor,
        ],
        dim=1,
    )


def richardson_number(
    dtv_dz_physical: torch.Tensor,
    tv_bar_kelvin: torch.Tensor,
    shear_z2: torch.Tensor,
) -> torch.Tensor:
    """Gradient Richardson number: (g/Tv)(dTv/dz) / ((du/dz)^2+(dv/dz)^2+1e-4)."""
    return (GRAVITY / tv_bar_kelvin) * dtv_dz_physical / (shear_z2 + 1e-4)


def damping_factor(ri: torch.Tensor, coupling: float = 1.0) -> torch.Tensor:
    """Vertical diffusivity factor D_z/D_par = 1 / (1 + 5 * coupling * max(0, Ri))."""
    return 1.0 / (1.0 + 5.0 * float(coupling) * torch.clamp(ri, min=0.0))


def buoyancy_velocity(
    temp_c: torch.Tensor,
    x_h2o: torch.Tensor,
    tv_mean_kelvin: torch.Tensor,
    coupling: float = 1.0,
) -> torch.Tensor:
    """(N, 1) vertical buoyancy speed (m/s) from one scenario's virtual-temperature excess.

    The square root is guarded at ``delta == 0`` (``torch.where`` + a ``1e-24`` clamp)
    so the zero-crossing cannot produce an infinite derivative.
    """
    tv = virtual_temp_kelvin(temp_c, x_h2o)
    delta = tv - tv_mean_kelvin
    ratio = (delta.abs() / tv_mean_kelvin).clamp(min=0.0)
    strength = torch.where(
        ratio > 0.0,
        C_BUOYANCY * torch.sqrt(GRAVITY * L_BUOYANCY * ratio.clamp(min=1e-24)),
        torch.zeros_like(ratio),
    )
    return float(coupling) * strength * torch.sign(delta)


def cdr_residual(
    dphi_dtau: torch.Tensor,
    grad_phi: torch.Tensor,
    hess_diag: torch.Tensor,
    u_total: torch.Tensor,
    d_parallel: torch.Tensor,
    d_z: torch.Tensor,
    source: torch.Tensor,
    delta_phi: float,
    l_ref: float,
    t_ref: float = HORIZON_S,
    grad_d_parallel: torch.Tensor | None = None,
    grad_d_z: torch.Tensor | None = None,
) -> torch.Tensor:
    """(N, 1) dimensionless CDR residual of Step 6.1.

    All derivative arguments are w.r.t. x_tilde (and tau_tilde for ``dphi_dtau``),
    in physical units of phi_hat. ``d_parallel``/``d_z`` are evaluated locally; the
    conservative cross term ``nabla_tilde . (D nabla_tilde phi)`` is completed by the
    optional ``grad_d_parallel`` (N, 3) and ``grad_d_z`` (N, 1), the *physical* gradients
    dD/dx in m/s (so the code multiplies by ``l_ref`` to convert to x_tilde). The local
    Richardson factor inside ``d_z`` is treated as frozen, so no second derivative of the
    flow speed is needed. The residual is normalised by the detached local advection scale
    ``max(1, (t_ref/l_ref)|u|)`` so it is O(1) at rest and in a fast jet; this is a loss
    scaling only, the operator is unchanged.
    """
    advection = (
        u_total[:, 0:1] * grad_phi[:, 0:1]
        + u_total[:, 1:2] * grad_phi[:, 1:2]
        + u_total[:, 2:3] * grad_phi[:, 2:3]
    )
    diffusion = (
        d_parallel * (hess_diag[:, 0:1] + hess_diag[:, 1:2]) + d_z * hess_diag[:, 2:3]
    )
    if grad_d_parallel is not None:
        dz_grad = grad_d_parallel[:, 2:3] if grad_d_z is None else grad_d_z
        diffusion = diffusion + float(l_ref) * (
            grad_d_parallel[:, 0:1] * grad_phi[:, 0:1]
            + grad_d_parallel[:, 1:2] * grad_phi[:, 1:2]
            + dz_grad * grad_phi[:, 2:3]
        )
    adv_scale = torch.clamp(
        (t_ref / l_ref) * u_total.norm(dim=1, keepdim=True), min=1.0
    ).detach()
    return (
        dphi_dtau
        + (t_ref / l_ref) * advection
        - (t_ref / l_ref**2) * diffusion
        - t_ref * source
    ) / (float(delta_phi) * adv_scale)


def window_scalar_residual(
    phi_hat: torch.Tensor,
    phi_in: torch.Tensor,
    normal_grad_phi: torch.Tensor,
    u_normal_in: torch.Tensor,
    d_parallel: torch.Tensor,
    delta_phi: float,
    l_ref: float,
    t_ref: float = HORIZON_S,
    tau_tilde: torch.Tensor | None = None,
) -> torch.Tensor:
    """(N, 1) self-switching Danckwerts inflow BC, normalised by inflow advection.

    ``normal_grad_phi`` is n_in . d(phi_hat)/dx_tilde. With u_normal_in = max(0, u.n_in)
    the shut-window case (u=0) collapses to the zero-flux Neumann condition. The residual
    is divided by max(1, (t_ref/l_ref) u_normal_in); when ``tau_tilde`` is given it is
    multiplied by tanh(tau_tilde / WINDOW_STARTUP_TAU), which relaxes the incompatible
    jump between the hard t=0 field and the inflow value over the first 2 % of the horizon.
    """
    adv_scale = torch.clamp((t_ref / l_ref) * u_normal_in, min=1.0).detach()
    res = (
        (t_ref / l_ref) * u_normal_in * (phi_hat - phi_in)
        - (t_ref / l_ref**2) * d_parallel * normal_grad_phi
    ) / (float(delta_phi) * adv_scale)
    if tau_tilde is not None:
        res = res * torch.tanh(tau_tilde / WINDOW_STARTUP_TAU).detach()
    return res


def neumann_residual(normal_grad_phi: torch.Tensor, delta_phi: float) -> torch.Tensor:
    """(N, 1) zero-flux condition n . grad(phi*) on walls and door outlets."""
    return normal_grad_phi / float(delta_phi)


def robin_temp_residual(
    temp_c: torch.Tensor,
    wall_temp_c: torch.Tensor,
    normal_grad_temp: torch.Tensor,
    alpha_parallel: torch.Tensor,
    delta_temp: float = DELTA_T_C,
    l_ref: float = 1.0,
    t_ref: float = HORIZON_S,
) -> torch.Tensor:
    """(N, 1) Robin wall condition for temperature; n is the outward unit normal."""
    return (
        (t_ref / l_ref**2) * alpha_parallel * normal_grad_temp
        + (t_ref / l_ref) * GAMMA_WALL * (temp_c - wall_temp_c)
    ) / float(delta_temp)


GLOBAL_CONSERVATION_SCALE_FLOOR = 1.0


def psychrometric_penalty(pred: torch.Tensor) -> torch.Tensor:
    """(N, 3) physical predictions -> (N, 1) squared moisture bound violation.

    ``x_H2O`` must lie in [0, x_sat(T)]. The saturation value is computed from a *detached*
    temperature, so ``pde_h2o`` can never lower its residual by pushing T upward to hide
    excess moisture. The violation is squared, like every other loss term.
    """
    temp = pred[:, 2:3].detach().clamp(-20.0, 60.0)
    x_sat = (magnus_psat_hpa(temp) / float(P_ATM_HPA)).detach()
    violation = (F.relu(-pred[:, 1:2]) + F.relu(pred[:, 1:2] - x_sat)) / float(DELTA_X)
    return violation.pow(2)


def global_conservation_residual(
    mean_dphi_dt: torch.Tensor,
    n_people: torch.Tensor,
    source_rate: float,
    window_exchange: torch.Tensor,
    wall_loss: torch.Tensor,
    volume_m3: float,
    delta_phi: float,
    q_in_m3_s: torch.Tensor | None = None,
    t_ref: float = HORIZON_S,
) -> torch.Tensor:
    """(B,) dimensionless room-mean balance, normalized by max(1, t_ref * Q_in / V)."""
    raw = (
        t_ref * mean_dphi_dt
        - (t_ref / volume_m3)
        * (n_people * float(source_rate) + window_exchange - wall_loss)
    ) / float(delta_phi)
    if q_in_m3_s is not None:
        scale = torch.clamp(
            (t_ref / volume_m3) * q_in_m3_s, min=GLOBAL_CONSERVATION_SCALE_FLOOR
        ).detach()
        raw = raw / scale
    return raw


DOOR_OUTFLOW_MIN_M3_S = 1e-4


def door_outflow_net_vent_flux(
    u_in_w: torch.Tensor,
    areas_win: torch.Tensor,
    u_out_d: torch.Tensor,
    areas_door: torch.Tensor,
    pred_doors_g: torch.Tensor,
    phi_in: torch.Tensor,
    q_out_floor: float = DOOR_OUTFLOW_MIN_M3_S,
) -> torch.Tensor:
    """(3,) net ventilation flux ``Q_in * (phi_in - phi_door_bar)``, difference form.

    ``u_in_w`` (6,) is the area-mean inward normal speed per window and ``u_out_d`` (2, Gp) the
    outward normal speed at every door patch point (detached); ``areas_win`` (6,) and
    ``areas_door`` (2,) their areas; ``pred_doors_g`` (2, Gp, 3) the predicted field on the door
    patches (live graph) and ``phi_in`` (3,) the outdoor values. ``phi_door_bar`` is the
    flux-weighted door mean ``sum_d A_d mean_g(u_d phi_d) / sum_d A_d mean_g(u_d)`` — the
    pointwise product, never ``mean(u) * mean(phi)``. Every argument is cast to
    ``pred_doors_g``'s device and dtype, so the caller can pass CPU float32 area tensors next to
    MPS predictions. The difference form (a) is 0 on a uniform field (to float32 round-off) at
    any q_in / q_out, (b) avoids the cancellation of two ~420 * Q_in numbers, and (c) falls back
    to the area-weighted door mean when ``Q_out <= q_out_floor`` (early t or a shut room), so
    the gradient stays finite instead of 0/0. It is shift-invariant in Celsius/Kelvin.
    """
    dtype, device = pred_doors_g.dtype, pred_doors_g.device
    u_in = u_in_w.detach().to(device=device, dtype=dtype).clamp(min=0.0)
    u_out = u_out_d.detach().to(device=device, dtype=dtype).clamp(min=0.0)
    a_win = areas_win.detach().to(device=device, dtype=dtype).reshape(-1)
    a_door = areas_door.detach().to(device=device, dtype=dtype).reshape(-1)
    phi_in_vec = phi_in.detach().to(device=device, dtype=dtype).reshape(3)

    q_in = (a_win * u_in).sum()
    q_out = (a_door * u_out.mean(dim=1)).sum()
    if float(q_out.item()) > float(q_out_floor):
        weighted = (
            a_door[:, None] * (u_out[:, :, None] * pred_doors_g).mean(dim=1)
        ).sum(dim=0)
        phi_door_bar = weighted / q_out
    else:
        area_total = a_door.sum().clamp(min=1e-12)
        phi_door_bar = (a_door[:, None] * pred_doors_g.mean(dim=1)).sum(
            dim=0
        ) / area_total
    return q_in * (phi_in_vec - phi_door_bar)


DEFAULT_SCALAR_FLOOR_PDE = 0.5
DEFAULT_SCALAR_FLOOR_WINDOW = 0.75
DEFAULT_SCALAR_FLOOR_BC = 0.5
DEFAULT_SCALAR_FLOOR_GLOBAL = 1.75


@dataclass(frozen=True)
class ScalarConfig:
    """Everything one scalar run depends on; serialised into every checkpoint."""

    geometry_dir: Path = GEOMETRY_DIR
    flow_checkpoint: str = ""
    u_max: float = 5.0
    nu: float = 1.51e-5
    grid_dims: tuple[int, int, int] = (192, 128, 64)
    grid_pad: float = 0.05
    grid_smooth_voxels: float = 1.0
    batch_scenarios: int = 8
    points_interior: int = 8192
    points_per_window: int = 64
    points_per_door: int = 48
    points_walls: int = 256
    global_bulk_points: int = 128
    global_patch_points: int = 24
    stage1_steps: int = 5000
    stage1_interior: int = 4096
    stage1_lr_start: float = 1e-3
    stage1_lr_end: float = 5e-4
    stage1_ramp_steps: int = 2000
    stage2_steps: int = 20000
    stage2_interior: int = 8192
    stage2_lr_start: float = 5e-4
    stage2_lr_end: float = 2.5e-5
    rar_every: int = 1000
    rar_pool: int = 12000
    rar_fraction: float = 0.15
    floor_pde: float = DEFAULT_SCALAR_FLOOR_PDE
    floor_window: float = DEFAULT_SCALAR_FLOOR_WINDOW
    floor_bc: float = DEFAULT_SCALAR_FLOOR_BC
    floor_global: float = DEFAULT_SCALAR_FLOOR_GLOBAL
    balance_alpha: float = 0.95
    balance_beta: float = 0.99
    balance_enabled: bool = True
    audit_on_end: bool = True
    audit_every: int = 5000
    data_free: bool = True
    progress_every: int = 1000
    terminal_images: bool = True
    terminal_panels: int = 1
    terminal_protocol: str = "auto"
    save_every: int = 1000
    log_every: int = 10
    seed: int = 0
    device: str = "auto"
    tag: str = "scalars_pinn"
    run_date: str = ""
    max_iters: int = 0
    resume: str = ""
    output_root: Path = OUTPUT_ROOT


def parse_args(argv: Sequence[str]) -> ScalarConfig:
    """Command line -> ScalarConfig; ``--smoke`` is the cheap contract check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow-checkpoint", required=True)
    parser.add_argument("--tag", default="scalars_pinn")
    parser.add_argument(
        "--device", default="auto", choices=("auto", "cpu", "mps", "cuda")
    )
    parser.add_argument("--max-iters", type=int, default=0)
    parser.add_argument("--resume", default="")
    parser.add_argument("--run-date", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--static-weights", action="store_true")
    parser.add_argument("--no-audit", action="store_true")
    parser.add_argument("--audit-every", type=int, default=None)
    parser.add_argument("--no-terminal-images", action="store_true")
    parser.add_argument(
        "--terminal-panels",
        type=int,
        default=1,
        choices=(1, 2, 3),
    )
    parser.add_argument(
        "--image-protocol",
        default="auto",
        choices=("auto", "kitty", "iterm", "blocks"),
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args(list(argv))
    cfg = ScalarConfig(
        flow_checkpoint=args.flow_checkpoint,
        tag=args.tag,
        device=args.device,
        max_iters=args.max_iters,
        resume=args.resume,
        run_date=args.run_date,
        seed=args.seed,
        balance_enabled=not args.static_weights,
        audit_on_end=not args.no_audit,
        audit_every=5000 if args.audit_every is None else int(args.audit_every),
        terminal_images=not args.no_terminal_images,
        terminal_panels=int(args.terminal_panels),
        terminal_protocol=str(args.image_protocol),
        output_root=args.output_root,
    )
    if args.smoke:
        cfg = replace(
            cfg,
            max_iters=cfg.max_iters or 2,
            grid_dims=(96, 64, 32),
            points_interior=256,
            stage1_interior=256,
            stage2_interior=256,
            points_per_window=16,
            points_per_door=8,
            points_walls=32,
            global_bulk_points=16,
            global_patch_points=8,
            rar_pool=64,
            rar_every=1,
            progress_every=1,
            save_every=1,
            log_every=1,
            stage1_ramp_steps=1,
            audit_every=0 if args.audit_every is None else cfg.audit_every,
        )
    return cfg


@dataclass(frozen=True)
class ScenarioSetup:
    """Per-scenario conditioning tensors for a batch of B scenarios."""

    coefficients: torch.Tensor  # (B, 3, 12) physical Phi_0 coefficients
    blob_centres_m: torch.Tensor  # (B, 2, 3) metres
    blob_amplitudes: torch.Tensor  # (B, 3, 2) physical, fields C/x/T
    n_people: torch.Tensor  # (B,)
    active_mask: torch.Tensor  # (B, 40)
    window_mus: torch.Tensor  # (B, 6)
    t_in_c: torch.Tensor  # (B,)
    t_room_c: torch.Tensor  # (B,)
    c_amb_ppm: torch.Tensor  # (B,)
    x_in: torch.Tensor  # (B,)
    theta_in: torch.Tensor  # (B,)
    theta_room: torch.Tensor  # (B,)


def points_in_fluid(
    grid: DistanceGrid, fluid: np.ndarray, points: np.ndarray
) -> np.ndarray:
    """Boolean mask: points whose nearest lattice node is in ``fluid``."""
    index = np.round(
        (
            np.asarray(points, dtype=np.float64)
            - np.asarray(grid.origin, dtype=np.float64)
        )
        / np.asarray(grid.spacing, dtype=np.float64)
    ).astype(int)
    index = np.clip(index, 0, np.asarray(grid.dims) - 1)
    return fluid[tuple(index.T)]


def sample_occupancy_points(
    count: int,
    spots_m: np.ndarray,
    active_indices: np.ndarray,
    grid: DistanceGrid,
    fluid: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """(count, 3) metres near the active spots, clipped to 2.5 sigma per axis, in fluid."""
    active = np.asarray(active_indices, dtype=int)
    if count <= 0:
        return np.zeros((0, 3), dtype=np.float64)
    if len(active) == 0:
        raise ValueError("no active spots: cannot sample an occupancy neighbourhood")
    sigmas = np.array([SIGMA_SPOT_XY, SIGMA_SPOT_XY, SIGMA_SPOT_Z])
    accepted = []
    remaining = int(count)
    while remaining > 0:
        draw = remaining * 3
        picks = rng.choice(active, size=draw, replace=True)
        offsets = np.clip(
            rng.normal(0.0, 1.0, (draw, 3)) * sigmas, -2.5 * sigmas, 2.5 * sigmas
        )
        candidates = spots_m[picks] + offsets
        keep = candidates[points_in_fluid(grid, fluid, candidates)][:remaining]
        accepted.append(keep)
        remaining -= len(keep)
    return np.concatenate(accepted, axis=0)


def wall_normals(points_m: np.ndarray, grid: DistanceGrid) -> np.ndarray:
    """(N, 3) outward unit normals at lattice nodes: -grad(|d|) / |grad|, nearest node."""
    values = np.asarray(grid.values, dtype=np.float64)
    spacing = np.asarray(grid.spacing, dtype=np.float64)
    gradient = np.gradient(values, spacing[0], spacing[1], spacing[2])
    stack = np.stack(gradient, axis=-1)
    index = np.round(
        (
            np.asarray(points_m, dtype=np.float64)
            - np.asarray(grid.origin, dtype=np.float64)
        )
        / spacing
    ).astype(int)
    index = np.clip(index, 0, np.asarray(grid.dims) - 1)
    inward = stack[tuple(index.T)]
    norm = np.linalg.norm(inward, axis=1, keepdims=True)
    return -inward / np.maximum(norm, 1e-12)


CROWDED_PEOPLE_MIN = 15
FLUSH_WINDOW_MU_RANGE = (0.2, 0.8)
FLUSH_SCENARIO_MIN_OPEN_SUM = 0.5
SCENARIO_ANCHOR_ROWS = 4
SINGLE_WINDOW_MU_RANGE = (0.2, 0.8)


def sample_scenario_setup(
    rng: np.random.Generator,
    cfg: ScalarConfig,
    grids: Grids,
    fluid: np.ndarray,
) -> ScenarioSetup:
    """Draw B scenarios: occupancy, ventilation, outdoor air and initial fields."""
    batch = int(cfg.batch_scenarios)
    params = sample_parameters(batch, rng)
    params[0, :6] = 0.0  # row 0: empty closed-room anchor (must stay flat)
    if batch > 1:
        params[1, :6] = 0.0  # row 1: crowded closed-room accumulation (S1)
    if batch > 2 and params[2, :6].sum() < FLUSH_SCENARIO_MIN_OPEN_SUM:
        params[2, :6] = rng.uniform(*FLUSH_WINDOW_MU_RANGE, size=6)
    if batch > 3:
        params[3, :6] = 0.0
        params[3, int(rng.integers(0, 6))] = rng.uniform(*SINGLE_WINDOW_MU_RANGE)
    mus = params[:, :6].copy()
    t_in = T_MIN_C + DELTA_T_C * params[:, 6]
    people = np.zeros(batch, dtype=np.int64)
    people[0] = 0
    if batch > 1:
        people[1] = int(rng.integers(CROWDED_PEOPLE_MIN, N_MAX + 1))
    if batch > 2:
        people[2] = 0
    if batch > 3:
        people[3] = int(rng.integers(0, N_MAX + 1))
    for index in range(SCENARIO_ANCHOR_ROWS, batch):
        people[index] = int(rng.integers(0, N_MAX + 1))
    masks = np.zeros((batch, N_MAX), dtype=np.float32)
    for index in range(batch):
        if people[index] > 0:
            masks[index, rng.choice(N_MAX, size=int(people[index]), replace=False)] = (
                1.0
            )
    coefficients = sample_scenario_coefficients(rng, batch)
    # Wall/room temperature is anchored to the initial room-mean temperature the
    # network observes through the 25 temperature anchors (beta_0 of T_0), not an
    # independent unobserved parameter.
    t_room = coefficients[:, 2, 0].copy()
    voxels = np.argwhere(fluid)
    cells = np.asarray(grids.domain.origin, dtype=np.float64) + voxels * np.asarray(
        grids.domain.spacing, dtype=np.float64
    )
    candidates = cells[cells[:, 2] > 0.5]
    if len(candidates) == 0:
        raise RuntimeError("no fluid nodes above 0.5 m for blob centres")
    blob_centres = candidates[rng.integers(0, len(candidates), size=(batch, 2))]
    blob_amplitudes = np.zeros((batch, 3, 2), dtype=np.float64)
    evolved = rng.random(batch) < 0.25
    magnitudes = np.array([[30.0, 80.0], [2e-4, 6e-4], [0.3, 0.8]])
    for index in np.where(evolved)[0]:
        signs = rng.choice([-1.0, 1.0], size=(3, 2))
        low = magnitudes[:, 0:1]
        high = magnitudes[:, 1:2]
        blob_amplitudes[index] = signs * rng.uniform(low, high, size=(3, 2))
    c_amb = rng.uniform(400.0, 460.0, batch)
    rh_in = rng.uniform(20.0, 90.0, batch)
    x_in = rh_to_xh2o_np(t_in, rh_in)
    return ScenarioSetup(
        coefficients=torch.as_tensor(coefficients, dtype=torch.float32),
        blob_centres_m=torch.as_tensor(blob_centres, dtype=torch.float32),
        blob_amplitudes=torch.as_tensor(blob_amplitudes, dtype=torch.float32),
        n_people=torch.as_tensor(people.astype(np.float32)),
        active_mask=torch.as_tensor(masks),
        window_mus=torch.as_tensor(mus, dtype=torch.float32),
        t_in_c=torch.as_tensor(t_in, dtype=torch.float32),
        t_room_c=torch.as_tensor(t_room, dtype=torch.float32),
        c_amb_ppm=torch.as_tensor(c_amb, dtype=torch.float32),
        x_in=torch.as_tensor(x_in, dtype=torch.float32),
        theta_in=torch.as_tensor((t_in - T_MIN_C) / DELTA_T_C, dtype=torch.float32),
        theta_room=torch.as_tensor((t_room - T_MIN_C) / DELTA_T_C, dtype=torch.float32),
    )


def fluid_wall_area_m2(geometry: Geometry) -> float:
    """Interior fluid-facing wall area (m^2) from ``geometry.mask_surface`` bodies.

    ``mask_surface`` carries two coincident room envelopes (436.8 and 439.4 m^2)
    plus 8 pillar bodies and 2 sealed panes: total 926.18 m^2 measured, so the
    envelope is counted once (drop the larger duplicate): 926.18 - 439.4 = 486.8 m^2.
    For comparison the bbox surface is 438.2 m^2 and the production-grid voxel
    boundary-face count is 473.5 m^2; ``geometry.walls.area`` (1367.9 m^2) is the
    thick 10-body CAD shell and must not be used for the wall-loss term.
    """
    areas = sorted(float(body.area) for body in geometry.mask_surface.split_bodies())
    if len([value for value in areas if value > 100.0]) == 2:
        areas = areas[:-1]
    return float(sum(areas))


@dataclass(frozen=True)
class ScalarBatch:
    """One step's sampled scenarios and collocation clouds, all on ``device``."""

    setup: ScenarioSetup
    interior: torch.Tensor  # (B, P, 3) metres
    interior_tau: torch.Tensor  # (B, P, 1)
    window_points: torch.Tensor  # (B, 6, W, 3)
    window_tau: torch.Tensor  # (B, 6, W, 1)
    door_points: torch.Tensor  # (B, 2, D, 3)
    door_tau: torch.Tensor  # (B, 2, D, 1)
    wall_points: torch.Tensor  # (B, Wd, 3)
    wall_normals: torch.Tensor  # (B, Wd, 3)
    wall_tau: torch.Tensor  # (B, Wd, 1)
    bulk_points: torch.Tensor  # (B, G, 3)
    bulk_tau: torch.Tensor  # (B, 1)
    window_global_points: torch.Tensor  # (B, 6, Gp, 3)
    door_global_points: torch.Tensor  # (B, 2, Gp, 3)
    wall_global_points: torch.Tensor  # (B, Gp, 3)
    inlet_normals: torch.Tensor  # (6, 3) inward
    door_normals: torch.Tensor  # (2, 3) outward
    window_areas: torch.Tensor  # (6,) m^2
    door_areas: torch.Tensor  # (2,) m^2
    wall_area: float  # m^2, fluid_wall_area_m2(geometry)
    volume_m3: float  # fluid voxel count * cell volume


def make_scalar_batch(
    cfg: ScalarConfig,
    geometry: Geometry,
    grids: Grids,
    fluid: np.ndarray,
    wall_pool: np.ndarray,
    wall_normal_pool: np.ndarray,
    rng: np.random.Generator,
    device: str = "cpu",
    interior_points: int | None = None,
    rar_bank: np.ndarray | None = None,
) -> ScalarBatch:
    """Sample B scenarios and their collocation clouds.

    Interior split per scenario: 50 % ``sample_interior`` bulk/jet/door mix,
    35 % occupancy neighbourhood (2.5 sigma), 15 % RAR bank or uniform bulk.
    Time is warped towards early transients: tau = U^1.3.
    """
    dev = torch.device(device)
    total = int(interior_points if interior_points is not None else cfg.points_interior)
    batch = int(cfg.batch_scenarios)
    per = max(1, total // batch)
    n_main = int(0.5 * per)
    n_occ = int(0.35 * per)
    n_rar = per - n_main - n_occ
    setup = sample_scenario_setup(rng, cfg, grids, fluid)
    setup = ScenarioSetup(
        **{
            name: getattr(setup, name).to(device=dev)
            for name in setup.__dataclass_fields__
        }
    )
    masks_np = setup.active_mask.cpu().numpy()
    spots = spot_coords_m()

    def arr(values, dtype=torch.float32):
        return torch.as_tensor(np.asarray(values), dtype=dtype, device=dev)

    interior = np.zeros((batch, per, 3))
    interior_tau = np.zeros((batch, per, 1))
    windows = np.zeros((batch, 6, cfg.points_per_window, 3))
    windows_tau = np.zeros((batch, 6, cfg.points_per_window, 1))
    doors = np.zeros((batch, 2, cfg.points_per_door, 3))
    doors_tau = np.zeros((batch, 2, cfg.points_per_door, 1))
    walls = np.zeros((batch, cfg.points_walls, 3))
    wall_norms = np.zeros((batch, cfg.points_walls, 3))
    walls_tau = np.zeros((batch, cfg.points_walls, 1))
    bulk = np.zeros((batch, cfg.global_bulk_points, 3))
    bulk_tau = np.zeros((batch, 1))
    win_global = np.zeros((batch, 6, cfg.global_patch_points, 3))
    door_global = np.zeros((batch, 2, cfg.global_patch_points, 3))
    wall_global = np.zeros((batch, cfg.global_patch_points, 3))
    for index in range(batch):
        main = sample_interior(
            n_main, grids.mask, fluid, geometry, rng, mix=(0.5, 0.25, 0.25, 0.0)
        ).points
        active = np.where(masks_np[index] > 0.0)[0]
        if n_occ > 0 and len(active) > 0:
            occ = sample_occupancy_points(
                n_occ, spots, active, grids.domain, fluid, rng
            )
        elif n_occ > 0:
            occ = sample_interior(
                n_occ, grids.mask, fluid, geometry, rng, mix=(1.0, 0.0, 0.0, 0.0)
            ).points
        else:
            occ = np.zeros((0, 3))
        if n_rar > 0:
            if rar_bank is not None and len(rar_bank) > 0:
                picks = rng.integers(0, len(rar_bank), size=n_rar)
                rar = rar_bank[picks]
            else:
                rar = sample_interior(
                    n_rar, grids.mask, fluid, geometry, rng, mix=(1.0, 0.0, 0.0, 0.0)
                ).points
        else:
            rar = np.zeros((0, 3))
        interior[index] = np.concatenate([main, occ, rar], axis=0)[:per]
        interior_tau[index] = rng.random((per, 1)) ** 1.3
        for k, patch in enumerate(geometry.inlets):
            windows[index, k] = sample_patch(patch, cfg.points_per_window, rng)
        windows_tau[index] = rng.random((6, cfg.points_per_window, 1)) ** 1.3
        for k, patch in enumerate(geometry.doors):
            doors[index, k] = sample_patch(patch, cfg.points_per_door, rng)
        for k, patch in enumerate(geometry.doors):
            door_global[index, k] = sample_patch(patch, cfg.global_patch_points, rng)
        doors_tau[index] = rng.random((2, cfg.points_per_door, 1)) ** 1.3
        replace = len(wall_pool) < cfg.points_walls
        w_pick = rng.choice(len(wall_pool), size=cfg.points_walls, replace=replace)
        walls[index] = wall_pool[w_pick]
        wall_norms[index] = wall_normal_pool[w_pick]
        walls_tau[index] = rng.random((cfg.points_walls, 1)) ** 1.3
        tau_b = float(rng.random() ** 1.3)
        bulk_tau[index, 0] = tau_b
        bulk[index] = sample_interior(
            cfg.global_bulk_points,
            grids.mask,
            fluid,
            geometry,
            rng,
            mix=(1.0, 0.0, 0.0, 0.0),
        ).points
        for k, patch in enumerate(geometry.inlets):
            win_global[index, k] = sample_patch(patch, cfg.global_patch_points, rng)
        wg_pick = rng.choice(
            len(wall_pool),
            size=cfg.global_patch_points,
            replace=len(wall_pool) < cfg.global_patch_points,
        )
        wall_global[index] = wall_pool[wg_pick]
    return ScalarBatch(
        setup=setup,
        interior=arr(interior),
        interior_tau=arr(interior_tau),
        window_points=arr(windows),
        window_tau=arr(windows_tau),
        door_points=arr(doors),
        door_tau=arr(doors_tau),
        wall_points=arr(walls),
        wall_normals=arr(wall_norms),
        wall_tau=arr(walls_tau),
        bulk_points=arr(bulk),
        bulk_tau=arr(bulk_tau),
        window_global_points=arr(win_global),
        door_global_points=arr(door_global),
        wall_global_points=arr(wall_global),
        inlet_normals=arr([p.inward_normal for p in geometry.inlets], torch.float32),
        door_normals=arr([p.outward_normal for p in geometry.doors], torch.float32),
        window_areas=arr([p.area for p in geometry.inlets], torch.float32),
        door_areas=arr([p.area for p in geometry.doors], torch.float32),
        wall_area=fluid_wall_area_m2(geometry),
        volume_m3=float(fluid.sum()) * float(np.prod(grids.domain.spacing)),
    )


SCALAR_LOSS_KEYS: tuple[str, ...] = (
    "pde_co2",
    "pde_h2o",
    "pde_temp",
    "win_co2",
    "win_h2o",
    "win_temp",
    "bc_co2",
    "bc_h2o",
    "bc_temp",
    "mass_co2",
    "mass_h2o",
    "energy_glob",
)
FIELD_NAMES = ("co2", "h2o", "temp")
FIELD_DELTAS = (DELTA_C_PPM, DELTA_X, DELTA_T_C)


def balancer_floors(cfg: ScalarConfig) -> dict[str, float]:
    """Minimum ReLoBraLo weights per loss key (spec Stage 8 floors)."""
    floors: dict[str, float] = {}
    for field in FIELD_NAMES:
        floors[f"pde_{field}"] = cfg.floor_pde
        floors[f"win_{field}"] = cfg.floor_window
        floors[f"bc_{field}"] = cfg.floor_bc
    floors["mass_co2"] = cfg.floor_global
    floors["mass_h2o"] = cfg.floor_global
    floors["energy_glob"] = cfg.floor_global
    return floors


def mean_square(values: torch.Tensor) -> torch.Tensor:
    """Mean of squares: the single reduction behind every one of the 12 loss keys.

    L1 (``.abs().mean()``) gives a bounded gradient to a large residual and so under-weights
    the extreme undershoots; ReLoBraLo's balancing is defined on squared terms. Every append
    in ``compute_loss_terms`` passes its residual through here, which
    ``tests/test_scalars_training.py::test_all_twelve_loss_terms_use_mean_square`` pins.
    """
    return values.pow(2).mean()


EXTREMUM_PENALTY_WEIGHT = 1.0


def extremum_principle_penalty(
    pred: torch.Tensor,
    phi0_samples: torch.Tensor,
    phi_in: torch.Tensor,
    t_room_c: torch.Tensor,
    n_people: float,
) -> torch.Tensor:
    """(N, 3) predictions -> (3,) squared pointwise extremum-principle violation per field.

    With non-negative occupant sources, the inflow at ``phi_in`` and a Robin wall at
    ``t_room_c`` no point may fall below ``min(phi0_min, phi_in)`` (temperature:
    ``min(phi0_min, T_in, T_room)``); a room with ``n_people == 0`` may not exceed the matching
    maximum either. ``phi0_samples`` must hold Phi_0 at *every* point set the penalty is
    applied to, so a spatial pocket of the initial field is never scored as a violation.
    Scaled by FIELD_DELTAS, i.e. the same units as the normalised residuals it is added to.
    """
    dtype, device = pred.dtype, pred.device
    samples = phi0_samples.detach().to(device=device, dtype=dtype)
    p0_min = samples.amin(dim=0)
    p0_max = samples.amax(dim=0)
    phi_in_vec = phi_in.detach().to(device=device, dtype=dtype).reshape(3)
    t_room_val = t_room_c.detach().to(device=device, dtype=dtype).reshape(())

    floor = torch.minimum(p0_min, phi_in_vec)
    floor = torch.stack([floor[0], floor[1], torch.minimum(floor[2], t_room_val)])
    scale = torch.as_tensor(FIELD_DELTAS, dtype=dtype, device=device)
    under = (F.relu(floor.unsqueeze(0) - pred) / scale.unsqueeze(0)).pow(2).mean(dim=0)

    if float(n_people) == 0.0:
        ceil = torch.maximum(p0_max, phi_in_vec)
        ceil = torch.stack([ceil[0], ceil[1], torch.maximum(ceil[2], t_room_val)])
        over = (
            (F.relu(pred - ceil.unsqueeze(0)) / scale.unsqueeze(0)).pow(2).mean(dim=0)
        )
        return under + over
    return under


def field_derivatives(
    pred: torch.Tensor, x_tilde: torch.Tensor, tau_tilde: torch.Tensor
):
    """(N,3) physical predictions -> d/dtau (N,3), grad (N,3,3), diag Hessian (N,3,3).

    Fifteen backward passes total: three in tau, three full spatial gradients,
    nine diagonal second derivatives.
    """
    d_tau, grad, hess = [], [], []
    for field in range(3):
        d_tau.append(
            torch.autograd.grad(
                pred[:, field].sum(), tau_tilde, create_graph=True, retain_graph=True
            )[0]
        )
        g = torch.autograd.grad(
            pred[:, field].sum(), x_tilde, create_graph=True, retain_graph=True
        )[0]
        grad.append(g)
        diagonal = [
            torch.autograd.grad(
                g[:, axis].sum(), x_tilde, create_graph=True, retain_graph=True
            )[0][:, axis : axis + 1]
            for axis in range(3)
        ]
        hess.append(torch.cat(diagonal, dim=1))
    return (
        torch.stack(d_tau, dim=1),
        torch.stack(grad, dim=1),
        torch.stack(hess, dim=1),
    )


def scenario_phi_in(setup: ScenarioSetup, index: int) -> torch.Tensor:
    """(3,) outdoor [dry CO2 ppm, x_H2O, T C] for scenario ``index``."""
    return torch.stack([setup.c_amb_ppm[index], setup.x_in[index], setup.t_in_c[index]])


def prior_delta_vent(phi_in: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
    """(1, 3) ventilation gap of the frozen prior: temperature only.

    ``phi_in`` is (3,) outdoor values and ``coefficients`` is (3, 12), whose column 0 is the
    initial field's constant beta_0. The frozen prior is a *thermal* mixing fraction, so its
    CO2 and H2O amplitudes are exactly zero; the CO2 gap it used to carry was -480 ppm at
    m = 1 (the whole flush on one rigid field; measured -330 ppm at the worst point of the
    11000 iteration). Training, ``predict_at_points`` and
    ``inference/14_inference_scalars.py`` all call this, so the three cannot drift apart.
    """
    zero = torch.zeros_like(phi_in[2])
    return torch.stack([zero, zero, phi_in[2] - coefficients[2, 0]]).reshape(1, 3)


def scenario_prior_inputs(
    setup: ScenarioSetup, index: int, n: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(delta_vent (1,3), mu (N,6), theta_in (N,1), theta_room (N,1)) for scenario ``index``.

    ``delta_vent`` is the physical ventilation amplitude the prior multiplies, temperature
    only (see ``prior_delta_vent``).
    """
    coefficients = setup.coefficients[index]
    phi_in = scenario_phi_in(setup, index)
    delta_vent = prior_delta_vent(phi_in, coefficients)
    mu = setup.window_mus[index].unsqueeze(0).expand(n, -1)
    theta_in = setup.theta_in[index].expand(n, 1)
    theta_room = setup.theta_room[index].expand(n, 1)
    return delta_vent, mu, theta_in, theta_room


def scalar_field_with_prior(
    model: ConditionedScalarsRFFMLP,
    x_tilde: torch.Tensor,
    tau_tilde: torch.Tensor,
    cond: torch.Tensor,
    phi0_phys: torch.Tensor,
    delta_vent: torch.Tensor,
    mu: torch.Tensor,
    theta_in: torch.Tensor,
    theta_room: torch.Tensor,
    deriv_order: int | str = 0,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """phi_hat = phi_train + g(tau) m_v12(x) (phi_in - phi0_mean) and its derivatives.

    ``g_prior(tau) = prior_time_gate(tau, Q*)`` is the model's own time gate with the
    early-transient handoff decay and stays in the tau graph, so ``d_tau`` carries the prior's
    tau derivative automatically. ``m_v12`` is detached, so the prior's *spatial* derivatives
    are added analytically from ``FrozenVentilationPrior.query``. Returns ``(pred, d_tau, grad,
    hess_diag)`` with the shapes ``field_derivatives`` returns: d_tau (N, 3, 1) — the axis
    ``cdr_residual`` slices as ``d_tau[:, field, :]`` — grad (N, 3, 3), hess (N, 3, 3), indexed
    [point, field, axis]; entries the order did not ask for are None.
    """
    if deriv_order not in (0, 1, "tau", 2):
        raise ValueError(f"deriv_order must be 0, 1, 'tau' or 2, got {deriv_order!r}")
    dtype = x_tilde.dtype
    pred_train = model(x_tilde, tau_tilde, cond, phi0_phys)
    prior_order = {0: 0, "tau": 0, 1: 1, 2: 2}[deriv_order]
    m, grad_m, hess_m = model.vent_prior.query(
        x_tilde, mu, theta_in, theta_room, order=prior_order
    )
    q_star = cond[:, 7:8].to(dtype=dtype).clamp(min=0.0)
    tau = tau_tilde.to(dtype=dtype)
    g = prior_time_gate(tau, q_star)
    delta = delta_vent.to(device=x_tilde.device, dtype=dtype)
    pred = pred_train + (g * m) * delta
    if deriv_order == 0:
        return pred, None, None, None
    if deriv_order == "tau":
        d_tau = torch.stack(
            [
                torch.autograd.grad(
                    pred[:, field].sum(),
                    tau_tilde,
                    create_graph=True,
                    retain_graph=True,
                )[0]
                for field in range(3)
            ],
            dim=1,
        )
        return pred, d_tau, None, None
    if deriv_order == 1:
        grad_train = torch.stack(
            [
                torch.autograd.grad(
                    pred[:, field].sum(),
                    x_tilde,
                    create_graph=True,
                    retain_graph=True,
                )[0]
                for field in range(3)
            ],
            dim=1,
        )
        grad = grad_train + (g * grad_m).unsqueeze(1) * delta.unsqueeze(-1)
        return pred, None, grad, None
    d_tau, grad_train, hess_train = field_derivatives(pred, x_tilde, tau_tilde)
    grad = grad_train + (g * grad_m).unsqueeze(1) * delta.unsqueeze(-1)
    hess = hess_train + (g * hess_m).unsqueeze(1) * delta.unsqueeze(-1)
    return pred, d_tau, grad, hess


def evaluate_scalar_model(
    model: ConditionedScalarsRFFMLP,
    basis: InitialFieldBasis,
    x_tilde: torch.Tensor,
    tau_tilde: torch.Tensor,
    cond_vec: torch.Tensor,
    coefficients: torch.Tensor,
    blob_centres_m: torch.Tensor,
    blob_amplitudes: torch.Tensor,
    delta_vent: torch.Tensor,
    mu: torch.Tensor,
    theta_in: torch.Tensor,
    theta_room: torch.Tensor,
    deriv_order: int | str = 0,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """One scenario's prior-corrected (N,3) field and the asked-for derivatives.

    Thin wrapper: build phi0 from the 12-term basis, expand the conditioning vector, then
    delegate to ``scalar_field_with_prior``. Every training site, ``predict_at_points`` and
    the inference rollout call this, so the prior can never be applied at one site only.
    """
    phi0 = evaluate_initial_field(
        x_tilde, coefficients, basis, blob_centres_m, blob_amplitudes
    )
    cond = cond_vec.unsqueeze(0).expand(x_tilde.shape[0], -1)
    return scalar_field_with_prior(
        model,
        x_tilde,
        tau_tilde,
        cond,
        phi0,
        delta_vent,
        mu,
        theta_in,
        theta_room,
        deriv_order=deriv_order,
    )


def scenario_conditioning(
    setup: ScenarioSetup,
    index: int,
    basis: InitialFieldBasis,
    window_areas_t: torch.Tensor,
) -> torch.Tensor:
    """(89,) conditioning for scenario ``index``; anchor evaluations are detached."""
    coefficients = setup.coefficients[index]
    dtype, device = coefficients.dtype, coefficients.device
    centre = torch.as_tensor(basis.centre, dtype=dtype, device=device)
    anchors = torch.as_tensor(ANCHOR_COORDS_M, dtype=dtype, device=device)
    anchor_x = (anchors - centre) / float(basis.l_ref)
    with torch.no_grad():
        phi0_anchors = evaluate_initial_field(
            anchor_x,
            coefficients,
            basis,
            setup.blob_centres_m[index],
            setup.blob_amplitudes[index],
        )
    return build_conditioning_vectors(
        setup.n_people[index : index + 1],
        setup.window_mus[index : index + 1],
        setup.c_amb_ppm[index : index + 1],
        setup.t_in_c[index : index + 1],
        setup.x_in[index : index + 1],
        phi0_anchors.unsqueeze(0),
        window_areas_t,
    )[0]


def interior_residuals_for_scenario(
    model: ConditionedScalarsRFFMLP,
    basis: InitialFieldBasis,
    occupancy: OccupancySpotField,
    flow: FrozenFlowBackbone,
    setup: ScenarioSetup,
    index: int,
    points_m: torch.Tensor,
    tau: torch.Tensor,
    cond_vec: torch.Tensor,
    coupling: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(pred (N,3), pde residuals (N,3)) at interior points of one scenario."""
    dtype, device = points_m.dtype, points_m.device
    n = points_m.shape[0]
    centre = torch.as_tensor(basis.centre, dtype=dtype, device=device)
    l_ref = float(basis.l_ref)
    x_tilde = ((points_m - centre) / l_ref).detach().clone().requires_grad_(True)
    tau_leaf = tau.detach().clone().requires_grad_(True)
    coefficients = setup.coefficients[index]
    delta_vent, mu, theta_in, theta_room = scenario_prior_inputs(setup, index, n)
    pred, d_tau, grad, hess = evaluate_scalar_model(
        model,
        basis,
        x_tilde,
        tau_leaf,
        cond_vec,
        coefficients,
        setup.blob_centres_m[index],
        setup.blob_amplitudes[index],
        delta_vent,
        mu,
        theta_in,
        theta_room,
        deriv_order=2,
    )
    u_flow, nu_t, shear, grad_nu_t = flow.query_interior(
        x_tilde, mu, theta_in, theta_room
    )
    n_people = setup.n_people[index].expand(n, 1)
    d_parallel = effective_diffusivity_parallel(nu_t, n_people)
    tv = virtual_temp_kelvin(pred[:, 2:3], pred[:, 1:2])
    tv_mean = tv.detach().mean(dim=0, keepdim=True)
    dtv_dz_tilde = (1.0 + 0.378 * pred[:, 1:2]) * grad[:, 2, 2:3] + 0.378 * (
        pred[:, 2:3] + 273.15
    ) * grad[:, 1, 2:3]
    dtv_dz_physical = dtv_dz_tilde / l_ref
    ri = richardson_number(dtv_dz_physical, tv_mean, shear)
    d_z_factor = damping_factor(ri, coupling)
    w_buoy = buoyancy_velocity(
        pred[:, 2:3].detach(), pred[:, 1:2].detach(), tv_mean, coupling
    )
    u_total = torch.cat(
        [u_flow[:, 0:1], u_flow[:, 1:2], u_flow[:, 2:3] + w_buoy], dim=1
    )
    coords_m = x_tilde * l_ref + centre
    mask = setup.active_mask[index].unsqueeze(0).expand(n, -1)
    density = occupancy.density(coords_m, mask)
    sources = (
        SOURCE_CO2 * density,
        SOURCE_H2O * density,
        SOURCE_HEAT * density,
    )
    residuals = []
    for field in range(3):
        grad_d_par = grad_nu_t / (SC_TURBULENT if field < 2 else PR_TURBULENT)
        residuals.append(
            cdr_residual(
                d_tau[:, field, :],
                grad[:, field, :],
                hess[:, field, :],
                u_total,
                d_parallel[:, field : field + 1],
                d_parallel[:, field : field + 1] * d_z_factor,
                sources[field],
                FIELD_DELTAS[field],
                l_ref,
                grad_d_parallel=grad_d_par,
                grad_d_z=grad_d_par[:, 2:3] * d_z_factor.detach(),
            )
        )
    return pred, torch.cat(residuals, dim=1)


def compute_loss_terms(
    model: ConditionedScalarsRFFMLP,
    basis: InitialFieldBasis,
    occupancy: OccupancySpotField,
    flow: FrozenFlowBackbone,
    batch: ScalarBatch,
    cfg: ScalarConfig,
    coupling: float,
    window_areas_t: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """All 12 scalar loss terms, each a mean square of its residual (``mean_square``)."""
    setup = batch.setup
    batch_size = int(setup.n_people.shape[0])
    dtype, device = batch.interior.dtype, batch.interior.device
    centre = torch.as_tensor(basis.centre, dtype=dtype, device=device)
    l_ref = float(basis.l_ref)
    window_areas_t = window_areas_t.to(device=device, dtype=dtype)
    collected: dict[str, list[torch.Tensor]] = {key: [] for key in SCALAR_LOSS_KEYS}
    phi_in_all = (
        setup.c_amb_ppm,
        setup.x_in,
        setup.t_in_c,
    )
    total_wall_area = float(batch.wall_area)
    volume = float(batch.volume_m3)
    for index in range(batch_size):
        cond_vec = scenario_conditioning(setup, index, basis, window_areas_t)
        coefficients = setup.coefficients[index]
        blobs_c = setup.blob_centres_m[index]
        blobs_a = setup.blob_amplitudes[index]
        phi_in_vec = scenario_phi_in(setup, index).detach()
        # Phi_0 at every point set the extremum bound scores, so a legitimate spatial pocket of
        # the initial field can never be mistaken for a violation at tau = 0.
        phi0_samples = torch.cat(
            [
                evaluate_initial_field(
                    (batch.interior[index] - centre) / l_ref,
                    coefficients,
                    basis,
                    blobs_c,
                    blobs_a,
                ),
                evaluate_initial_field(
                    (batch.bulk_points[index] - centre) / l_ref,
                    coefficients,
                    basis,
                    blobs_c,
                    blobs_a,
                ),
            ],
            dim=0,
        ).detach()
        # ---- interior PDE
        pred_int, residuals = interior_residuals_for_scenario(
            model,
            basis,
            occupancy,
            flow,
            setup,
            index,
            batch.interior[index],
            batch.interior_tau[index],
            cond_vec,
            coupling,
        )
        ext_int = extremum_principle_penalty(
            pred_int,
            phi0_samples,
            phi_in_vec,
            setup.t_room_c[index],
            float(setup.n_people[index]),
        )
        psych_int = psychrometric_penalty(pred_int).mean()
        for field in range(3):
            term = mean_square(residuals[:, field])
            if field == 1:
                term = term + psych_int
            collected[f"pde_{FIELD_NAMES[field]}"].append(
                term + EXTREMUM_PENALTY_WEIGHT * ext_int[field]
            )
        # ---- window inflow BC
        w_points = batch.window_points[index].reshape(-1, 3)
        w_tau = batch.window_tau[index].reshape(-1, 1)
        n_w = w_points.shape[0]
        x_w = ((w_points - centre) / l_ref).detach().clone().requires_grad_(True)
        tau_w = w_tau.detach().clone().requires_grad_(True)
        delta_w, mu_w, theta_in_w, theta_room_w = scenario_prior_inputs(
            setup, index, n_w
        )
        pred_w, _, grad_w, _ = evaluate_scalar_model(
            model,
            basis,
            x_w,
            tau_w,
            cond_vec,
            coefficients,
            blobs_c,
            blobs_a,
            delta_w,
            mu_w,
            theta_in_w,
            theta_room_w,
            deriv_order=1,
        )
        u_w, nu_w, _ = flow.query(x_w, mu_w, theta_in_w, theta_room_w, need_shear=False)
        inlet_normals = batch.inlet_normals.to(dtype=dtype, device=device)
        normals_w = inlet_normals.repeat_interleave(cfg.points_per_window, dim=0)
        u_in = (u_w * normals_w).sum(dim=1, keepdim=True).clamp(min=0.0)
        d_par_w = effective_diffusivity_parallel(
            nu_w, setup.n_people[index].expand(n_w, 1)
        )
        for field in range(3):
            normal_grad = (grad_w[:, field, :] * normals_w).sum(dim=1, keepdim=True)
            residual_w = window_scalar_residual(
                pred_w[:, field : field + 1],
                phi_in_all[field][index].expand(n_w, 1),
                normal_grad,
                u_in,
                d_par_w[:, field : field + 1],
                FIELD_DELTAS[field],
                l_ref,
                tau_tilde=tau_w,
            )
            collected[f"win_{FIELD_NAMES[field]}"].append(mean_square(residual_w))
        # ---- doors: zero normal flux for all three fields
        d_points = batch.door_points[index].reshape(-1, 3)
        d_tau = batch.door_tau[index].reshape(-1, 1)
        n_d = d_points.shape[0]
        x_d = ((d_points - centre) / l_ref).detach().clone().requires_grad_(True)
        tau_d = d_tau.detach().clone().requires_grad_(True)
        delta_d, mu_d, theta_in_d, theta_room_d = scenario_prior_inputs(
            setup, index, n_d
        )
        pred_d, _, grad_d, _ = evaluate_scalar_model(
            model,
            basis,
            x_d,
            tau_d,
            cond_vec,
            coefficients,
            blobs_c,
            blobs_a,
            delta_d,
            mu_d,
            theta_in_d,
            theta_room_d,
            deriv_order=1,
        )
        door_normals = batch.door_normals.to(dtype=dtype, device=device)
        normals_d = door_normals.repeat_interleave(cfg.points_per_door, dim=0)
        door_residuals = []
        for field in range(3):
            normal_grad = (grad_d[:, field, :] * normals_d).sum(dim=1, keepdim=True)
            door_residuals.append(neumann_residual(normal_grad, FIELD_DELTAS[field]))
        # ---- walls + sealed panes: Neumann for CO2/H2O, Robin for T
        wall_points = batch.wall_points[index]
        wall_normals_t = batch.wall_normals[index]
        wall_tau = batch.wall_tau[index]
        n_wall = wall_points.shape[0]
        x_wall = ((wall_points - centre) / l_ref).detach().clone().requires_grad_(True)
        tau_wall = wall_tau.detach().clone().requires_grad_(True)
        delta_wall, mu_wall, theta_in_wall, theta_room_wall = scenario_prior_inputs(
            setup, index, n_wall
        )
        pred_wall, _, grad_wall, _ = evaluate_scalar_model(
            model,
            basis,
            x_wall,
            tau_wall,
            cond_vec,
            coefficients,
            blobs_c,
            blobs_a,
            delta_wall,
            mu_wall,
            theta_in_wall,
            theta_room_wall,
            deriv_order=1,
        )
        _, nu_wall, _ = flow.query(
            x_wall, mu_wall, theta_in_wall, theta_room_wall, need_shear=False
        )
        d_par_wall = effective_diffusivity_parallel(
            nu_wall, setup.n_people[index].expand(n_wall, 1)
        )
        for field in range(3):
            normal_grad = (grad_wall[:, field, :] * wall_normals_t).sum(
                dim=1, keepdim=True
            )
            if field < 2:
                residual_wall = neumann_residual(normal_grad, FIELD_DELTAS[field])
            else:
                residual_wall = robin_temp_residual(
                    pred_wall[:, 2:3],
                    setup.t_room_c[index].expand(n_wall, 1),
                    normal_grad,
                    d_par_wall[:, 2:3],
                    l_ref=l_ref,
                )
            combined = torch.cat([residual_wall, door_residuals[field]], dim=0)
            collected[f"bc_{FIELD_NAMES[field]}"].append(mean_square(combined))
        # ---- global conservation
        bulk_points = batch.bulk_points[index]
        n_bulk = bulk_points.shape[0]
        tau_b = batch.bulk_tau[index].expand(n_bulk, 1).clone().requires_grad_(True)
        x_bulk = ((bulk_points - centre) / l_ref).detach().clone().requires_grad_(True)
        delta_b, mu_b, theta_in_b, theta_room_b = scenario_prior_inputs(
            setup, index, n_bulk
        )
        pred_bulk, d_tau_bulk, _, _ = evaluate_scalar_model(
            model,
            basis,
            x_bulk,
            tau_b,
            cond_vec,
            coefficients,
            blobs_c,
            blobs_a,
            delta_b,
            mu_b,
            theta_in_b,
            theta_room_b,
            deriv_order="tau",
        )
        mean_dphi_dt = d_tau_bulk.mean(dim=0).reshape(3, 1) / HORIZON_S
        wg_points = batch.window_global_points[index].reshape(-1, 3)
        n_wg = wg_points.shape[0]
        x_g = (wg_points - centre) / l_ref
        _, mu_g, theta_in_g, theta_room_g = scenario_prior_inputs(setup, index, n_wg)
        u_g, _, _ = flow.query(x_g, mu_g, theta_in_g, theta_room_g, need_shear=False)
        normals_g = inlet_normals.repeat_interleave(cfg.global_patch_points, dim=0)
        u_in_g = (
            (u_g * normals_g)
            .sum(dim=1, keepdim=True)
            .clamp(min=0.0)
            .reshape(6, cfg.global_patch_points, 1)
            .mean(dim=1)
        )
        # ---- door outflow: the concentration that actually leaves the room
        door_g = batch.door_global_points[index].reshape(-1, 3)
        n_dg = door_g.shape[0]
        x_dg = (door_g - centre) / l_ref
        delta_dg, mu_dg, theta_in_dg, theta_room_dg = scenario_prior_inputs(
            setup, index, n_dg
        )
        u_dg, _, _ = flow.query(
            x_dg, mu_dg, theta_in_dg, theta_room_dg, need_shear=False
        )
        door_normals_g = batch.door_normals.to(
            dtype=dtype, device=device
        ).repeat_interleave(cfg.global_patch_points, dim=0)
        u_out_g = (
            (u_dg * door_normals_g)
            .sum(dim=1, keepdim=True)
            .clamp(min=0.0)
            .reshape(2, cfg.global_patch_points)
        )
        pred_dg = evaluate_scalar_model(
            model,
            basis,
            x_dg,
            batch.bulk_tau[index].expand(n_dg, 1),
            cond_vec,
            coefficients,
            blobs_c,
            blobs_a,
            delta_dg,
            mu_dg,
            theta_in_dg,
            theta_room_dg,
            deriv_order=0,
        )[0].reshape(2, cfg.global_patch_points, 3)
        net_vent_flux = door_outflow_net_vent_flux(
            u_in_g.reshape(6),
            batch.window_areas,
            u_out_g,
            batch.door_areas,
            pred_dg,
            scenario_phi_in(setup, index),
        )
        wall_g = batch.wall_global_points[index]
        n_wall_g = wall_g.shape[0]
        delta_wg, mu_wg, theta_in_wg, theta_room_wg = scenario_prior_inputs(
            setup, index, n_wall_g
        )
        t_wall = evaluate_scalar_model(
            model,
            basis,
            (wall_g - centre) / l_ref,
            batch.bulk_tau[index].expand(n_wall_g, 1),
            cond_vec,
            coefficients,
            blobs_c,
            blobs_a,
            delta_wg,
            mu_wg,
            theta_in_wg,
            theta_room_wg,
            deriv_order=0,
        )[0][:, 2].mean()
        wall_loss_t = total_wall_area * GAMMA_WALL * (t_wall - setup.t_room_c[index])
        q_in_g = (window_areas_t * u_in_g[:, 0]).sum().reshape(1)
        ext_bulk = extremum_principle_penalty(
            pred_bulk,
            phi0_samples,
            phi_in_vec,
            setup.t_room_c[index],
            float(setup.n_people[index]),
        )
        psych_bulk = psychrometric_penalty(pred_bulk).mean()
        for field in range(3):
            wall_loss = wall_loss_t if field == 2 else torch.zeros_like(wall_loss_t)
            residual_glob = global_conservation_residual(
                mean_dphi_dt[field].reshape(1),
                setup.n_people[index].reshape(1),
                SOURCE_CO2 if field == 0 else SOURCE_H2O if field == 1 else SOURCE_HEAT,
                net_vent_flux[field : field + 1],
                wall_loss.reshape(1),
                volume,
                FIELD_DELTAS[field],
                q_in_m3_s=q_in_g,
            )
            key = (
                "mass_co2"
                if field == 0
                else "mass_h2o"
                if field == 1
                else "energy_glob"
            )
            penalty = (
                mean_square(residual_glob) + EXTREMUM_PENALTY_WEIGHT * ext_bulk[field]
            )
            if field == 1:
                penalty = penalty + psych_bulk
            collected[key].append(penalty)
    return {key: torch.stack(values).mean() for key, values in collected.items()}


@dataclass(frozen=True)
class ScalarStage:
    label: str
    steps: int
    interior: int
    lr_start: float
    lr_end: float
    ramp_steps: int
    rar: bool


def scalar_stage_plan(cfg: ScalarConfig) -> list[ScalarStage]:
    """Spec Stage 8 curriculum: 5 000 warmup, then 20 000 refinement with RAR."""
    first = min(cfg.max_iters, cfg.stage1_steps) if cfg.max_iters else cfg.stage1_steps
    second = min(cfg.max_iters, cfg.stage2_steps) if cfg.max_iters else cfg.stage2_steps
    return [
        ScalarStage(
            "warmup",
            first,
            cfg.stage1_interior,
            cfg.stage1_lr_start,
            cfg.stage1_lr_end,
            cfg.stage1_ramp_steps,
            False,
        ),
        ScalarStage(
            "refine",
            second,
            cfg.stage2_interior,
            cfg.stage2_lr_start,
            cfg.stage2_lr_end,
            0,
            True,
        ),
    ]


def cosine_lr(step: int, steps: int, start: float, end: float) -> float:
    """Cosine learning rate from ``start`` at step 0 to ``end`` at the last step."""
    if steps <= 1:
        return float(start)
    progress = float(step) / float(steps - 1)
    return float(end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * progress)))


def buoyancy_coupling(stage: ScalarStage, step: int) -> float:
    """Linear ramp 0 -> 1 over ``stage.ramp_steps`` in warmup, full in refinement."""
    if stage.ramp_steps <= 0:
        return 1.0
    return min(1.0, float(step) / float(stage.ramp_steps))


def select_top_pool(pool: np.ndarray, scores: np.ndarray, count: int) -> np.ndarray:
    """The ``count`` highest-scoring rows of ``pool`` (ties keep pool order)."""
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(values) != len(pool):
        raise ValueError("scores and pool must have the same length")
    order = np.argsort(-values, kind="stable")[: max(1, int(count))]
    return np.asarray(pool, dtype=np.float64)[order]


def pde_scores_for_points(
    model: ConditionedScalarsRFFMLP,
    basis: InitialFieldBasis,
    occupancy: OccupancySpotField,
    flow: FrozenFlowBackbone,
    setup: ScenarioSetup,
    index: int,
    points_m: torch.Tensor,
    cond_vec: torch.Tensor,
    coupling: float,
) -> np.ndarray:
    """(N,) |CDR residual| norm per point at tau = 0.5, parameter grads off."""
    n = points_m.shape[0]
    tau = torch.full((n, 1), 0.5, dtype=points_m.dtype, device=points_m.device)
    flags = [parameter.requires_grad for parameter in model.parameters()]
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    try:
        with torch.enable_grad():
            _, residuals = interior_residuals_for_scenario(
                model,
                basis,
                occupancy,
                flow,
                setup,
                index,
                points_m,
                tau,
                cond_vec,
                coupling,
            )
            scores = residuals.detach().abs().mean(dim=1)
    finally:
        for parameter, flag in zip(model.parameters(), flags):
            parameter.requires_grad_(flag)
    return scores.cpu().numpy()


def refresh_rar_bank(
    model: ConditionedScalarsRFFMLP,
    basis: InitialFieldBasis,
    occupancy: OccupancySpotField,
    flow: FrozenFlowBackbone,
    cfg: ScalarConfig,
    geometry: Geometry,
    grids: Grids,
    fluid: np.ndarray,
    rng: np.random.Generator,
    coupling: float,
    window_areas_t: torch.Tensor,
) -> np.ndarray:
    """Draw ``rar_pool`` uniform points, score them on two scenarios, keep the top fraction."""
    scoring_cfg = replace(cfg, batch_scenarios=2)
    setup = sample_scenario_setup(rng, scoring_cfg, grids, fluid)
    device = window_areas_t.device
    setup = ScenarioSetup(
        **{
            name: getattr(setup, name).to(device=device)
            for name in setup.__dataclass_fields__
        }
    )
    pool = sample_interior(
        cfg.rar_pool, grids.mask, fluid, geometry, rng, mix=(1.0, 0.0, 0.0, 0.0)
    ).points
    scores = np.zeros(len(pool), dtype=np.float64)
    chunk = 1024
    for index in range(2):
        cond_vec = scenario_conditioning(setup, index, basis, window_areas_t)
        for start in range(0, len(pool), chunk):
            stop = min(start + chunk, len(pool))
            points_t = torch.as_tensor(
                pool[start:stop], dtype=torch.float32, device=device
            )
            scores[start:stop] += pde_scores_for_points(
                model,
                basis,
                occupancy,
                flow,
                setup,
                index,
                points_t,
                cond_vec,
                coupling,
            )
    keep = max(1, round(cfg.rar_fraction * cfg.points_interior))
    return select_top_pool(pool, scores, keep)


SCALAR_MODEL_ARCH = "scalars_rff_mlp_v4"


def make_scalar_scales(geometry: Geometry, cfg: ScalarConfig) -> Scales:
    """One 300 s window; the same geometry non-dimensionalisation as the flow model."""
    return reference_scales(
        geometry,
        cfg.u_max,
        cfg.nu,
        (0.0, HORIZON_S),
        T_MIN_C,
        T_MIN_C + DELTA_T_C,
    )


def scales_dict(scales: Scales) -> dict[str, object]:
    """The ``scales`` block of a checkpoint, in the sibling's key layout."""
    return {
        "centre": np.asarray(scales.centre),
        "l_ref": float(scales.l_ref),
        "u_ref": float(scales.u_ref),
        "re_0": float(scales.re_0),
        "u_max": float(scales.u_max),
        "window_edges": list(scales.window_edges),
        "h_room": float(scales.h_room),
        "delta_wall": float(scales.delta_wall),
        "delta_frame": float(scales.delta_frame),
        "t_min": float(scales.t_min),
        "t_span": float(scales.t_span),
        "ri_0": float(scales.ri_0),
        "pr_laminar": float(scales.pr_laminar),
        "pr_turbulent": float(scales.pr_turbulent),
    }


def basis_dict(basis: InitialFieldBasis) -> dict[str, object]:
    return {
        "centre": np.asarray(basis.centre),
        "l_ref": float(basis.l_ref),
        "x_win_m": np.asarray(basis.x_win_m),
        "y_win_m": float(basis.y_win_m),
        "y_door_m": float(basis.y_door_m),
        "z_min_m": float(basis.z_min_m),
        "z_max_m": float(basis.z_max_m),
        "z_win_m": float(basis.z_win_m),
        "l_x_m": float(basis.l_x_m),
    }


def basis_from_dict(saved: Mapping[str, object]) -> InitialFieldBasis:
    return InitialFieldBasis(
        centre=np.asarray(saved["centre"], dtype=np.float64),
        l_ref=float(saved["l_ref"]),
        x_win_m=np.asarray(saved["x_win_m"], dtype=np.float64),
        y_win_m=float(saved["y_win_m"]),
        y_door_m=float(saved["y_door_m"]),
        z_min_m=float(saved["z_min_m"]),
        z_max_m=float(saved["z_max_m"]),
        z_win_m=float(saved["z_win_m"]),
        l_x_m=float(saved["l_x_m"]),
    )


def save_scalar_checkpoint(
    path: Path,
    model: ConditionedScalarsRFFMLP,
    cfg: ScalarConfig,
    basis: InitialFieldBasis,
    flow: FrozenFlowBackbone,
    scalar_scales: Scales,
    history: Sequence[Mapping[str, object]],
    iteration: int,
    stage_index: int,
    stage_step: int = 0,
    optimiser: torch.optim.Optimizer | None = None,
    balancer_weights: Mapping[str, float] | None = None,
) -> Path:
    """Everything a consumer needs: weights, config, geometry basis, flow provenance, resume state."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    config_values = {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in asdict(cfg).items()
    }
    torch.save(
        {
            "model_arch": SCALAR_MODEL_ARCH,
            "prior_handoff_gain": float(PRIOR_HANDOFF_GAIN),
            "model": model.state_dict(),
            "model_shape": {
                "cond_dim": model.cond_dim,
                "n_rff": model.n_rff,
                "width": model.width,
                "layers": model.layers,
                "seed": SCALAR_SEED,
                "vent_prior_n_f": model.vent_prior.n_f,
                "vent_prior_head_width": model.vent_prior.head_width,
                "has_vent_prior": bool(model.vent_prior.has_prior.item()),
            },
            "config": config_values,
            "basis": basis_dict(basis),
            "scales": scales_dict(scalar_scales),
            "flow": {
                "checkpoint": str(flow.path),
                "sha256": flow.fingerprint,
                "model_arch": str(flow.payload.get("model_arch", "")),
                "scales": scales_dict(flow.scales),
            },
            "spots": spot_coords_m(),
            "anchor_coords": ANCHOR_COORDS_M,
            "sensor_coords": SENSOR_COORDS_M,
            "iteration": int(iteration),
            "stage_index": int(stage_index),
            "stage_step": int(stage_step),
            "optimiser": optimiser.state_dict() if optimiser is not None else None,
            "balancer_weights": (
                dict(balancer_weights) if balancer_weights is not None else None
            ),
            "history": list(history)[-50:],
            "data_free": bool(cfg.data_free),
        },
        path,
    )
    return path


def load_scalar_checkpoint(
    path: Path | str, device: str = "cpu"
) -> tuple[ConditionedScalarsRFFMLP, ScalarConfig, InitialFieldBasis, dict]:
    """Rebuild model, config and basis from a scalar checkpoint alone."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    saved_arch = str(payload.get("model_arch", ""))
    if saved_arch != SCALAR_MODEL_ARCH:
        raise ValueError(
            f"{path} was written by scalar architecture {saved_arch!r}; this code "
            f"builds {SCALAR_MODEL_ARCH!r}"
        )
    shape = payload["model_shape"]
    model = ConditionedScalarsRFFMLP(
        cond_dim=int(shape["cond_dim"]),
        n_rff=int(shape["n_rff"]),
        width=int(shape["width"]),
        layers=int(shape["layers"]),
        seed=int(shape["seed"]),
        vent_prior_n_f=int(shape.get("vent_prior_n_f", VENT_PRIOR_N_F)),
        vent_prior_head_width=int(
            shape.get("vent_prior_head_width", VENT_PRIOR_HEAD_WIDTH)
        ),
    ).to(device=device, dtype=dtype_for(device))
    model.load_state_dict(payload["model"])
    model.eval()
    values = dict(payload["config"])
    values["geometry_dir"] = Path(values["geometry_dir"])
    values["grid_dims"] = tuple(values["grid_dims"])
    values["output_root"] = Path(values["output_root"])
    config = ScalarConfig(**values)
    basis = basis_from_dict(payload["basis"])
    return model, config, basis, payload


def resolve_run_dir(cfg: ScalarConfig) -> Path:
    """output_root/<run_date>/<tag>; a resume inherits the checkpoint's date when none is given."""
    run_date = cfg.run_date
    if not run_date and cfg.resume and Path(cfg.resume).exists():
        saved = torch.load(Path(cfg.resume), map_location="cpu", weights_only=False)
        run_date = str(saved.get("config", {}).get("run_date", ""))
    run_date = run_date or date.today().isoformat()
    return Path(cfg.output_root) / run_date / cfg.tag


def scalar_stage_step_from_payload(
    payload: Mapping[str, object], stages: Sequence[ScalarStage], global_step: int
) -> int:
    """Stage-local completed step count; inferred from the iteration for pre-2026-12-22 files."""
    saved = payload.get("stage_step")
    if isinstance(saved, (int, float)):
        return int(saved)
    raw_stage = payload.get("stage_index", 1)
    stage_number = max(1, int(raw_stage) if isinstance(raw_stage, (int, float)) else 1)
    completed_before = sum(stage.steps for stage in stages[: stage_number - 1])
    current = stages[min(stage_number, len(stages)) - 1].steps
    return max(0, min(global_step - completed_before, current))


def basis_matches_saved(saved: InitialFieldBasis, basis: InitialFieldBasis) -> bool:
    """True when two room bases describe the same geometry (the scalar model is basis-specific)."""
    left = basis_dict(saved)
    right = basis_dict(basis)
    if set(left) != set(right):
        return False
    for key in left:
        a = np.asarray(left[key], dtype=np.float64)
        b = np.asarray(right[key], dtype=np.float64)
        if a.shape != b.shape or not np.allclose(a, b):
            return False
    return True


def loss_header() -> str:
    """Header line of ``loss_history.csv``: position, time, total, terms, weights."""
    return (
        "step,stage,stage_step,seconds,lr,total,"
        + ",".join(SCALAR_LOSS_KEYS)
        + ","
        + ",".join(f"w_{key}" for key in SCALAR_LOSS_KEYS)
        + "\n"
    )


def write_loss_header(path: Path) -> None:
    path.write_text(loss_header())


def write_scalar_audit(
    run_dir: Path,
    model: ConditionedScalarsRFFMLP,
    basis: InitialFieldBasis,
    flow: FrozenFlowBackbone,
    cfg: ScalarConfig,
    geometry: Geometry,
    grids: Grids,
    fluid: np.ndarray,
    window_areas_t: torch.Tensor,
    step: int,
) -> dict[str, object]:
    """Run the S1-S6 audit and write audit_<step>.json plus audit_scalars.json."""
    model.eval()
    audit = audit_scalars_field(
        model, basis, flow, cfg, geometry, grids, fluid, window_areas_t
    )
    model.train()
    text = json.dumps(audit, indent=2, default=float)
    (run_dir / f"audit_{step:06d}.json").write_text(text)
    (run_dir / "audit_scalars.json").write_text(text)
    return audit


def install_stop_handlers() -> dict[str, bool]:
    """Route SIGINT/SIGTERM to a stop flag instead of raising KeyboardInterrupt mid-step.

    The handler never raises: a KeyboardInterrupt inside a backward pass would leave the autograd
    graph and the run directory in an unknown state. The training loop checks the flag at the top
    of every step, finishes the step in flight, and ``main`` writes ``model_interrupted.pth`` and
    ``model_latest.pth`` before returning.
    """
    log = logging.getLogger("scalars")
    state = {"stop": False}

    def _request_stop(signum: int, frame: object) -> None:
        log.warning(
            "signal %s: finishing the current step and saving",
            signal.Signals(signum).name,
        )
        state["stop"] = True

    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    return state


def main(argv: Sequence[str] | None = None) -> int:
    """Train one scalar model through both stages, writing artefacts under outputs/<date>/<tag>."""
    cfg = parse_args(sys.argv[1:] if argv is None else argv)
    device = resolve_device(cfg.device)
    dtype = dtype_for(device)
    run_dir = resolve_run_dir(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(run_dir / "launch.log"),
        ],
    )
    log = logging.getLogger("scalars")
    (run_dir / "run_config.json").write_text(
        json.dumps(asdict(cfg), default=str, indent=2)
    )
    geometry = load_geometry(cfg.geometry_dir)
    scalar_scales = make_scalar_scales(geometry, cfg)
    cache = run_dir / (
        f"distance_grids_v1_{cfg.grid_dims[0]}x{cfg.grid_dims[1]}x{cfg.grid_dims[2]}.npz"
    )
    if cache.exists():
        grids = load_grids(cache)
    else:
        grids = build_grids(
            geometry,
            dims=cfg.grid_dims,
            pad=cfg.grid_pad,
            smooth_voxels=cfg.grid_smooth_voxels,
        )
        save_grids(grids, cache)
    fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geometry))
    for patch in list(geometry.inlets) + list(geometry.doors):
        assert_patch_is_open(
            patch,
            FluidMask(grids.mask, 0.12, closed_windows=geometry.closed_windows),
            0.12,
            spacing=max(grids.mask.spacing),
        )
    wall_pool = wall_surface_pool(grids.mask, fluid, geometry, band=0.04)
    wall_pool_normals = wall_normals(wall_pool, grids.mask)
    flow = FrozenFlowBackbone(cfg.flow_checkpoint, device=device)
    assert_compatible_geometry(flow.scales, scalar_scales)
    log.info("flow backbone %s sha256=%s", flow.path, flow.fingerprint[:12])
    basis = InitialFieldBasis.from_geometry(geometry, scalar_scales)
    occupancy = OccupancySpotField(spot_coords_m(), grids.domain, fluid).to(
        device=device, dtype=dtype
    )
    model = ConditionedScalarsRFFMLP().to(device=device, dtype=dtype)
    attached = model.attach_flow_prior(
        flow.model, str(flow.payload.get("model_arch", ""))
    )
    model.vent_prior.to(device=device, dtype=dtype)
    log.info(
        "ventilation prior %s (n_f=%d, has_prior=%s)",
        "attached" if attached else "unavailable",
        model.vent_prior.n_f,
        bool(model.vent_prior.has_prior.item()),
    )
    window_areas_t = torch.as_tensor(
        [patch.area for patch in geometry.inlets], dtype=dtype, device=device
    )
    slice_points = plan_slice(geometry, grids.mask, fluid)
    progress_setup = move_scenario_setup(
        scalar_progress_scenario(), device=device, dtype=dtype
    )
    progress_dir = run_dir / "progress"
    rng = np.random.default_rng(cfg.seed)
    optimiser = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.stage1_lr_start,
        betas=(0.9, 0.999),
    )
    balancer = LossBalancer(
        SCALAR_LOSS_KEYS,
        alpha=cfg.balance_alpha,
        beta=cfg.balance_beta,
        enabled=cfg.balance_enabled,
        floors=balancer_floors(cfg),
    )
    history_path = run_dir / "loss_history.csv"
    if cfg.resume and history_path.exists() and history_path.stat().st_size > 0:
        if history_path.read_text().splitlines()[0] + "\n" != loss_header():
            raise ValueError(
                f"{history_path} has a different loss header; resume from a matching run"
            )
    else:
        write_loss_header(history_path)
    history: list[dict[str, object]] = []
    global_step = 0
    rar_bank: np.ndarray | None = None
    stages = scalar_stage_plan(cfg)
    last_audit_step = -1
    state = install_stop_handlers()
    started = time.monotonic()
    elapsed_offset = 0.0
    resume_stage = 1
    resume_stage_step = 0
    if cfg.resume:
        saved_model, _, saved_basis, payload = load_scalar_checkpoint(
            cfg.resume, device=device
        )
        saved_flow = payload.get("flow", {})
        if (
            not isinstance(saved_flow, Mapping)
            or saved_flow.get("sha256") != flow.fingerprint
        ):
            recorded = (
                saved_flow.get("sha256") if isinstance(saved_flow, Mapping) else None
            )
            raise ValueError(
                f"{cfg.resume} records flow {recorded!r}; this run loads "
                f"{flow.fingerprint!r}. A scalar checkpoint belongs to the exact flow file "
                "it was trained against."
            )
        if not basis_matches_saved(saved_basis, basis):
            raise ValueError(f"{cfg.resume} was built for a different room basis")
        model.load_state_dict(saved_model.state_dict())
        model.train()
        global_step = int(payload["iteration"])
        resume_stage = max(1, int(payload["stage_index"]))
        resume_stage_step = scalar_stage_step_from_payload(payload, stages, global_step)
        if payload.get("optimiser") is not None:
            optimiser.load_state_dict(payload["optimiser"])
        else:
            log.warning(
                "resume: %s carries no optimiser state; Adam restarts from zero moments",
                cfg.resume,
            )
        saved_weights = payload.get("balancer_weights")
        if isinstance(saved_weights, Mapping):
            floors = balancer_floors(cfg)
            for key, value in saved_weights.items():
                if key in balancer.weights:
                    balancer.weights[key] = max(
                        float(value), float(floors.get(key, 0.0))
                    )
        saved_history = payload.get("history") or []
        if saved_history and isinstance(saved_history[-1], Mapping):
            elapsed_offset = float(saved_history[-1].get("seconds", 0.0))
        if (run_dir / f"audit_{global_step:06d}.json").exists():
            last_audit_step = global_step
        log.info(
            "resumed from %s at step %d, stage %d, stage step %d",
            cfg.resume,
            global_step,
            resume_stage,
            resume_stage_step,
        )
    completed_steps = 0
    for stage_index, stage in enumerate(stages, start=1):
        if stage_index < resume_stage:
            continue
        start_step = resume_stage_step if stage_index == resume_stage else 0
        if start_step >= stage.steps:
            continue
        completed_steps = start_step
        stage_started = time.monotonic()
        for step in range(start_step, stage.steps):
            if state["stop"]:
                break
            global_step += 1
            coupling = buoyancy_coupling(stage, step)
            lr = cosine_lr(step, stage.steps, stage.lr_start, stage.lr_end)
            for group in optimiser.param_groups:
                group["lr"] = lr
            if stage.rar and step % cfg.rar_every == 0:
                rar_bank = refresh_rar_bank(
                    model,
                    basis,
                    occupancy,
                    flow,
                    cfg,
                    geometry,
                    grids,
                    fluid,
                    rng,
                    coupling,
                    window_areas_t,
                )
            batch = make_scalar_batch(
                cfg,
                geometry,
                grids,
                fluid,
                wall_pool,
                wall_pool_normals,
                rng,
                device=str(device),
                interior_points=stage.interior,
                rar_bank=rar_bank if stage.rar else None,
            )
            losses = compute_loss_terms(
                model,
                basis,
                occupancy,
                flow,
                batch,
                cfg,
                coupling,
                batch.window_areas,
            )
            weights = balancer.update(
                {key: value.detach() for key, value in losses.items()}
            )
            total = sum(weights[key] * losses[key] for key in SCALAR_LOSS_KEYS)
            optimiser.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimiser.step()
            completed_steps = step + 1
            row = {
                "step": global_step,
                "stage": stage_index,
                "stage_step": step,
                "lr": lr,
                "total": float(total.detach()),
            }
            row.update({key: float(losses[key].detach()) for key in SCALAR_LOSS_KEYS})
            row["seconds"] = elapsed_offset + time.monotonic() - started
            history.append(row)
            with history_path.open("a") as handle:
                handle.write(
                    f"{row['step']},{row['stage']},{row['stage_step']},"
                    f"{row['seconds']:.1f},{row['lr']:.6g},{row['total']:.6g},"
                    + ",".join(f"{row[key]:.6g}" for key in SCALAR_LOSS_KEYS)
                    + ","
                    + ",".join(f"{weights[key]:.4f}" for key in SCALAR_LOSS_KEYS)
                    + "\n"
                )
            if step % cfg.log_every == 0:
                done = step + 1
                rate = (time.monotonic() - stage_started) / max(done, 1)
                terms = " ".join(f"{key} {row[key]:.1e}" for key in SCALAR_LOSS_KEYS)
                log.info(
                    "Stage %d %s | %d/%d | total %.3e | %s | lr %.2e | "
                    "%.2f s/step | ETA %s",
                    stage_index,
                    stage.label,
                    done,
                    stage.steps,
                    row["total"],
                    terms,
                    lr,
                    rate,
                    time.strftime("%Hh%M", time.gmtime(rate * (stage.steps - done))),
                )
            if step % cfg.progress_every == 0 or step == stage.steps - 1:
                model.eval()
                progress_samples = [
                    (
                        tau_value,
                        predict_at_points(
                            model,
                            basis,
                            progress_setup,
                            0,
                            slice_points,
                            tau_value,
                            window_areas_t,
                        ),
                    )
                    for tau_value in PROGRESS_TAUS
                ]
                model.train()
                progress_path = progress_dir / f"iter_{global_step:06d}.png"
                plot_scalars_progress(
                    progress_path,
                    geometry,
                    grids.mask,
                    slice_points,
                    progress_samples,
                    step=global_step,
                    stage=stage_index,
                    total_loss=float(row["total"]),
                )
                show_image(
                    progress_path,
                    panels=cfg.terminal_panels,
                    enabled=cfg.terminal_images,
                    cfg_protocol=cfg.terminal_protocol,
                )
            if (step + 1) % cfg.save_every == 0 or step == stage.steps - 1:
                save_scalar_checkpoint(
                    run_dir / "model_latest.pth",
                    model,
                    cfg,
                    basis,
                    flow,
                    scalar_scales,
                    history,
                    global_step,
                    stage_index,
                    stage_step=step + 1,
                    optimiser=optimiser,
                    balancer_weights=balancer.weights,
                )
            if cfg.audit_every > 0 and global_step % cfg.audit_every == 0:
                audit = write_scalar_audit(
                    run_dir,
                    model,
                    basis,
                    flow,
                    cfg,
                    geometry,
                    grids,
                    fluid,
                    window_areas_t,
                    global_step,
                )
                last_audit_step = global_step
                log.info(
                    "audit at step %d all_passed=%s",
                    global_step,
                    audit["all_passed"],
                )
        if state["stop"]:
            break
        save_scalar_checkpoint(
            run_dir / f"model_stage{stage_index}.pth",
            model,
            cfg,
            basis,
            flow,
            scalar_scales,
            history,
            global_step,
            stage_index,
            stage_step=stage.steps,
            optimiser=optimiser,
            balancer_weights=balancer.weights,
        )
    if state["stop"]:
        for name in ("model_interrupted.pth", "model_latest.pth"):
            save_scalar_checkpoint(
                run_dir / name,
                model,
                cfg,
                basis,
                flow,
                scalar_scales,
                history,
                global_step,
                stage_index,
                stage_step=completed_steps,
                optimiser=optimiser,
                balancer_weights=balancer.weights,
            )
    else:
        save_scalar_checkpoint(
            run_dir / "model_final.pth",
            model,
            cfg,
            basis,
            flow,
            scalar_scales,
            history,
            global_step,
            len(stages),
            stage_step=stages[-1].steps,
            optimiser=optimiser,
            balancer_weights=balancer.weights,
        )
    if cfg.audit_on_end and last_audit_step != global_step:
        audit = write_scalar_audit(
            run_dir,
            model,
            basis,
            flow,
            cfg,
            geometry,
            grids,
            fluid,
            window_areas_t,
            global_step,
        )
        log.info("audit all_passed=%s", audit["all_passed"])
    if state["stop"]:
        log.warning(
            "stopped at step %d; wrote model_interrupted.pth and model_latest.pth in %s",
            global_step,
            run_dir,
        )
    else:
        log.info("finished %d steps; artefacts in %s", global_step, run_dir)
    return 0


def closed_room_expected_delta(
    n_people: int, seconds: float, volume_m3: float
) -> dict[str, float]:
    """Uniform closed-room accumulation of dry CO2, moisture and sensible heat."""
    return {
        "co2_ppm": float(n_people) * SOURCE_CO2 * seconds / volume_m3,
        "x_h2o": float(n_people) * SOURCE_H2O * seconds / volume_m3,
        "temp_c": float(n_people) * SOURCE_HEAT * seconds / volume_m3,
    }


def closed_room_expected_delta_robin(
    n_people: int, seconds: float, volume_m3: float, wall_area_m2: float
) -> dict[str, float]:
    """Closed-room accumulation; temperature includes the Robin wall heat loss.

    dT/dt = N S/V - (A gamma_wall / V) (T - T_room) gives
    T - T_room = N S / (A gamma_wall) * (1 - exp(-A gamma_wall t / V)).
    """
    base = closed_room_expected_delta(n_people, seconds, volume_m3)
    k_wall = wall_area_m2 * GAMMA_WALL / volume_m3
    if k_wall > 0.0:
        base["temp_c"] = (
            float(n_people)
            * SOURCE_HEAT
            / (wall_area_m2 * GAMMA_WALL)
            * (1.0 - math.exp(-k_wall * seconds))
        )
    return base


def move_scenario_setup(
    setup: ScenarioSetup, device: torch.device | str, dtype: torch.dtype
) -> ScenarioSetup:
    """Move every conditioning tensor of a scenario setup onto one device/dtype."""
    return ScenarioSetup(
        **{
            name: getattr(setup, name).to(device=device, dtype=dtype)
            for name in setup.__dataclass_fields__
        }
    )


def audit_setup(
    n_people: int,
    window_mus: Sequence[float],
    c_amb_ppm: float,
    t_in_c: float,
    rh_in_pct: float,
    t_room_c: float,
    mean_co2_ppm: float = 420.0,
    mean_rh_pct: float = 50.0,
    mean_temp_c: float = 20.0,
) -> ScenarioSetup:
    """A single scenario with a uniform initial field (Phi_0 beta0 only)."""
    mus = torch.as_tensor(np.asarray(window_mus, dtype=np.float32)).reshape(1, 6)
    t_in = torch.tensor([t_in_c], dtype=torch.float32)
    t_room = torch.tensor([t_room_c], dtype=torch.float32)
    x_in = torch.tensor([float(rh_to_xh2o_np(t_in_c, rh_in_pct))], dtype=torch.float32)
    coefficients = torch.zeros((1, 3, 12), dtype=torch.float32)
    coefficients[0, 0, 0] = mean_co2_ppm
    coefficients[0, 1, 0] = float(rh_to_xh2o_np(mean_temp_c, mean_rh_pct))
    coefficients[0, 2, 0] = mean_temp_c
    mask = torch.zeros((1, N_MAX), dtype=torch.float32)
    count = int(max(0, min(N_MAX, n_people)))
    if count:
        mask[0, :count] = 1.0
    return ScenarioSetup(
        coefficients=coefficients,
        blob_centres_m=torch.zeros((1, 2, 3), dtype=torch.float32),
        blob_amplitudes=torch.zeros((1, 3, 2), dtype=torch.float32),
        n_people=torch.tensor([float(count)], dtype=torch.float32),
        active_mask=mask,
        window_mus=mus,
        t_in_c=t_in,
        t_room_c=t_room,
        c_amb_ppm=torch.tensor([c_amb_ppm], dtype=torch.float32),
        x_in=x_in,
        theta_in=(t_in - T_MIN_C) / DELTA_T_C,
        theta_room=(t_room - T_MIN_C) / DELTA_T_C,
    )


def predict_at_points(
    model: ConditionedScalarsRFFMLP,
    basis: InitialFieldBasis,
    setup: ScenarioSetup,
    index: int,
    points_m: np.ndarray,
    tau_value: float,
    window_areas_t: torch.Tensor,
) -> np.ndarray:
    """(N, 3) physical predictions for one scenario at a single tau, no autograd."""
    dtype = setup.coefficients.dtype
    device = setup.coefficients.device
    centre = torch.as_tensor(basis.centre, dtype=dtype, device=device)
    points = torch.as_tensor(points_m, dtype=dtype, device=device)
    x_tilde = (points - centre) / float(basis.l_ref)
    tau = torch.full((points.shape[0], 1), float(tau_value), dtype=dtype, device=device)
    cond = scenario_conditioning(setup, index, basis, window_areas_t)
    with torch.no_grad():
        delta_vent, mu, theta_in, theta_room = scenario_prior_inputs(
            setup, index, points.shape[0]
        )
        pred = evaluate_scalar_model(
            model,
            basis,
            x_tilde,
            tau,
            cond,
            setup.coefficients[index],
            setup.blob_centres_m[index],
            setup.blob_amplitudes[index],
            delta_vent,
            mu,
            theta_in,
            theta_room,
            deriv_order=0,
        )[0]
    return pred.detach().cpu().numpy()


def scalar_progress_scenario() -> ScenarioSetup:
    """Fixed representative scenario for progress images: 15 people, windows half open."""
    return audit_setup(
        15,
        [0.5] * 6,
        c_amb_ppm=420.0,
        t_in_c=16.0,
        rh_in_pct=45.0,
        t_room_c=22.0,
        mean_co2_ppm=900.0,
        mean_rh_pct=50.0,
        mean_temp_c=22.0,
    )


def progress_panel_specs(
    predictions: np.ndarray,
) -> list[tuple[str, str, np.ndarray, str, float, float]]:
    """(label, title, values, cmap, vmin, vmax) for the four progress panels.

    Each window has the fixed width ``2 * half`` centred on that field's mean: the spatial
    structure fills the colour map at every iteration and two steps stay comparable by eye. The
    absolute mean and the data range are in the title.
    """
    pred = np.asarray(predictions, dtype=np.float64)
    dry = pred[:, 0]
    x_h2o = pred[:, 1]
    temp = pred[:, 2]
    wet = dry * (1.0 - x_h2o)
    rh = xh2o_to_rh_np(temp, x_h2o)
    fields = (
        ("dry CO2 [ppm]", dry, "viridis", PROGRESS_CO2_HALF_RANGE),
        ("wet CO2 [ppm]", wet, "viridis", PROGRESS_CO2_HALF_RANGE),
        ("relative humidity [%]", rh, "Blues", PROGRESS_RH_HALF_RANGE),
        ("temperature [C]", temp, "coolwarm", PROGRESS_TEMP_HALF_RANGE),
    )
    panels: list[tuple[str, str, np.ndarray, str, float, float]] = []
    for label, values, cmap, half in fields:
        mean = float(values.mean())
        title = (
            f"{label}  mean {mean:.1f}  "
            f"[{float(values.min()):.1f}, {float(values.max()):.1f}]"
        )
        panels.append((label, title, values, cmap, mean - half, mean + half))
    return panels


# The three scalar times the progress figure draws: t = 0, 10 s and 300 s (tau = t / 300).
PROGRESS_TAUS: tuple[float, ...] = (0.0, 10.0 / HORIZON_S, 1.0)


def progress_row_bounds(
    samples: Sequence[tuple[float, np.ndarray]],
) -> dict[str, tuple[float, float]]:
    """Field label -> (low, high) over every time shown, so one row scale is shared and unclipped.

    The per-time fixed-width windows of ``progress_panel_specs`` are centred on each time's own
    mean; used as the row scale they clip the tau = 0 column (the initial field is ~470 ppm above
    the steady field for CO2) or, centred on the union mean, clip both ends -- the temporal swing
    is wider than the spatial span. The union min/max over the three slices is therefore the row
    scale; the exact mean and range stay printed in every panel title.
    """
    bounds: dict[str, tuple[float, float]] = {}
    for _tau, pred in samples:
        for label, _title, values, _cmap, _low, _high in progress_panel_specs(pred):
            lo, hi = float(np.min(values)), float(np.max(values))
            if label in bounds:
                lo = min(lo, bounds[label][0])
                hi = max(hi, bounds[label][1])
            bounds[label] = (lo, hi)
    return {
        label: (lo - 0.5, hi + 0.5) if hi <= lo else (lo, hi)
        for label, (lo, hi) in bounds.items()
    }


def plot_scalars_progress(
    path: Path,
    geometry: Geometry,
    grid: DistanceGrid,
    slice_points: np.ndarray,
    samples: Sequence[tuple[float, np.ndarray]],
    *,
    step: int,
    stage: int | None = None,
    total_loss: float | None = None,
) -> None:
    """Plan-view map of dry/wet CO2, RH and temperature at each ``(tau, predictions)`` in samples.

    Four rows (one per field) x one column per time, one shared colour scale per row
    (``progress_row_bounds``: the union over the times shown), the mean and data range of each
    panel printed in its title.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = np.asarray(slice_points, dtype=np.float64)
    b = geometry.bounds
    z_mid = 0.5 * (b[4] + b[5])
    xs = grid.origin[0] + np.arange(grid.dims[0]) * grid.spacing[0]
    ys = grid.origin[1] + np.arange(grid.dims[1]) * grid.spacing[1]
    zs = grid.origin[2] + np.arange(grid.dims[2]) * grid.spacing[2]
    k = int(np.argmin(np.abs(zs - z_mid)))

    specs = [progress_panel_specs(pred) for _tau, pred in samples]
    bounds = progress_row_bounds(samples)
    n_rows = len(specs[0])
    n_cols = len(samples)
    figure, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5.2 * n_cols, 3.9 * n_rows),
        dpi=110,
        constrained_layout=True,
        squeeze=False,
    )
    for row in range(n_rows):
        label = specs[0][row][0]
        cmap = specs[0][row][3]
        low, high = bounds[label]
        row_images = []
        for column, ((tau_value, _pred), panels) in enumerate(zip(samples, specs)):
            _label, title, values, _cmap, _low, _high = panels[row]
            axis = axes[row][column]
            image = axis.scatter(
                points[:, 0],
                points[:, 1],
                c=values,
                cmap=cmap,
                s=9,
                vmin=low,
                vmax=high,
            )
            axis.contour(
                xs,
                ys,
                grid.values[:, :, k].T,
                levels=[0.05],
                colors="black",
                linewidths=0.8,
            )
            axis.set_title(f"t = {tau_value * HORIZON_S:.0f} s | {title}", fontsize=9)
            axis.set_xlabel("x [m]")
            axis.set_ylabel("y [m]")
            axis.set_aspect("equal")
            row_images.append(image)
        figure.colorbar(row_images[-1], ax=list(axes[row]), shrink=0.85, label=label)
    header = f"scalar prediction at t = 0, 10, 300 s, z = {z_mid:.2f} m, step {step}"
    if stage is not None:
        header += f", stage {stage}"
    if total_loss is not None:
        header += f", total {total_loss:.2e}"
    figure.suptitle(header, fontsize=12)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


# assessment acceptance tolerance (coupled_scalar_pinn_training_fixes_and_evaluation_plan.md)
S1_TEMP_REL_TOL = 0.10


def audit_scalars_field(
    model: ConditionedScalarsRFFMLP,
    basis: InitialFieldBasis,
    flow: FrozenFlowBackbone,
    cfg: ScalarConfig,
    geometry: Geometry,
    grids: Grids,
    fluid: np.ndarray,
    window_areas_t: torch.Tensor,
    samples: int = 256,
    seed: int = 0,
) -> dict[str, object]:
    """S1-S6 data-free internal-consistency gates (never a validation against reality)."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    rng = np.random.default_rng(seed)
    points = sample_interior(
        samples, grids.mask, fluid, geometry, rng, mix=(1.0, 0.0, 0.0, 0.0)
    ).points
    volume = float(fluid.sum()) * float(np.prod(grids.domain.spacing))
    areas_t = window_areas_t.to(device=device, dtype=dtype)
    numbers: dict[str, object] = {}

    def put_device(setup: ScenarioSetup) -> ScenarioSetup:
        return move_scenario_setup(setup, device=device, dtype=dtype)

    def value(setup: ScenarioSetup, tau: float, pts: np.ndarray = None) -> np.ndarray:
        moved = put_device(setup)
        return predict_at_points(
            model, basis, moved, 0, points if pts is None else pts, tau, areas_t
        )

    # S1 closed-room accumulation (30 people, all windows shut)
    base = audit_setup(30, [0.0] * 6, 420.0, 16.0, 40.0, 20.0)
    before = value(base, 0.0).mean(axis=0)
    after = value(base, 1.0).mean(axis=0)
    expected = closed_room_expected_delta_robin(
        30, HORIZON_S, volume, fluid_wall_area_m2(geometry)
    )
    delta_co2 = float(after[0] - before[0])
    delta_x = float(after[1] - before[1])
    delta_temp = float(after[2] - before[2])
    numbers.update(
        S1_delta_co2_ppm=delta_co2,
        S1_expected_co2_ppm=expected["co2_ppm"],
        S1_delta_x_h2o=delta_x,
        S1_expected_x_h2o=expected["x_h2o"],
        S1_delta_temp_c=delta_temp,
        S1_expected_temp_c=expected["temp_c"],
    )
    err_co2 = abs(delta_co2 - expected["co2_ppm"]) / expected["co2_ppm"]
    err_x = abs(delta_x - expected["x_h2o"]) / expected["x_h2o"]
    err_temp = abs(delta_temp - expected["temp_c"]) / expected["temp_c"]
    numbers["S1_co2_rel_err"] = err_co2
    numbers["S1_x_rel_err"] = err_x
    numbers["S1_temp_rel_err"] = err_temp
    numbers["S1_pass"] = bool(
        err_co2 < 0.04 and err_x < 0.04 and err_temp < S1_TEMP_REL_TOL
    )

    # S2 empty-room flushing towards outdoor conditions at observable tau values
    flush = audit_setup(0, [0.5] * 6, 420.0, 16.0, 40.0, 28.0, 1400.0, 70.0, 28.0)
    s2_taus = (0.0, 0.05, 0.20, 1.0)
    s2_means = [value(flush, tau).mean(axis=0) for tau in s2_taus]
    numbers["S2_taus"] = list(s2_taus)
    numbers["S2_co2_means"] = [float(mean[0]) for mean in s2_means]
    numbers["S2_x_means"] = [float(mean[1]) for mean in s2_means]
    numbers["S2_temp_means"] = [float(mean[2]) for mean in s2_means]
    numbers["S2_pass"] = bool(
        all(
            s2_means[i][field] > s2_means[i + 1][field]
            for field in range(3)
            for i in range(len(s2_means) - 1)
        )
    )

    # S3 selective window_4 (index 3 at mu = 0.8), all three scalars
    mus = [0.0] * 6
    mus[3] = 0.8
    selective = audit_setup(0, mus, 420.0, 16.0, 40.0, 24.0, 1400.0, 50.0, 24.0)
    near = np.array(
        [
            [x, y, z]
            for x in np.linspace(8.5, 11.5, 4)
            for y in np.linspace(6.0, 8.0, 3)
            for z in (1.0, 2.0)
        ]
    )
    far = np.array(
        [
            [x, y, z]
            for x in np.linspace(2.0, 5.0, 4)
            for y in np.linspace(1.0, 3.0, 3)
            for z in (1.0, 2.0)
        ]
    )
    near_before = value(selective, 0.0, near).mean(axis=0)
    near_after = value(selective, 1.0, near).mean(axis=0)
    far_before = value(selective, 0.0, far).mean(axis=0)
    far_after = value(selective, 1.0, far).mean(axis=0)
    near_drop = near_before - near_after
    far_drop = far_before - far_after
    numbers.update(
        S3_near_drop_ppm=float(near_drop[0]),
        S3_far_drop_ppm=float(far_drop[0]),
        S3_near_drop_x=float(near_drop[1]),
        S3_far_drop_x=float(far_drop[1]),
        S3_near_drop_temp_c=float(near_drop[2]),
        S3_far_drop_temp_c=float(far_drop[2]),
    )
    # shut-window probes: window 5 is 0.69 m from the open window 4, so only 1, 2 and 6
    # are distant enough to be expected flat; all four are recorded, none gates S3.
    for window in (1, 2, 5, 6):
        probe = SENSOR_COORDS_M[window : window + 1]
        before = value(selective, 0.0, probe).mean(axis=0)
        after = value(selective, 1.0, probe).mean(axis=0)
        numbers[f"S3_window_{window}_co2_drop_ppm"] = float(before[0] - after[0])
        numbers[f"S3_window_{window}_x_drop"] = float(before[1] - after[1])
        numbers[f"S3_window_{window}_temp_drop_c"] = float(before[2] - after[2])
    numbers["S3_pass"] = bool(
        all(near_drop[field] > far_drop[field] for field in range(3))
        and all(near_drop[field] > 0.0 for field in range(3))
    )

    # S4 occupancy monotonicity at tau = 1, windows shut
    means = []
    for count in (0, 10, 20, 40):
        setup = audit_setup(
            count, [0.0] * 6, 420.0, 16.0, 40.0, 22.0, 800.0, 50.0, 22.0
        )
        means.append(value(setup, 1.0).mean(axis=0))
    table = np.stack(means, axis=0)  # (4, 3) for N = 0, 10, 20, 40
    slopes = np.diff(table, axis=0)
    numbers.update(
        S4_slopes_co2=float(slopes[:, 0].min()),
        S4_slopes_h2o=float(slopes[:, 1].min()),
        S4_slopes_temp=float(slopes[:, 2].min()),
    )
    numbers["S4_pass"] = bool((slopes > 0.0).all())

    # S5 psychrometric bounds (unclamped RH) and cooling-at-constant-x property
    probe = put_device(flush)
    pred_flush = predict_at_points(model, basis, probe, 0, points, 1.0, areas_t)
    raw_rh = xh2o_to_rh_np(pred_flush[:, 2], pred_flush[:, 1])
    numbers["S5_rh_min"] = float(raw_rh.min())
    numbers["S5_rh_max"] = float(raw_rh.max())
    cooling = xh2o_to_rh_np(pred_flush[:, 2] - 2.0, pred_flush[:, 1])
    numbers["S5_pass"] = bool(
        float(raw_rh.min()) >= 0.0
        and float(raw_rh.max()) <= 100.0
        and bool((cooling > raw_rh).all())
    )

    # S7 progress-scenario bounds at t = 300 s (the figure's scenario): with non-negative
    # sources the minimum principle keeps every point above min(phi0_min, phi_in) for CO2 and
    # min(phi0_min, T_in, T_room) for temperature, and RH must stay inside [0, 100] %.
    progress_setup = scalar_progress_scenario()
    progress_pred = value(progress_setup, 1.0)
    x_progress = torch.as_tensor(
        (points - basis.centre) / basis.l_ref, dtype=progress_setup.coefficients.dtype
    )
    phi0_progress = (
        evaluate_initial_field(
            x_progress,
            progress_setup.coefficients[0],
            basis,
            progress_setup.blob_centres_m[0],
            progress_setup.blob_amplitudes[0],
        )
        .detach()
        .cpu()
        .numpy()
    )
    co2_floor = float(
        min(phi0_progress[:, 0].min(), float(progress_setup.c_amb_ppm[0]))
    )
    temp_floor = float(
        min(
            phi0_progress[:, 2].min(),
            float(progress_setup.t_in_c[0]),
            float(progress_setup.t_room_c[0]),
        )
    )
    progress_rh = xh2o_to_rh_np(progress_pred[:, 2], progress_pred[:, 1])
    co2_min = float(progress_pred[:, 0].min())
    temp_min = float(progress_pred[:, 2].min())
    numbers.update(
        S7_co2_min_ppm=co2_min,
        S7_temp_min_c=temp_min,
        S7_rh_min_pct=float(progress_rh.min()),
        S7_rh_max_pct=float(progress_rh.max()),
        max_under_co2_ppm=max(0.0, co2_floor - co2_min),
        max_under_temp_c=max(0.0, temp_floor - temp_min),
        max_rh_violation_pct=float(
            max(0.0, float(np.maximum(-progress_rh, progress_rh - 100.0).max()))
        ),
    )
    numbers["S7_pass"] = bool(
        numbers["max_under_co2_ppm"] == 0.0
        and numbers["max_under_temp_c"] == 0.0
        and numbers["max_rh_violation_pct"] == 0.0
    )

    # S6 hard t=0 constraint at the 25 anchors, through the prior-corrected field: the
    # prior's time gate is g(0) = 0, so the audit checks that the prior path itself is
    # exactly phi0 at tau = 0 rather than only the prior-free 4-argument branch.
    anchor_setup = put_device(base)
    anchors = torch.as_tensor(
        (ANCHOR_COORDS_M - basis.centre) / basis.l_ref, dtype=dtype, device=device
    )
    cond = scenario_conditioning(anchor_setup, 0, basis, areas_t)
    phi0 = evaluate_initial_field(
        anchors,
        anchor_setup.coefficients[0],
        basis,
        anchor_setup.blob_centres_m[0],
        anchor_setup.blob_amplitudes[0],
    )
    tau_zero = torch.zeros((anchors.shape[0], 1), dtype=dtype, device=device)
    delta_s6, mu_s6, theta_in_s6, theta_room_s6 = scenario_prior_inputs(
        anchor_setup, 0, anchors.shape[0]
    )
    with torch.no_grad():
        pred0 = evaluate_scalar_model(
            model,
            basis,
            anchors,
            tau_zero,
            cond,
            anchor_setup.coefficients[0],
            anchor_setup.blob_centres_m[0],
            anchor_setup.blob_amplitudes[0],
            delta_s6,
            mu_s6,
            theta_in_s6,
            theta_room_s6,
            deriv_order=0,
        )[0]
    error = float((pred0 - phi0).abs().max())
    numbers["S6_t0_max_error"] = error
    numbers["S6_pass"] = bool(error < 1e-6)
    numbers["all_passed"] = bool(all(bool(numbers[f"S{i}_pass"]) for i in range(1, 7)))
    return numbers


if __name__ == "__main__":
    raise SystemExit(main())
