# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""36D openings-aware 3D room Navier-Stokes + CO2 dispersion + energy PINN.

Maps, in raw physical units:

    (x, y, z, t,
     probe_0..probe_door_2 CO2 (centre, 6 windows, 2 doors),
     W_1..W_6 each (velocity, co2),
     D_1..D_2 each (velocity))
        -> (u, v, w, p, c [ppm], N [people/m3])

The CO2 equation is the conservation form dc/dt + div(u c) - D lap(c) - N*kappa = 0
(training/openings_physics.py). Occupancy N is an OUTPUT: mass balance infers the head count from
the measured concentrations, so nothing has to measure people. The horizon is 300 s because the
sensor network reports every 60 s, and the initial condition is anchored directly at the nine
probe points - no reconstruction, no interpolation kernel in the trainer.

Ordered feature names go into every checkpoint as `input_layout` / `output_layout`; that metadata,
not a literal index, is what the inference client trusts (training/openings_inputs.py).

All configuration lives in config_openings.yaml at the repo root.
"""

import os
import signal
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
GEOM_DIR = os.path.join(REPO_ROOT, "geometries")

import hydra
import numpy as np
import pyvista as pv
import torch
from omegaconf import DictConfig
from torch.optim import Adam

from physicsnemo.mesh.io import from_pyvista
from physicsnemo.mesh.sampling import sample_random_points_on_cells
from physicsnemo.models.mlp.fully_connected import FullyConnected
from physicsnemo.nn import get_activation
from physicsnemo.utils.logging import PythonLogger
from training.checkpoint_utils import save_training_checkpoint
from training.geometry_utils import (
    extract_room_domain,
    split_walls_and_obstacles,
    exclude_obstacle_volumes,
    verify_flow_direction,
    select_windows,
    split_doors,
    find_seated_breathing_center,
)
from training.openings_inputs import PROBE_COUNT, build_input_layout, build_output_layout, probe_names
from training.openings_physics import (
    compute_mass_balance_residuals,
    door_boundary_residuals,
    feature_scaling,
    occupancy_penalty,
    resolve_probe_positions,
    source_coefficient,
    window_boundary_residuals,
)


def format_duration(seconds: float) -> str:
    """Format duration in seconds to a human-readable HH:MM:SS or MM:SS string."""
    seconds = max(0, int(seconds))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:d}h {m:02d}m {s:02d}s"
    return f"{m:02d}m {s:02d}s"


def write_pvd_file(pvd_path: str, entries: list) -> None:
    """Write a ParaView Data (PVD) collection referencing VTU time slices."""
    root = ET.Element("VTKFile", type="Collection", version="0.1")
    collection = ET.SubElement(root, "Collection")
    for timestep, filepath in entries:
        ET.SubElement(collection, "DataSet", timestep=str(timestep), file=filepath)
    tree = ET.ElementTree(root)
    os.makedirs(os.path.dirname(os.path.abspath(pvd_path)), exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(pvd_path, xml_declaration=True, encoding="utf-8")


def load_checkpoint_local(
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: torch.device = torch.device("cpu"),
    resume: bool = False,
    expected_arch: Optional[Dict[str, Any]] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Load a checkpoint written by save_training_checkpoint, optionally resuming iteration count.

    Args:
        checkpoint_path: Path to the .pth checkpoint.
        model: Model to load state into.
        optimizer: Optional optimizer to restore.
        device: Device to map tensors onto.
        resume: When True, return the saved iteration so training continues from there.
        expected_arch: Mapping of model_config keys to the values configured for this run.

    Returns:
        Tuple of (start_iteration, metadata).
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model_config = checkpoint.get("model_config")
    if model_config is None and isinstance(checkpoint.get("metadata"), dict):
        model_config = checkpoint["metadata"].get("model_config")
    if expected_arch:
        if model_config is None:
            raise ValueError(
                f"{checkpoint_path} carries no model_config; refusing to load it into a "
                f"{expected_arch.get('num_layers')}x{expected_arch.get('layer_size')} "
                f"[{expected_arch.get('activation')}] model."
            )
        for key, want in expected_arch.items():
            got = model_config.get(key)
            if got != want:
                raise ValueError(
                    f"Checkpoint architecture mismatch on {key!r}: checkpoint has {got!r}, "
                    f"this run expects {want!r}. Change the config or load another checkpoint."
                )

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    metadata = checkpoint.get("metadata", {}) or checkpoint.get("extra_metadata", {}) or {}
    start_iter = int(checkpoint.get("iteration", 0)) if resume else 0
    print(f"Loaded checkpoint {checkpoint_path} (iteration {checkpoint.get('iteration', '?')})")
    return start_iter, metadata


@hydra.main(version_base="1.3", config_path="../", config_name="config_openings.yaml")
def room_trainer_openings(cfg: DictConfig) -> None:
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Accelerating neural network training with Apple Silicon (MPS) 🚀")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        print("Warning: Running on CPU.")

    # ---------------------------------------------------------------- architecture
    arch_activation = str(cfg.arch.activation).lower()
    try:
        # Fail fast, before any STL I/O, with the full list of valid options
        get_activation(arch_activation)
    except KeyError as exc:
        raise ValueError(f"Unknown arch.activation={arch_activation!r}. {exc}") from exc

    arch_num_layers = int(cfg.arch.num_layers)
    arch_layer_size = int(cfg.arch.layer_size)
    skip_connections = bool(cfg.arch.skip_connections)
    weight_norm = bool(cfg.arch.weight_norm)

    # ------------------------------------------------------------------- optimizer
    lr = float(cfg.optimizer.lr)

    # ----------------------------------------------------------------- loss weights
    w_phy = float(cfg.loss_weights.phy)
    w_walls = float(cfg.loss_weights.walls)
    w_windows = float(cfg.loss_weights.windows)
    w_doors = float(cfg.loss_weights.doors)
    w_ic = float(cfg.loss_weights.ic)
    w_sealed = float(cfg.loss_weights.sealed)
    w_occupancy = float(cfg.loss_weights.occupancy)

    # ----------------------------------------------------------------- point counts
    pts_int = int(cfg.points.interior)
    pts_walls = int(cfg.points.walls)
    pts_win = int(cfg.points.windows_per_window)
    pts_doors_per_door = int(cfg.points.doors_per_door)
    pts_ic = int(cfg.points.ic)

    # -------------------------------------------------------------- physics / ranges
    t_max = float(cfg.physics.t_max)
    v_min = float(cfg.physics.v_min)
    v_max = float(cfg.physics.v_max)
    window_co2_min, window_co2_max = (float(v) for v in cfg.physics.window_co2_ppm)
    probe_co2_min, probe_co2_max = (float(v) for v in cfg.physics.probe_co2_ppm)
    closed_probability = float(cfg.physics.closed_probability)
    gate_velocity = float(cfg.physics.gate_velocity)
    tau_ramp = float(cfg.physics.tau_ramp)
    nu = float(cfg.physics.nu)
    rho = float(cfg.physics.rho)
    diffusivity = float(cfg.physics.diffusivity)
    emission_g_s = float(cfg.physics.emission_per_person_g_s)
    breathing_height = float(cfg.physics.breathing_height)
    c_ref = float(cfg.physics.c_ref)
    source_kappa = source_coefficient(emission_g_s)
    beta = float(cfg.physics.beta)
    t_ambient = float(cfg.physics.t_ambient)
    t_alpha = float(cfg.physics.t_alpha)
    t_ref_scale = float(cfg.physics.t_ref_scale)
    probe_temperature_min, probe_temperature_max = (
        float(value) for value in cfg.physics.probe_temperature_c
    )

    # -------------------------------------------------------------------- training
    total_iters = int(cfg.max_iters)
    log_every = int(cfg.log_every)
    snapshot_every = int(cfg.snapshot_every)
    snapshot_resolution = int(cfg.snapshot_resolution)
    log_csv = bool(cfg.log_csv)

    date_str = datetime.now().strftime("%Y-%m-%d")
    subdir = cfg.get("output_subdir") or (
        f"parametric_openings_{arch_activation}_L{arch_num_layers}_W{arch_layer_size}"
    )
    output_dir = os.path.join(REPO_ROOT, "outputs", date_str, subdir)
    os.makedirs(output_dir, exist_ok=True)

    log = PythonLogger(name=f"room_openings_{arch_activation}_L{arch_num_layers}_W{arch_layer_size}")
    # Explicit path is REQUIRED here: PythonLogger.file_logging() defaults to ./launch.log
    # in the cwd AND os.removes the existing file first, which would wipe the baseline
    # trainer's log at the repo root.
    log.file_logging(file_name=os.path.join(output_dir, "launch.log"))

    log.info("Loading STL geometries from geometries/ ...")
    volume_pv = pv.read(os.path.join(GEOM_DIR, "RoomVolume.stl"))
    walls_pv = pv.read(os.path.join(GEOM_DIR, "RoomVolume_Walls.stl"))
    windows_pv = pv.read(os.path.join(GEOM_DIR, "Windows.stl"))
    doors_pv = pv.read(os.path.join(GEOM_DIR, "Doors.stl"))

    # Verify physical flow direction: Windows -> Doors along -Y
    verify_flow_direction(windows_pv, doors_pv)

    # Six kept window bodies (the two outermost are out of scope) and both doors. Nothing is
    # merged and the STL is never re-exported, so the geometry stays what it always was.
    window_bodies = select_windows(windows_pv, drop_from_ends=1)
    door_bodies = split_doors(doors_pv)
    num_windows, num_doors = len(window_bodies), len(door_bodies)
    log.info(f"Using {num_windows} of {len(windows_pv.split_bodies())} window bodies and {num_doors} doors")
    for kind, bodies in (("Window", window_bodies), ("Door", door_bodies)):
        for idx, body in enumerate(bodies, start=1):
            log.info(
                f"  {kind} {idx}: X in [{body.bounds[0]:.2f}, {body.bounds[1]:.2f}], "
                f"Center=({body.center[0]:.2f}, {body.center[1]:.2f}, {body.center[2]:.2f}), "
                f"Area={body.area:.2f} m2"
            )
    mesh_windows = [from_pyvista(body) for body in window_bodies]
    windows_areas = [
        torch.tensor(body.compute_cell_sizes().cell_data["Area"], dtype=torch.float32)
        for body in window_bodies
    ]
    mesh_doors_list = [from_pyvista(body) for body in door_bodies]
    door_areas = [
        torch.tensor(body.compute_cell_sizes().cell_data["Area"], dtype=torch.float32)
        for body in door_bodies
    ]

    # Identify outer walls and any internal obstacle bodies (columns + furniture)
    walls_pv, obstacle_bodies = split_walls_and_obstacles(walls_pv, geom_dir=GEOM_DIR)
    mesh_walls = from_pyvista(walls_pv)

    bounds = volume_pv.bounds
    center = find_seated_breathing_center(volume_pv, breathing_height=breathing_height)

    probes_cfg = cfg.get("probes") or {}
    explicit_probes = probes_cfg.get("explicit")
    probes = resolve_probe_positions(
        tuple(float(b) for b in bounds),
        window_bodies,
        door_bodies,
        explicit=[list(entry) for entry in explicit_probes] if explicit_probes else None,
        drop_from_roof=float(probes_cfg.get("drop_from_roof", 0.33)),
        standoff=float(probes_cfg.get("standoff", 0.70)),
    )
    log.info(f"Probe positions ({'explicit' if explicit_probes else 'derived'}):")
    for probe_index, (probe_x, probe_y, probe_z) in enumerate(probes, start=1):
        log.info(f"  probe {probe_index}: ({probe_x:.3f}, {probe_y:.3f}, {probe_z:.3f})")
    probes_xyz = torch.tensor(probes, dtype=torch.float32, device=device)

    walls_areas = torch.tensor(walls_pv.compute_cell_sizes().cell_data["Area"], dtype=torch.float32)

    layout = build_input_layout(num_windows, num_doors)

    def sample_window_parameters(n_points: int):
        """Velocities and inlet concentrations for the six windows.

        A window is closed with probability `closed_probability`, and closed means exactly 0 m/s:
        the state lives in the velocity, so it must be a hard zero, not a small number.
        """
        velocity = v_min + torch.rand(n_points, num_windows, device=device) * (v_max - v_min)
        closed = torch.bernoulli(
            torch.full((n_points, num_windows), closed_probability, device=device)
        )
        velocity = velocity * (1.0 - closed)
        co2 = window_co2_min + torch.rand(n_points, num_windows, device=device) * (
            window_co2_max - window_co2_min
        )
        return velocity, co2

    def sample_door_parameters(n_points: int):
        """Outlet velocities for the two doors.

        No concentration: a door's CO2 reading is already the value of its probe, and an outlet does
        not need a concentration boundary condition.
        """
        return v_min + torch.rand(n_points, num_doors, device=device) * (v_max - v_min)

    def sample_probe_values(n_points: int):
        """Nine CO2 concentrations and nine temperatures per case, in probe order.

        Temperature is needed because the momentum equation carries a Boussinesq buoyancy term: the
        network has to know how warm each probe is for the predicted temperature field to start from
        the measurement instead of from the ambient reference.
        """
        co2 = probe_co2_min + torch.rand(n_points, PROBE_COUNT, device=device) * (
            probe_co2_max - probe_co2_min
        )
        temperature = probe_temperature_min + torch.rand(
            n_points, PROBE_COUNT, device=device
        ) * (probe_temperature_max - probe_temperature_min)
        return co2, temperature

    # Every feature is mapped to roughly [-1, 1] before it reaches the network. Raw metres, seconds,
    # ppm and kelvin as separate inputs differ by three orders of magnitude, and a tanh MLP fed them
    # saturates in every layer at initialisation: the first run collapsed to a constant field with an
    # identically zero physics residual because no gradient survived. The same numbers are written
    # into the checkpoint, where the serving side applies the identical transform.
    feature_scale_list, feature_offset_list = feature_scaling(
        layout,
        tuple(float(value) for value in bounds),
        t_max,
        (probe_co2_min, probe_co2_max),
        (probe_temperature_min, probe_temperature_max),
        (window_co2_min, window_co2_max),
        (v_min, v_max),
    )
    feature_scale = torch.tensor(feature_scale_list, device=device, dtype=torch.float32)
    feature_offset = torch.tensor(feature_offset_list, device=device, dtype=torch.float32)

    def assemble_features(coords, t, probes, window_params, door_params):
        """Build (n, 36) from named columns, scaled, in the order the checkpoint declares."""
        probe_co2, probe_temperature = probes
        window_v, window_c = window_params
        door_v = door_params
        columns = {
            "x": coords[:, 0:1],
            "y": coords[:, 1:2],
            "z": coords[:, 2:3],
            "t": t,
        }
        for probe_index, name in enumerate(probe_names(layout, "co2")):
            columns[name] = probe_co2[:, probe_index : probe_index + 1]
        for probe_index, name in enumerate(probe_names(layout, "temperature")):
            columns[name] = probe_temperature[:, probe_index : probe_index + 1]
        for k in range(num_windows):
            columns[f"window_{k + 1}_velocity"] = window_v[:, k : k + 1]
            columns[f"window_{k + 1}_inlet_co2"] = window_c[:, k : k + 1]
        for d in range(num_doors):
            columns[f"door_{d + 1}_velocity"] = door_v[:, d : d + 1]
        features = torch.cat([columns[name] for name in layout], dim=1)
        return features * feature_scale + feature_offset

    def sample_boundary_30d(surface_mesh, areas, n_points, current_device):
        """Points on a wall: no-slip only, so the opening parameters just carry the case."""
        cell_indices = torch.multinomial(areas, n_points, replacement=True).to(current_device)
        pts = sample_random_points_on_cells(surface_mesh, cell_indices).to(
            device=current_device, dtype=torch.float32
        )
        t = torch.rand(n_points, 1, device=current_device, dtype=torch.float32) * t_max
        return assemble_features(
            pts,
            t,
            sample_probe_values(n_points),
            sample_window_parameters(n_points),
            sample_door_parameters(n_points),
        )

    def sample_windows(n_points_per_window: int):
        """Points on every window body, each with that window's own target flux.

        Returns the magnitudes as well as the ramped targets: the CO2 gate is computed from the
        magnitude, so a closed window (0 m/s) is gated shut even though the ramp would take time.

        The points are concatenated into ONE leaf tensor before the features are built, because
        `window_boundary_residuals` differentiates the predicted concentration along Y: autograd
        needs the tensor the features were built from, not a second copy of it.
        """
        pts_batches: List[torch.Tensor] = []
        t_batches: List[torch.Tensor] = []
        velocity_batches: List[torch.Tensor] = []
        inlet_batches: List[torch.Tensor] = []
        window_of_point: List[torch.Tensor] = []

        for index, body_mesh in enumerate(mesh_windows):
            cell_indices = torch.multinomial(
                windows_areas[index], n_points_per_window, replacement=True
            ).to(device)
            pts_batches.append(
                sample_random_points_on_cells(body_mesh, cell_indices).to(
                    device=device, dtype=torch.float32
                )
            )
            t_batches.append(
                torch.rand(n_points_per_window, 1, device=device, dtype=torch.float32) * t_max
            )
            window_v, window_c = sample_window_parameters(n_points_per_window)
            velocity_batches.append(window_v)
            inlet_batches.append(window_c)
            window_of_point.append(
                torch.full((n_points_per_window,), index, device=device, dtype=torch.long)
            )

        pts = torch.cat(pts_batches, dim=0).requires_grad_(True)  # sealed-window term differentiates in Y
        t = torch.cat(t_batches, dim=0)
        window_v = torch.cat(velocity_batches, dim=0)
        window_c = torch.cat(inlet_batches, dim=0)
        # Each point's own window column: the through-flow it is subject to.
        selector = torch.cat(window_of_point).view(-1, 1)
        velocity = window_v.gather(1, selector)
        inlet_co2 = window_c.gather(1, selector)

        features = assemble_features(
            pts,
            t,
            sample_probe_values(pts.shape[0]),
            (window_v, window_c),
            sample_door_parameters(pts.shape[0]),
        )
        target = velocity * torch.tanh(3.0 * t / tau_ramp)
        return features, pts, target, velocity, inlet_co2

    def sample_doors(n_points_per_door: int):
        """Points on every door, each with that door's own outlet flux (velocity only)."""
        feature_batches, target_batches = [], []
        for index, body_mesh in enumerate(mesh_doors_list):
            cell_indices = torch.multinomial(
                door_areas[index], n_points_per_door, replacement=True
            ).to(device)
            pts = sample_random_points_on_cells(body_mesh, cell_indices).to(
                device=device, dtype=torch.float32
            )
            t = torch.rand(n_points_per_door, 1, device=device, dtype=torch.float32) * t_max
            door_params = sample_door_parameters(n_points_per_door)
            feature_batches.append(
                assemble_features(
                    pts,
                    t,
                    sample_probe_values(n_points_per_door),
                    sample_window_parameters(n_points_per_door),
                    door_params,
                )
            )
            target_batches.append(door_params[:, index : index + 1] * torch.tanh(3.0 * t / tau_ramp))
        return torch.cat(feature_batches, dim=0), torch.cat(target_batches, dim=0)

    raw_pts = np.random.uniform(
        [bounds[0], bounds[2], bounds[4]],
        [bounds[1], bounds[3], bounds[5]],
        size=(200000, 3),
    )
    cloud = pv.PolyData(raw_pts)
    watertight_domain = extract_room_domain(volume_pv)
    enclosed = cloud.select_interior_points(watertight_domain, check_surface=False)
    mask = enclosed["selected_points"].astype(bool)
    valid_interior_pts = raw_pts[mask]

    # Exclude interior columns and any internal obstacles from fluid domain
    valid_interior_pts, col_excluded_count = exclude_obstacle_volumes(valid_interior_pts, obstacle_bodies)
    log.info(
        f"Excluded {col_excluded_count:,} points from inside {len(obstacle_bodies)} internal obstacles/columns."
    )
    interior_pool = torch.tensor(valid_interior_pts, dtype=torch.float32, device=device)
    log.info(f"Interior point pool ready: {len(interior_pool):,} points inside watertight room (obstacles excluded).")

    def sample_interior_30d(n_points):
        idx = torch.randint(0, len(interior_pool), (n_points,), device=device)
        coords = interior_pool[idx].clone().requires_grad_(True)
        t = (torch.rand(n_points, 1, device=device, dtype=torch.float32) * t_max).requires_grad_(True)
        features = assemble_features(
            coords,
            t,
            sample_probe_values(n_points),
            sample_window_parameters(n_points),
            sample_door_parameters(n_points),
        )
        return coords, t, features

    def sample_initial_condition_30d(n_points):
        """t = 0 at the nine probe points: each point carries its own measured values.

        Direct anchoring, no reconstruction: the network learns whatever spatial structure the
        physics implies between the probes, and nothing is invented by an interpolation kernel.
        Temperature is anchored the same way, because the buoyancy term acts on the predicted
        temperature field and ``t = 0`` is the only measured state it has.
        """
        probe_index = torch.randint(0, PROBE_COUNT, (n_points,), device=device)
        coords = probes_xyz[probe_index]
        t_zero = torch.zeros(n_points, 1, device=device, dtype=torch.float32)
        probe_co2, probe_temperature = sample_probe_values(n_points)
        co2_target = probe_co2.gather(1, probe_index.view(-1, 1))
        temperature_target = probe_temperature.gather(1, probe_index.view(-1, 1))
        features = assemble_features(
            coords,
            t_zero,
            (probe_co2, probe_temperature),
            sample_window_parameters(n_points),
            sample_door_parameters(n_points),
        )
        return features, co2_target, temperature_target

    in_features = len(layout)
    out_features = len(build_output_layout())  # u, v, w, p, co2_ppm, occupancy, temperature_c
    log.info(f"Input layout ({in_features} features): {' '.join(layout)}")
    log.info(f"Output layout ({out_features} channels): {' '.join(build_output_layout())}")

    model = FullyConnected(
        in_features=in_features,
        out_features=out_features,
        num_layers=arch_num_layers,        # HIDDEN layers; a separate linear head is added on top
        layer_size=arch_layer_size,
        activation_fn=arch_activation,     # bare lowercase string -> physicsnemo.nn.get_activation
        skip_connections=skip_connections,
        weight_norm=weight_norm,
    ).to(device)

    log.info(
        f"Architecture: FullyConnected({in_features} -> {arch_num_layers} x {arch_layer_size} "
        f"[{arch_activation}] -> {out_features}) | skip_connections={skip_connections}, "
        f"weight_norm={weight_norm} | params={sum(p.numel() for p in model.parameters()):,}"
    )

    optimizer = Adam(model.parameters(), lr=lr)
    # Deliberately NO lr_scheduler: the learning rate is flat for the whole run. Saves use
    # the imported save_training_checkpoint with scheduler=None (it stores
    # scheduler_state_dict: None); loads use load_checkpoint_local, which has no scheduler
    # code path at all.

    expected_arch = {
        "in_features": in_features,
        "out_features": out_features,
        "num_layers": arch_num_layers,
        "layer_size": arch_layer_size,
        "activation": arch_activation,
        "skip_connections": skip_connections,
        "weight_norm": weight_norm,
    }

    def build_extra_meta() -> Dict[str, Any]:
        """Checkpoint metadata. Plain Python types only - never pickle a DictConfig, or every
        future loader of this .pth would depend on omegaconf."""
        return {
            "model_family": "openings",
            "input_layout": list(layout),
            "output_layout": build_output_layout(),
            "co2_unit": "ppm",
            "occupancy_unit": "people/m3",
            "c_ref": c_ref,
            "bounds": tuple(float(b) for b in bounds),
            "center": tuple(float(c) for c in center),
            "t_max": t_max,
            "v_min": v_min,
            "v_max": v_max,
            "num_windows": num_windows,
            "num_doors": num_doors,
            "dropped_window_bodies": 2,
            "window_centers": [[float(x) for x in b.center] for b in window_bodies],
            "window_bounds": [[float(x) for x in b.bounds] for b in window_bodies],
            "door_centers": [[float(x) for x in b.center] for b in door_bodies],
            "door_bounds": [[float(x) for x in b.bounds] for b in door_bodies],
            "probe_positions": [[float(v) for v in point] for point in probes],
            "probe_source": "explicit" if explicit_probes else "derived",
            "probe_co2_ppm": [probe_co2_min, probe_co2_max],
            "temperature_unit": "degC",
            "probe_temperature_c": [probe_temperature_min, probe_temperature_max],
            "beta": beta,
            "t_ambient": t_ambient,
            "t_alpha": t_alpha,
            "t_ref_scale": t_ref_scale,
            # The network's inputs are scaled by these, one pair per layout column: the serving side
            # must apply the identical transform, or it feeds raw values into a scaled network.
            "input_scale": list(feature_scale_list),
            "input_offset": list(feature_offset_list),
            "closed_probability": closed_probability,
            "gate_velocity": gate_velocity,
            "window_co2_ppm": [window_co2_min, window_co2_max],
            # What the network is valid for, so the twin can warn instead of silently extrapolating.
            "input_ranges": {
                "velocity": [v_min, v_max],
                "probe_co2": [probe_co2_min, probe_co2_max],
                "window_co2": [window_co2_min, window_co2_max],
                "probe_temperature": [probe_temperature_min, probe_temperature_max],
            },
            "tau_ramp": tau_ramp,
            "flat_lr": lr,
            "loss_weights": {
                "phy": w_phy, "walls": w_walls, "windows": w_windows, "doors": w_doors,
                "ic": w_ic, "sealed": w_sealed, "occupancy": w_occupancy,
            },
            "point_counts": {
                "interior": pts_int, "walls": pts_walls, "windows_per_window": pts_win,
                "doors_per_door": pts_doors_per_door, "ic": pts_ic,
            },
            "model_config": dict(expected_arch),
        }

    # Checkpoint loading / Resumption
    resume_path = cfg.get("resume")
    checkpoint_path = cfg.get("checkpoint")

    start_iter = 0
    if resume_path:
        start_iter, _ = load_checkpoint_local(
            checkpoint_path=resume_path,
            model=model,
            optimizer=optimizer,
            device=device,
            resume=True,
            expected_arch=expected_arch,
        )
        # Adam's optimizer_state_dict carries its own lr, so re-assert the configured flat
        # value: otherwise resuming a run trained at a different lr would silently keep it.
        for group in optimizer.param_groups:
            group["lr"] = lr
        log.info(f"Flat LR re-asserted to {lr:.2e} after resume (no scheduler).")
    elif checkpoint_path:
        _, _ = load_checkpoint_local(
            checkpoint_path=checkpoint_path,
            model=model,
            optimizer=optimizer,
            device=device,
            resume=False,
            expected_arch=expected_arch,
        )

    if start_iter >= total_iters:
        log.warning(
            f"Start iteration ({start_iter}) is >= max_iters ({total_iters}). "
            f"No training needed. Increase max_iters if you wish to continue further."
        )
        return

    csv_path = os.path.join(output_dir, "loss_history.csv")
    if log_csv and not os.path.exists(csv_path):
        with open(csv_path, "w") as fh:
            fh.write(
                "iter,weighted_total,raw_sum,raw_phy,raw_ic,raw_walls,raw_windows,raw_doors,"
                "occupancy,lr\n"
            )

    log.info(
        f"Starting 36D Openings Parametric PINN training from iteration {start_iter} to {total_iters:,} "
        f"(t in [0, {t_max:.1f}]s, V in [{v_min:.1f}, {v_max:.1f}] m/s across {num_windows} windows "
        f"and {num_doors} doors, probes at {probe_co2_min:.0f}-{probe_co2_max:.0f} ppm)..."
    )
    log.info(
        f"Loss weights: phy={w_phy:g}, walls={w_walls:g}, windows={w_windows:g}, "
        f"doors={w_doors:g}, ic={w_ic:g}, sealed={w_sealed:g}, occupancy={w_occupancy:g} | "
        f"flat LR={lr:.2e} (no scheduler)"
    )
    log.info(
        f"Points per iteration: interior={pts_int}, walls={pts_walls}, "
        f"windows={pts_win}x{num_windows}, doors={pts_doors_per_door}x{num_doors}, ic={pts_ic}"
    )
    # ----------------------------------------------------------- graceful Ctrl+C
    # A bare KeyboardInterrupt would kill the run mid-iteration and throw away every
    # iteration since the last snapshot_every checkpoint. Instead the first SIGINT only
    # raises a flag, which the loop checks once the current iteration has fully finished
    # (forward, backward and optimizer.step all done), so the checkpoint written on the
    # way out is a consistent, resumable state. A second SIGINT is an explicit "don't
    # bother saving": it restores the default handler and raises.
    stop_requested = {"flag": False}

    def handle_sigint(signum, frame):
        if stop_requested["flag"]:
            log.warning("Second interrupt received - aborting NOW, without saving.")
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            raise KeyboardInterrupt
        stop_requested["flag"] = True
        log.warning(
            "\nInterrupt received (Ctrl+C). Finishing the current iteration, then writing a "
            "resumable checkpoint. Press Ctrl+C again to abort immediately."
        )

    previous_sigint = signal.signal(signal.SIGINT, handle_sigint)
    interrupted_at = None
    i = start_iter  # bound up-front so the abort message below is safe on an early interrupt

    start_time = time.time()
    last_log_time = start_time
    last_log_iter = start_iter

    try:
        for i in range(start_iter, total_iters):
            optimizer.zero_grad()

            inp_walls = sample_boundary_30d(mesh_walls, walls_areas, pts_walls, device)
            window_features, window_pts, window_target, window_velocity, window_co2 = sample_windows(
                pts_win
            )
            door_features, door_target = sample_doors(pts_doors_per_door)
            inp_ic, ic_target, ic_temperature_target = sample_initial_condition_30d(pts_ic)
            coords_int, t_int, inp_interior = sample_interior_30d(pts_int)

            out_walls = model(inp_walls)
            out_windows = model(window_features)
            out_doors = model(door_features)
            out_ic = model(inp_ic)
            out_interior = model(inp_interior)

            # 1. Initial condition: at rest, CO2 and temperature equal to the measured value at
            #    each probe point
            loss_ic = (
                torch.mean(out_ic[:, 0:3] ** 2)
                + torch.mean(((out_ic[:, 4:5] - ic_target) / c_ref) ** 2)
                + torch.mean(
                    ((out_ic[:, 6:7] - ic_temperature_target) / t_ref_scale) ** 2
                )
            )

            # 2. Walls: no slip
            loss_walls = torch.mean(out_walls[:, 0:3] ** 2)

            # 3. Windows: measured inflow, measured inlet air, both gated by the velocity itself
            window_res = window_boundary_residuals(
                out_windows,
                window_pts,
                window_velocity,
                window_target,
                window_co2,
                gate_velocity=gate_velocity,
                c_ref=c_ref,
            )
            loss_windows = window_res["tangential"] + window_res["normal"] + window_res["inlet_co2"]
            loss_sealed = window_res["sealed_co2"]

            # 4. Doors: always outlets, velocity only (their CO2 is a probe, not a boundary)
            door_res = door_boundary_residuals(out_doors, door_target)
            loss_doors = door_res["tangential"] + door_res["normal"] + door_res["outlet_pressure"]

            # 5. Continuity, momentum (with Boussinesq buoyancy), CO2 dispersion, energy, and
            #    non-negative occupancy
            res_dict = compute_mass_balance_residuals(
                coords=coords_int,
                t=t_int,
                out=out_interior,
                nu=nu,
                rho=rho,
                D=diffusivity,
                source_kappa=source_kappa,
                beta=beta,
                t_ambient=t_ambient,
                alpha=t_alpha,
                t_ref=t_ref_scale,
                c_ref=c_ref,
            )
            loss_phy = (
                torch.mean(res_dict["continuity"] ** 2)
                + torch.mean(res_dict["momentum_x"] ** 2)
                + torch.mean(res_dict["momentum_y"] ** 2)
                + torch.mean(res_dict["momentum_z"] ** 2)
                + torch.mean(res_dict["transport"] ** 2)
                + torch.mean(res_dict["energy"] ** 2)
            )
            loss_occupancy = occupancy_penalty(out_interior)

            # Weighted objective: the only thing that is optimized. The per-term formulas above
            # are the raw residuals, so the values logged below stay comparable across weightings.
            total_loss = (
                w_phy * loss_phy
                + w_walls * loss_walls
                + w_windows * loss_windows
                + w_doors * loss_doors
                + w_ic * loss_ic
                + w_sealed * loss_sealed
                + w_occupancy * loss_occupancy
            )
            total_loss.backward()
            optimizer.step()
            # (no scheduler.step())

            do_short = (i % log_every == 0 and i > 0 and i % snapshot_every != 0)
            do_block = (i % snapshot_every == 0)

            if do_short or do_block:
                # .item() forces a device sync on MPS, so only fetch inside the logging branches
                with torch.no_grad():
                    r_phy = loss_phy.item()
                    r_walls = loss_walls.item()
                    r_win = loss_windows.item()
                    r_doors = loss_doors.item()
                    r_ic = loss_ic.item()
                    r_sealed = loss_sealed.item()
                    r_occ = loss_occupancy.item()
                raw_sum = r_phy + r_walls + r_win + r_doors + r_ic + r_sealed + r_occ
                w_total = total_loss.item()
                current_lr = optimizer.param_groups[0]["lr"]

                if log_csv:
                    with open(csv_path, "a") as fh:
                        fh.write(
                            f"{i},{w_total:.8f},{raw_sum:.8f},{r_phy:.8f},{r_ic:.8f},"
                            f"{r_walls:.8f},{r_win:.8f},{r_doors:.8f},{r_occ:.8f},{current_lr:.8e}\n"
                        )

            if do_short:
                now = time.time()
                elapsed = now - start_time
                recent_elapsed = now - last_log_time
                recent_iters = i - last_log_iter
                speed = recent_iters / recent_elapsed if recent_elapsed > 0 else 0.0
                sec_per_it = 1.0 / speed if speed > 0 else 0.0
                eta_seconds = (total_iters - i) / speed if speed > 0 else 0.0
                pct = (i / total_iters) * 100.0
                log.info(
                    f"[Iter: {i:05d}/{total_iters} ({pct:4.1f}%)] | "
                    f"WLoss: {w_total:.5f} | RawSum: {raw_sum:.5f} | "
                    f"raw Phy={r_phy:.5f}, IC={r_ic:.5f}, Walls={r_walls:.5f}, "
                    f"Win={r_win:.5f}, Doors={r_doors:.5f}, Sealed={r_sealed:.5f}, "
                    f"Occupancy={r_occ:.5f} | "
                    f"Speed: {sec_per_it:.2f} s/it ({speed:4.2f} it/s) | "
                    f"Elapsed: {format_duration(elapsed)} | "
                    f"ETA: {format_duration(eta_seconds)}"
                )

            if do_block:
                now = time.time()
                elapsed = now - start_time
                pct = (i / total_iters) * 100.0
                avg_speed = i / elapsed if (i > 0 and elapsed > 0) else 0.0
                eta_seconds = (total_iters - i) / avg_speed if avg_speed > 0 else 0.0
                eta_str = format_duration(eta_seconds) if i > 0 else "estimating..."

                log.info(
                    f"\n{'='*72}\n"
                    f"[Iter: {i:05d}/{total_iters} ({pct:4.1f}%)] "
                    f"Weighted Total: {w_total:.5f} | Unweighted Sum: {raw_sum:.5f}\n"
                    f"  Raw (unweighted, comparable across weightings):\n"
                    f"    Phy={r_phy:.5f}, IC={r_ic:.5f}, Walls={r_walls:.5f}, "
                    f"Win={r_win:.5f}, Doors={r_doors:.5f}, Sealed={r_sealed:.5f}, "
                    f"Occupancy={r_occ:.5f}\n"
                    f"  Weighted contributions (weight x raw):\n"
                    f"    Phy={w_phy*r_phy:.5f} (w={w_phy:g}), IC={w_ic*r_ic:.5f} (w={w_ic:g}), "
                    f"Walls={w_walls*r_walls:.5f} (w={w_walls:g}), "
                    f"Win={w_windows*r_win:.5f} (w={w_windows:g}), "
                    f"Doors={w_doors*r_doors:.5f} (w={w_doors:g}), "
                    f"Sealed={w_sealed*r_sealed:.5f} (w={w_sealed:g}), "
                    f"Occupancy={w_occupancy*r_occ:.5f} (w={w_occupancy:g})\n"
                    f"  Arch: {arch_num_layers}x{arch_layer_size} [{arch_activation}] | "
                    f"LR={current_lr:.2e} (flat, no scheduler)\n"
                    f"  Time Remaining: ETA={eta_str} | Elapsed={format_duration(elapsed)}\n"
                    f"  Speed:          {avg_speed:5.1f} it/s\n"
                    f"{'='*72}"
                )
                last_log_time = now
                last_log_iter = i

                # Validation snapshot: windows 1, 3 and 6 open at 1.2 m/s with 420 ppm outside
                # (the other three at exactly 0 m/s, i.e. closed); both doors at 0.5 m/s; all
                # nine probes at 700 ppm.
                with torch.no_grad():
                    res_grid = snapshot_resolution
                    grid_x, grid_y, grid_z = np.mgrid[
                        bounds[0] : bounds[1] : complex(0, res_grid),
                        bounds[2] : bounds[3] : complex(0, res_grid),
                        bounds[4] : bounds[5] : complex(0, res_grid),
                    ]
                    grid_pts = np.vstack((grid_x.flatten(), grid_y.flatten(), grid_z.flatten())).T.astype(
                        np.float32
                    )
                    time_slices = np.linspace(0.0, t_max, 5)
                    pvd_entries = []
                    iter_dir = os.path.join(output_dir, f"snapshots_iter_{i:05d}")
                    os.makedirs(iter_dir, exist_ok=True)

                    window_v_nom = np.zeros(num_windows, dtype=np.float32)
                    window_v_nom[[0, 2, 5]] = 1.2
                    window_c_nom = np.full(num_windows, 420.0, dtype=np.float32)
                    door_v_nom = np.full(num_doors, 0.5, dtype=np.float32)
                    probe_nom = np.full(PROBE_COUNT, 700.0, dtype=np.float32)
                    probe_temp_nom = np.full(PROBE_COUNT, t_ambient, dtype=np.float32)
                    for t_val in time_slices:
                        n_pts = grid_pts.shape[0]
                        # assemble_features, not a hand-built hstack: the feature vector is scaled
                        # and carries a column per probe quantity, so concatenating by hand here
                        # would feed the network a different vector than it was trained on.
                        eval_inp = assemble_features(
                            torch.tensor(grid_pts, dtype=torch.float32, device=device),
                            torch.full((n_pts, 1), float(t_val), dtype=torch.float32, device=device),
                            (
                                torch.tensor(
                                    np.tile(probe_nom, (n_pts, 1)),
                                    dtype=torch.float32,
                                    device=device,
                                ),
                                torch.tensor(
                                    np.tile(probe_temp_nom, (n_pts, 1)),
                                    dtype=torch.float32,
                                    device=device,
                                ),
                            ),
                            (
                                torch.tensor(
                                    np.tile(window_v_nom, (n_pts, 1)),
                                    dtype=torch.float32,
                                    device=device,
                                ),
                                torch.tensor(
                                    np.tile(window_c_nom, (n_pts, 1)),
                                    dtype=torch.float32,
                                    device=device,
                                ),
                            ),
                            torch.tensor(
                                np.tile(door_v_nom, (n_pts, 1)),
                                dtype=torch.float32,
                                device=device,
                            ),
                        )
                        preds = model(eval_inp).cpu().numpy()

                        vtu = pv.PolyData(grid_pts).cast_to_unstructured_grid()
                        vtu.point_data["velocity_u"] = preds[:, 0]
                        vtu.point_data["velocity_v"] = preds[:, 1]
                        vtu.point_data["velocity_w"] = preds[:, 2]
                        vtu.point_data["velocity_mag"] = np.linalg.norm(preds[:, 0:3], axis=1)
                        vtu.point_data["pressure"] = preds[:, 3]
                        vtu.point_data["co2_ppm"] = preds[:, 4]
                        vtu.point_data["pollutant_c"] = preds[:, 4]
                        vtu.point_data["occupancy"] = preds[:, 5]
                        vtu.point_data["temperature_c"] = preds[:, 6]

                        vtu_name = f"openings_t_{t_val:05.1f}s.vtu"
                        vtu.save(os.path.join(iter_dir, vtu_name))
                        pvd_entries.append((float(t_val), vtu_name))

                    pvd_path = os.path.join(iter_dir, "openings_timelapse.pvd")
                    write_pvd_file(pvd_path, pvd_entries)

                extra_meta = build_extra_meta()
                save_training_checkpoint(
                    os.path.join(output_dir, f"model_checkpoint_{i:05d}.pth"),
                    iteration=i,
                    model=model,
                    optimizer=optimizer,
                    scheduler=None,
                    extra_metadata=extra_meta,
                )
                save_training_checkpoint(
                    os.path.join(output_dir, "model_latest.pth"),
                    iteration=i,
                    model=model,
                    optimizer=optimizer,
                    scheduler=None,
                    extra_metadata=extra_meta,
                )

            if stop_requested["flag"]:
                interrupted_at = i
                break

    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, previous_sigint)
        log.warning(
            f"Training aborted at iteration {i} without saving. The newest checkpoint on disk "
            f"is {os.path.join(output_dir, 'model_latest.pth')}."
        )
        return

    signal.signal(signal.SIGINT, previous_sigint)

    if interrupted_at is not None:
        extra_meta = build_extra_meta()
        interrupted_path = os.path.join(output_dir, f"model_interrupted_{interrupted_at:05d}.pth")
        for path in (interrupted_path, os.path.join(output_dir, "model_latest.pth")):
            save_training_checkpoint(
                path,
                iteration=interrupted_at,
                model=model,
                optimizer=optimizer,
                scheduler=None,
                extra_metadata=extra_meta,
            )
        elapsed = time.time() - start_time
        log.info(
            f"Training stopped by user after iteration {interrupted_at} "
            f"({format_duration(elapsed)} this session). Saved {interrupted_path}\n"
            f"  Resume with: .venv/bin/python training/train_parametric_openings.py "
            f"resume={os.path.join(output_dir, 'model_latest.pth')}"
        )
        return

    extra_meta = build_extra_meta()
    save_training_checkpoint(
        os.path.join(output_dir, "model_final.pth"),
        iteration=total_iters,
        model=model,
        optimizer=optimizer,
        scheduler=None,
        extra_metadata=extra_meta,
    )
    save_training_checkpoint(
        os.path.join(output_dir, "model_latest.pth"),
        iteration=total_iters,
        model=model,
        optimizer=optimizer,
        scheduler=None,
        extra_metadata=extra_meta,
    )
    total_time = time.time() - start_time
    log.info(
        f"36D Openings PINN training complete in {format_duration(total_time)}! "
        f"Saved final model to {os.path.join(output_dir, 'model_final.pth')}"
    )


if __name__ == "__main__":
    room_trainer_openings()
