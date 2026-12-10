# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Family 13, stage 2: CO2 and water vapour as passive scalars on a frozen stage-1 flow.

Stage 1 (training/13a_train_flow_thermal.py) solves (u, v, w, p, T) and writes a five-channel
checkpoint. This file loads that file, freezes it, and trains **two independent one-channel
networks** - one for CO2 in ppm, one for the humidity ratio W in kg/kg - on the same sampled cases.
The flow is a boundary condition of this stage, never a parameter: every velocity the scalars are
advected by is queried under ``torch.no_grad()``, so a scalar cannot bend the flow to fit its own
transport residual (the defect that made family 11 manufacture CO2 wherever continuity was soft).

    (x, y, z, t,
     window_1..6 velocity, door_1..2 velocity,
     the nine probe readings of the net's own quantity,
     n_people)
        -> co2_ppm          (network "co2")
        -> humidity_ratio   (network "humidity")

Each stage's 22 columns are built by name from training/openings_inputs.py (`build_scalar_layout`,
`build_flow_layout`); nothing is committed to a column index. The humidity net's nine probe columns
are *derived* - that probe's measured %RH at that probe's own temperature - because %RH alone does
not determine W: 50 %RH is 0.0060 kg/kg at 17 degC and 0.0100 at 25 degC. A net fed %RH would be
asked for a target its input does not carry.

Per scalar, the objective is family 11's five terms in one degree of freedom:

    w_pde * mean(res^2) + w_windows * (inlet + sealed) + w_wall * wall_flux + w_ic * IC + w_bulk * bulk

with the transport residual from training/openings_physics.compute_passive_scalar_residual (the
advective form, non-dimensionalised by that scalar's own reference, so 1.0 is a 100 %-scale
residual). `physics.scalar_closure` picks the ventilation, and it is one or the other, never both:

    advected (default)  no volumetric term; an open window imposes the air it admits and
                        `sink=0.0`, so the resolved flow flushes the room through the doors.
    exchange            the window imposes its velocity only, and `sink=(Q/V)(phi_in - phi)` is the
                        whole ventilation. The sign is the physics: the residual subtracts `sink`,
                        so it enters the right-hand side as +(Q/V)(phi_in - phi) and decays toward
                        the inlet air. `(phi - phi_in)` would drive the field away exponentially.

The initial condition anchors each scalar at the nine probes at t = 0 (CO2 in ppm, W from the
probes' own RH and temperature), and the bulk term pins the room mean to the probe mean on a fixed
lattice - nine pinned points cannot determine a 444.8 m3 room.

One checkpoint, three networks: the frozen flow is saved *inside* the bundle (`DecoupledBundle`,
prefixed state dict), so a served file carries the flow it was trained against and there is no
second file to keep in step.

    stage 1  trains from scratch for ``schedule.base_fraction`` of ``max_iters``.
    stage 2  resumes that bundle and spends the rest of the budget on the fine-tune lr.

All configuration lives in config_decoupled_scalars.yaml at the repo root. ``flow_checkpoint`` names
the stage-1 file and has no default: without one this trainer has nothing to train against, so it
raises rather than guessing.
"""

import os
import signal
import sys
import time
from copy import deepcopy
from dataclasses import dataclass, field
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
from omegaconf import DictConfig, OmegaConf
from torch.optim import Adam

from physicsnemo.mesh.io import from_pyvista
from physicsnemo.mesh.sampling import sample_random_points_on_cells
from physicsnemo.nn import get_activation
from physicsnemo.utils.logging import PythonLogger
from training.checkpoint_utils import save_training_checkpoint
from training.decoupled_bundle import OUTPUT_LAYOUT, STAGES, DecoupledBundle, build_stage
from training.geometry_utils import (
    extract_room_domain,
    opening_footprints,
    room_boundary_surface,
    split_walls_and_obstacles,
    exclude_obstacle_volumes,
    verify_flow_direction,
    select_windows,
    split_doors,
    find_seated_breathing_center,
)
from training.openings_inputs import (
    PROBE_COUNT,
    build_flow_layout,
    build_scalar_layout,
    probe_names,
)
from training.openings_physics import (
    compute_passive_scalar_residual,
    feature_scaling,
    output_scaling,
    relative_humidity_to_ratio,
    relative_humidity_to_ratio_torch,
    resolve_probe_positions,
    wall_scalar_flux,
    window_scalar_residuals,
)
from training.hard_bc import WallOpeningProjection, project_from_features
from training.openings_sampling import (
    SealedHistogram,
    SealedSampling,
    WindowHistogram,
    WindowSampling,
)
from training.openings_sources import gaussian_source_shape, people_sources, zone_source

#: The seed the two scalar networks are drawn from. Two separate seeds, because they are two separate
#: heads on the same flow: an identical initialisation would give them identical early gradients.
#: Fixed rather than random so a rerun of the same config is the same run.
STAGE_SEED = 13



def _weight(weights: Any, key: str, default: float) -> float:
    # `0.0` is a legitimate "this term is off", so the default applies only to None: `get(key) or
    # default` would quietly restore the default over an explicit 0.0 in the YAML.
    value = weights.get(key)
    return default if value is None else float(value)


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




# ------------------------------------------------------------------ stage booking

@dataclass(frozen=True)
class TrainStage:
    """One booked stretch of training: where it stops, what may move, and how loud each term is."""

    label: str
    start_iters: int
    target_iters: int
    resume_from: Optional[str] = None
    lr: Optional[float] = None
    loss_weights: Dict[str, float] = field(default_factory=dict)
    log_name: str = "launch.log"


def run_output_dir(cfg: DictConfig) -> str:
    """The run's output directory, so the stage driver and the trainer cannot disagree about it.

    ``run_date`` is how the driver pins the whole session to one directory: without it a run that
    crosses midnight would look for stage 1's checkpoint in the next day's folder.
    """
    date_str = str(cfg.get("run_date") or datetime.now().strftime("%Y-%m-%d"))
    subdir = cfg.get("output_subdir") or (
        f"decoupled_scalars_{str(cfg.arch.activation).lower()}"
        f"_L{int(cfg.arch.num_layers)}_W{int(cfg.arch.layer_size)}"
    )
    return os.path.join(REPO_ROOT, "outputs", date_str, subdir)


def checkpoint_iteration(path: str) -> int:
    """The iteration a checkpoint stopped at, read once so the driver can book the next stage."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"fine-tune checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return int(checkpoint.get("iteration", 0))


def plan_stages(cfg: DictConfig) -> List[TrainStage]:
    """Book the stages from ``schedule``: the whole budget from zero, or a fine-tune of one file."""
    schedule = cfg.get("schedule") or {}
    if not schedule:
        raise ValueError(
            "config_decoupled_scalars.yaml needs a `schedule:` block (base_fraction, lr, ...)"
        )

    total = int(cfg.max_iters)
    weights = {
        str(key): float(value) for key, value in (schedule.get("loss_weights") or {}).items()
    }
    lr = schedule.get("lr")

    from_checkpoint = schedule.get("from_checkpoint") or cfg.get("resume")
    if from_checkpoint:
        start = checkpoint_iteration(str(from_checkpoint))
        iters = int(schedule.get("iters") or total)
        return [
            TrainStage(
                label="fine-tune",
                start_iters=start,
                target_iters=start + iters,
                resume_from=str(from_checkpoint),
                lr=None if lr is None else float(lr),
                loss_weights=weights,
            )
        ]

    base_iters = int(round(total * float(schedule.get("base_fraction", 0.5))))
    # A budget too small to split (a two-iteration smoke) books one stage instead of raising, and a
    # fraction that rounds up to the whole budget still leaves the fine-tune its one iteration: the
    # file stage 2 writes is the served one, so it cannot be the stage that is dropped.
    if total < 2:
        return [TrainStage(label="base", start_iters=0, target_iters=total)]
    base_iters = min(max(base_iters, 1), total - 1)
    return [
        TrainStage(label="base", start_iters=0, target_iters=base_iters),
        TrainStage(
            label="fine-tune",
            start_iters=base_iters,
            target_iters=total,
            resume_from=os.path.join(run_output_dir(cfg), "model_latest.pth"),
            lr=None if lr is None else float(lr),
            loss_weights=weights,
            # PythonLogger.file_logging removes the file it is given, so the second stage cannot
            # share stage 1's launch.log without deleting its history.
            log_name="launch_finetune.log",
        ),
    ]


def describe_stage(stage: TrainStage, start: int) -> str:
    """One line saying what the stage is about to do, for the log the operator reads at handover."""
    parts = [f"stage '{stage.label}'", f"iterations {start:,} -> {stage.target_iters:,}"]
    if stage.resume_from:
        parts.append(f"from {os.path.basename(stage.resume_from)}")
    if stage.lr is not None:
        parts.append(f"lr {stage.lr:.2e}")
    if stage.loss_weights:
        parts.append(
            "weights " + ", ".join(f"{key}={value:g}" for key, value in stage.loss_weights.items())
        )
    return "; ".join(parts)




def load_bundle_weights(
    checkpoint_path: str, bundle: DecoupledBundle, device: torch.device
) -> int:
    """Reload a bundle this trainer wrote, and return the iteration it stopped at.

    Weights only: `save_training_checkpoint` is called with `optimizer=None`, so the file carries no
    optimizer state and both Adam instances start fresh at the configured lr. That is deliberate - the
    two scalar nets have two optimizers, and the checkpoint format has room for one.
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"resume checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    bundle.load_state_dict(checkpoint["model_state_dict"])
    return int(checkpoint.get("iteration", 0))


def train_stage(cfg: DictConfig, stage: TrainStage) -> None:
    # ------------------------------------------------------- the frozen stage-1 flow
    # First, before a single STL is read: without a stage-1 file there is nothing to advect with, and
    # `flow_checkpoint: null` is what a fresh checkout looks like.
    flow_setting = cfg.get("flow_checkpoint")
    if not flow_setting:
        raise ValueError(
            "config_decoupled_scalars.yaml needs flow_checkpoint=<a 13a model_final.pth or "
            "model_checkpoint_NNNNN.pth>"
        )
    flow_path = os.path.expanduser(str(flow_setting))
    if not os.path.isabs(flow_path):
        flow_path = os.path.join(REPO_ROOT, flow_path)
    if not os.path.exists(flow_path):
        raise FileNotFoundError(
            f"flow_checkpoint not found: {flow_path} (a relative path resolves from {REPO_ROOT})"
        )

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Accelerating neural network training with Apple Silicon (MPS) 🚀")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        print("Warning: Running on CPU.")

    flow_state = torch.load(flow_path, map_location=device, weights_only=False)
    if flow_state.get("model_family") != "decoupled_flow_thermal":
        raise ValueError(
            f"{flow_path} carries model_family {flow_state.get('model_family')!r}, not "
            "'decoupled_flow_thermal': stage 2 needs the five-channel stage-1 file"
        )
    flow_config = dict(flow_state.get("model_config") or {})
    if not flow_config:
        raise ValueError(f"{flow_path} carries no model_config; the flow network cannot be rebuilt")
    flow_output_layout = [str(name) for name in (flow_state.get("output_layout") or [])]
    if flow_output_layout != ["u", "v", "w", "p", "temperature_c"]:
        raise ValueError(
            f"{flow_path} declares output_layout {flow_output_layout}, expected the five stage-1 "
            "channels ['u', 'v', 'w', 'p', 'temperature_c']"
        )
    for key in ("input_layout", "input_scale", "input_offset", "output_scale", "output_offset"):
        if key not in flow_state:
            raise ValueError(f"{flow_path} carries no {key}; the flow stage cannot be rebuilt")

    # ---------------------------------------------------------------- architecture
    arch_activation = str(cfg.arch.activation).lower()
    try:
        # Fail fast, before any STL I/O, with the full list of valid options
        get_activation(arch_activation)
    except KeyError as exc:
        raise ValueError(f"Unknown arch.activation={arch_activation!r}. {exc}") from exc

    # The two scalar nets' width. The flow's own width is in its file and is never re-read here.
    arch_num_layers = int(cfg.arch.num_layers)
    arch_layer_size = int(cfg.arch.layer_size)
    skip_connections = bool(cfg.arch.skip_connections)
    weight_norm = bool(cfg.arch.weight_norm)

    # ------------------------------------------------------------------- optimizer
    lr = float(cfg.optimizer.lr)

    # ----------------------------------------------------------------- loss weights
    # Family 11's five terms, per scalar. `_weight` and not `get(...) or default`: 0.0 is a legitimate
    # "this term is off", and the default must apply only to a key the YAML does not carry.
    w_pde = _weight(cfg.loss_weights, "phy", 1.0)
    w_windows = _weight(cfg.loss_weights, "windows", 3.0)
    w_wall_scalar = _weight(cfg.loss_weights, "walls_scalar_flux", 0.5)
    w_ic = _weight(cfg.loss_weights, "ic", 1.0)
    w_bulk = _weight(cfg.loss_weights, "bulk", 1.0)

    # ----------------------------------------------------------------- point counts
    pts_int = int(cfg.points.interior)
    pts_walls = int(cfg.points.walls)
    pts_win = int(cfg.points.windows_per_window)
    pts_doors_per_door = int(cfg.points.doors_per_door)
    pts_ic = int(cfg.points.ic)
    walls_refresh_every = max(1, int(cfg.points.get("walls_refresh_every") or 1))
    walls_face_min_share = float(cfg.points.get("walls_face_min_share") or 0.0)

    # -------------------------------------------------------------- physics / ranges
    t_max = float(cfg.physics.t_max)
    v_min = float(cfg.physics.v_min)
    v_max = float(cfg.physics.v_max)
    # What an open window admits: outside air, not the window station's reading (that sensor stands 70 cm
    # inside the glass and reports the room).
    ambient_co2 = float(cfg.physics.get("ambient_co2_ppm", 420.0))
    # The door boundary pins a speed over the geometric area, so the outlet carries the window inflow
    # only at 1.0; anything below asks the doors for more air than the windows admit.
    door_discharge = float(cfg.physics.get("door_discharge", 1.0))
    if not 0.0 < door_discharge <= 1.0:
        raise ValueError(
            f"physics.door_discharge must be in (0, 1], got {door_discharge}: it is a loss, not a gain"
        )
    probe_co2_min, probe_co2_max = (float(v) for v in cfg.physics.probe_co2_ppm)
    probe_temperature_min, probe_temperature_max = (
        float(value) for value in cfg.physics.probe_temperature_c
    )
    probe_humidity_min, probe_humidity_max = (
        float(value) for value in cfg.physics.probe_humidity_pct
    )
    # The measured distributions the probe draw follows. Absent means the old uniform draw.
    probe_co2_quantiles = [float(v) for v in (cfg.physics.get("probe_co2_quantiles") or [])]
    probe_quantile_probs = [
        float(v) for v in (cfg.physics.get("probe_co2_quantile_probs") or [])
    ]
    probe_temperature_quantiles = [
        float(v) for v in (cfg.physics.get("probe_temperature_quantiles") or [])
    ]
    probe_humidity_quantiles = [
        float(v) for v in (cfg.physics.get("probe_humidity_quantiles") or [])
    ]
    closed_probability = float(cfg.physics.closed_probability)
    sealed_probability = float(cfg.sampling.sealed_probability)
    gate_velocity = float(cfg.physics.gate_velocity)
    # The ramp is stage 1's opening boundary. It is recorded, not applied: stage 2 imposes no velocity.
    tau_ramp = float(cfg.physics.tau_ramp)
    inlet_floor = float(cfg.physics.inlet_floor)
    rho = float(cfg.physics.rho)
    diffusivity = float(cfg.physics.diffusivity)
    humidity_diffusivity = float(cfg.physics.humidity_diffusivity)
    pressure_pa = float(cfg.physics.pressure_pa)
    humidity_ref = float(cfg.physics.humidity_ref_kg_per_kg)
    breathing_height = float(cfg.physics.breathing_height)
    c_ref = float(cfg.physics.c_ref)
    # How the scalars are ventilated; exactly one of the two, never both.
    #   `advected` (default): no volumetric term. The window imposes its inlet value and the resolved
    #     flow carries the air out through the doors.
    #   `exchange`: the room-scale (Q/V)(phi_in - phi) is the only ventilation and the window imposes
    #     its velocity only. The fallback for a run whose decay gate says the field cannot flush.
    scalar_closure = str(cfg.physics.get("scalar_closure") or "advected").lower()
    if scalar_closure not in ("exchange", "advected"):
        raise ValueError(
            f"physics.scalar_closure must be 'exchange' or 'advected', got {scalar_closure!r}"
        )

    # ------------------------------------------------------------- people and their sources
    max_people = int(cfg.physics.people.max)
    min_people = int(cfg.physics.people.min)
    source_sigma_m = float(cfg.physics.source_sigma_m)
    if not 0 <= min_people < max_people:
        raise ValueError(f"people.min={min_people} and people.max={max_people} are not a range")

    # -------------------------------------------------------------------- training
    total_iters = int(cfg.max_iters)
    log_every = int(cfg.log_every)
    snapshot_every = int(cfg.snapshot_every)
    snapshot_resolution = int(cfg.snapshot_resolution)
    log_csv = bool(cfg.log_csv)

    output_dir = run_output_dir(cfg)
    os.makedirs(output_dir, exist_ok=True)

    log = PythonLogger(name=f"room_scalars_{arch_activation}_L{arch_num_layers}_W{arch_layer_size}")
    # Explicit path is REQUIRED here: PythonLogger.file_logging() defaults to ./launch.log in the cwd
    # AND os.removes the existing file first.
    log.file_logging(file_name=os.path.join(output_dir, stage.log_name))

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

    sampling = WindowSampling(
        num_windows=num_windows,
        closed_probability=closed_probability,
        hot_threshold=int(cfg.sampling.hot_people_threshold),
        hot_all_closed_probability=float(cfg.sampling.hot_all_closed_probability),
        bucket_width=int(cfg.sampling.people_bucket_width),
        fine_tune_cap=float(cfg.sampling.fine_tune_cap),
    )
    histogram = WindowHistogram(bucket_width=int(cfg.sampling.people_bucket_width))
    histogram_path = os.path.join(output_dir, str(cfg.sampling.histogram_file))
    sealed_sampling = SealedSampling(
        probability=sealed_probability,
        bucket_width=int(cfg.sampling.people_bucket_width),
        fine_tune_cap=float(cfg.sampling.fine_tune_cap),
    )
    sealed_histogram = SealedHistogram(bucket_width=int(cfg.sampling.people_bucket_width))
    sealed_histogram_path = os.path.join(
        output_dir, str(cfg.sampling.sealed_histogram_file)
    )
    sealed_weights = None
    if stage.label == "fine-tune":
        sealed_weights = sealed_sampling.weights_from_file(
            sealed_histogram_path, stage="base"
        )
        log.info(
            "fine-tune sealed sampling: "
            + (
                f"weights from {sealed_histogram_path}"
                if sealed_weights is not None
                else "independent draw (no base histogram)"
            )
        )
    # The base stage draws independently; the fine-tune reweights by what the base stage saw. A
    # fine-tune from an outside checkpoint has no histogram and falls back to the independent draw.
    window_weights = None
    if stage.label == "fine-tune":
        window_weights = sampling.weights_from_file(histogram_path, stage="base")
        log.info(
            "fine-tune window sampling: "
            + (
                "independent draw (no base histogram)"
                if window_weights is None
                else f"{window_weights.shape[0]} people buckets reweighted from {histogram_path}"
            )
        )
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
    window_area_m2 = torch.tensor(
        [float(areas.sum()) for areas in windows_areas], device=device, dtype=torch.float32
    ).view(1, -1)
    door_area_total_m2 = float(sum(float(areas.sum()) for areas in door_areas))
    if door_area_total_m2 <= 0.0:
        raise ValueError("the door bodies carry no area; the outlet flux cannot be derived")

    def tie_openings(window_velocity: torch.Tensor, sealed: torch.Tensor):
        """Window speeds and the outlet speed that carries exactly the inflow they admit.

        A room is incompressible, so what the windows admit has to leave through the doors. The door
        boundary pins a speed over the geometric area the mesh gives it, so the flux asked of the model
        is ``v_door * A_door`` and ``door_discharge`` has to stay 1.0: below it the doors discharge more
        air than the windows admit and the walls supply the difference - the leak V6 measures. Momentum
        lost crossing the room belongs in the pressure field, not the mass balance.

        Sampling the two independently was the defect: a case could ask for more outlet than its windows
        admitted, which makes continuity unsatisfiable. A sealed or all-shut case derives a zero outlet
        with no special case, and the windows are scaled down when the derived door speed would leave
        [v_min, v_max], which makes the sampled ventilation door-limited.
        """
        total_flow = (window_velocity * window_area_m2).sum(dim=1, keepdim=True)  # m3/s
        speed = total_flow / (door_discharge * door_area_total_m2)
        excess = (speed / max(v_max, 1e-9)).clamp(min=1.0)
        scale = 1.0 / excess
        door_velocity = (speed * scale * (1.0 - sealed)).expand(-1, num_doors)
        return window_velocity * scale, door_velocity

    # Identify any internal obstacle bodies (columns + furniture), then build the surface a no-slip
    # condition belongs on: the interior air volume's own boundary plus those obstacles, with the
    # opening footprints cut out because a window or door imposes a measured influx instead.
    _, obstacle_bodies = split_walls_and_obstacles(walls_pv, geom_dir=GEOM_DIR)
    wall_boundary_pv = room_boundary_surface(volume_pv, obstacle_bodies)
    # A window or door imposes a measured influx, so points sampled inside one are rejected rather
    # than the whole cell being dropped: on a coarse wall one triangle contains a whole door.
    wall_opening_footprints = opening_footprints([*window_bodies, *door_bodies])
    mesh_walls = from_pyvista(wall_boundary_pv)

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

    walls_areas = torch.tensor(
        wall_boundary_pv.compute_cell_sizes().cell_data["Area"], dtype=torch.float32
    )

    # ------------------------------------------------------------------- wall face strata
    # Two things went wrong with a single uniform draw over the whole wall area: it changed every
    # step (a variance floor under the wall loss), and half of it landed on surfaces that do not
    # bound the room at all - the exported shell closes the walls from outside, and the room's long
    # walls sit 0.32 m inside the bounding box. Keep only cells whose normal points into the room,
    # then read the face off that normal's dominant axis and sign (+x is the low-x wall), which is
    # correct for a box and files an obstacle's faces with the wall they face.
    wall_cell_centres = np.asarray(wall_boundary_pv.cell_centers().points, dtype=np.float64)
    wall_cell_normals = np.asarray(wall_boundary_pv.cell_normals, dtype=np.float32)
    wall_sample_cells = np.arange(len(wall_cell_centres))
    dominant_axis = np.argmax(np.abs(wall_cell_normals[wall_sample_cells]), axis=1)
    normal_sign = np.sign(
        wall_cell_normals[wall_sample_cells][np.arange(len(wall_sample_cells)), dominant_axis]
    )
    wall_face_of_cell = 2 * dominant_axis + (normal_sign < 0).astype(np.int64)
    wall_face_names = ("x-min", "x-max", "y-min", "y-max", "z-min", "z-max")
    wall_cell_areas = np.asarray(walls_areas.numpy(), dtype=np.float64)[wall_sample_cells]
    wall_face_areas = np.zeros(len(wall_face_names), dtype=np.float64)
    for label in range(len(wall_face_names)):
        wall_face_areas[label] = float(wall_cell_areas[wall_face_of_cell == label].sum())
    total_wall_area = max(float(wall_face_areas.sum()), 1e-9)
    shares = np.where(
        wall_face_areas > 0,
        np.maximum(wall_face_areas / total_wall_area, walls_face_min_share),
        0.0,
    )
    wall_face_share = shares / max(float(shares.sum()), 1e-9)
    wall_cells_by_face = [
        torch.from_numpy(wall_sample_cells[wall_face_of_cell == label])
        for label in range(len(wall_face_names))
    ]
    log.info(
        f"Wall boundary: {len(wall_sample_cells)} cells, "
        f"{float(wall_cell_areas.sum()):.1f} m2; faces: "
        + ", ".join(
            f"{name} {share * 100:.0f}% ({len(cells)})"
            for name, share, cells in zip(wall_face_names, wall_face_share, wall_cells_by_face)
            if share > 0
        )
    )

    # Which wall cells bound the room and which belong to an internal obstacle. The surface carries
    # both, and an obstacle's +y face is filed under y-min by the normal rule above: it shares the
    # direction but it is not the envelope, so averaging them let penetration of the shell cancel
    # against furniture. The obstacles are solid bodies inside the room, so a cell whose centre lies
    # inside one of their boxes is that obstacle's face.
    wall_is_envelope = np.ones(len(wall_cell_centres), dtype=bool)
    for body in obstacle_bodies:
        low = np.array([body.bounds[0], body.bounds[2], body.bounds[4]], dtype=np.float64) - 0.02
        high = np.array([body.bounds[1], body.bounds[3], body.bounds[5]], dtype=np.float64) + 0.02
        wall_is_envelope &= ~np.all(
            (wall_cell_centres >= low) & (wall_cell_centres <= high), axis=1
        )
    wall_face_envelope_area = np.zeros(len(wall_face_names), dtype=np.float64)
    for label in range(len(wall_face_names)):
        cells = (wall_face_of_cell == label) & wall_is_envelope
        wall_face_envelope_area[label] = float(wall_cell_areas[cells].sum())
    log.info(
        "Envelope (own area of each face's area, obstacles excluded): "
        + ", ".join(
            f"{name} {wall_face_envelope_area[label]:.1f} of {wall_face_areas[label]:.1f} m2"
            for label, name in enumerate(wall_face_names)
            if wall_face_areas[label] > 0
        )
        + f"; {int((~wall_is_envelope).sum())} of {len(wall_cell_centres)} wall cells are obstacle faces"
    )

    def sample_people(n_points: int) -> torch.Tensor:
        """The number of people in each case, an integer from min_people to max_people.

        An integer, because the twin asks a person for a count; the checkpoints are trained on the
        same discrete values that will be sent at serving time.
        """
        return torch.randint(
            min_people, max_people + 1, (n_points, 1), device=device, dtype=torch.float32
        )

    def draw_sealed(people: torch.Tensor) -> torch.Tensor:
        """(n, 1) of 1.0 for a sealed room.

        The state is the door state: both doors at zero speed. It is drawn with the configured
        probability (or the fine-tune weights) and recorded in its own histogram. A sealed case
        closes every window too, because an inflow with no outlet is not a room state.
        """
        sealed = sealed_sampling.draw(people, sealed_weights)
        sealed_histogram.record(people, sealed)
        return sealed

    def sample_window_velocities(
        n_points: int, people: torch.Tensor, sealed: torch.Tensor
    ):
        """Window speeds for each case; a sealed room closes every window.

        The sealed flag is folded into the closed flags *before* they are recorded, so the window
        histogram counts the state the case is actually in. Recording the raw draw would report a
        sealed case as having windows open.
        """
        flags = torch.maximum(sampling.draw(people, window_weights), sealed)
        histogram.record(people, flags)
        velocity = v_min + torch.rand(n_points, num_windows, device=device) * (v_max - v_min)
        return velocity * (1.0 - flags)

    def draw_probe(n_rows: int, values, low: float, high: float, spread: float):
        """Probe readings, following the measured distribution when one is configured.

        Uniform over [min, max] puts a right-skewed room at the middle of its range: the old CO2 range
        [388, 3759] had a midpoint of 2073 ppm against a measured median of 536, and every family before
        12 sat at that midpoint because of it. With a quantile table the draw is uniform in probability
        and linear in value, so it follows the measured shape.
        """
        if not values or not probe_quantile_probs:
            return low + torch.rand(n_rows, PROBE_COUNT, device=device) * (high - low)
        knots = torch.tensor(values, device=device, dtype=torch.float32)
        cumulative = torch.tensor(probe_quantile_probs, device=device, dtype=torch.float32)
        # One room level, then a small per-probe offset. Independent draws per probe make a uniformly
        # elevated room essentially impossible (nine probes all above 1 000 ppm would need p > 0.9 nine
        # times), while the measured room does exactly that: its stations move together.
        # Uniform in probability and inside [p1, p99.9]; outside the knots the interpolation would
        # otherwise extrapolate past the measured extremes.
        width = (cumulative[-1] - cumulative[0]).clamp(min=1e-9)
        uniform = cumulative[0] + torch.rand(n_rows, 1, device=device, dtype=torch.float32) * width
        # The interval index by comparison, not by searchsorted: the knot count is six, and searchsorted
        # on MPS costs far more than six comparisons.
        upper = torch.ones_like(uniform, dtype=torch.long)
        for index in range(1, len(values) - 1):
            upper = upper + (uniform > cumulative[index]).long()
        lower = upper - 1
        span = (cumulative[upper] - cumulative[lower]).clamp(min=1e-9)
        weight = (uniform - cumulative[lower]) / span
        shared = knots[lower] + weight * (knots[upper] - knots[lower])
        noise = torch.randn(n_rows, PROBE_COUNT, device=device, dtype=torch.float32) * spread
        return (shared + noise).clamp(low, high)

    def sample_probe_values(n_points: int):
        """Nine CO2, nine temperature and nine humidity readings per case, in probe order.

        One draw per probe, and the same numbers fill that probe's columns: a window's reading is the
        probe's own measured state, so sampling them separately would let the two disagree inside one
        case. They are not the inlet condition any more - that is `physics.ambient_co2_ppm`, because a
        station 70 cm inside the glass reports the room.
        """
        return (
            draw_probe(
                n_points,
                probe_co2_quantiles,
                probe_co2_min,
                probe_co2_max,
                float(cfg.physics.get("probe_co2_spread_ppm", 40.0)),
            ),
            draw_probe(
                n_points,
                probe_temperature_quantiles,
                probe_temperature_min,
                probe_temperature_max,
                float(cfg.physics.get("probe_temperature_spread_c", 0.6)),
            ),
            draw_probe(
                n_points,
                probe_humidity_quantiles,
                probe_humidity_min,
                probe_humidity_max,
                float(cfg.physics.get("probe_humidity_spread_pct", 2.5)),
            ),
        )

    # ------------------------------------------------------------ the three layouts
    # One 22-column layout per stage, all built by name: the flow's own (the opening speeds, the nine
    # probe temperatures, n_people) and one per scalar whose nine probe columns are that scalar's own
    # measurement - derived, for water vapour.
    flow_layout = build_flow_layout(num_windows, num_doors)
    co2_layout = build_scalar_layout("co2", num_windows, num_doors)
    humidity_layout = build_scalar_layout("humidity_ratio", num_windows, num_doors)
    layouts = {"flow": flow_layout, "co2": co2_layout, "humidity": humidity_layout}
    if [str(name) for name in flow_state["input_layout"]] != flow_layout:
        raise ValueError(
            f"{flow_path} was trained on a different flow layout than this geometry produces "
            f"({len(flow_state['input_layout'])} vs {len(flow_layout)} columns). A frozen flow whose "
            "inputs are ordered differently cannot be queried here."
        )
    for name in STAGES:
        log.info(f"{name} layout ({len(layouts[name])} features): {' '.join(layouts[name])}")

    def probe_humidity_ratio(
        probe_temperature: torch.Tensor, probe_humidity: torch.Tensor
    ) -> torch.Tensor:
        """The probes report RH; the balance is linear in W, so convert with their own temperature.

        Column i uses probe i's own temperature, which is why this is a per-column conversion and not
        a room mean: 50 %RH is 0.0060 kg/kg at 17 degC and 0.0100 at 25 degC.
        """
        return relative_humidity_to_ratio_torch(probe_humidity, probe_temperature, pressure_pa)

    room_bounds = tuple(float(value) for value in bounds)
    # W rises with both RH and T, so the measured envelope's corners (min RH, min T) and
    # (max RH, max T) bound every draw - the same pair family 11 uses for the output table.
    humidity_ratio_range = (
        float(relative_humidity_to_ratio(probe_humidity_min, probe_temperature_min, pressure_pa)),
        float(relative_humidity_to_ratio(probe_humidity_max, probe_temperature_max, pressure_pa)),
    )

    # Every feature is mapped to roughly [-1, 1] before it reaches its own network, one pair per stage:
    # metres, seconds, ppm and kg/kg as separate inputs differ by three orders of magnitude, and a tanh
    # MLP fed them saturates in every layer at initialisation. The pairs are written into the
    # checkpoint, where the exporter applies the identical transform.
    flow_feature_scale, flow_feature_offset = feature_scaling(
        flow_layout,
        room_bounds,
        t_max,
        probe_temperature_c=(probe_temperature_min, probe_temperature_max),
        velocity=(v_min, v_max),
        max_people=float(max_people),
    )
    saved_scale = [float(value) for value in (flow_state.get("input_scale") or [])]
    saved_offset = [float(value) for value in (flow_state.get("input_offset") or [])]
    if len(saved_scale) == len(flow_layout) and len(saved_offset) == len(flow_layout):
        # The frozen network learned *that* transform. Recomputing it from this config is only right
        # while the ranges agree, and a silent disagreement would feed the flow a vector it never saw.
        drift = max(
            [abs(a - b) for a, b in zip(saved_scale, flow_feature_scale)]
            + [abs(a - b) for a, b in zip(saved_offset, flow_feature_offset)]
        )
        if drift > 1.0e-5:
            log.info(
                f"flow_checkpoint's input transform differs from this config's ranges (max drift "
                f"{drift:.3g}); the file's own pair is applied, because that is what its network "
                "was trained on"
            )
        flow_feature_scale, flow_feature_offset = saved_scale, saved_offset
    co2_feature_scale, co2_feature_offset = feature_scaling(
        co2_layout,
        room_bounds,
        t_max,
        probe_co2_ppm=(probe_co2_min, probe_co2_max),
        velocity=(v_min, v_max),
        max_people=float(max_people),
    )
    humidity_feature_scale, humidity_feature_offset = feature_scaling(
        humidity_layout,
        room_bounds,
        t_max,
        probe_humidity_ratio=humidity_ratio_range,
        velocity=(v_min, v_max),
        max_people=float(max_people),
    )
    feature_scale = {
        "flow": torch.tensor(flow_feature_scale, device=device, dtype=torch.float32),
        "co2": torch.tensor(co2_feature_scale, device=device, dtype=torch.float32),
        "humidity": torch.tensor(humidity_feature_scale, device=device, dtype=torch.float32),
    }
    feature_offset = {
        "flow": torch.tensor(flow_feature_offset, device=device, dtype=torch.float32),
        "co2": torch.tensor(co2_feature_offset, device=device, dtype=torch.float32),
        "humidity": torch.tensor(humidity_feature_offset, device=device, dtype=torch.float32),
    }

    def stage_features(
        coords: torch.Tensor,
        t: torch.Tensor,
        probes: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        window_velocity: torch.Tensor,
        door_velocity: torch.Tensor,
        people: torch.Tensor,
        stages: Tuple[str, ...] = STAGES,
    ) -> Dict[str, torch.Tensor]:
        """The 22-column matrix of every requested stage, built by name from the same tensors.

        One `probes` tuple feeds all of them: the CO2 net's nine columns are `probes[0]`, the flow's
        nine are `probes[1]`, and the humidity net's nine are the *derived* ratio of `probes[2]` at
        `probes[1]`. Scaling is per stage, because each network was trained with its own pair.
        """
        blocks = {
            "co2": probes[0],
            "temperature": probes[1],
            "humidity": probes[2],
            "humidity_ratio": probe_humidity_ratio(probes[1], probes[2]),
        }
        velocity_columns = {
            f"window_{index}_velocity": window_velocity[:, index - 1 : index]
            for index in range(1, num_windows + 1)
        }
        velocity_columns.update(
            {
                f"door_{index}_velocity": door_velocity[:, index - 1 : index]
                for index in range(1, num_doors + 1)
            }
        )
        matrices: Dict[str, torch.Tensor] = {}
        for name in stages:
            stage_layout = layouts[name]
            columns: Dict[str, torch.Tensor] = {
                "x": coords[:, 0:1],
                "y": coords[:, 1:2],
                "z": coords[:, 2:3],
                "t": t,
                **velocity_columns,
            }
            for quantity, values in blocks.items():
                for probe_index, column in enumerate(probe_names(stage_layout, quantity)):
                    columns[column] = values[:, probe_index : probe_index + 1]
            if "n_people" in stage_layout:
                columns["n_people"] = people
            try:
                raw = torch.cat([columns[column] for column in stage_layout], dim=1)
            except KeyError as error:
                raise KeyError(
                    f"stage {name!r} names a column nothing supplies: {error.args[0]!r}"
                ) from error
            matrices[name] = raw * feature_scale[name] + feature_offset[name]
        return matrices


    # The room's own volume and the volume average the bulk term pins: both from the geometry, never
    # from a config, so the trainer, the box model and the audit cannot disagree.
    x_min, x_max, y_min, y_max, z_min, z_max = (float(value) for value in bounds)
    room_volume_m3 = (x_max - x_min) * (y_max - y_min) * (z_max - z_min)
    # The volume average the bulk-IC term pins: a fixed lattice, so the mean is deterministic and the
    # term measures the model rather than the sampler.
    bulk_pts = room_mean_lattice(bounds).to(device)
    # The source shape must average to 1 over the room, or the configured rate means nothing. The
    # reference grid is fixed, so the normaliser does not change between iterations.
    source_grid = torch.tensor(
        [
            [x, y, z]
            for x in np.linspace(x_min, x_max, 24)
            for y in np.linspace(y_min, y_max, 18)
            for z in np.linspace(z_min, z_max, 12)
        ],
        dtype=torch.float32,
        device=device,
    )
    source_normaliser = float(
        gaussian_source_shape(source_grid, center, source_sigma_m).mean()
    )

    def ventilation_of(
        window_velocity: torch.Tensor, probe_ratio: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Air-change rate (1/s) and the flow-weighted inlet humidity ratio, per point.

        Q/V is data, not a knob: the window through-flow over the room's own volume. Stage 2 carries
        no temperature, so the inlet *temperature* family 11 also derives is not here; it belongs to
        the stage that solves T.
        """
        window_flow = window_velocity * window_area_m2  # (n, num_windows) in m3/s
        total_flow = window_flow.sum(dim=1, keepdim=True)
        safe_flow = torch.clamp(total_flow, min=1e-9)
        inlet_ratio = (
            window_flow * probe_ratio[:, 1 : 1 + num_windows]
        ).sum(dim=1, keepdim=True) / safe_flow
        return total_flow / room_volume_m3, inlet_ratio

    wall_batch: Dict[str, Any] = {"key": None, "points": None, "normals": None, "envelope": None}

    def draw_wall_cells(n_points: int) -> torch.Tensor:
        """Cell indices with a per-face quota, so no face is starved by area alone."""
        counts = np.floor(wall_face_share * n_points).astype(np.int64)
        counts[int(np.argmax(counts))] += n_points - int(counts.sum())
        batches: List[torch.Tensor] = []
        shortfall = 0
        for label, count in enumerate(counts):
            cells = wall_cells_by_face[label]
            if count <= 0:
                continue
            if len(cells) == 0:
                shortfall += int(count)
                continue
            batches.append(cells[torch.randint(0, len(cells), (int(count),))])
        if shortfall:
            largest = max(batches, key=len)
            batches.append(largest[torch.randint(0, len(largest), (shortfall,))])
        return torch.cat(batches)

    def sample_walls(n_points: int, iteration: int):
        """Wall points and their normals, with the two scalar nets' features there.

        Stage 2 has no wall *velocity* term - the flow is frozen - so the batch is used for one thing:
        the zero-normal-flux condition of each scalar, which differentiates the one-channel field in
        the coordinates returned here. The drawn points are reused for `points.walls_refresh_every`
        iterations so the term stops being a fresh random estimate every step; the times are still
        redrawn, so coverage of the horizon does not collapse.
        """
        key = iteration // walls_refresh_every
        stale = (
            wall_batch["key"] != key
            or wall_batch["normals"] is None
            or len(wall_batch["points"]) != n_points
        )
        if stale:
            cells = draw_wall_cells(n_points)
            cell_index = cells.detach().cpu().numpy()
            wall_batch["points"] = np.asarray(
                sample_random_points_on_cells(mesh_walls, cells).detach().cpu().numpy(),
                dtype=np.float32,
            )
            wall_batch["normals"] = wall_cell_normals[cell_index]
            wall_batch["envelope"] = wall_is_envelope[cell_index]
            wall_batch["key"] = key
        points = wall_batch["points"]
        normals_np = wall_batch["normals"]
        envelope_np = wall_batch["envelope"]
        if wall_opening_footprints:
            # Oversample and reject the points inside an opening, so the drawn batch is always the
            # requested size and the openings never receive a no-slip condition.
            for _ in range(4):
                keep = np.ones(len(points), dtype=bool)
                for wall_axis, low_a, high_a, low_b, high_b in wall_opening_footprints:
                    in_plane = [axis for axis in range(3) if axis != wall_axis]
                    on_wall = np.abs(normals_np[:, wall_axis]) > 0.9
                    inside = (
                        on_wall
                        & (points[:, in_plane[0]] >= low_a)
                        & (points[:, in_plane[0]] <= high_a)
                        & (points[:, in_plane[1]] >= low_b)
                        & (points[:, in_plane[1]] <= high_b)
                    )
                    keep &= ~inside
                if keep.sum() >= n_points:
                    points, normals_np, envelope_np = (
                        points[keep][:n_points],
                        normals_np[keep][:n_points],
                        envelope_np[keep][:n_points],
                    )
                    wall_batch["points"], wall_batch["normals"] = points, normals_np
                    wall_batch["envelope"] = envelope_np
                    break
                extra = draw_wall_cells(int(n_points) + 32)
                extra_index = extra.detach().cpu().numpy()
                more = np.asarray(
                    sample_random_points_on_cells(mesh_walls, extra).detach().cpu().numpy(),
                    dtype=np.float32,
                )
                points = np.concatenate([points, more], axis=0)
                normals_np = np.concatenate([normals_np, wall_cell_normals[extra_index]])
                envelope_np = np.concatenate([envelope_np, wall_is_envelope[extra_index]])
                wall_batch["points"], wall_batch["normals"] = points, normals_np
                wall_batch["envelope"] = envelope_np
            points = wall_batch["points"][:n_points]
            normals_np = wall_batch["normals"][:n_points]
            envelope_np = wall_batch["envelope"][:n_points]
        coords = torch.tensor(points, device=device, dtype=torch.float32, requires_grad=True)
        normals = torch.tensor(normals_np, device=device, dtype=torch.float32)
        # ONE scenario for the whole wall batch: time, people, sealed state, opening speeds and probe
        # readings are drawn once and expanded. The wall term is an aggregate (a mean normal
        # derivative), and an aggregate over points that answer to different scenarios is meaningless.
        t_leaf = (torch.rand(1, 1, device=device, dtype=torch.float32) * t_max).requires_grad_(True)
        t = t_leaf.expand(n_points, 1)
        people_single = sample_people(1)
        sealed_single = draw_sealed(people_single)
        window_single, door_single = tie_openings(
            sample_window_velocities(1, people_single, sealed_single), sealed_single
        )
        probe_single = sample_probe_values(1)
        feats = stage_features(
            coords,
            t,
            tuple(values.expand(n_points, -1) for values in probe_single),
            window_single.expand(n_points, -1),
            door_single.expand(n_points, -1),
            people_single.expand(n_points, -1),
            stages=("co2", "humidity"),
        )
        return coords, normals, feats

    def sample_windows(n_points_per_window: int):
        """Points on every window body, each with that window's own speed and its inlet reading.

        The gate is computed from the speed *after* `tie_openings`, so a closed window (0 m/s) is
        gated shut and a window scaled down to keep the doors inside [v_min, v_max] is gated at the
        speed it actually carries.

        The points are concatenated into ONE leaf tensor before the features are built, because
        `window_scalar_residuals` differentiates the predicted field along Y: autograd needs the
        tensor the features were built from, not a second copy of it.
        """
        pts_batches: List[torch.Tensor] = []
        t_batches: List[torch.Tensor] = []
        velocity_batches: List[torch.Tensor] = []
        people_batches: List[torch.Tensor] = []
        sealed_batches: List[torch.Tensor] = []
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
            people_batch = sample_people(n_points_per_window)
            people_batches.append(people_batch)
            sealed_batch = draw_sealed(people_batch)
            sealed_batches.append(sealed_batch)
            velocity_batches.append(
                sample_window_velocities(
                    n_points_per_window, people_batch, sealed_batch
                )
            )
            window_of_point.append(
                torch.full((n_points_per_window,), index, device=device, dtype=torch.long)
            )

        pts = torch.cat(pts_batches, dim=0).requires_grad_(True)  # the sealed term differentiates in Y
        t = torch.cat(t_batches, dim=0)
        window_v = torch.cat(velocity_batches, dim=0)
        people = torch.cat(people_batches, dim=0)
        sealed = torch.cat(sealed_batches, dim=0)
        # One tie for the batch, before anything reads the velocities: the window gate and the door
        # column in the features must see the same mass-balanced pair.
        window_v, door_v = tie_openings(window_v, sealed)
        # Each point's own window column: the through-flow it is subject to.
        selector = torch.cat(window_of_point).view(-1, 1)
        velocity = window_v.gather(1, selector)
        probes = sample_probe_values(pts.shape[0])
        # Each window's own probe supplies its inlet condition: one measurement, one column.
        window_temperature = probes[1][:, 1 : 1 + num_windows].gather(1, selector)
        window_humidity = probes[2][:, 1 : 1 + num_windows].gather(1, selector)

        feats = stage_features(
            pts,
            t,
            probes,
            window_v,
            door_v,
            people,
            stages=("co2", "humidity"),
        )
        return feats, pts, velocity, window_temperature, window_humidity

    def sample_doors(n_points_per_door: int):
        """Points on every door with that door's own outlet speed. **Not called by this trainer.**

        A door is an outlet for every scalar - air leaves and the scalar leaves with it - so stage 2
        has no door residual. The door speed reaches both networks as a feature, through the
        `tie_openings` call in the samplers above. The closure is kept because it is this file's own
        geometry draw and would be the starting point of a door condition; nothing here depends on it.
        """
        feature_batches: List[Dict[str, torch.Tensor]] = []
        for index, body_mesh in enumerate(mesh_doors_list):
            cell_indices = torch.multinomial(
                door_areas[index], n_points_per_door, replacement=True
            ).to(device)
            pts = sample_random_points_on_cells(body_mesh, cell_indices).to(
                device=device, dtype=torch.float32
            )
            t = torch.rand(n_points_per_door, 1, device=device, dtype=torch.float32) * t_max
            people_batch = sample_people(n_points_per_door)
            sealed = draw_sealed(people_batch)
            window_velocity, door_velocity = tie_openings(
                sample_window_velocities(n_points_per_door, people_batch, sealed), sealed
            )
            feature_batches.append(
                stage_features(
                    pts,
                    t,
                    sample_probe_values(n_points_per_door),
                    window_velocity,
                    door_velocity,
                    people_batch,
                    stages=("co2", "humidity"),
                )
            )
        return {
            name: torch.cat([batch[name] for batch in feature_batches], dim=0)
            for name in ("co2", "humidity")
        }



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
        """Interior points, with the leaves the residuals differentiate, and the flow's features.

        `coords` and `t` are returned as leaves: `compute_passive_scalar_residual` differentiates the
        one-channel field in them, and the frozen flow query is built from the same tensors, so the
        velocity that transports `phi` is the velocity at the point `phi` was evaluated at.
        """
        idx = torch.randint(0, len(interior_pool), (n_points,), device=device)
        coords = interior_pool[idx].clone().requires_grad_(True)
        t = (torch.rand(n_points, 1, device=device, dtype=torch.float32) * t_max).requires_grad_(True)
        probes = sample_probe_values(n_points)
        people = sample_people(n_points)
        sealed = draw_sealed(people)
        window_velocity, door_velocity = tie_openings(
            sample_window_velocities(n_points, people, sealed), sealed
        )
        feats = stage_features(coords, t, probes, window_velocity, door_velocity, people)
        ventilation, inlet_ratio = ventilation_of(
            window_velocity,
            probe_humidity_ratio(probes[1], probes[2]),
        )
        return coords, t, feats, ventilation, inlet_ratio, people

    def sample_initial_condition_30d(n_points):
        """t = 0 at the nine probe points: each point carries its own measured values.

        Direct anchoring, no reconstruction: the network learns whatever spatial structure the
        physics implies between the probes, and nothing is invented by an interpolation kernel. Both
        scalars are anchored the same way - CO2 in ppm, and W from that probe's own RH and
        temperature, because W is the quantity the humidity net predicts.
        """
        probe_index = torch.randint(0, PROBE_COUNT, (n_points,), device=device)
        coords = probes_xyz[probe_index]
        t_zero = torch.zeros(n_points, 1, device=device, dtype=torch.float32)
        probes = sample_probe_values(n_points)
        co2_target = probes[0].gather(1, probe_index.view(-1, 1))
        # The station reports RH; the field carries W, so the anchor is the converted value.
        ratio_target = probe_humidity_ratio(probes[1], probes[2]).gather(
            1, probe_index.view(-1, 1)
        )
        people = sample_people(n_points)
        sealed = draw_sealed(people)
        window_velocity, door_velocity = tie_openings(
            sample_window_velocities(n_points, people, sealed), sealed
        )
        feats = stage_features(
            coords,
            t_zero,
            probes,
            window_velocity,
            door_velocity,
            people,
            stages=("co2", "humidity"),
        )
        return feats, co2_target, ratio_target

    # One head per scalar, trained as (physical - offset) / scale and multiplied back. The pairs are the
    # same `output_scaling` table family 11 uses for channels 4 and 6: the table is a property of the
    # channel, not of the architecture that emits it, so a scalar net's output means the same thing as
    # the corresponding channel of a seven-channel file.
    co2_output_scale, co2_output_offset = output_scaling(
        ["co2_ppm"], probe_co2_ppm=(probe_co2_min, probe_co2_max)
    )
    humidity_output_scale, humidity_output_offset = output_scaling(
        ["humidity_ratio"], probe_humidity_ratio=humidity_ratio_range
    )
    out_scale_list = {
        # The frozen flow's pair is the stage-1 file's own: its head was trained against that scale.
        "flow": [float(value) for value in (flow_state.get("output_scale") or [])],
        "co2": co2_output_scale,
        "humidity": humidity_output_scale,
    }
    out_offset_list = {
        "flow": [float(value) for value in (flow_state.get("output_offset") or [])],
        "co2": co2_output_offset,
        "humidity": humidity_output_offset,
    }
    out_scale = {
        name: torch.tensor(values, device=device, dtype=torch.float32)
        for name, values in out_scale_list.items()
    }
    out_offset = {
        name: torch.tensor(values, device=device, dtype=torch.float32)
        for name, values in out_offset_list.items()
    }

    def scalar_model_config(in_features: int) -> Dict[str, Any]:
        """One 1-channel net: the configured width, one linear head. Four hidden layers of 256 on
        purpose - stage 1's width belongs to stage 1."""
        return {
            "in_features": in_features,
            "out_features": 1,
            "num_layers": arch_num_layers,
            "layer_size": arch_layer_size,
            "activation": arch_activation,
            "skip_connections": skip_connections,
            "weight_norm": weight_norm,
        }

    stage_configs = {
        "flow": flow_config,
        "co2": scalar_model_config(len(co2_layout)),
        "humidity": scalar_model_config(len(humidity_layout)),
    }
    # Two independent draws: a fresh seed before each build, so the two heads cannot start from the
    # same weights (identical initialisation, identical early gradients, one of them learns nothing
    # the other does not).
    torch.manual_seed(STAGE_SEED)
    co2_net = build_stage(stage_configs["co2"])
    torch.manual_seed(STAGE_SEED + 1)
    humidity_net = build_stage(stage_configs["humidity"])
    bundle = DecoupledBundle(stage_configs)
    bundle.stages["flow"].load_state_dict(flow_state["model_state_dict"])
    bundle.stages["co2"] = co2_net
    bundle.stages["humidity"] = humidity_net
    bundle = bundle.to(device)
    # Frozen: eval() and no gradients. The scalars keep theirs - they are a boundary condition's
    # passengers, and the flow must not be able to move to help them.
    bundle.stages["flow"].eval().requires_grad_(False)

    log.info(
        f"Frozen flow from {flow_path} (iteration {flow_state.get('iteration', '?')}, "
        f"FullyConnected({flow_config.get('in_features')} -> {flow_config.get('num_layers')} x "
        f"{flow_config.get('layer_size')} [{flow_config.get('activation')}] -> "
        f"{flow_config.get('out_features')}))"
    )
    log.info(
        f"Scalars: 2 x FullyConnected({len(co2_layout)} -> {arch_num_layers} x {arch_layer_size} "
        f"[{arch_activation}] -> 1) | trainable parameters="
        f"{sum(p.numel() for p in bundle.stages['co2'].parameters()):,} + "
        f"{sum(p.numel() for p in bundle.stages['humidity'].parameters()):,}"
    )

    optimizer_co2 = Adam(bundle.stages["co2"].parameters(), lr=lr)
    optimizer_humidity = Adam(bundle.stages["humidity"].parameters(), lr=lr)

    def stage_output(name: str, feats: Dict[str, torch.Tensor]) -> torch.Tensor:
        """One stage in physical units: its raw head times its own (scale, offset) pair."""
        return bundle.forward_stage(name, feats[name]) * out_scale[name] + out_offset[name]

    # The flow was trained with the envelope conditions, and the scalars advect on its velocity: the
    # frozen stage has to carry them too, or stage 2 describes transport through the walls.
    flow_scale_tensor = torch.tensor(flow_feature_scale, device=device, dtype=torch.float32)
    flow_offset_tensor = torch.tensor(flow_feature_offset, device=device, dtype=torch.float32)
    flow_projection = (
        WallOpeningProjection(
            tuple(float(value) for value in flow_state["bounds"]),
            [list(box) for box in flow_state["window_bounds"]],
            [list(box) for box in flow_state["door_bounds"]],
            layer_m=float(flow_state["hard_wall_bc_layer_m"]),
            probe_standoff_m=float(flow_state.get("probe_standoff_m") or 0.70),
        ).to(device)
        if flow_state.get("hard_wall_bc")
        else None
    )
    log.info(
        f"Frozen flow envelope conditions: {'on' if flow_projection is not None else 'off'}"
    )

    def flow_output(feats: torch.Tensor) -> torch.Tensor:
        """The frozen flow in physical units, with the envelope conditions it was trained with."""
        flow = bundle.forward_stage("flow", feats) * out_scale["flow"] + out_offset["flow"]
        if flow_projection is None:
            return flow
        return project_from_features(
            flow,
            feats,
            flow_layout,
            flow_scale_tensor,
            flow_offset_tensor,
            projection=flow_projection,
            num_windows=num_windows,
            num_doors=num_doors,
            tau_ramp=tau_ramp,
            inlet_floor=inlet_floor,
        )

    def flow_velocity(feats: Dict[str, torch.Tensor]) -> torch.Tensor:
        """The frozen flow's (u, v, w) in m/s, detached: a boundary condition, not a parameter."""
        with torch.no_grad():
            return flow_output(feats["flow"])[:, 0:3].detach()

    def predict_channels(
        coords: torch.Tensor,
        t: torch.Tensor,
        probes: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        window_velocity: torch.Tensor,
        door_velocity: torch.Tensor,
        people: torch.Tensor,
    ) -> torch.Tensor:
        """``(n, 7)`` in ``OUTPUT_LAYOUT`` order: three stages, three pairs, concatenated by name."""
        feats = stage_features(coords, t, probes, window_velocity, door_velocity, people)
        with torch.no_grad():
            flow = flow_output(feats["flow"])
            co2 = bundle.forward_stage("co2", feats["co2"]) * out_scale["co2"] + out_offset["co2"]
            humidity = (
                bundle.forward_stage("humidity", feats["humidity"]) * out_scale["humidity"]
                + out_offset["humidity"]
            )
            # By name, never by position in a concatenation: the served order is OUTPUT_LAYOUT's.
            channels = {
                "u": flow[:, 0:1],
                "v": flow[:, 1:2],
                "w": flow[:, 2:3],
                "p": flow[:, 3:4],
                "co2_ppm": co2,
                "temperature_c": flow[:, 4:5],
                "humidity_ratio": humidity,
            }
            return torch.cat([channels[name] for name in OUTPUT_LAYOUT], dim=1)

    # The frozen flow's envelope conditions, recorded on its stage: the exporter has to impose them on
    # the velocity the scalars advect on, and a checkpoint that does not say so cannot be served right.
    flow_envelope_block: dict[str, Any] = {}
    if flow_state.get("hard_wall_bc"):
        flow_envelope_block = {
            "hard_wall_bc": True,
            "hard_wall_bc_layer_m": flow_state["hard_wall_bc_layer_m"],
            "probe_standoff_m": flow_state.get("probe_standoff_m"),
            "bounds": flow_state["bounds"],
            "window_bounds": flow_state["window_bounds"],
            "door_bounds": flow_state["door_bounds"],
            "tau_ramp": tau_ramp,
            "inlet_floor": inlet_floor,
        }

    def build_extra_meta() -> Dict[str, Any]:
        """Checkpoint metadata. Plain Python types only - never pickle a DictConfig, or every future
        loader of this .pth would depend on omegaconf."""
        return {
            "model_family": "decoupled_openings",
            "output_layout": list(OUTPUT_LAYOUT),
            # One entry per stage: the file's own contract. The exporter and the twin rebuild each
            # stage's vector from `input_layout` and apply its own pair, so no column index and no
            # single scale table is committed anywhere.
            "stages": {
                "flow": {
                    **(flow_envelope_block or {}),
                    "input_layout": list(flow_layout),
                    "output_layout": list(flow_output_layout),
                    "input_scale": [float(value) for value in flow_feature_scale],
                    "input_offset": [float(value) for value in flow_feature_offset],
                    "output_scale": out_scale_list["flow"],
                    "output_offset": out_offset_list["flow"],
                    "model_config": dict(flow_config),
                },
                "co2": {
                    "input_layout": list(co2_layout),
                    "output_layout": ["co2_ppm"],
                    "input_scale": [float(value) for value in co2_feature_scale],
                    "input_offset": [float(value) for value in co2_feature_offset],
                    "output_scale": co2_output_scale,
                    "output_offset": co2_output_offset,
                    "model_config": scalar_model_config(len(co2_layout)),
                },
                "humidity": {
                    "input_layout": list(humidity_layout),
                    "output_layout": ["humidity_ratio"],
                    "input_scale": [float(value) for value in humidity_feature_scale],
                    "input_offset": [float(value) for value in humidity_feature_offset],
                    "output_scale": humidity_output_scale,
                    "output_offset": humidity_output_offset,
                    "model_config": scalar_model_config(len(humidity_layout)),
                },
            },
            "scalar_closure": scalar_closure,
            "scalar_form": "advective",
            "c_ref": c_ref,
            "humidity_ref_kg_per_kg": humidity_ref,
            "diffusivity": diffusivity,
            "humidity_diffusivity": humidity_diffusivity,
            "pressure_pa": pressure_pa,
            "ambient_co2_ppm": ambient_co2,
            "gate_velocity": gate_velocity,
            "tau_ramp": tau_ramp,
            "inlet_floor": inlet_floor,
            "humidity_unit": "kg/kg",
            "humidity_input_unit": "kg/kg",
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
            "window_area_m2": [float(areas.sum()) for areas in windows_areas],
            "door_area_m2": door_area_total_m2,
            "room_volume_m3": room_volume_m3,
            "probe_positions": [[float(v) for v in point] for point in probes],
            "probe_source": "explicit" if explicit_probes else "derived",
            "probe_co2_ppm": [probe_co2_min, probe_co2_max],
            "probe_temperature_c": [probe_temperature_min, probe_temperature_max],
            "probe_humidity_pct": [probe_humidity_min, probe_humidity_max],
            "probe_humidity_ratio": list(humidity_ratio_range),
            "n_people_range": [min_people, max_people],
            "people": {
                "co2_g_s": float(cfg.physics.people.co2_g_s),
                "sensible_w": float(cfg.physics.people.sensible_w),
                "latent_kg_s": float(cfg.physics.people.latent_kg_s),
            },
            "source_sigma_m": source_sigma_m,
            "source_center": [float(value) for value in center],
            "sampling": sampling.describe(),
            "sealed_probability": sealed_probability,
            "sealed_sampling": sealed_sampling.describe(),
            "door_discharge": door_discharge,
            # Which stage-1 file this bundle carries, so a served checkpoint can be traced back to the
            # run whose flow it froze.
            "flow_checkpoint": flow_path,
            "flow_checkpoint_iteration": int(flow_state.get("iteration", 0)),
            "input_ranges": {
                "velocity": [v_min, v_max],
                "probe_co2": [probe_co2_min, probe_co2_max],
                "probe_temperature": [probe_temperature_min, probe_temperature_max],
                "probe_humidity": [probe_humidity_min, probe_humidity_max],
                "n_people": [min_people, max_people],
            },
            "flat_lr": lr,
            "loss_weights": {
                "phy": w_pde,
                "windows": w_windows,
                "walls_scalar_flux": w_wall_scalar,
                "ic": w_ic,
                "bulk": w_bulk,
            },
            "point_counts": {
                "interior": pts_int, "walls": pts_walls, "windows_per_window": pts_win,
                "doors_per_door": pts_doors_per_door, "ic": pts_ic,
            },
        }

    # ------------------------------------------------------------------- resumption
    start_iter = 0
    resume_path = cfg.get("resume")
    warm_start = cfg.get("checkpoint")
    if resume_path:
        start_iter = load_bundle_weights(str(resume_path), bundle, device)
        log.info(
            f"Resumed the bundle at iteration {start_iter} from {resume_path} (weights only: the "
            "file stores no optimizer state, so both Adams restart at lr "
            f"{lr:.2e})"
        )
    elif warm_start:
        # `checkpoint` keeps family 11's meaning: load these weights, start counting at zero.
        load_bundle_weights(str(warm_start), bundle, device)
        log.info(f"Warm-started the bundle from {warm_start} at iteration 0")

    log.info(f"Booked {describe_stage(stage, start_iter)}")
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
                "iter,co2_total,humidity_total,co2_pde,co2_windows,co2_sealed,co2_wall,co2_ic,"
                "co2_bulk,humidity_pde,humidity_windows,humidity_sealed,humidity_wall,"
                "humidity_ic,humidity_bulk,lr\n"
            )

    log.info(
        f"Starting family-13 stage-2 passive-scalar training from iteration {start_iter} to "
        f"{total_iters:,} (frozen flow, closure={scalar_closure}, t in [0, {t_max:.1f}]s, "
        f"V in [{v_min:.1f}, {v_max:.1f}] m/s across {num_windows} windows and {num_doors} doors, "
        f"probes at {probe_co2_min:.0f}-{probe_co2_max:.0f} ppm, "
        f"W {humidity_ratio_range[0]:.5f}-{humidity_ratio_range[1]:.5f} kg/kg)..."
    )
    log.info(
        f"Loss weights per scalar: pde={w_pde:g}, windows={w_windows:g}, "
        f"walls_scalar_flux={w_wall_scalar:g}, ic={w_ic:g}, bulk={w_bulk:g} | "
        f"wall batch refreshed every {walls_refresh_every} iter | flat LR={lr:.2e} (no scheduler)"
    )
    log.info(
        f"Points per iteration: interior={pts_int}, walls={pts_walls}, "
        f"windows={pts_win}x{num_windows}, ic={pts_ic}, bulk lattice={bulk_pts.shape[0]}"
    )
    # ----------------------------------------------------------- graceful Ctrl+C
    # A bare KeyboardInterrupt would kill the run mid-iteration and throw away every iteration since
    # the last snapshot. The first SIGINT only raises a flag, which the loop checks once the current
    # iteration has fully finished (both backwards and both steps done), so the checkpoint written on
    # the way out is a consistent, resumable state. A second SIGINT aborts without saving.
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
            wall_coords, wall_normals, wall_feats = sample_walls(pts_walls, i)
            (
                window_feats,
                window_pts,
                window_velocity,
                window_temperature,
                window_humidity,
            ) = sample_windows(pts_win)
            ic_feats, ic_co2, ic_humidity = sample_initial_condition_30d(pts_ic)
            (
                coords_int,
                t_int,
                interior_feats,
                ventilation,
                inlet_ratio,
                people_int,
            ) = sample_interior_30d(pts_int)

            advected = scalar_closure == "advected"
            # The frozen flow at the interior points, in physical m/s. No graph: the scalars are
            # carried by this field, they cannot reshape it.
            flow_uvw = flow_velocity(interior_feats)

            # 1. CO2: the initial condition at t = 0, the wall, the window, the interior and the bulk.
            out_co2_walls = stage_output("co2", wall_feats)
            out_co2_windows = stage_output("co2", window_feats)
            out_co2_ic = stage_output("co2", ic_feats)
            out_co2 = stage_output("co2", interior_feats)
            loss_ic_co2 = torch.mean(((out_co2_ic - ic_co2) / c_ref) ** 2)
            loss_wall_co2 = wall_scalar_flux(out_co2_walls, wall_coords, wall_normals, c_ref)
            co2_inlet, co2_sealed = window_scalar_residuals(
                out_co2_windows,
                window_pts,
                window_velocity,
                # The air entering is the ambient concentration, not the window probe's own reading:
                # that sensor stands 70 cm inside the glass and reports the room.
                torch.full_like(window_velocity, ambient_co2) if advected else None,
                c_ref,
                gate_velocity=gate_velocity,
            )
            rates = people_sources(people_int, room_volume_m3)
            co2_source = zone_source(
                coords_int, center, source_sigma_m, rates.co2_ppm_s, source_normaliser
            )
            # `sink` lands on the right-hand side with a plus sign (the residual subtracts it), so it
            # is (phi_in - phi): the room decays toward the air it admits. (phi - phi_in) would drive
            # the field away from the inlet exponentially.
            co2_sink = 0.0 if advected else ventilation * (ambient_co2 - out_co2)
            res_co2 = compute_passive_scalar_residual(
                coords_int,
                t_int,
                out_co2,
                flow_uvw,
                diffusivity,
                co2_source,
                c_ref,
                sink=co2_sink,
            )
            loss_pde_co2 = torch.mean(res_co2**2)

            bulk_probes = sample_probe_values(1)
            bulk_people = sample_people(1)
            bulk_sealed = draw_sealed(bulk_people)
            bulk_window, bulk_door = tie_openings(
                sample_window_velocities(1, bulk_people, bulk_sealed), bulk_sealed
            )
            n_bulk = bulk_pts.shape[0]
            bulk_feats = stage_features(
                bulk_pts,
                torch.zeros(n_bulk, 1, device=device, dtype=torch.float32),
                tuple(values.expand(n_bulk, -1) for values in bulk_probes),
                bulk_window.expand(n_bulk, -1),
                bulk_door.expand(n_bulk, -1),
                bulk_people.expand(n_bulk, -1),
                stages=("co2", "humidity"),
            )
            loss_bulk_co2 = (
                (stage_output("co2", bulk_feats).mean() - bulk_probes[0].mean()) / c_ref
            ) ** 2

            loss_co2 = (
                w_pde * loss_pde_co2
                + w_windows * (co2_inlet + co2_sealed)
                + w_wall_scalar * loss_wall_co2
                + w_ic * loss_ic_co2
                + w_bulk * loss_bulk_co2
            )
            optimizer_co2.zero_grad(set_to_none=True)
            loss_co2.backward()
            optimizer_co2.step()

            # 2. Water vapour: the same five terms, its own diffusivity, reference, source and sink.
            out_humidity_walls = stage_output("humidity", wall_feats)
            out_humidity_windows = stage_output("humidity", window_feats)
            out_humidity_ic = stage_output("humidity", ic_feats)
            out_humidity = stage_output("humidity", interior_feats)
            loss_ic_humidity = torch.mean(((out_humidity_ic - ic_humidity) / humidity_ref) ** 2)
            loss_wall_humidity = wall_scalar_flux(
                out_humidity_walls, wall_coords, wall_normals, humidity_ref
            )
            humidity_inlet, humidity_sealed = window_scalar_residuals(
                out_humidity_windows,
                window_pts,
                window_velocity,
                # The inlet value is the flow-weighted W of the windows that admit air, from their own
                # RH and temperature - the same conversion the initial condition uses.
                probe_humidity_ratio(window_temperature, window_humidity) if advected else None,
                humidity_ref,
                gate_velocity=gate_velocity,
            )
            # m_gen/(rho V): the people's latent output as a volume rate, exactly as family 11's
            # humidity balance writes it (condensation is dropped, it is always zero in this room).
            moisture_source = rates.moisture_kg_s / (rho * room_volume_m3)
            humidity_sink = 0.0 if advected else ventilation * (inlet_ratio - out_humidity)
            res_humidity = compute_passive_scalar_residual(
                coords_int,
                t_int,
                out_humidity,
                flow_uvw,
                humidity_diffusivity,
                moisture_source,
                humidity_ref,
                sink=humidity_sink,
            )
            loss_pde_humidity = torch.mean(res_humidity**2)
            loss_bulk_humidity = (
                (
                    stage_output("humidity", bulk_feats).mean()
                    - probe_humidity_ratio(bulk_probes[1], bulk_probes[2]).mean()
                )
                / humidity_ref
            ) ** 2

            loss_humidity = (
                w_pde * loss_pde_humidity
                + w_windows * (humidity_inlet + humidity_sealed)
                + w_wall_scalar * loss_wall_humidity
                + w_ic * loss_ic_humidity
                + w_bulk * loss_bulk_humidity
            )
            optimizer_humidity.zero_grad(set_to_none=True)
            loss_humidity.backward()
            optimizer_humidity.step()

            do_short = (i % log_every == 0 and i > 0 and i % snapshot_every != 0)
            do_block = (i % snapshot_every == 0)

            if do_short or do_block:
                # .item() forces a device sync on MPS, so only fetch inside the logging branches
                with torch.no_grad():
                    r_co2 = loss_co2.item()
                    r_humidity = loss_humidity.item()
                    r_co2_pde = loss_pde_co2.item()
                    r_co2_win = (co2_inlet + co2_sealed).item()
                    r_co2_sealed = co2_sealed.item()
                    r_co2_wall = loss_wall_co2.item()
                    r_co2_ic = loss_ic_co2.item()
                    r_co2_bulk = loss_bulk_co2.item()
                    r_hum_pde = loss_pde_humidity.item()
                    r_hum_win = (humidity_inlet + humidity_sealed).item()
                    r_hum_sealed = humidity_sealed.item()
                    r_hum_wall = loss_wall_humidity.item()
                    r_hum_ic = loss_ic_humidity.item()
                    r_hum_bulk = loss_bulk_humidity.item()
                current_lr = optimizer_co2.param_groups[0]["lr"]

                if log_csv:
                    with open(csv_path, "a") as fh:
                        fh.write(
                            f"{i},{r_co2:.8f},{r_humidity:.8f},{r_co2_pde:.8f},{r_co2_win:.8f},"
                            f"{r_co2_sealed:.8f},{r_co2_wall:.8f},{r_co2_ic:.8f},{r_co2_bulk:.8f},"
                            f"{r_hum_pde:.8f},{r_hum_win:.8f},{r_hum_sealed:.8f},"
                            f"{r_hum_wall:.8f},{r_hum_ic:.8f},{r_hum_bulk:.8f},"
                            f"{current_lr:.8e}\n"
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
                    f"CO2 {r_co2:.5f} (pde={r_co2_pde:.5f}, win={r_co2_win:.5f}, "
                    f"wall={r_co2_wall:.5f}, ic={r_co2_ic:.5f}, bulk={r_co2_bulk:.5f}) | "
                    f"W {r_humidity:.5f} (pde={r_hum_pde:.5f}, win={r_hum_win:.5f}, "
                    f"wall={r_hum_wall:.5f}, ic={r_hum_ic:.5f}, bulk={r_hum_bulk:.5f}) | "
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
                    f"[Iter: {i:05d}/{total_iters} ({pct:4.1f}%)] Passive scalars on a frozen flow\n"
                    f"  CO2      total={r_co2:.5f} | pde={r_co2_pde:.5f}, "
                    f"windows={r_co2_win:.5f} (sealed {r_co2_sealed:.5f}), "
                    f"wall={r_co2_wall:.5f}, ic={r_co2_ic:.5f}, bulk={r_co2_bulk:.5f}\n"
                    f"  humidity total={r_humidity:.5f} | pde={r_hum_pde:.5f}, "
                    f"windows={r_hum_win:.5f} (sealed {r_hum_sealed:.5f}), "
                    f"wall={r_hum_wall:.5f}, ic={r_hum_ic:.5f}, bulk={r_hum_bulk:.5f}\n"
                    f"  Closure: {scalar_closure} | Arch: 2 x {arch_num_layers}x{arch_layer_size} "
                    f"[{arch_activation}] | LR={current_lr:.2e} (flat, no scheduler)\n"
                    f"  Time Remaining: ETA={eta_str} | Elapsed={format_duration(elapsed)}\n"
                    f"  Speed:          {avg_speed:5.1f} it/s\n"
                    f"{'='*72}"
                )
                last_log_time = now
                last_log_iter = i

                # Validation snapshot: windows 1, 3 and 6 open at 1.2 m/s (the other three at
                # exactly 0 m/s, i.e. closed); both doors at 0.5 m/s; every probe at 700 ppm, the
                # ambient temperature and 45 % RH. Seven channels out of three networks.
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
                    door_v_nom = np.full(num_doors, 0.5, dtype=np.float32)
                    probe_co2_nom = np.full(PROBE_COUNT, 700.0, dtype=np.float32)
                    probe_temp_nom = np.full(PROBE_COUNT, float(cfg.physics.t_ambient), dtype=np.float32)
                    probe_hum_nom = np.full(PROBE_COUNT, 45.0, dtype=np.float32)
                    # The showcase snapshot is the case of interest: a full room with three windows
                    # open. Clamped so a configuration without 30 people still produces a snapshot.
                    people_nom = float(min(max(30, min_people), max_people))
                    for t_val in time_slices:
                        n_pts = grid_pts.shape[0]
                        # stage_features, not a hand-built hstack: each stage's vector is scaled and
                        # carries a column per probe quantity, so concatenating by hand here would
                        # feed a network a different vector than it was trained on.
                        preds = (
                            predict_channels(
                                torch.tensor(grid_pts, dtype=torch.float32, device=device),
                                torch.full(
                                    (n_pts, 1), float(t_val), dtype=torch.float32, device=device
                                ),
                                tuple(
                                    torch.tensor(
                                        np.tile(nominal, (n_pts, 1)),
                                        dtype=torch.float32,
                                        device=device,
                                    )
                                    for nominal in (probe_co2_nom, probe_temp_nom, probe_hum_nom)
                                ),
                                torch.tensor(
                                    np.tile(window_v_nom, (n_pts, 1)),
                                    dtype=torch.float32,
                                    device=device,
                                ),
                                torch.tensor(
                                    np.tile(door_v_nom, (n_pts, 1)),
                                    dtype=torch.float32,
                                    device=device,
                                ),
                                torch.full(
                                    (n_pts, 1), people_nom, dtype=torch.float32, device=device
                                ),
                            )
                            .cpu()
                            .numpy()
                        )

                        vtu = pv.PolyData(grid_pts).cast_to_unstructured_grid()
                        vtu.point_data["velocity_u"] = preds[:, 0]
                        vtu.point_data["velocity_v"] = preds[:, 1]
                        vtu.point_data["velocity_w"] = preds[:, 2]
                        vtu.point_data["velocity_mag"] = np.linalg.norm(preds[:, 0:3], axis=1)
                        vtu.point_data["pressure"] = preds[:, 3]
                        vtu.point_data["co2_ppm"] = preds[:, 4]
                        vtu.point_data["pollutant_c"] = preds[:, 4]
                        vtu.point_data["temperature_c"] = preds[:, 5]
                        vtu.point_data["humidity_ratio"] = preds[:, 6]

                        vtu_name = f"decoupled_t_{t_val:05.1f}s.vtu"
                        vtu.save(os.path.join(iter_dir, vtu_name))
                        pvd_entries.append((float(t_val), vtu_name))

                    pvd_path = os.path.join(iter_dir, "decoupled_timelapse.pvd")
                    write_pvd_file(pvd_path, pvd_entries)

                histogram.write_csv(histogram_path, iteration=i, stage=stage.label)
                sealed_histogram.write_csv(
                    sealed_histogram_path, iteration=i, stage=stage.label
                )
                extra_meta = build_extra_meta()
                # No optimizer: the checkpoint format has room for one, and this bundle has two. The
                # weights, the three layouts and the six pairs are what a served file needs.
                save_training_checkpoint(
                    os.path.join(output_dir, f"model_checkpoint_{i:05d}.pth"),
                    i,
                    bundle,
                    None,
                    None,
                    extra_metadata=extra_meta,
                )
                save_training_checkpoint(
                    os.path.join(output_dir, "model_latest.pth"),
                    i,
                    bundle,
                    None,
                    None,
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
                interrupted_at,
                bundle,
                None,
                None,
                extra_metadata=extra_meta,
            )
        elapsed = time.time() - start_time
        log.info(
            f"Training stopped by user after iteration {interrupted_at} "
            f"({format_duration(elapsed)} this session). Saved {interrupted_path}\n"
            f"  Resume with: PYTHONPATH= uv run python training/13b_train_passive_scalars.py "
            f"resume={os.path.join(output_dir, 'model_latest.pth')}"
        )
        return

    extra_meta = build_extra_meta()
    save_training_checkpoint(
        os.path.join(output_dir, "model_final.pth"),
        total_iters,
        bundle,
        None,
        None,
        extra_metadata=extra_meta,
    )
    save_training_checkpoint(
        os.path.join(output_dir, "model_latest.pth"),
        total_iters,
        bundle,
        None,
        None,
        extra_metadata=extra_meta,
    )
    total_time = time.time() - start_time
    log.info(
        f"Family-13 stage-2 training complete in {format_duration(total_time)}! "
        f"Saved the three-network bundle to {os.path.join(output_dir, 'model_final.pth')}"
    )


def room_mean_lattice(bounds: tuple, cells: int = 4) -> torch.Tensor:
    """Cell centres of a ``cells**3`` lattice over the room: a deterministic volume average.

    A random subsample adds noise to a mean; the lattice is fixed, so the bulk-IC term measures the
    model and not the sampler. Every cell has the same volume, so every point carries the same weight.
    """
    x_min, x_max, y_min, y_max, z_min, z_max = (float(value) for value in bounds)

    def axis(low: float, high: float) -> np.ndarray:
        return low + (np.arange(cells) + 0.5) * (high - low) / cells

    grid = np.stack(
        np.meshgrid(
            axis(x_min, x_max), axis(y_min, y_max), axis(z_min, z_max), indexing="ij"
        ),
        axis=-1,
    ).reshape(-1, 3)
    return torch.tensor(grid, dtype=torch.float32)



@hydra.main(
    version_base="1.3", config_path="../", config_name="config_decoupled_scalars.yaml"
)
def main(cfg: DictConfig) -> None:
    """Book the stages, then run them in order against one output directory."""
    OmegaConf.set_struct(cfg, False)  # the driver writes each stage's settings into this config
    cfg["run_date"] = str(cfg.get("run_date") or datetime.now().strftime("%Y-%m-%d"))
    base = OmegaConf.to_container(cfg, resolve=True)
    stages = plan_stages(cfg)

    print(f"Planned {len(stages)} stage(s): {' -> '.join(stage.label for stage in stages)}")
    for index, stage in enumerate(stages, start=1):
        stage_cfg = OmegaConf.create(deepcopy(base))
        stage_cfg.max_iters = stage.target_iters
        if stage.resume_from:
            stage_cfg.resume = stage.resume_from
        if stage.lr is not None:
            stage_cfg.optimizer.lr = stage.lr
        for key, value in stage.loss_weights.items():
            if key not in stage_cfg.loss_weights:
                raise ValueError(
                    f"schedule.loss_weights names '{key}', which is not a loss weight "
                    f"(choose from {sorted(stage_cfg.loss_weights.keys())})"
                )
            stage_cfg.loss_weights[key] = value
        print(f"--- stage {index}/{len(stages)}: {describe_stage(stage, stage.start_iters)}")
        train_stage(stage_cfg, stage)


if __name__ == "__main__":
    main()
