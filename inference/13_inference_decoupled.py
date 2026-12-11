# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Inference and visualization exporter for family 13's decoupled, three-network checkpoints.

Serves a family-13 bundle written by training/13_train_decoupled.py: the exported checkpoint is the
contract, and training/decoupled_bundle.py holds the layout. A family
13 file is **one** ``dt_models`` row carrying **three** networks, and no single network emits the
seven served channels:

    stages.flow      22 -> (u, v, w, p, temperature_c)          frozen, from stage 1
    stages.co2       22 -> co2_ppm                              one channel
    stages.humidity  22 -> humidity_ratio  (kg/kg)               one channel

Each stage has its own 22-column ``input_layout`` and its own ``(scale, offset)`` pair for both its
inputs and its outputs, all recorded in the checkpoint's ``stages`` block. This script rebuilds the
bundle from that block and rebuilds every feature vector **by name** from that stage's own layout:
the humidity stage's nine probe columns are ``*_humidity_ratio``, which are *derived* from the
measured ``%RH`` at that probe's own temperature. Feeding ``%RH`` into a net trained on ``W`` loads
without complaint and predicts a humidity field ~100x too large, which is why the columns are named
for the quantity and converted here rather than looked up.

Two habits from the sibling scripts are kept on purpose:

  1. Nothing about the architecture, the layouts or the scalings is assumed: all of it is read from
     the checkpoint, and a file that does not carry a key is refused by name.
  2. Counts (windows, doors, probes) come from the checkpoint metadata and every caller-supplied
     list is validated against them, naming both numbers when they disagree.

A window velocity of 0 means CLOSED. There is no separate open/closed flag in the model, so
``--window-velocities 1.2 1.2 0 0 1.2 0`` is a complete scenario.

Outputs are additive: the script writes into ``--output-dir`` and never removes a file or a
directory, so it is safe to point at a run directory that a trainer is still writing to.
"""

import argparse
import os
import sys
from typing import Dict, List, Tuple
from xml.etree import ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
GEOM_DIR = os.path.join(REPO_ROOT, "geometries")

# Needs REPO_ROOT on sys.path, hence the import position.
from training.old_protocols.decoupled_bundle import OUTPUT_LAYOUT, STAGES, DecoupledBundle  # noqa: E402
from training.old_protocols.hard_bc import WallOpeningProjection, project_from_features
from training.old_protocols.openings_inputs import probe_names  # noqa: E402
from training.old_protocols.openings_physics import relative_humidity_to_ratio  # noqa: E402

#: How many channels each stage's own `output_layout` must declare.
STAGE_OUTPUTS = {"flow": 5, "co2": 1, "humidity": 1}


#: The pressure the humidity block is converted at; ``load_model`` replaces it from the file.
_PRESSURE_PA = 101325.0


def select_device(requested_device: str = "auto") -> torch.device:
    if requested_device != "auto":
        return torch.device(requested_device)
    if torch.backends.mps.is_available():
        print("Using Apple Silicon (MPS) acceleration")
        return torch.device("mps")
    elif torch.cuda.is_available():
        print("Using NVIDIA CUDA acceleration")
        return torch.device("cuda")
    else:
        print("Running on CPU.")
        return torch.device("cpu")


def stage_block(stages: Dict, name: str) -> Dict:
    """One stage's metadata block, validated. The file is the contract, so a missing key is an error."""
    block = stages.get(name)
    if not isinstance(block, dict):
        raise ValueError(f"the checkpoint's stages block has no {name!r} entry")
    for key in (
        "input_layout",
        "output_layout",
        "input_scale",
        "input_offset",
        "output_scale",
        "output_offset",
        "model_config",
    ):
        if key not in block:
            raise ValueError(f"stages[{name!r}] carries no {key!r}")
    layout = [str(column) for column in block["input_layout"]]
    if len(block["input_scale"]) != len(layout) or len(block["input_offset"]) != len(
        layout
    ):
        raise ValueError(
            f"stages[{name!r}]: input_scale/input_offset declare "
            f"{len(block['input_scale'])}/{len(block['input_offset'])} values but input_layout has "
            f"{len(layout)} columns"
        )
    expected_outputs = STAGE_OUTPUTS[name]
    if (
        len(block["output_layout"]) != expected_outputs
        or len(block["output_scale"]) != expected_outputs
    ):
        raise ValueError(
            f"stages[{name!r}]: expected {expected_outputs} output channel(s), the file declares "
            f"{len(block['output_layout'])} name(s) and {len(block['output_scale'])} scale(s)"
        )
    return block


class DecoupledExport(torch.nn.Module):
    """Three frozen stages behind one ``forward``: the 40-column union in, ``(n, 7)`` out.

    The three networks take 22 columns each, but they are not the same 22: stage 2's probe block is its
    own quantity. Serving them behind one matrix is what makes this file interchangeable with
    ``inference/10`` - the union is built once from the stage layouts, each stage's columns are picked
    out of it by name, and every caller keeps handing over one row per point.

    Each stage's own input pair is applied here, so callers hand over raw physical columns (metres,
    seconds, ppm, kg/kg), and its own output pair too - the head is linear and was trained as
    ``(physical - offset) / scale``. The seven channels are concatenated in ``OUTPUT_LAYOUT`` order.
    """

    def __init__(
        self, bundle: DecoupledBundle, stages: Dict, device: torch.device | None = None
    ) -> None:
        super().__init__()
        self.bundle = bundle
        self.layouts: Dict[str, List[str]] = {
            name: [str(column) for column in stages[name]["input_layout"]]
            for name in STAGES
        }
        self.layout: List[str] = aggregate_layout(self.layouts)
        self.in_features = len(self.layout)
        self.out_features = len(OUTPUT_LAYOUT)
        position = {name: index for index, name in enumerate(self.layout)}
        self.stage_columns = {
            name: torch.tensor(
                [position[column] for column in self.layouts[name]], dtype=torch.long
            )
            for name in STAGES
        }
        # The parameters are frozen: the graph a caller builds runs through its own inputs only, which
        # is what lets the audit differentiate the field twice.
        for parameter in self.bundle.parameters():
            parameter.requires_grad_(False)
        # Plain dicts of 1-D tensors, moved next to the input at call time: the pairs are 22 and 5
        # floats wide, and `predict_in_batches` slices a new batch dict every call anyway.
        self.input_scale = {
            name: torch.as_tensor(
                stages[name]["input_scale"], dtype=torch.float32
            ).reshape(1, -1)
            for name in STAGES
        }
        self.input_offset = {
            name: torch.as_tensor(
                stages[name]["input_offset"], dtype=torch.float32
            ).reshape(1, -1)
            for name in STAGES
        }
        self.output_scale = {
            name: torch.as_tensor(
                stages[name]["output_scale"], dtype=torch.float32
            ).reshape(1, -1)
            for name in STAGES
        }
        self.output_offset = {
            name: torch.as_tensor(
                stages[name]["output_offset"], dtype=torch.float32
            ).reshape(1, -1)
            for name in STAGES
        }
        # The flow stage's envelope conditions, if the run that wrote it imposed them. The scalars
        # advect on this velocity, so the exporter has to reproduce them before the scalar stages read.
        flow = stages["flow"]
        self.flow_projection = (
            WallOpeningProjection(
                flow["bounds"],
                flow["window_bounds"],
                flow["door_bounds"],
                layer_m=float(flow["hard_wall_bc_layer_m"]),
                probe_standoff_m=float(flow.get("probe_standoff_m") or 0.70),
            )
            if flow.get("hard_wall_bc")
            else None
        )
        self.flow_tau_ramp = float(flow.get("tau_ramp") or 0.05)
        self.flow_inlet_floor = float(flow.get("inlet_floor") or 1e-3)
        self.num_windows = len(flow.get("window_bounds") or [])
        self.num_doors = len(flow.get("door_bounds") or [])
        if self.flow_projection is not None and device is not None:
            self.flow_projection = self.flow_projection.to(device)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """The union matrix in, the seven served channels out."""
        return self.forward_stages(
            {
                name: features.index_select(
                    1, self.stage_columns[name].to(features.device)
                )
                for name in STAGES
            }
        )

    def forward_stages(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """The three raw stage matrices (22 columns each) in, the seven served channels out.

        The export helpers build one matrix per stage - they know which points are the inlet and which
        are sealed - so they hand the three over directly instead of round-tripping through the union.
        """
        outputs: Dict[str, torch.Tensor] = {}
        for name in STAGES:
            device = features[name].device
            scaled = features[name] * self.input_scale[name].to(
                device
            ) + self.input_offset[name].to(device)
            raw = self.bundle.forward_stage(name, scaled)
            stage_out = raw * self.output_scale[name].to(device) + self.output_offset[
                name
            ].to(device)
            if name == "flow" and self.flow_projection is not None:
                stage_out = project_from_features(
                    stage_out,
                    scaled,
                    self.layouts["flow"],
                    self.input_scale["flow"][0].to(device),
                    self.input_offset["flow"][0].to(device),
                    projection=self.flow_projection,
                    num_windows=self.num_windows,
                    num_doors=self.num_doors,
                    tau_ramp=self.flow_tau_ramp,
                    inlet_floor=self.flow_inlet_floor,
                )
            outputs[name] = stage_out
        # By name, never by position in the concatenation: OUTPUT_LAYOUT is the served order and
        # no single network emits it.
        channels = {
            "u": outputs["flow"][:, 0:1],
            "v": outputs["flow"][:, 1:2],
            "w": outputs["flow"][:, 2:3],
            "p": outputs["flow"][:, 3:4],
            "co2_ppm": outputs["co2"],
            "temperature_c": outputs["flow"][:, 4:5],
            "humidity_ratio": outputs["humidity"],
        }
        return torch.cat([channels[name] for name in OUTPUT_LAYOUT], dim=1)


def aggregate_layout(layouts: Dict[str, List[str]]) -> List[str]:
    """The 40 columns a caller supplies: the stage layouts, in stage order, one copy per name.

    Stage 2 sees its own probe block, so no stage layout contains all the columns a decoupled model
    needs. The union is what every consumer already speaks for the seven-channel families: 4 spatial,
    8 opening speeds, 9 temperatures, 9 concentrations, 9 humidity ratios, the occupant count.
    """
    layout: List[str] = []
    for name in STAGES:
        for column in layouts[name]:
            if column not in layout:
                layout.append(column)
    return layout


def load_model(
    checkpoint_path: str, device: torch.device
) -> Tuple[DecoupledExport, Dict]:
    """Rebuild the bundle from the checkpoint's ``stages`` block and wrap it as a 7-channel model."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            f"{checkpoint_path} is a bare state_dict: the family needs the metadata "
            "(stages, probe_positions, t_max) that save_training_checkpoint writes."
        )

    metadata: Dict = {k: v for k, v in checkpoint.items() if k != "model_state_dict"}
    family = metadata.get("model_family")
    if family != "decoupled_openings":
        raise ValueError(
            f"{checkpoint_path} carries model_family {family!r}; this exporter serves "
            "'decoupled_openings' only (inference/10 serves the seven-channel families, "
            "inference/12 the time-induced one)"
        )

    stages = metadata.get("stages")
    if not isinstance(stages, dict):
        raise ValueError(
            f"{checkpoint_path} carries no stages block: a decoupled checkpoint names all three "
            "networks, and without it there is nothing to rebuild"
        )
    for name in STAGES:
        stage_block(stages, name)

    configs = {name: stages[name]["model_config"] for name in STAGES}
    for name in STAGES:
        if int(configs[name]["out_features"]) != STAGE_OUTPUTS[name]:
            raise ValueError(
                f"stages[{name!r}].model_config declares "
                f"{configs[name]['out_features']} outputs, expected {STAGE_OUTPUTS[name]}"
            )
        print(
            f"  {name:<9} FullyConnected({configs[name]['in_features']} -> "
            f"{configs[name]['num_layers']} x {configs[name]['layer_size']} "
            f"[{configs[name].get('activation', 'silu')}] -> {configs[name]['out_features']})"
        )

    global _PRESSURE_PA
    _PRESSURE_PA = float(metadata.get("pressure_pa") or 101325.0)

    bundle = DecoupledBundle(configs).to(device)
    bundle.load_state_dict(checkpoint["model_state_dict"])
    bundle.eval()
    return DecoupledExport(bundle, stages, device), metadata


def probe_blocks(
    probes: Dict[str, np.ndarray], pressure_pa: float
) -> Dict[str, np.ndarray]:
    """The four per-probe blocks, including the derived humidity ratio (kg/kg).

    The nine ``*_humidity_ratio`` columns are not a sensor: they are this probe's own ``%RH`` at its
    own temperature, which is exactly what 13b fed its humidity net. Same conversion, same order.
    """
    blocks = dict(probes)
    blocks["humidity_ratio"] = np.array(
        [
            relative_humidity_to_ratio(float(rh), float(temperature), pressure_pa)
            for rh, temperature in zip(probes["humidity"], probes["temperature"])
        ],
        dtype=np.float32,
    )
    return blocks


def stage_features(
    grid_pts: np.ndarray,
    t_val: float,
    probes: Dict[str, np.ndarray],
    window_velocity: np.ndarray,
    door_velocity: np.ndarray,
    layouts: Dict[str, List[str]],
    pressure_pa: float,
    people: float | None = None,
) -> Dict[str, np.ndarray]:
    """One raw (unscaled) feature matrix per stage, assembled BY NAME from that stage's layout.

    The scaling is not applied here: ``DecoupledExport`` owns each stage's pair and applies it in its
    own ``forward``, so a caller cannot hand the flow stage the scalar stage's transform.

    ``probes`` maps a measured quantity (``co2``, ``temperature``, ``humidity``) to its nine per-probe
    values in probe order. Each opening column is filled from the matching probe block, so a window's
    concentration is the same number the trainer used for its inlet and its initial condition, and
    the humidity stage's columns are the derived ratio, never the raw ``%RH``.
    """
    n = grid_pts.shape[0]
    base_columns: Dict[str, np.ndarray] = {
        "x": grid_pts[:, 0:1],
        "y": grid_pts[:, 1:2],
        "z": grid_pts[:, 2:3],
        "t": np.full((n, 1), t_val, dtype=np.float32),
    }
    blocks = probe_blocks(probes, pressure_pa)
    features: Dict[str, np.ndarray] = {}
    for stage_name, layout in layouts.items():
        columns = dict(base_columns)
        for k in range(len(window_velocity)):
            columns[f"window_{k + 1}_velocity"] = np.full(
                (n, 1), window_velocity[k], dtype=np.float32
            )
        for d in range(len(door_velocity)):
            columns[f"door_{d + 1}_velocity"] = np.full(
                (n, 1), door_velocity[d], dtype=np.float32
            )
        for quantity, values in blocks.items():
            names = probe_names(layout, quantity)
            if names and len(values) != len(names):
                raise ValueError(
                    f"stage {stage_name!r} declares {len(names)} {quantity} probe columns but "
                    f"{len(values)} values were given"
                )
            for index, name in enumerate(names):
                columns[name] = np.full((n, 1), values[index], dtype=np.float32)
        # The one column no sensor supplies: the occupant count is a scenario parameter.
        if "n_people" in layout:
            if people is None:
                raise ValueError(
                    "the checkpoint takes n_people but no count was given (pass --occupants N)"
                )
            columns["n_people"] = np.full((n, 1), float(people), dtype=np.float32)
        missing = [name for name in layout if name not in columns]
        if missing:
            raise ValueError(f"stage {stage_name!r}: no values for columns {missing}")
        features[stage_name] = np.hstack([columns[name] for name in layout]).astype(
            np.float32
        )
    return features


def stage_predict_in_batches(
    model: DecoupledExport,
    features: Dict[str, np.ndarray],
    device: torch.device,
    batch_size: int = 65536,
) -> np.ndarray:
    """Every stage's slice of the same rows, in the checkpoint's channel order."""
    total_pts = next(iter(features.values())).shape[0]
    preds = np.empty((total_pts, int(model.out_features)), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, total_pts, batch_size):
            end = min(start + batch_size, total_pts)
            batch = {
                name: torch.from_numpy(values[start:end]).to(
                    device=device, dtype=torch.float32
                )
                for name, values in features.items()
            }
            preds[start:end] = model.forward_stages(batch).cpu().numpy()
    return preds


def layout_of(metadata: Dict, in_features: int) -> List[str]:
    """The checkpoint's 40 input columns, validated against the rebuilt model.

    A decoupled file has three 22-column layouts that overlap but do not coincide: the scalar stages
    each own their probe block. The union is the one vector every consumer hands over.
    """
    stages = metadata.get("stages")
    if not isinstance(stages, dict):
        raise ValueError(
            "Checkpoint has no stages block; this is not a decoupled checkpoint."
        )
    layouts = {
        name: [str(c) for c in stage_block(stages, name)["input_layout"]]
        for name in STAGES
    }
    layout = aggregate_layout(layouts)
    if len(layout) != in_features:
        raise ValueError(
            f"the stage layouts union to {len(layout)} columns but in_features={in_features}"
        )
    return layout


def scaling_from(metadata: Dict, layout: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """The per-column input pair for the union, taken from the stage blocks.

    A column shared by two stages must carry the same pair in both. The trainers derive it from the
    same measured ranges, so a disagreement means the file was written by two different scalings.
    """
    stages = metadata["stages"]
    table: Dict[str, Tuple[float, float]] = {}
    for name in STAGES:
        block = stage_block(stages, name)
        for column, scale, offset in zip(
            block["input_layout"],
            block["input_scale"],
            block["input_offset"],
            strict=True,
        ):
            pair = (float(scale), float(offset))
            if column in table and table[column] != pair:
                raise ValueError(
                    f"column {column!r} is scaled {table[column]} in one stage and {pair} in {name!r}"
                )
            table[column] = pair
    missing = [column for column in layout if column not in table]
    if missing:
        raise ValueError(f"no input pair for columns: {missing}")
    scale = np.array([table[column][0] for column in layout], dtype=np.float32).reshape(
        1, -1
    )
    offset = np.array(
        [table[column][1] for column in layout], dtype=np.float32
    ).reshape(1, -1)
    return scale, offset


def probes_for(
    probes: Dict[str, np.ndarray], metadata: Dict | None = None
) -> Dict[str, np.ndarray]:
    """Every probe block a build needs: the measured ones plus the derived humidity ratio."""
    pressure = float((metadata or {}).get("pressure_pa") or _PRESSURE_PA)
    return probe_blocks(probes, pressure)


def build_features(
    grid_pts: np.ndarray,
    t_val: float,
    probes: Dict[str, np.ndarray],
    window_velocity: np.ndarray,
    door_velocity: np.ndarray,
    layout: List[str],
    scaling: Tuple[np.ndarray, np.ndarray] | None = None,
    people: float | None = None,
) -> np.ndarray:
    """Assemble the union vector BY NAME, in the checkpoint's declared order, then scale it.

    Same contract as the seven-channel exporters: one row per point, raw physical columns in, the
    checkpoint's own feature scaling applied. The humidity stage's columns are the derived ratio, so a
    caller holding only %RH gets the conversion here, at that probe's own temperature.
    """
    n = grid_pts.shape[0]
    blocks = probes_for(probes)
    columns: Dict[str, np.ndarray] = {
        "x": grid_pts[:, 0:1],
        "y": grid_pts[:, 1:2],
        "z": grid_pts[:, 2:3],
        "t": np.full((n, 1), t_val, dtype=np.float32),
    }
    for k in range(len(window_velocity)):
        columns[f"window_{k + 1}_velocity"] = np.full(
            (n, 1), window_velocity[k], dtype=np.float32
        )
    for d in range(len(door_velocity)):
        columns[f"door_{d + 1}_velocity"] = np.full(
            (n, 1), door_velocity[d], dtype=np.float32
        )
    for quantity, values in blocks.items():
        names = probe_names(layout, quantity)
        if names and len(values) != len(names):
            raise ValueError(
                f"checkpoint declares {len(names)} {quantity} probe columns but "
                f"{len(values)} values were given"
            )
        for index, name in enumerate(names):
            columns[name] = np.full((n, 1), values[index], dtype=np.float32)
    if "n_people" in layout:
        if people is None:
            raise ValueError(
                "the checkpoint takes n_people but no count was given (pass --occupants N)"
            )
        columns["n_people"] = np.full((n, 1), float(people), dtype=np.float32)
    missing = [name for name in layout if name not in columns]
    if missing:
        raise ValueError(f"no values for checkpoint columns: {missing}")
    features = np.hstack([columns[name] for name in layout]).astype(np.float32)
    if scaling is not None:
        scale, offset = scaling
        features = (features * scale + offset).astype(np.float32)
    return features


def predict_in_batches(
    model: DecoupledExport,
    features: np.ndarray,
    device: torch.device,
    batch_size: int = 65536,
) -> np.ndarray:
    """Seven channels for every row, one block at a time."""
    total_pts = features.shape[0]
    preds = np.empty((total_pts, int(model.out_features)), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, total_pts, batch_size):
            end = min(start + batch_size, total_pts)
            batch = torch.from_numpy(features[start:end]).to(
                device=device, dtype=torch.float32
            )
            preds[start:end] = model(batch).cpu().numpy()
    return preds


def print_channel_ranges(preds: np.ndarray) -> None:
    """The seven channels' ranges, in the served order - the one-line sanity check of a load.

    A humidity stage fed ``%RH`` instead of ``W`` shows up here as ``humidity_ratio`` in the tens
    rather than in [0.002, 0.012], and a CO2 stage trained on another room as ppm in the thousands.
    """
    print("Predicted channel ranges:")
    for index, name in enumerate(OUTPUT_LAYOUT):
        column = preds[:, index]
        print(
            f"  {name:<14} [{float(column.min()):12.5f}, {float(column.max()):12.5f}]"
        )


def write_pvd_file(pvd_path: str, entries: List[Tuple[float, str]]) -> None:
    root = ET.Element("VTKFile", type="Collection", version="0.1")
    collection = ET.SubElement(root, "Collection")
    for timestep, filepath in entries:
        ET.SubElement(collection, "DataSet", timestep=str(timestep), file=filepath)
    tree = ET.ElementTree(root)
    os.makedirs(os.path.dirname(os.path.abspath(pvd_path)), exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(pvd_path, xml_declaration=True, encoding="utf-8")


def _scenario_field_data(
    vtu: pv.UnstructuredGrid,
    people: float | None,
    iteration: int | None,
    family: str | None,
) -> None:
    """Provenance a screenshot needs: which checkpoint, which count, which family.

    Field data is separate from point data, so a ParaView state that colours ``co2_ppm`` is unaffected
    and the same numbers appear in the Information panel.
    """
    vtu.field_data["model_family"] = np.array([family or "unknown"])
    vtu.field_data["iteration"] = np.array([int(iteration or 0)])
    if people is not None:
        vtu.field_data["n_people"] = np.array([float(people)])


def _point_data(vtu: pv.UnstructuredGrid, preds: np.ndarray) -> None:
    """The channel names the twin and the UI use, plus the legacy aliases for old ParaView states."""
    vtu.point_data["velocity_u"] = preds[:, 0]
    vtu.point_data["velocity_v"] = preds[:, 1]
    vtu.point_data["velocity_w"] = preds[:, 2]
    vtu.point_data["velocity_mag"] = np.linalg.norm(preds[:, 0:3], axis=1)
    vtu.point_data["pressure"] = preds[:, 3]
    vtu.point_data["co2_ppm"] = preds[:, 4]
    vtu.point_data["pollutant_c"] = preds[:, 4]
    vtu.point_data["temperature_c"] = preds[:, 5]
    vtu.point_data["humidity_ratio"] = preds[:, 6]


def export_snapshot(
    model: DecoupledExport,
    bounds: Tuple[float, float, float, float, float, float],
    layouts: Dict[str, List[str]],
    t_eval: float,
    probes: Dict[str, np.ndarray],
    window_velocity: np.ndarray,
    door_velocity: np.ndarray,
    device: torch.device,
    output_vtu: str,
    pressure_pa: float,
    resolution: int = 40,
    people: float | None = None,
    iteration: int | None = None,
    family: str | None = None,
) -> pv.UnstructuredGrid:
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    res = resolution
    print(
        f"Evaluating 3D grid ({res}x{res}x{res} = {res**3:,} pts) at t={t_eval:.1f}s, "
        f"windows={np.round(window_velocity, 2).tolist()}, "
        f"doors={np.round(door_velocity, 2).tolist()}, people={people}..."
    )

    grid_x, grid_y, grid_z = np.mgrid[
        xmin : xmax : complex(0, res),
        ymin : ymax : complex(0, res),
        zmin : zmax : complex(0, res),
    ]
    grid_pts = np.vstack(
        (grid_x.flatten(), grid_y.flatten(), grid_z.flatten())
    ).T.astype(np.float32)

    features = stage_features(
        grid_pts,
        t_eval,
        probes,
        window_velocity,
        door_velocity,
        layouts,
        pressure_pa,
        people=people,
    )
    preds = stage_predict_in_batches(model, features, device)
    print_channel_ranges(preds)

    vtu = pv.PolyData(grid_pts).cast_to_unstructured_grid()
    _point_data(vtu, preds)
    _scenario_field_data(vtu, people, iteration, family)
    os.makedirs(os.path.dirname(os.path.abspath(output_vtu)), exist_ok=True)
    vtu.save(output_vtu)
    print(f"Saved 3D VTU snapshot to: {output_vtu}")
    return vtu


def export_timelapse(
    model: DecoupledExport,
    bounds: Tuple[float, float, float, float, float, float],
    layouts: Dict[str, List[str]],
    t_max: float,
    probes: Dict[str, np.ndarray],
    window_velocity: np.ndarray,
    door_velocity: np.ndarray,
    device: torch.device,
    output_dir: str,
    pressure_pa: float,
    n_frames: int = 60,
    resolution: int = 40,
    people: float | None = None,
    iteration: int | None = None,
    family: str | None = None,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    res = resolution

    print(
        f"Generating timelapse ({n_frames} frames, {res}x{res}x{res}) across t in [0, {t_max:.1f}]s..."
    )

    grid_x, grid_y, grid_z = np.mgrid[
        xmin : xmax : complex(0, res),
        ymin : ymax : complex(0, res),
        zmin : zmax : complex(0, res),
    ]
    grid_pts = np.vstack(
        (grid_x.flatten(), grid_y.flatten(), grid_z.flatten())
    ).T.astype(np.float32)

    entries: List[Tuple[float, str]] = []
    for frame, t_val in enumerate(np.linspace(0.0, t_max, n_frames)):
        features = stage_features(
            grid_pts,
            float(t_val),
            probes,
            window_velocity,
            door_velocity,
            layouts,
            pressure_pa,
            people=people,
        )
        preds = stage_predict_in_batches(model, features, device)

        vtu = pv.PolyData(grid_pts).cast_to_unstructured_grid()
        _point_data(vtu, preds)
        _scenario_field_data(vtu, people, iteration, family)

        frame_file = f"step_{frame:04d}_t_{t_val:05.1f}s.vtu"
        vtu.save(os.path.join(output_dir, frame_file))
        entries.append((float(t_val), frame_file))

        if (frame + 1) % 10 == 0 or frame == n_frames - 1:
            print(f"    Exported frame {frame + 1}/{n_frames} at t = {t_val:.2f} s")

    pvd_path = os.path.join(output_dir, "decoupled_timelapse.pvd")
    write_pvd_file(pvd_path, entries)
    return pvd_path


def plot_2d_slice(
    model: DecoupledExport,
    bounds: Tuple[float, float, float, float, float, float],
    layouts: Dict[str, List[str]],
    t_eval: float,
    probes: Dict[str, np.ndarray],
    window_velocity: np.ndarray,
    door_velocity: np.ndarray,
    device: torch.device,
    output_png: str,
    pressure_pa: float,
    z_eval: float = 1.10,
    resolution: int = 100,
    people: float | None = None,
    iteration: int | None = None,
    family: str | None = None,
) -> None:
    """2D XY slice at ``z_eval``: velocity, CO2 in ppm, the predicted humidity, and w."""
    xmin, xmax, ymin, ymax, _, _ = bounds

    x = np.linspace(xmin, xmax, resolution)
    y = np.linspace(ymin, ymax, resolution)
    xx, yy = np.meshgrid(x, y)
    zz = np.full_like(xx, fill_value=z_eval)

    slice_pts = np.vstack((xx.flatten(), yy.flatten(), zz.flatten())).T.astype(
        np.float32
    )
    features = stage_features(
        slice_pts,
        t_eval,
        probes,
        window_velocity,
        door_velocity,
        layouts,
        pressure_pa,
        people=people,
    )
    preds = stage_predict_in_batches(model, features, device)

    u = preds[:, 0].reshape(resolution, resolution)
    v = preds[:, 1].reshape(resolution, resolution)
    w = preds[:, 2].reshape(resolution, resolution)
    v_mag = np.linalg.norm(preds[:, 0:3], axis=1).reshape(resolution, resolution)
    c = preds[:, 4].reshape(resolution, resolution)
    humidity = preds[:, 6].reshape(resolution, resolution) * 1000.0

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    scenario = f"{family or 'openings'}, iteration {iteration or 0}"
    if people is not None:
        scenario += f", {float(people):g} people"
    fig.suptitle(
        f"{scenario} — slice at Z = {z_eval:.2f} m, t = {t_eval:.1f} s", fontsize=13
    )

    im0 = axes[0, 0].imshow(
        v_mag, origin="lower", extent=[xmin, xmax, ymin, ymax], cmap="viridis"
    )
    axes[0, 0].streamplot(
        x, y, u, v, color="white", density=0.8, linewidth=0.7, arrowsize=0.8
    )
    fig.colorbar(im0, ax=axes[0, 0], label="Velocity Magnitude (m/s)")
    axes[0, 0].set_title(
        f"Velocity & Streamlines (Z = {z_eval:.2f} m, t = {t_eval:.1f} s)"
    )
    axes[0, 0].set_xlabel("X (m)")
    axes[0, 0].set_ylabel("Y (m)")

    im1 = axes[0, 1].imshow(
        c, origin="lower", extent=[xmin, xmax, ymin, ymax], cmap="inferno"
    )
    fig.colorbar(im1, ax=axes[0, 1], label="CO2 (ppm)")
    axes[0, 1].set_title(f"CO2 Concentration (ppm, mean {float(np.mean(c)):.0f})")
    axes[0, 1].set_xlabel("X (m)")
    axes[0, 1].set_ylabel("Y (m)")

    im2 = axes[1, 0].imshow(
        humidity, origin="lower", extent=[xmin, xmax, ymin, ymax], cmap="YlGnBu"
    )
    fig.colorbar(im2, ax=axes[1, 0], label="Humidity ratio (g water / kg dry air)")
    axes[1, 0].set_title(
        f"Predicted Humidity Ratio (g/kg, mean {float(np.mean(humidity)):.2f})"
    )
    axes[1, 0].set_xlabel("X (m)")
    axes[1, 0].set_ylabel("Y (m)")

    im3 = axes[1, 1].imshow(
        w, origin="lower", extent=[xmin, xmax, ymin, ymax], cmap="bwr"
    )
    fig.colorbar(im3, ax=axes[1, 1], label="Vertical Velocity w (m/s)")
    axes[1, 1].set_title("Vertical Velocity (w)")
    axes[1, 1].set_xlabel("X (m)")
    axes[1, 1].set_ylabel("Y (m)")

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_png)), exist_ok=True)
    plt.savefig(output_png, dpi=200)
    plt.close()
    print(f"Exported 2D slice visualization to: {output_png}")


def bounds_from(metadata: Dict) -> Tuple[float, float, float, float, float, float]:
    """The room's six bounds: from the checkpoint when present, else straight from the STL."""
    raw = metadata.get("bounds")
    if raw is None:
        raw = pv.read(os.path.join(GEOM_DIR, "RoomVolume.stl")).bounds
    x_min, x_max, y_min, y_max, z_min, z_max = (float(value) for value in raw)
    return (x_min, x_max, y_min, y_max, z_min, z_max)


def _expand(
    values: List[float] | None, count: int, name: str, default: float
) -> np.ndarray:
    """One value expands to all; otherwise the count must match exactly."""
    if values is None:
        return np.full(count, fill_value=default, dtype=np.float32)
    if len(values) == 1:
        return np.full(count, fill_value=values[0], dtype=np.float32)
    if len(values) != count:
        raise ValueError(f"expected {count} {name}, got {len(values)}")
    return np.array(values, dtype=np.float32)


def validate_count(values: List[float] | None, count: int, label: str) -> None:
    if values is not None and len(values) not in (1, count):
        raise ValueError(f"expected {count} {label}, got {len(values)}")


def default_output_dir(checkpoint_path: str, people: float | None) -> str:
    """Next to the checkpoint, in a subdirectory that names the scenario's occupant count.

    A trainer keeps writing its own run directory while this runs, so the subdirectory is a fixed
    name derived from the scenario instead of a timestamp: two renders of the same scenario overwrite
    their own files and nothing else.
    """
    base = os.path.join(os.path.dirname(os.path.abspath(checkpoint_path)), "inference")
    if people is None:
        return base
    return f"{base}_people{float(people):g}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Inference and visualization for a family-13 decoupled checkpoint "
            "(three networks, seven channels)."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to a trained decoupled checkpoint (.pth with the stages block).",
    )
    parser.add_argument(
        "--occupants",
        type=int,
        default=None,
        help="People in the room, 0-60. Required: every family-13 layout names n_people.",
    )
    parser.add_argument(
        "--probe-co2",
        type=float,
        nargs="+",
        default=None,
        help="Probe CO2 in ppm: nine values (centre, windows west->east, doors west->east) "
        "or one value for all nine.",
    )
    parser.add_argument(
        "--probe-temperature",
        type=float,
        nargs="+",
        default=None,
        help="Probe temperature in degrees Celsius: nine values or one for all nine. "
        "Defaults to the middle of the checkpoint's measured range. Also the temperature the "
        "humidity stage's W columns are derived at.",
    )
    parser.add_argument(
        "--window-velocities",
        type=float,
        nargs="+",
        default=None,
        help="One velocity per window in m/s; 0 means CLOSED "
        "(e.g. --window-velocities 1.2 1.2 0 0 1.2 0).",
    )
    parser.add_argument(
        "--probe-humidity",
        type=float,
        nargs="+",
        default=None,
        help="Probe relative humidity, 0-100: nine values or one for all nine.",
    )
    parser.add_argument(
        "--door-velocities",
        type=float,
        nargs="+",
        default=None,
        help="One outlet velocity per door in m/s (one value expands to all).",
    )
    parser.add_argument(
        "--time",
        type=float,
        default=300.0,
        help="Evaluation time in seconds, within [0, t_max] (default: 300.0).",
    )
    parser.add_argument(
        "--resolution", type=int, default=40, help="Grid resolution (default: 40)."
    )
    parser.add_argument(
        "--slice",
        action="store_true",
        help="Export a 2D PNG slice at --slice-z (default 1.10 m).",
    )
    parser.add_argument(
        "--slice-z",
        type=float,
        default=1.10,
        help="Height of the 2D slice (default: 1.10 m).",
    )
    parser.add_argument(
        "--timelapse", action="store_true", help="Export a PVD/VTU time series."
    )
    parser.add_argument(
        "--n-frames", type=int, default=60, help="Frames for --timelapse (default: 60)."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: <checkpoint directory>/inference[_people<N>]).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Computing device (default: auto).",
    )

    args = parser.parse_args()
    device = select_device(args.device)

    model, metadata = load_model(args.checkpoint, device)
    stages: Dict = metadata["stages"]
    layouts: Dict[str, List[str]] = {
        name: [str(column) for column in stages[name]["input_layout"]]
        for name in STAGES
    }

    num_windows = int(metadata.get("num_windows", 0))
    num_doors = int(metadata.get("num_doors", 0))
    probe_count = len(probe_names(layouts["co2"], "co2"))
    pressure_pa = float(metadata.get("pressure_pa", 101325.0))
    family = str(metadata.get("model_family") or "unknown family")
    iteration = int(metadata.get("iteration") or 0)

    print(
        f"Decoupled checkpoint: {family}, iteration {iteration}, "
        f"{num_windows} windows, {num_doors} doors "
        f"({', '.join(f'{name}={len(layouts[name])}' for name in STAGES)} features, "
        f"{int(model.out_features)} channels)"
    )

    if num_windows < 1 or num_doors < 1 or probe_count < 1:
        raise ValueError(
            f"checkpoint metadata looks incomplete: num_windows={num_windows}, "
            f"num_doors={num_doors}, probes={probe_count}"
        )

    # The occupant count: required when a layout names the column, reported when it does not.
    people: float | None = None
    if any("n_people" in layout for layout in layouts.values()):
        if args.occupants is None:
            raise ValueError(
                "this checkpoint takes n_people: pass --occupants N (the trainer sampled "
                f"{metadata.get('n_people_range', [0, 60])})"
            )
        people = float(args.occupants)
        people_range = metadata.get("n_people_range") or [0, 60]
        if not float(people_range[0]) <= people <= float(people_range[1]):
            print(
                f"  WARNING: {people:g} people is outside the trained range "
                f"{people_range[0]}-{people_range[1]}: the field is an extrapolation."
            )
    elif args.occupants is not None:
        print(
            f"  (checkpoint takes no n_people; --occupants {args.occupants} is ignored)"
        )

    validate_count(args.window_velocities, num_windows, "window velocities")
    validate_count(args.door_velocities, num_doors, "door velocities")
    validate_count(args.probe_co2, probe_count, "probe CO2 values")
    validate_count(args.probe_temperature, probe_count, "probe temperatures")
    validate_count(args.probe_humidity, probe_count, "probe humidities")

    window_velocity = _expand(
        args.window_velocities, num_windows, "window velocities", 1.0
    )
    door_velocity = _expand(args.door_velocities, num_doors, "door velocities", 0.5)
    temperature_range = metadata.get("probe_temperature_c") or [15.9, 30.6]
    # A decoupled file carries no `t_ambient`: that is stage 1's buoyancy reference, and stage 2 does
    # not solve temperature. The default probe temperature is the middle of the measured range.
    default_temperature = 0.5 * (
        float(temperature_range[0]) + float(temperature_range[1])
    )
    humidity_range = metadata.get("probe_humidity_pct") or [25.0, 75.0]
    probe_co2 = _expand(args.probe_co2, probe_count, "probe CO2 values", 700.0)
    probe_temperature = _expand(
        args.probe_temperature, probe_count, "probe temperatures", default_temperature
    )
    probe_humidity = _expand(args.probe_humidity, probe_count, "probe humidities", 45.0)
    probes = {
        "co2": probe_co2,
        "temperature": probe_temperature,
        "humidity": probe_humidity,
    }

    t_max = float(metadata.get("t_max", 300.0))
    if not 0.0 <= args.time <= t_max:
        raise ValueError(
            f"--time {args.time} is outside the checkpoint's horizon [0, {t_max}]"
        )

    bounds = bounds_from(metadata if "bounds" in metadata else {})

    output_dir = args.output_dir or default_output_dir(args.checkpoint, people)
    os.makedirs(output_dir, exist_ok=True)

    window_centers = metadata.get("window_centers")
    print("\n" + "=" * 60)
    print(f"Opening Configuration ({num_windows} windows, {num_doors} doors):")
    for w_idx, vel in enumerate(window_velocity, start=1):
        loc = ""
        if window_centers is not None and len(window_centers) >= w_idx:
            loc = f" (X = {window_centers[w_idx - 1][0]:.2f} m)"
        status = "CLOSED" if vel == 0.0 else f"OPEN ({vel:.2f} m/s)"
        print(f"  Window {w_idx}{loc}: {status}")
    for d_idx, vel in enumerate(door_velocity, start=1):
        print(f"  Door {d_idx}: outlet {vel:.2f} m/s")
    print(f"  Probes (ppm): {np.round(probe_co2, 0).tolist()}")
    print(
        f"  Probe temperatures (degC, valid {temperature_range[0]}-{temperature_range[1]}): "
        f"{np.round(probe_temperature, 1).tolist()}"
    )
    print(
        f"  Probe humidity (percent, valid {humidity_range[0]}-{humidity_range[1]}): "
        f"{np.round(probe_humidity, 0).tolist()}"
    )
    print(
        f"  Probe humidity ratios (kg/kg, derived): "
        f"{np.round(probe_blocks(probes, pressure_pa)['humidity_ratio'], 5).tolist()}"
    )
    if people is not None:
        print(f"  People in the room: {people:g}")
    print(f"  Closure: {metadata.get('scalar_closure', 'unknown')}")
    print(f"Evaluation Time: {args.time:.1f} s of {t_max:.0f} s")
    print(f"Checkpoint: {family} at iteration {iteration}")
    print("=" * 60 + "\n")

    people_tag = "" if people is None else f"_people{people:g}"

    if args.timelapse:
        pvd_path = export_timelapse(
            model=model,
            bounds=bounds,
            layouts=layouts,
            t_max=t_max,
            probes=probes,
            window_velocity=window_velocity,
            door_velocity=door_velocity,
            device=device,
            output_dir=os.path.join(output_dir, f"timelapse{people_tag}"),
            pressure_pa=pressure_pa,
            n_frames=args.n_frames,
            resolution=args.resolution,
            people=people,
            iteration=iteration,
            family=family,
        )
        print(f"Exported timelapse to {pvd_path}")

    export_snapshot(
        model=model,
        bounds=bounds,
        layouts=layouts,
        t_eval=args.time,
        probes=probes,
        window_velocity=window_velocity,
        door_velocity=door_velocity,
        device=device,
        output_vtu=os.path.join(
            output_dir, f"snapshot{people_tag}_t_{args.time:.1f}s.vtu"
        ),
        pressure_pa=pressure_pa,
        resolution=args.resolution,
        people=people,
        iteration=iteration,
        family=family,
    )

    if args.slice:
        plot_2d_slice(
            model=model,
            bounds=bounds,
            layouts=layouts,
            t_eval=args.time,
            probes=probes,
            window_velocity=window_velocity,
            door_velocity=door_velocity,
            device=device,
            output_png=os.path.join(
                output_dir, f"slice{people_tag}_t_{args.time:.1f}s.png"
            ),
            pressure_pa=pressure_pa,
            z_eval=args.slice_z,
            resolution=max(args.resolution, 80),
            people=people,
            iteration=iteration,
            family=family,
        )


if __name__ == "__main__":
    main()
