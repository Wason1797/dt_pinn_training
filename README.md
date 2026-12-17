# Room PINN models

Physics-informed neural networks for one room: airflow, CO2, temperature and moisture. This file tells
you how to install the code, train a model, evaluate a checkpoint and check a run.

## Requirements

macOS or Linux. `uv` (the resolved versions are in `uv.lock`). The Python version comes from
`.python-version`.

## Install

```bash
brew install uv
uv sync
```

Run any script with the environment's interpreter; activation is not necessary:

```bash
uv run python training/rans_train.py --help
```

## Current model

The 3D RANS Navier–Stokes field of this room, conditioned on six window inlet speeds over
`t ∈ [0, 300] s`, with a temperature field and the CO₂/moisture scalars on top:

| Script | Role |
| --- | --- |
| `training/rans_train.py` | airflow RANS: geometry → distance grids → fluid volume → FourierMLP (6×256) → residuals → losses → training loop; writes `inference/*.vtu` + `flow.pvd` |
| `training/train_rans_temperature.py` | the same flow plus a temperature head and buoyancy coupling; `--warm-start` an airflow checkpoint |
| `training/train_scalars_pinn.py` | CO₂, water vapour and temperature on a frozen thermal flow checkpoint (`--flow-checkpoint`, required) |
| `inference/14_inference_scalars.py` | autoregressive 5-minute scalar rollout from a flow + scalar checkpoint |

```bash
uv run python training/rans_train.py --smoke          # 10 steps per stage, tiny grid and batch
uv run python training/rans_train.py --tag baseline   # the real run (hours)
uv run python training/train_rans_temperature.py --smoke
uv run python training/train_rans_temperature.py --tag thermal
uv run python training/train_scalars_pinn.py \
  --flow-checkpoint outputs/<date>/thermal/model_final.pth --smoke
uv run python inference/14_inference_scalars.py \
  --flow-checkpoint outputs/<date>/thermal/model_final.pth \
  --scalars-checkpoint outputs/<date>/scalars_pinn/model_final.pth \
  --sensors-json sensors.json \
  --window-velocities 1.2 1.2 0 0 1.2 0 --outdoor-co2 420 --outdoor-temp 16 \
  --outdoor-rh 45 --people 15,15,25 --resolution 24 --output-dir rollout/
```

`--dry-run` builds the geometry and mask only; `--resume` continues a checkpoint's own stage
exactly; `--warm-start` seeds a new run at stage 1 from another checkpoint's weights. There is no
separate RANS inference script: the trainer writes its own `.vtu` snapshots (see below).

A run writes `run_config.json`, `geometry_manifest.json`, `geometry_and_conditions.png`,
`loss_history.csv`, `loss.png`, `model_latest.pth`, `model_final.pth`, `audit.json`, `launch.log` and
`inference/*.vtu` + `flow.pvd` (a snapshot every 10 000 iterations) into `outputs/<date>/<tag>/`.

The physics, the gates and the numbers this model is built on live in `.hermes/plans/` — the plan of
record is the `rans-ns-pinn` file, and its constants were measured against `geometries/*.stl`.

## Parked model families

The thirteen families below are **paused**. They live under `training/old_protocols/`, together with
their shared helper modules, their `config_*.yaml` files and their generated documents. They still run;
they are not developed further.

| # | Trainer | Config | Inputs to outputs | Document |
| --- | --- | --- | --- | --- |
| 01 | `training/old_protocols/01_train_steady.py` | `config.yaml` | x,y,z to u,v,w,p,c | [01](training/old_protocols/docs/01-steady.html) |
| 02 | `training/old_protocols/02_train_time_dependent.py` | `config.yaml` | x,y,z,t to u,v,w,p,c | [02](training/old_protocols/docs/02-time-dependent.html) |
| 03 | `training/old_protocols/03_finetune_initial_velocity.py` | command line | x,y,z,t to u,v,w,p,c | [03](training/old_protocols/docs/03-finetune-initial-velocity.html) |
| 04 | `training/old_protocols/04_train_parametric.py` | `config.yaml` | + inlet speed | [04](training/old_protocols/docs/04-parametric.html) |
| 05 | `training/old_protocols/05_train_parametric_occupancy.py` | `config.yaml` | + inlet speed, people | [05](training/old_protocols/docs/05-parametric-occupancy.html) |
| 06 | `training/old_protocols/06_train_parametric_multi_window.py` | `config.yaml` | + 8 window speeds, people | [06](training/old_protocols/docs/06-multi-window.html) |
| 07 | `training/old_protocols/07_train_parametric_multi_window_tanh.py` | `config_multi_window_tanh.yaml` | + tunable network | [07](training/old_protocols/docs/07-multi-window-tanh.html) |
| 08 | `training/old_protocols/08_train_parametric_openings.py` | `config_openings.yaml` | 39 inputs to 7 fields | [08](training/old_protocols/docs/08-openings.html) |
| 09 | `training/old_protocols/09_train_parametric_openings_finetune.py` | `config_openings_finetune.yaml` | staged 08 | [09](training/old_protocols/docs/09-openings-finetune.html) |
| 10 | `training/old_protocols/10_train_parametric_openings_occupancy.py` | `config_openings_occupancy.yaml` | 40 inputs to 7 fields | [10](training/old_protocols/docs/10-openings-occupancy.html) |
| 11 | `training/old_protocols/11_train_parametric_openings_ventilation.py` | `config_openings_ventilation.yaml` | 40 inputs to 7 fields, heat lost through the openings | [11](training/old_protocols/docs/11-openings-ventilation.html) |
| 12 | `training/old_protocols/12_train_parametric_openings_ventilation_time_induced.py` | `config_openings_time_induced.yaml` | 40 inputs to 7 fields, time modulates the hidden layers | [12](training/old_protocols/docs/12-time-induced.html) |
| 13 | `training/old_protocols/13_train_decoupled.py` | `config_decoupled_flow.yaml`, `config_decoupled_scalars.yaml` | One script, two stages: 22 inputs to `(u, v, w, p, T)`, then each scalar on the frozen flow | [13](training/old_protocols/docs/13-decoupled-model.html) |

## Train a parked family

```bash
uv run python training/old_protocols/01_train_steady.py
uv run python training/old_protocols/03_finetune_initial_velocity.py \
  --checkpoint outputs/2026-09-15/time_dependent/model_final.pth \
  --initial-velocity 0.0 -0.2 0.0 --iterations 3000 --lr 2e-4
uv run python training/old_protocols/08_train_parametric_openings.py
uv run python training/old_protocols/09_train_parametric_openings_finetune.py max_iters=60000
```

Guard the openings geometry and the probe contract before a long run:

```bash
uv run python training/old_protocols/verify_openings_setup.py
uv run python training/old_protocols/verify_wall_boundary.py
uv run python training/old_protocols/verify_geometry_match.py
```

A smoke run is the cheap way to prove the pipeline before a night of compute:

```bash
uv run python training/old_protocols/08_train_parametric_openings.py max_iters=2 snapshot_every=2 \
  points.interior=500 points.walls=200 points.windows_per_window=60 \
  points.doors_per_door=60 points.ic=200
```

Every trainer prints its output directory and writes `model_latest.pth`, `model_final.pth`,
`loss_history.csv` and `launch.log` there. A full run is hours; start it yourself, with `caffeinate -i`
on a laptop.

## Run a trained model

Each inference script takes `--checkpoint`. The full flag list is in `--help`.

```bash
uv run python inference/08_inference_openings.py \
  --checkpoint outputs/2026-11-30/parametric_openings_tanh_L6_W512/model_checkpoint_26000.pth \
  --probe-co2 700 700 700 750 800 750 700 700 700 \
  --window-velocities 1.2 1.2 0 0 1.2 0 \
  --door-velocities 0.5 0.5 --time 300 --resolution 24 --slice
uv run python inference/10_inference_openings_occupancy.py \
  --checkpoint outputs/2026-12-07/openings_ventilation_tanh_L6_W412/model_checkpoint_31000.pth \
  --occupants 30 --probe-co2 700 700 700 750 800 750 700 700 700 \
  --window-velocities 1.2 1.2 0 0 1.2 0 \
  --door-velocities 0.5 0.5 --time 300 --resolution 24 --slice
```

Families 10 and 11 take a people count: `--occupants N`, 0 to 60. The script reads the count as a
scenario parameter because no sensor reports it. A 39-column checkpoint from family 08 or 09 is
accepted and the flag is ignored. The writers add files to the checkpoint's `inference` subdirectory
and remove nothing, so the command is safe to run against a run directory that a trainer is still
writing to.

The openings checkpoints are also served by `dt_monitoring_server`; copy the file into that
repository's `digital_twin/checkpoints/` and register it there.

## Check a run

```bash
uv run python scripts/loss_trend.py outputs/<date>/<run>
uv run python scripts/eval_checkpoint.py outputs/<date>/<run>/model_checkpoint_24000.pth --occupants 30
uv run python scripts/verify_freeze.py SOURCE.pth FINE.pth
uv run python scripts/equation_audit.py outputs/<date>/<run>/model_final.pth --people 0
```

`equation_audit.py` is the physicality gate for the parked families: it measures the five equations
against the field's own scales (A1-A5), the walls and openings (V1-V5), and the scalar budgets against a
well-mixed room (S1-S6). It prints one PASS or FAIL line per gate and exits non-zero when a gate fails.
`--json` writes the same numbers.

The RANS trainer has its own audit, `audit.json`, written by the run itself: mass balance, leakage on
the closed end panels, quiescence at zero inlet speed, the divergence integral, wall asymptotics,
parameter sensitivity, inlet momentum and the door split. It is a data-free run — there is no
measurement or CFD set in this repository, so those numbers bound what the field can be, not what the
room is.

Judge a run by the field and by the bucket means, not by the last loss line. The commands are
read-only.

## What a run writes

```
outputs/<date>/<tag>/
  run_config.json          every setting the run used
  geometry_manifest.json   every patch: plane, area, normals, aperture
  conditions_initial.png   the room, the sample points, the six conditions
  launch.log                 the console log, with the stage lines
  loss_history.csv         one row every plot_every steps: total, every term, every weight
  loss.png                 the same history, rewritten in place
  progress/iter_*.png      the prediction on the plan slice, every progress_every
  inference/iter_*.vtu     seven point arrays for ParaView, every inference_every
  inference/flow.pvd       the collection; the timestep is the ITERATION, not seconds
  model_stage<N>.pth       the end of each stage
  model_latest.pth         the newest checkpoint, every snapshot_every
  model_interrupted.pth    written when SIGINT arrives
  model_final.pth          the end of the run
  audit.json               A1-A8, also printed at the end of every stage
```

Open `inference/flow.pvd` in ParaView and press play to watch training, or load one `.vtu`:
`velocity_magnitude` is m/s, `pressure_pa` is Pa, `eddy_viscosity` is m^2/s. The two physical arrays
exist so a snapshot can be read without knowing the non-dimensionalisation.

```bash
uv run python training/rans_train.py --smoke          # 4 x 10 steps, 96x64x32, ~3 min
uv run python training/rans_train.py --dry-run        # geometry, mask and the setup figure only
uv run python training/rans_train.py --tag baseline   # the real schedule: 30 000 steps
uv run python training/rans_train.py --resume outputs/<date>/<tag>/model_latest.pth
```

Four stages, each with a **fresh** optimiser, scheduler and balancer: three transient windows over
`t = 0..15..75..300 s` (650, 1 350 and 3 600 steps of convective time at `U_ref = 12.51 m/s`) and then
the steady sweep over the six inlet speeds. The initial condition of window `m+1` is the **frozen**
field at the end of window `m` — never the live model, or the join loss shrinks by moving its target.

## Tests

```bash
uv run pytest -q
```

## Documents

* `training/old_protocols/docs/` — one page per parked family: inputs, equations, boundary conditions,
  loss terms, the function reference and the checkpoint contract.
* `docs/` — standalone HTML pages for the current families (protocol, commands, equations,
  limits), built by `docs/build_model_docs.py`: `docs/index.html`, `docs/rans-flow.html`,
  `docs/rans-thermal.html`, `docs/coupled-scalars.html`.
* `.hermes/plans/` — the implementation plan of record for the current model, with every measured
  constant and the gate each one is pinned by.
