# Room PINN models

Physics-informed neural networks for one room: airflow, CO2, temperature and moisture. This file tells
you how to install the code, train a model, evaluate a checkpoint and check a run. The equations and the
model contracts are in the documents linked under **Documents**.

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
.venv/bin/python training/01_train_steady.py
```

## Model families

| # | Trainer | Config | Inputs to outputs | Document |
| --- | --- | --- | --- | --- |
| 01 | `training/01_train_steady.py` | `config.yaml` | x,y,z to u,v,w,p,c | [01](docs/01-steady.html) |
| 02 | `training/02_train_time_dependent.py` | `config.yaml` | x,y,z,t to u,v,w,p,c | [02](docs/02-time-dependent.html) |
| 03 | `training/03_finetune_initial_velocity.py` | command line | x,y,z,t to u,v,w,p,c | [03](docs/03-finetune-initial-velocity.html) |
| 04 | `training/04_train_parametric.py` | `config.yaml` | + inlet speed | [04](docs/04-parametric.html) |
| 05 | `training/05_train_parametric_occupancy.py` | `config.yaml` | + inlet speed, people | [05](docs/05-parametric-occupancy.html) |
| 06 | `training/06_train_parametric_multi_window.py` | `config.yaml` | + 8 window speeds, people | [06](docs/06-multi-window.html) |
| 07 | `training/07_train_parametric_multi_window_tanh.py` | `config_multi_window_tanh.yaml` | + tunable network | [07](docs/07-multi-window-tanh.html) |
| 08 | `training/08_train_parametric_openings.py` | `config_openings.yaml` | 39 inputs to 7 fields | [08](docs/08-openings.html) |
| 09 | `training/09_train_parametric_openings_finetune.py` | `config_openings_finetune.yaml` | staged 08 | [09](docs/09-openings-finetune.html) |
| 10 | `training/10_train_parametric_openings_occupancy.py` | `config_openings_occupancy.yaml` | 40 inputs to 7 fields | [10](docs/10-openings-occupancy.html) |
| 11 | `training/11_train_parametric_openings_ventilation.py` | `config_openings_ventilation.yaml` | 40 inputs to 7 fields, heat lost through the openings | [11](docs/11-openings-ventilation.html) |
| 12 | `training/12_train_parametric_openings_ventilation_time_induced.py` | `config_openings_time_induced.yaml` | 40 inputs to 7 fields, time modulates the hidden layers instead of entering as an input | [12](docs/12-time-induced.html) |
| 13 | `training/13a_train_flow_thermal.py` then `training/13b_train_passive_scalars.py` | `config_decoupled_flow.yaml`, `config_decoupled_scalars.yaml` | Two stages: 22 inputs to `(u, v, w, p, T)`, then each scalar on the frozen flow. One bundled checkpoint | [13](docs/13-decoupled-model.html) |

## Train

```bash
.venv/bin/python training/01_train_steady.py
.venv/bin/python training/02_train_time_dependent.py
.venv/bin/python training/03_finetune_initial_velocity.py \
  --checkpoint outputs/2026-09-15/time_dependent/model_final.pth \
  --initial-velocity 0.0 -0.2 0.0 --iterations 3000 --lr 2e-4
.venv/bin/python training/04_train_parametric.py
.venv/bin/python training/05_train_parametric_occupancy.py
.venv/bin/python training/06_train_parametric_multi_window.py
.venv/bin/python training/07_train_parametric_multi_window_tanh.py
.venv/bin/python training/08_train_parametric_openings.py
.venv/bin/python training/09_train_parametric_openings_finetune.py max_iters=60000
.venv/bin/python training/10_train_parametric_openings_occupancy.py
.venv/bin/python training/11_train_parametric_openings_ventilation.py
```

Guard the openings geometry and the probe contract before a long run:

```bash
.venv/bin/python training/verify_openings_setup.py
.venv/bin/python training/verify_wall_boundary.py
.venv/bin/python training/verify_geometry_match.py
```

A smoke run is the cheap way to prove the pipeline before a night of compute:

```bash
.venv/bin/python training/08_train_parametric_openings.py max_iters=2 snapshot_every=2 \
  points.interior=500 points.walls=200 points.windows_per_window=60 \
  points.doors_per_door=60 points.ic=200
```

Every trainer prints its output directory and writes `model_latest.pth`, `model_final.pth`,
`loss_history.csv` and `launch.log` there. A full run is hours; start it yourself, with `caffeinate -i`
on a laptop.

## Run a trained model

Each inference script takes `--checkpoint`. The full flag list is in `--help`.

```bash
.venv/bin/python inference/01_inference_steady.py \
  --checkpoint outputs/2026-09-15/model_final.pth --animate all \
  --anim-frames 120 --resolution 50 --anim-output-dir outputs/2026-09-15/steady_animations
.venv/bin/python inference/02_inference_time_dependent.py \
  --checkpoint outputs/2026-09-15/time_dependent/model_final.pth --probe 7.0 4.5 1.5 30.0
.venv/bin/python inference/04_inference_parametric.py \
  --checkpoint outputs/2026-09-15/parametric/model_final.pth --probe 7.0 4.5 1.5 20.0 1.5
.venv/bin/python inference/05_inference_parametric_occupancy.py \
  --checkpoint outputs/2026-09-15/parametric_occupancy/model_final.pth \
  --probe 7.0 4.5 1.1 30.0 1.5 30.0
.venv/bin/python inference/06_inference_parametric_multi_window.py \
  --checkpoint outputs/2026-09-16/parametric_multi_window/model_final.pth \
  --velocities 1.5 0.0 0.0 1.2 0.0 0.0 0.0 1.5 --occupancy 30.0 --time 30.0
.venv/bin/python inference/07_inference_parametric_multi_window_tanh.py \
  --checkpoint outputs/2026-09-17/parametric_multi_window_tanh_L5_W128/model_final.pth \
  --velocities 1.5 0.0 0.0 1.2 0.0 0.0 0.0 1.5 --occupancy 30.0 --time 30.0
.venv/bin/python inference/08_inference_openings.py \
  --checkpoint outputs/2026-11-30/parametric_openings_tanh_L6_W512/model_checkpoint_26000.pth \
  --probe-co2 700 700 700 750 800 750 700 700 700 \
  --window-velocities 1.2 1.2 0 0 1.2 0 \
  --door-velocities 0.5 0.5 --time 300 --resolution 24 --slice
.venv/bin/python inference/10_inference_openings_occupancy.py \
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
python scripts/loss_trend.py outputs/<date>/<run>
python scripts/eval_checkpoint.py outputs/<date>/<run>/model_checkpoint_24000.pth --occupants 30
python scripts/verify_freeze.py SOURCE.pth FINE.pth
python scripts/equation_audit.py outputs/<date>/<run>/model_final.pth --people 0
python scripts/equation_audit.py outputs/<date>/<run>/model_final.pth --people 40 --window 0
```

`equation_audit.py` is the physicality gate: it measures the five equations against the field's own
scales (A1-A5), the walls and openings (V1-V5), and the scalar budgets against a well-mixed room (S1-S6).
It prints one PASS or FAIL line per gate and exits non-zero when a gate fails, so a checkpoint is only
servable when the run is green: A1-A5 are the equations, V1-V6 the walls, openings and the envelope's
mass balance, S1-S6 the scalar budgets against a well-mixed room. `--json` writes the same numbers.

Judge a run by the field and by the bucket means, not by the last loss line. The commands are
read-only.

## Documents

* [01 steady](docs/01-steady.html) · [02 time-dependent](docs/02-time-dependent.html) ·
  [03 fine-tune](docs/03-finetune-initial-velocity.html) · [04 parametric](docs/04-parametric.html) ·
  [05 occupancy](docs/05-parametric-occupancy.html) · [06 multi-window](docs/06-multi-window.html) ·
  [07 multi-window tunable](docs/07-multi-window-tanh.html) · [08 openings](docs/08-openings.html) ·
  [09 staged openings](docs/09-openings-finetune.html) ·
  [10 openings occupancy](docs/10-openings-occupancy.html) ·
  [11 openings ventilation](docs/11-openings-ventilation.html) — one page for each trainer: inputs,
  equations, boundary conditions, loss terms, the function reference and the checkpoint contract.
