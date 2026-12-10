# Training failure modes — what broke, and what fixed it

Catalogue of the failure modes hit while training the room PINNs (families 01–13) in `pinn_training`,
with the cause and the change that addressed each. Compiled from the session record (October–December 2026)
and from the `pinn-room-models` skill notes.

Ordered by where the failure hides, because that decides what it costs. A collapse in the field is caught by
an audit in minutes; a stale checkpoint caught after 30 000 iterations costs a day of machine time.

Legend for the status line: **Fixed** = change landed and verified; **Reverted** = tried, measured, rolled
back; **Open** = known and still unsolved at the last session.

---

## 1. Silent model collapse

### 1.1 Inputs in raw physical units saturate the network
- Symptom: loss falls smoothly and looks healthy (8.75 after 39 000 iterations) while every field is
  constant — 1843 ppm CO2 everywhere, unchanged by any input or by time.
- Cause: metres, seconds, ppm (400–4000) and °C in one vector saturate every tanh layer at initialisation;
  mean |activation| sat 0.99–1.0 for the whole run. A saturated net has no gradient, so a constant field
  satisfies the PDE trivially and the physics residual was identically `0.00000` from iteration 0.
- Fix: map each column to roughly [-1, 1] with one `(scale, offset)` pair per layout name, apply it in the
  single assembler that builds the vector, and record the pairs in the checkpoint (`input_scale` /
  `input_offset`) so serving applies the same transform. Guard: a random batch through the real
  architecture must give mean |activation| < 0.9.
- Status: Fixed. A scaled net served raw returns a plausible wrong field, so the guard matters as much as
  the transform.

### 1.2 An output channel that is orders of magnitude too small
- Symptom: the humidity ratio (7e-3 kg/kg) started ~250 σ from its target and its IC term alone reached ~1e4,
  swamping every other term at iteration 0.
- Cause: only the inputs were scaled; the network's natural output range is O(1).
- Fix: train the channel as `(value - offset) / scale`, multiply back in one wrapper around the forward pass,
  record the factor in the checkpoint, apply the same factor in the inference exporter and the serving
  adapter. This grew into a general per-channel `output_scale` / `output_offset` table (u/v/w 1 m/s, p 10 Pa,
  CO2 779/1204, T 4.2/21.2, W 0.00396/0.00729) so no channel is special-cased any more.
- Status: Fixed. A checkpoint served without its output scaling looks converged and is wrong.

### 1.3 A field that never moves in time passes every equation
- Symptom: room mean CO2 flat at 2067 → 2072 ppm over 300 s, temperature 21.37 → 21.34 °C; every equation
  gate passes.
- Cause: a field flat in x and constant in t is the exact solution of transport with zero ventilation. It is
  what a family sits at when the IC term is violated 18× more than the physics term (`raw_ic` ≈ 1.0 against
  `raw_phy` ≈ 0.06).
- Fix: gate it — `V7` requires the room mean to move ≥ 50 ppm over the horizon, read next to the CO2 budget
  gate so a uniform drift cannot pass by ventilating. Then attack the cause (missing exchange term, 1.4).
- Status: Fixed (two gates). A longer run does not fix this; the 60 000-iteration model was worse than the
  31 000 one on every gate.

### 1.4 A stalled boundary term is not a width problem
- Symptom: `walls` held 0.26 from iteration 2 000 to 24 000 while `phy` and `ic` kept falling.
- Cause: the residual lived in the mesh — 2 000 wall points 0.47 m apart, reused for 500 iterations, cannot
  carry a centimetre boundary layer.
- Fix: sample walls denser and refresh every step (`points.walls 2000 → 8000`, `walls_refresh_every 500 → 1`),
  add a per-face integral term, and abandon the two rejected levers: width and re-weighting (4.2, 4.3).
- Status: Fixed for the sampling; the per-face term is still not binding (9.1).

---

## 2. Physics that was missing or inverted

### 2.1 Conservative scalar transport — shipped, then removed
- Symptom: a closed room *gains* CO2 — +0.5 ppm/s with nobody in it, +1.6 % in 300 s even with balanced
  door fluxes.
- Cause: the notebook's form `u·∇c` conserves only where `∇·u = 0`. With the model's own `mean |∇·u| ≈ 1.6e-2
  1/s` at 2000 ppm that is tens of ppm/s of invented air.
- Fix: the conservative form
  `res = c_t + u·c_x + v·c_y + w·c_z + c·∇·u − D∇²c − S` shipped in `37907f3` and was **removed** in
  `bee84c3`, one day later. The divergence correction is proportional to the continuity *residual*, so
  wherever the flow is not exactly divergence-free the optimiser could lower the transport residual by
  raising `φ` — the equation then carries what reads as a source. The tree is advective, one caller one form,
  no switch (`training/openings_physics.py:332-336`).
- Status: **Reverted.** Do not re-add it as a "fix" for the drift; it trades an invented sink for an
  invented source. The remaining ~0.5 ppm/s is the advective floor — quote it beside any source term.

### 2.2 The ventilation exchange term had the wrong sign on CO2
- Symptom: CO2 climbed while every station reading decayed.
- Cause: energy and humidity both subtract `(Q/V)(φ_in − φ)`; dispersion added it. `+ exchange` rearranges to
  `dC/dt = S + (Q/V)(C − C_in)`, driving the room away from the air entering.
- Fix: `- exchange_co2`, gated behind `scalar_exchange: bool = False` so the shipped families keep their
  checkpoint semantics bit for bit; prove the default by reproducing an existing audit residual to three
  digits, and prove the sign on a synthetic box decay (`c=1500`, `c_in=500`, `Q/V=0.01`, `c_t=-10` → 0).
- Status: Fixed. This defect appeared twice — once in the physics module, once again in the family-13 plan —
  so grep the sign in every new residual.

### 2.3 The exchange inlet is the outside air, not the window sensor
- Symptom: a model trained to decay toward its inlet showed CO2 falling 200 ppm in 300 s while the inlet
  column sat 32 ppm *below* the room mean.
- Cause: `window_k_co2` stands 70 cm inside the glass and reports the room, not the air entering it.
- Fix: `c_amb = physics.ambient_co2_ppm` (420) for the exchange; the window columns keep their measured value
  only as the probe's `t = 0` anchor. The exchange is multiplied by the window flow, so a sealed room
  exchanges nothing.
- Status: Fixed, with a comment at the site so the next reader does not "restore" the sensor as the inlet.

### 2.4 Dispersion had no ventilation term at all
- Symptom: CO2 static while temperature and humidity behaved; the humidity budget gate passed, which made the
  CO2 column look like a velocity problem.
- Cause: heat and moisture carried `(Q/V)(φ_in − φ)` from the start; dispersion carried neither, so CO2 could
  only move if the resolved velocity carried it — and in a nearly uniform field it did not.
- Fix: same exchange term on dispersion, default-off keyword, metadata flag, then a separate architecture
  change if one is needed.
- Status: Fixed. Diagnostic rule: one static scalar beside two siblings that track the box model is a missing
  term, not a bad velocity field.

### 2.5 The occupant source was too weak to see
- Symptom: 40 people changed the room mean by 0.010–0.043 ppm/s against the 0.493 ppm/s physics gives — a
  2–9 % response: the network ignored the count.
- Cause: 0.49 ppm/s is 4.9e-4 after `/c_ref`, while the advective term beside it is ~3.7e-2 — a ratio of
  1/76. Ignoring the input is the cheapest way to satisfy the equation.
- Fix: make the flow conservative (2.1) and constrain the budget directly (a bulk-mean term); record that
  more iterations, more width and re-weighting are not answers. Also: the count must be an *input* column
  sampled as an integer from 0–60, not a scalar baked into the weights (a scalar is correct for one count
  only), and it belongs in a separate family, never in a served 39-column trainer.
- Status: Fixed as a family, still judged weak; `S4` remains the gate that fails.

### 2.6 Window and door speeds were sampled independently
- Symptom: `V6` envelope leak of −3.65 m³/s on the 60 k model; a field that supplies air through the walls.
- Cause: air is incompressible, but a case could draw 2 m³/s through the doors while its windows admitted
  0.2. Continuity has no solution, so the wall datum absorbs the difference. The sampler also produced
  all-windows-shut with doors open, which the serving side never asks for.
- Fix: derive the outlet — `Q_window = Σ v_w A_w`, `v_door = Q_window / A_door`, zero doors where the case is
  sealed — and scale the windows back inside `[v_min, v_max]` when the derived door speed would leave it.
  `door_discharge` must be 1.0: a coefficient below 1 asks the doors for more air than the windows admit.
  Guard the identity in the verifier on two random matrices (rtol ~1e-5).
- Status: Fixed. An earlier attempt shipped 0.8 as "momentum loss", was off by 25 %, and was reverted.

### 2.7 A velocity boundary cannot carry a discharge loss
- Symptom: doors pinned at a speed over their geometric area discharged more than the windows admitted.
- Cause: momentum lost crossing the room belongs in the pressure field, not in a coefficient on the outlet
  speed.
- Fix: derive the outlet from the inflow (2.6) and leave the pressure field to carry the loss.
- Status: Fixed, with the measurement recorded beside the revert.

---

## 3. Boundary conditions and sampling

### 3.1 The wall surface came from the wrong geometry
- Symptom: no-slip never improved on the floor.
- Cause: `RoomVolume_Walls.stl` closes the room from outside and omitted 0.7 m² of floor in a room of
  138.6 m² planes.
- Fix: build the surface from `extract_room_domain(volume_pv)` (the air volume) plus the obstacle bodies,
  read each cell's face from its normal's dominant axis and sign, and reject sampled *points* inside an
  opening footprint rather than dropping *cells*. Never place a plane at `bounds` — exported bounds include
  the wall thickness.
- Status: Fixed. Verify script asserts faces present, floor and ceiling as the two largest area shares, area
  invariance under translation and `factor²` under uniform scale.

### 3.2 Obstacle faces averaged into the envelope
- Symptom: wall penetration cancelled against furniture; the face term read 0.05 while the audit read a leak.
- Cause: the boundary surface is air volume *plus* obstacles, and a cell's `+y` face is filed under `y-min`
  by the normal alone. On this room 1506 of 1856 wall cells are obstacle faces — 11 % of the area but most
  of the cells.
- Fix: test each cell centre against the obstacle bodies' bounds (not against a coordinate plane — the side
  walls are not planar to 1 cm, and the plane rule kept 2.2 of 55 m² on `x-min`), carry one boolean per point,
  weight each face by its own envelope area.
- Status: Fixed in families 11–13.

### 3.3 A closed opening sampled as a small number
- Symptom: a sealed room acquired ~1 mm/s of phantom ventilation and no-slip stopped being no-slip.
- Cause: the "fast ramp" was built as an offset on the start value instead of a cap.
- Fix: encode the discrete state in the quantity, not in a flag:
  `opening_target = min(V, floor) + (V − min(V, floor))·tanh(3t/tau_ramp)`, closed drawn as an exact zero
  (Bernoulli mask × uniform draw). `tanh(3t/tau)` is 0 at t = 0 whatever tau is, so only a *floor* can put
  flow in the first served frame — and the floor must be a cap.
- Status: Fixed (`tau_ramp 0.05`, `inlet_floor 0.001`, both in the checkpoint and the verifier). Two families
  share the construction; change both together.

### 3.4 Doors were never closed in the sampler
- Symptom: the twin could request a fully sealed room the checkpoint had never seen.
- Cause: `sample_door_velocities` drew uniform on [0, 5]; a door speed of exactly 0 has probability zero.
- Fix: door closed flags, the hot-room all-shut rule, and a dedicated sealed family that draws a sealed case
  at a config probability, records the histogram and inverts it in the fine-tune.
- Status: Fixed as family 11/12/13; a train/serve coverage gap is the general class to look for.

### 3.5 Probe initial conditions drawn uniformly over min–max
- Symptom: the interior mean sat at 2067–2068 ppm and the bulk gate *passed* against a probe mean of 2074,
  while the CO2 budget gate failed by 100 %.
- Cause: a uniform draw over `[388, 3759]` puts every case near 2073 ppm; the measured median is 536 ppm
  because the distribution is right-skewed.
- Fix: draw through measured quantiles (p1/p10/p50/p90/p99 knots, uniform in probability, linear in value),
  keep the min–max range only for the extrapolation warning (`input_ranges`), and assert the drawn
  p10/p50/p90 against the measured ones.
- Status: Fixed in family 12+. A model that matches the midpoint of its own training range is obeying its
  data — check the sampling plan before blaming the bulk term or the network.

### 3.6 Nine probes drawn independently
- Symptom: uniformly elevated rooms vanished (`> 700 ppm` on all nine probes had probability < 1e-9) while
  artificial 1000+ ppm jumps at `t = 0` inflated `raw_ic` and drowned the source term.
- Cause: independent draws from a skewed distribution.
- Fix: draw one shared room quantile per case plus a small per-probe jitter (clamped into [p1, p99]) for most
  of each batch, and draw the rest independently so spatial gradients still train.
- Status: Fixed in family 12; family 11's YAML still carries the old range by design (frozen baseline).

### 3.7 Ranges guessed instead of measured
- Symptom: extrapolation on live data the network would actually see.
- Cause: a hand-picked envelope like `[350, 1200]` ppm "seems reasonable".
- Fix: take the ranges from the room's own dump (`scripts/observed_ranges.sh`), cover the **max** not the
  p99 (0.91 % of samples sit above 2000 ppm — ~5 000 real readings), record them in `input_ranges`, and warn
  on extrapolation at serving time.
- Status: Fixed.

### 3.8 The IC anchored at a reconstruction instead of at the measurements
- Symptom: the network learned a smooth field that ignored the sensors.
- Cause: rebuilding a continuous field from nine numbers (IDW or similar) invents structure the sensors never
  saw.
- Fix: sample the nine probe positions at `t = 0` and constrain each to its own value. Interpolation kernels
  belong in the display path.
- Status: Fixed. Consequence to state openly: nine pinned points honour 700 ppm within 4 % while the interior
  mean sits at 1800–2000 ppm — bulk blindness is a property of a nine-point IC.

---

## 4. Loss construction and scale

### 4.1 A new term denominated in the wrong unit cannot bind
- Symptom: the envelope face-flux term entered the loss as 1.7e-3 beside a window term of order 3, and the
  net leak drifted *further* from zero while every other term improved — 18.7 m³/s, 4.2× what the openings
  admit.
- Cause: it was `(net_flow / envelope_area)²`, three orders below its neighbours.
- Fix: divide by the opening flow (the same scale the audit's V6 uses), making it the square of the leak as
  a fraction of the admitted air — the same leak then reads 17.5. Floor the denominator at 0.05 m³/s for the
  all-shut case (a sealed batch would otherwise pay 1e12) and use a Huber cap so a gross leak stays expensive
  without exploding the gradient.
- Status: Fixed. Rule: before claiming a new term works, print its value beside the other terms' raw values.

### 4.2 The wall terms were unnormalised and averaged
- Symptom: `walls` read 0.264 against a window term of 10 — present in the log, absent from the argument —
  while the field crossed the walls at 1.8× the interior speed.
- Cause: raw (m/s)² terms, averaged over a batch of which ~81 % is obstacle faces, while the gate reports the
  worst of six envelope faces.
- Fix: divide no-penetration by `0.05·U` and no-slip by `0.30·U` (the same references V1/V2 use), and
  penalise the six faces **per face**, joined under the existing `walls_normal` weight.
- Status: Fixed. Expect the rebalanced term to dominate at iteration 0 (254.7 against `Win` 8.6) — that is
  the price of a gross violation, not a reason to renormalise again.

### 4.3 An aggregate residual computed over mixed scenarios cancels
- Symptom: the loss reported a balanced envelope (0.03 of the admitted flow) while the audit, pinning one
  scenario, measured −7.3 m³/s against 4.47 admitted.
- Cause: every point in the wall batch drew its own window speed, door speed, people count and time, so a
  leak at 5 m/s cancelled against one at 0.05 m/s. Both numbers were computed correctly; only one measured
  the room.
- Fix: draw the scenario once per batch and expand it (`t_single = …expand(n,1)`, one `sample_people(1)`,
  one `tie_openings(…)`). Pointwise residuals stay per point — a derivative at a point is a property of that
  point. Guards: stand the term down on a sealed draw (`loss_sealed` owns that state) and Huber-cap the ratio
  when a barely-open window admits ~0.01 m³/s.
- Status: Fixed (commit `aadc00a`). The log gets noisier iteration to iteration — that variance is the fix
  working.

### 4.4 A denominator inside the graph becomes a lever
- Symptom: the wall ratio sat at 0.76–0.92 of the interior speed for 250 iterations while every absolute term
  fell 100×; walls wandered 355 → 218 → 302 instead of falling.
- Cause: the wall terms divide by `0.05 × U_int` computed from the *same batch*, so the optimiser could lower
  the ratio by inflating the interior speed as cheaply as by closing the wall. The terms that would resist
  were five orders of magnitude smaller in the same sum.
- Fix: `interior_speed = ….detach()`, pass it as an explicit reference to both wall terms, in families 11, 12
  and family 13's flow stage (stage 2's bars are fixed constants). Commit `265e4b4`.
- Status: Fixed. Measured effect at 150 iterations: walls lower through the middle of the run, `phy`/IC in the
  same regime. The term only becomes informative once the field is a fluid.

### 4.5 Re-weighting moves the problem to the neighbouring term
- Symptom: `walls=4` took walls 0.264 → 0.185 but `windows`/`doors` gave back ~0.03; 8:1 on the tangential
  term took walls 0.10 → 0.064 while `windows` went 0.13 → 0.40 and stayed.
- Cause: a boundary term wins by starving the condition it competes with.
- Fix: read the *other* boundary residuals after a re-weight, weight the competitor up instead of pushing the
  target harder, and stay inside `[1.0, 1.5]`. Standing rule since: new physical/data terms are allowed,
  changed existing weights are not.
- Status: Fixed as policy. Final shipped shape: `walls_normal 1.0`, `windows 3.0`, `walls_tangential` 0.1
  (base) → 0.9 (fine-tune), expressed as `loss_weights` + `schedule.loss_weights`.

### 4.6 Bar-normalising the equation block (negative result)
- Symptom: `phy` 16.4 → 0.62 → 0.08, then 69.1 → 30.7 → 44.8; IC 2.1 → 0.65, then 13.6 → 16.1; walls
  197 → 245, then 334–589.
- Cause: continuity and momentum were divided by `U/L` and `U²/L` so every term would read 1.0 at the audit's
  tolerance. That bar is a per-batch statistic of a field still forming, so it is not a stable normaliser —
  and the gates are already normalised by it when they judge a fixed field.
- Fix: reverted after 150 iterations, numbers kept in a comment at the site.
- Status: Reverted (measurement recorded so nobody tries it a third time).

### 4.7 Ten times the wall weight (negative result)
- Symptom: walls_n median 258 → 231 (11 %), against a MAD of 40 (arm A) / 13 (arm B), i.e. 0.7 MAD — inside
  the noise. IC 0.51 → 0.97 and `phy` 0.010 → 0.020 paid for it; nothing closed.
- Cause: not a weight problem. The per-face `face_flux` term is already frequently 10–100× the pointwise wall
  term, and the field still leaks 26 m³/s.
- Fix: reverted. Structural options only (build the wall into the field); the constraint is present and
  weighted and simply not being satisfied.
- Status: Open — waiting on the decision for the structural fix.

### 4.8 Deleting a loss term touches six places
- Symptom: `NameError` on the first `save_training_checkpoint`, thousands of iterations in — after the run had
  been logging plausibly.
- Cause: a term lives in its residual computation, the weighted total, `raw_sum`, the CSV header plus row
  format, the checkpoint metadata dict and the log line. The metadata dict is the trap.
- Fix: grep the term across the trainer and every config and require zero hits; verify arithmetically from one
  log line that `Weighted Total == Σ w·raw`, on a smoke run from zero *and* one from a checkpoint.
- Status: Fixed as procedure.

---

## 5. Architecture and checkpoint contract

### 5.1 Activation is metadata
- Symptom: a mismatched activation loaded with identical keys, no warning, and wrong fields.
- Cause: Tanh, SiLU and GELU are parameterless, so the state dict cannot reveal which was trained.
- Fix: rebuild `FullyConnected` with `activation_fn` from `model_config`; depth/width/`weight_norm`
  mismatches at least raise.
- Status: Fixed.

### 5.2 A loader that dispatches on the wrong key
- Symptom: a family-12 checkpoint crashed loading `TimeInducedMLP` weights into `FullyConnected`.
- Cause: `time_induced` was written at the top level of `extra_metadata`, while the loaders dispatch on
  `model_config["time_induced"]`.
- Fix: put it in `model_config` and in `expected_arch` so the loader also refuses a family-11 file passed to
  `resume=`; align the config filename and the module docstring.
- Status: Fixed.

### 5.3 One wrapper bypassed on one branch
- Symptom: humidity 100× too large in the audit and in inference — but only for the time-induced
  architecture.
- Cause: `_ScaledHumidity` was applied on the `FullyConnected` fallthrough, after an early `return` in the
  time-induced branch.
- Fix: build the model in the if/else, then apply the scaling once for both branches. Related defect in the
  same class: a wrapper that exposes only `out_features` breaks `layout_of(metadata, model.in_features)` on
  every checkpoint carrying the scale — forward every attribute read from outside.
- Status: Fixed.

### 5.4 Output width is not in the output directory name
- Symptom: the second family's run silently overwrote the first one's `model_final.pth`, its numbered
  checkpoints and its `audit_history.csv`. A comparison then read the wrong file.
- Cause: two trainers built the same `openings_ventilation_tanh_L6_W{width}` directory.
- Fix: name the family in the stem (`openings_ventilation_time_induced_…`), and prove coexistence by running
  each for two iterations and reading the directories out of the logs.
- Status: Fixed.

### 5.5 Width cost is not a FLOP projection
- Symptom: 5 s/it at width 384, 8–26 s/it at 412/416/420, and 210 s/it at 512 (1 733 799 params, 73 days for
  30 000 iterations) on identical point counts.
- Cause: the time-induced backbone's cost is non-linear in width; neither 8/128-alignment nor tile counts
  explain it (416 and 420 are indistinguishable).
- Fix: 384 is the working-set sweet spot — measure the width you will actually ship and quote the number
  beside the command. Below it if a run must be cheaper.
- Status: Fixed as policy.

---

## 6. Runs, checkpoints and artefacts

### 6.1 A checkpoint trained on equations the tree no longer implements
- Symptom: the 30 000-iteration family-11 W384 checkpoint collapsed a sealed room with 30 people in it from
  19.0 °C to 2.1 °C and from 668 ppm to 189 ppm (below the 420 ppm ambient), invented an interior circulation
  0.17 → 0.88 m/s that pushed the scalars through the envelope (audit: −7.27 m³/s; the openings carry 4.47),
  and drew its strongest inflow — 0.57 m/s — through a *closed* window.
- Cause: both stages ran before two physics commits (`aadc00a` one-scenario wall batches, `ddc86f2` 20k+20k
  budget). The twin was innocent: adapter vs the trainer's own snapshot agreed to 1e-3 ppm / 3e-5 K over
  42 875 points. The run's own audit at 10k/20k already said `measurements_pass: no`, `co2_mae 286–590 ppm`,
  `x explains 0.27 of the variance`, and no audit was written at 30k.
- Fix: quarantine the checkpoint, do not fine-tune it further — a fresh run from zero on the current code is
  the only test. Compare each checkpoint's metadata against the tree before serving or evaluating it; an
  absent key means the file predates that flag.
- Status: Fixed as procedure. This is the most expensive failure in the list: 8 h of training, plus the
  diagnosis, for a file that failed its own audit.

### 6.2 A "finished" run that is really a boundary death
- Symptom: a directory of `.pth` files and a loss table that look like a completed run.
- Cause: a staged run died at the base→fine-tune boundary; no `model_final.pth`, last iteration below
  `max_iters`, `launch.log` stops mid-iteration.
- Fix: three checks before any evaluation — `model_final.pth` exists, the last iteration in
  `loss_history.csv` equals `max_iters`, `pgrep -f train_parametric_<family>` returns nothing. When it has
  not finished, report iteration, elapsed time and ETA instead of testing it.
- Status: Fixed as procedure.

### 6.3 A live trainer keeps the code it imported
- Symptom: a loss fix landed and nothing changed.
- Cause: editing a trainer or config while a run is live changes nothing about that run, audits included —
  they keep measuring the old objective.
- Fix: say so when the fix and the run overlap; treat the in-flight run's audits as the baseline for the old
  behaviour, and relaunch to test the fix.
- Status: Fixed as procedure.

### 6.4 Resume and fine-tune are one mechanism
- Symptom: a fine-tune configured at 2e-4 trained at 1e-3; a stage 2 log wiped stage 1's history.
- Cause: Adam's state carries the lr it was saved with; `PythonLogger.file_logging` *deletes* the file it is
  handed.
- Fix: re-assert the configured lr immediately after `optimizer.load_state_dict` (the trainer already does);
  give stage 2 its own log name (`launch_finetune.log`). `arch.layer_size` cannot change across that
  boundary — a width comparison is a from-zero run.
- Status: Fixed.

### 6.5 Smoke runs that disturb real runs
- Symptom: a smoke deleted a live run's directory (`FileNotFoundError: …/loss_history.csv` at the next CSV
  write); or a "smoke" overwrote the dated real run.
- Cause: `hydra.run.dir=` redirects only Hydra's directory, not `run_output_dir(cfg)`; `rm -rf outputs/<date>`
  takes the real checkpoints with it; plain `run_date=smoke` is refused because the key exists only in the
  trainer's defaults.
- Fix: set both keys with a leading `+` (`+run_date=smoke +output_subdir=<name>`), delete only the named
  stem, `pgrep` first, and never `rm -rf outputs/<date>`. Also: `max_iters=1` cannot run at all
  (`plan_stages` refuses a zero-iteration stage) — the cheapest run is `max_iters=2 evaluation.every=2`;
  `base_fraction=1.0` raises the same way, use 0.999.
- Status: Fixed as procedure.

### 6.6 Loss histories that lie
- Symptom: a fresh run read 10–200× worse on every raw term; a loss column added later was silently missing
  from every row; a resumed stage's lr averaged 1e-3 with 2e-4 as 8.6e-4.
- Cause: comparisons taken at mismatched iterations/stages; a resumed stage keeps the old CSV header; a fixed
  run directory concatenates whole separate launches (`0..n` rows under the first run's).
- Fix: compare at matched iteration *and* matched stage; test `name in reader.fieldnames` before reading;
  split the CSV wherever the iteration count drops; discard the first ~40 iterations after an lr or weight
  change (Adam's restored momentum carries a transient).
- Status: Fixed as procedure.

### 6.7 The measurement was contaminated by the machine
- Symptom: a steady 5 s/it shape became 25–40 s/it and disagreed between rounds by 3×.
- Cause: two trainers, a `pytest` and a `ty check` in flight together.
- Fix: one job at a time, interleave arms (`A B A B`), take s/it from the delta of consecutive `Elapsed=`
  lines *inside one stage*, two rounds per arm, believe the slower. Test a hypothesis with the arm it predicts
  to be slow, or the experiment proves nothing.
- Status: Fixed as procedure.

### 6.8 Memory: the audit and the trainer in the same unified memory
- Symptom: 19 GB of swap; `ps` RSS showed ~150 MB, so nothing looked wrong.
- Cause: the audit differentiates a whole grid twice; Metal keeps freed blocks cached; `ps` cannot see MPS
  buffers.
- Fix: `torch.mps.empty_cache()` on both sides of the evaluation, `--chunk 2048` at 16³ for an in-training
  grade, and never run a second torch workload beside a run.
- Status: Fixed.

---

## 7. Evaluation, audits and gates

### 7.1 A gate whose reference came from the scenario default
- Symptom: S1/S2 compared the field to `--co2` (the *inlet* air) under the name "probes".
- Cause: the gate read its reference from the CLI default instead of from the checkpoint.
- Fix: read the probe values out of the checkpoint (`probe_co2_ppm`; two numbers mean a sampled range, so
  gate "inside the range" plus "mean matches the midpoint") and print both numbers in the detail line.
- Status: Fixed.

### 7.2 A ratio improving is not the residual improving
- Symptom: A2 fell 97 → 21 while the momentum residual *rose* 0.0115 → 0.0173 m/s².
- Cause: `U²/L` grew 6.3× with the mean speed.
- Fix: quote the residual and the scale in physical units beside the ratio whenever it moves by more than ~2×;
  fall back to an absolute tolerance when the reference is flat (a gate divided by a flat span once printed
  `9178 %` for 0.42 K and `0 %` for a humidity 2 % off).
- Status: Fixed.

### 7.3 A gate judged on a state the trainer never produces
- Symptom: `V6` and `S3` failed by construction on every model.
- Cause: the audit defaulted to `--window 0 --door 0.5`: 0 m³/s in, 9.39 m³/s out. `V7` was also being
  evaluated on an empty shut room, which is *supposed* to stay flat.
- Fix: `--balanced`, deriving the window speed that matches the requested door flow and printing the pair;
  evaluate `V7` only where the scenario moves air.
- Status: Fixed.

### 7.4 A residual that is identically zero
- Symptom: the continuity residual read `0.00000` at iteration 0.
- Cause: either an unwired term, or a synthetic test field that is divergence-free by construction.
- Fix: assert every equation's residual is non-zero on a synthetic field that is *not* divergence-free
  (u depending on y, v on x, w on z).
- Status: Fixed.

### 7.5 An evaluation that never raises hides its own failures
- Symptom: `[eval N] … failed: No such file: <report>.json` with no traceback.
- Cause: the in-loop audit and measurement comparison are wrapped in `except Exception` so a broken evaluator
  cannot end a day-long run; a refactor that renames a variable reports only the missing file.
- Fix: reproduce as one command to get the traceback; have the wrapper print the child's exit status and the
  last stderr lines, because the child returns 1 for "outside the band" and only an absent report means it
  never finished.
- Status: Fixed as procedure.

### 7.6 A verifier that pins an architectural constant
- Symptom: "parameter count: 1,189,799 (backbone 870,151)" printed long after the config moved to 384.
- Cause: `WIDTH = 412` hard-coded in the verifier.
- Fix: read `arch.layer_size` / `arch.num_layers` out of the config inside the verifier and re-run it before
  quoting its line. A stale verifier is worse than none — its output reads as a proof.
- Status: Fixed.

### 7.7 Judging a run by its loss curve
- Symptom: raw sum 13.2 → 2.37 by iteration 7 000, then 2.37 → 2.22 by 25 000, read as "converged".
- Cause: the loss plateaus long before the field does. The field was degenerate at 1 000 (8 ppm response),
  useful from ~26 000 (746 ppm).
- Fix: judge from three artefacts — bucket means of the raw terms, the field's per-channel statistics for two
  boundary scenarios that must differ, and a tensor audit — then a physicality pass. A zero response means
  the model ignores its inputs.
- Status: Fixed as procedure. It also explains the budget history: 60 000 (30+30) → 30 000 (15+15) → 40 000
  (20+20), each cut following a measurement, not a guess.

---

## 8. Code defects that cost runs (same bug class, several families)

- **`+` where `−` belongs** in a ventilation term — appeared in `openings_physics.py` and again in the
  family-13 plan. Fixed twice; grep the sign in every new residual.
- **`torch.bincount` has no MPS kernel** and hangs a run. Count on CPU, then move back. `searchsorted` works
  but costs seconds per call at this size; five comparisons are faster.
- **`autograd.grad` on a tensor that is not in the graph**: forgetting `requires_grad_(True)`, or sampling
  per opening, assembling per opening, then `torch.cat`-ing the coordinates — the concatenation is a new node.
  Collect the samples, cat once, call `requires_grad_(True)` on that single leaf, build features from it, and
  select per-point parameters with `gather(1, selector)`. A non-scalar output also needs `grad_outputs`.
- **`cfg.get(key) or default`** turns an explicit `0.0` weight into the default. Read `if value is None`.
- **A renamed loss term leaves its override inert**: `schedule.loss_weights.walls = 4.0` logged a plausible
  "Booked …" line after the loss moved to `walls_normal`/`walls_tangential`, and trained nothing differently.
- **`PythonLogger.info` takes one string** — `info("x: %s", v)` dies at the first call.
- **A CPU weight table beside an MPS batch** raises in `torch.multinomial`; move it inside the sampler.
- **A `%` in an argparse help string** makes `--help` itself raise.
- **A required column with a `None` default** runs to completion and renders the wrong vector; grep its call
  sites after adding an input.
- **A `%RH` column without temperature** is not a unique humidity: 50 % RH is 0.0060 kg/kg at 17 °C and
  0.0100 at 25 °C. Convert to humidity ratio before scaling.
- **A 1-channel output handed to a 7-channel boundary helper** raises on `out[:, 4:5]`; factor
  single-scalar helpers out of the 7-channel ones.
- **A wrapper that is not an `nn.Module`** is not callable (`TypeError: object is not callable`); and one that
  touches `network.in_features` unconditionally breaks on `nn.Identity`.
- **A wrong probe count** (7 filled against 9 declared) raises inside `build_features`; the two door probes
  have no station and take the centre value.
- **A dimension error in a constant** — `44.01 / 0.02405e-6` is 1.83e9, the intended value is
  `(44.01 / 0.02405) * 1e-6 = 1.83e-3`.
- **τ versus half-life**: `ln(2)/k` is the half-life, `1/k` the time constant. Pick one and use it in both the
  box-model comparison and the acceptance band.
- **`--help` probes every entry point**: a tool that crashes before argparse has parsed anything is a defect,
  not a missing feature. After touching tooling, run `--help` on `training/*.py`, `inference/*.py`,
  `scripts/*.py` and require zero failures.
- **A stale docstring is the second source of truth** — a trainer advertised an occupancy output and the
  conservative form for as long as the code had neither. Fix it in the same commit as the code.

---

## 9. Still open at the last session

1. **The wall term is not binding.** Walls carry 0.76–0.80 of the interior speed against a 0.05 bar
   (`walls_n` ≈ 230–340, the bar needs 258×). Ten times the weight moved it 11 %, inside the noise, and cost
   IC and `phy`. The per-face `face_flux` term is present and frequently 10–100× the pointwise term, and the
   field still leaks ~26 m³/s. Decision pending: build the wall into the field (structural), not a weight.
2. **The 40 000-iteration run from current code has not been judged.** The 30 k W384 checkpoint is quarantined
   (6.1); the fresh run is the test, not a fix that is known to work.
3. **`S4` (people response) and `S3` (CO2 budget) still fail** on scored checkpoints: 2–9 % response against
   the 0.5 ppm/s physics gives, and a room that gains ~0.5 ppm/s with nobody in it.
4. **Family 13 (decoupled flow+thermal / passive scalars) is planned, not validated** — stage 1 must keep
   temperature's wall, window and sealed closures, and stage 2 must be fed humidity ratio, not %RH.
5. **Family 11's YAML still carries the old `[388, 3759]` probe range** by design (frozen baseline); it will
   reproduce the 2 k ppm bias if retrained as-is.

---

## How to use this list

- Before a run: check 6.1 (metadata vs tree), 6.5 (smoke directories), and the sampling entries in §3.
- Before reading a result: check 7.7 (loss is not the verdict) and 7.1–7.3 (gate defects flatter or damn a
  model wrongly).
- Before changing a trainer: check §4 and §5 — most of those failures are silent, and three of them were
  diagnosed only from a served field being wrong.
