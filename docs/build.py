"""Build one self-contained HTML page for each model family.

Run from the repository root:  python docs/build.py
"""

from __future__ import annotations

import ast
import html
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS = Path(__file__).resolve().parent

CSS = """
:root{
  --ink:#16202b; --muted:#55636f; --line:#dde4eb; --bg:#fff; --panel:#f5f8fa;
  --accent:#0f6b62; --accent-soft:#e7f3f1; --warn:#9a4b07; --warn-soft:#fdf4e9;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);
  font:15.5px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
.wrap{max-width:1200px;margin:0 auto;padding:0 26px;display:grid;
  grid-template-columns:236px minmax(0,1fr);gap:40px}
nav{position:sticky;top:0;align-self:start;padding:26px 0;font-size:13px}
nav .brand{font-weight:700;margin-bottom:12px;font-size:13.5px}
nav a{display:block;color:var(--muted);text-decoration:none;padding:3px 0 3px 10px;
  border-left:2px solid transparent}
nav a:hover{color:var(--accent);border-left-color:var(--accent)}
main{padding:30px 0 90px;min-width:0}
h1{font-size:28px;line-height:1.22;margin:0 0 8px;letter-spacing:-.01em}
.sub{color:var(--muted);font-size:14.5px;margin:0 0 22px}
h2{font-size:20px;margin:40px 0 8px;padding-top:8px;border-top:1px solid var(--line)}
h3{font-size:15.5px;margin:24px 0 6px}
p{margin:9px 0}
ul,ol{margin:9px 0;padding-left:22px}
li{margin:5px 0}
code{font-family:var(--mono);font-size:.87em;background:var(--panel);
  border:1px solid var(--line);border-radius:4px;padding:1px 4px}
pre{background:var(--panel);border:1px solid var(--line);border-radius:8px;
  padding:12px 14px;overflow-x:auto;font-size:12.5px;line-height:1.5}
pre code{background:none;border:0;padding:0}
table{border-collapse:collapse;width:100%;margin:12px 0;font-size:13.6px}
th,td{text-align:left;vertical-align:top;padding:6px 9px;border-bottom:1px solid var(--line)}
th{font-weight:600;color:var(--muted);font-size:11.5px;text-transform:uppercase;letter-spacing:.05em}
caption{caption-side:top;text-align:left;color:var(--muted);font-size:12.5px;padding:0 0 6px}
td.tight code{white-space:nowrap}
.eq{background:var(--panel);border:1px solid var(--line);border-radius:8px;
  padding:13px 16px;margin:12px 0;font-family:"Iowan Old Style",Georgia,serif;
  font-size:16px;line-height:2.05;overflow-x:auto}
.eq .tag{display:block;font-family:var(--mono);font-size:11px;color:var(--muted);
  letter-spacing:.04em;text-transform:uppercase;margin-bottom:2px}
.frac{display:inline-flex;flex-direction:column;vertical-align:.12em;text-align:center;
  margin:0 .16em;font-size:.94em}
.frac .num{padding:0 .3em;border-bottom:1px solid var(--ink)}
.frac .den{padding:0 .3em}
.note{border-left:3px solid var(--accent);background:var(--accent-soft);
  padding:9px 13px;border-radius:0 6px 6px 0;margin:12px 0;font-size:14px}
.warn{border-left:3px solid var(--warn);background:var(--warn-soft);
  padding:9px 13px;border-radius:0 6px 6px 0;margin:12px 0;font-size:14px}
.fn{border:1px solid var(--line);border-radius:8px;padding:11px 14px;margin:10px 0}
.fn h4{margin:0;font-family:var(--mono);font-size:13px;font-weight:600;
  color:var(--accent);word-break:break-word}
.fn dl{display:grid;grid-template-columns:74px minmax(0,1fr);gap:2px 12px;
  margin:7px 0 0;font-size:13.8px}
.fn dt{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.04em;
  padding-top:3px}
.fn dd{margin:0}
.pipe{display:flex;flex-wrap:wrap;gap:7px;align-items:center;margin:14px 0;font-size:12.8px}
.pipe span{background:var(--panel);border:1px solid var(--line);border-radius:999px;
  padding:4px 11px}
.pipe b{color:var(--muted);font-weight:400}
@media (max-width:900px){
  .wrap{grid-template-columns:1fr;gap:0}
  nav{position:static;border-bottom:1px solid var(--line);padding:14px 0}
  nav a{display:inline-block;border-left:0;padding:2px 10px 2px 0}
}
@media print{nav{display:none}.wrap{grid-template-columns:1fr}}
"""

SECTIONS = (
    ("terms", "Terms"),
    ("overview", "1. What the trainer trains"),
    ("contract", "2. Inputs and outputs"),
    ("equations", "3. Equations"),
    ("boundaries", "4. Boundary and initial conditions"),
    ("loss", "5. Loss terms"),
    ("iteration", "6. One iteration"),
    ("functions", "7. Function reference"),
    ("checkpoint", "8. Checkpoint contents"),
    ("limits", "9. Limits"),
)

TERMS = (
    ("network", "The multilayer perceptron. It maps the input row to the output fields."),
    ("trainer", "The program in the <code>training/</code> directory that changes the weights."),
    ("checkpoint", "One <code>.pth</code> file with the weights, the optimiser state and the metadata."),
    ("residual", "The value an equation must set to zero at one point."),
    ("loss term", "The mean square of a residual. The trainer adds the terms into one number."),
    ("batch", "The set of points the trainer samples in one iteration."),
    ("field", "One predicted quantity at all points of the room."),
)

RUN_DIR = "the run directory that the trainer prints, under <code>outputs/&lt;date&gt;/</code>"


@dataclass(frozen=True)
class Family:
    number: str
    slug: str
    title: str
    summary: str
    trainer: str
    inference: str
    config: str
    inputs: str
    outputs: str
    horizon: str
    losses: tuple[tuple[str, str], ...]
    boundaries: tuple[tuple[str, str], ...]
    notes: tuple[str, ...]
    equations: str
    output_dir: str


FAMILIES = (
    Family(
        number="01", slug="steady", title="The steady-state model",
        summary="The network predicts the settled airflow and the CO2 field at one instant.",
        trainer="training/01_train_steady.py", inference="inference/01_inference_steady.py",
        config="config.yaml",
        inputs="The three coordinates <code>x</code>, <code>y</code> and <code>z</code>, in metres.",
        outputs="<code>u</code>, <code>v</code>, <code>w</code> in m/s, <code>p</code> in Pa and "
                "<code>c</code> in ppm.",
        horizon="No time column: the field does not change with time.",
        losses=(("physics", "The continuity and momentum residuals."),
                ("walls", "Zero speed on the solid walls."),
                ("windows", "The measured inlet speed and the inlet concentration."),
                ("doors", "Zero relative pressure on the doors.")),
        boundaries=(("walls", "No slip: <i>u</i> = <i>v</i> = <i>w</i> = 0."),
                    ("windows", "Inlet speed along &minus;Y; the inlet concentration is imposed."),
                    ("doors", "Outlet with <i>p</i> = 0.")),
        notes=("The steady model has no initial condition: nothing is anchored at <i>t</i> = 0.",
               "The network has 3 inputs and 5 outputs."),
        equations="steady", output_dir=RUN_DIR,
    ),
    Family(
        number="02", slug="time-dependent", title="The time-dependent model",
        summary="The network predicts how the airflow and the CO2 field develop from rest.",
        trainer="training/02_train_time_dependent.py",
        inference="inference/02_inference_time_dependent.py", config="config.yaml",
        inputs="<code>x</code>, <code>y</code>, <code>z</code> and the time <code>t</code>, in "
               "metres and seconds.",
        outputs="<code>u</code>, <code>v</code>, <code>w</code> in m/s, <code>p</code> in Pa and "
                "<code>c</code> in ppm.",
        horizon="The horizon is 120 s.",
        losses=(("physics", "The continuity, momentum and transport residuals."),
                ("walls", "Zero speed on the solid walls."),
                ("windows", "The measured inlet speed and the inlet concentration."),
                ("doors", "Zero relative pressure on the doors."),
                ("initial condition", "The field at <i>t</i> = 0.")),
        boundaries=(("walls", "No slip."),
                    ("windows", "Inlet speed along &minus;Y; the inlet concentration is imposed."),
                    ("doors", "Outlet with <i>p</i> = 0."),
                    ("initial condition", "The flow starts at rest and the field at the sampled values.")),
        notes=("The initial-condition term is what makes the solution unique in time.",),
        equations="transient", output_dir=RUN_DIR,
    ),
    Family(
        number="03", slug="finetune-initial-velocity", title="Fine-tuning the initial velocity",
        summary="A trained time-dependent model is adapted to a different starting flow.",
        trainer="training/03_finetune_initial_velocity.py", inference="", config="command-line arguments",
        inputs="<code>x</code>, <code>y</code>, <code>z</code> and <code>t</code>.",
        outputs="<code>u</code>, <code>v</code>, <code>w</code>, <code>p</code> and <code>c</code>.",
        horizon="The horizon of the checkpoint it resumes.",
        losses=(("physics", "The continuity, momentum and transport residuals."),
                ("walls", "Zero speed on the solid walls."),
                ("windows", "The measured inlet speed and the inlet concentration."),
                ("doors", "Zero relative pressure on the doors."),
                ("initial condition", "The target velocity at <i>t</i> = 0, with weight 2.0.")),
        boundaries=(("walls", "No slip."),
                    ("windows", "Inlet speed along &minus;Y; the inlet concentration is imposed."),
                    ("doors", "Outlet with <i>p</i> = 0."),
                    ("initial condition", "The velocity is the value given on the command line.")),
        notes=("This program takes <code>--checkpoint</code>, <code>--initial-velocity u v w</code>, "
               "<code>--iterations</code> and <code>--lr</code>; it does not read a YAML file.",),
        equations="transient", output_dir=RUN_DIR,
    ),
    Family(
        number="04", slug="parametric", title="The parametric model",
        summary="One network predicts the field for any inlet speed in its training range.",
        trainer="training/04_train_parametric.py",
        inference="inference/04_inference_parametric.py", config="config.yaml",
        inputs="<code>x</code>, <code>y</code>, <code>z</code>, <code>t</code> and the inlet speed "
               "<code>V_inlet</code>.",
        outputs="<code>u</code>, <code>v</code>, <code>w</code>, <code>p</code> and <code>c</code>.",
        horizon="The horizon is 120 s.",
        losses=(("physics", "The continuity, momentum and transport residuals."),
                ("walls", "Zero speed on the solid walls."),
                ("windows", "The inlet speed and the inlet concentration of each case."),
                ("doors", "Zero relative pressure on the doors."),
                ("initial condition", "The field at <i>t</i> = 0.")),
        boundaries=(("walls", "No slip."),
                    ("windows", "Inlet speed is the case value along &minus;Y."),
                    ("doors", "Outlet with <i>p</i> = 0."),
                    ("initial condition", "The flow starts at rest.")),
        notes=("The inlet speed is sampled from its range in each iteratation, so one network covers "
               "the whole range.",),
        equations="transient", output_dir=RUN_DIR,
    ),
    Family(
        number="05", slug="parametric-occupancy", title="The parametric occupancy model",
        summary="The network adds a person count and a CO2 source at the seating zone.",
        trainer="training/05_train_parametric_occupancy.py",
        inference="inference/05_inference_parametric_occupancy.py", config="config.yaml",
        inputs="<code>x</code>, <code>y</code>, <code>z</code>, <code>t</code>, "
               "<code>V_inlet</code> and the count <code>N_people</code>.",
        outputs="<code>u</code>, <code>v</code>, <code>w</code>, <code>p</code> and <code>c</code>.",
        horizon="The horizon is 120 s.",
        losses=(("physics", "The continuity, momentum and sourced transport residuals."),
                ("walls", "Zero speed on the solid walls."),
                ("windows", "The inlet speed and the inlet concentration."),
                ("doors", "Zero relative pressure on the doors."),
                ("initial condition", "The field at <i>t</i> = 0.")),
        boundaries=(("walls", "No slip."),
                    ("windows", "Inlet speed along &minus;Y; the inlet concentration is imposed."),
                    ("doors", "Outlet with <i>p</i> = 0."),
                    ("source", "A Gaussian CO2 source at the seating zone, scaled by the count.")),
        notes=("The count changes the amplitude of the source, not the shape of the field directly.",),
        equations="transient", output_dir=RUN_DIR,
    ),
    Family(
        number="06", slug="multi-window", title="The multi-window model",
        summary="Each window has its own speed, so the network covers every combination of open windows.",
        trainer="training/06_train_parametric_multi_window.py",
        inference="inference/06_inference_parametric_multi_window.py", config="config.yaml",
        inputs="<code>x</code>, <code>y</code>, <code>z</code>, <code>t</code>, the eight window "
               "speeds <code>V_1..V_8</code> and <code>N_people</code>.",
        outputs="<code>u</code>, <code>v</code>, <code>w</code>, <code>p</code> and <code>c</code>.",
        horizon="The horizon is 120 s.",
        losses=(("physics", "The continuity, momentum and transport residuals."),
                ("walls", "Zero speed on the solid walls."),
                ("windows", "The inlet speed of each window and its inlet concentration."),
                ("doors", "Zero relative pressure on the doors."),
                ("initial condition", "The field at <i>t</i> = 0.")),
        boundaries=(("walls", "No slip."),
                    ("windows", "One inlet speed for each window, along &minus;Y."),
                    ("doors", "Outlet with <i>p</i> = 0."),
                    ("initial condition", "The flow starts at rest.")),
        notes=("The network has 13 inputs: four coordinates, eight window speeds and the count.",),
        equations="transient", output_dir=RUN_DIR,
    ),
    Family(
        number="07", slug="multi-window-tanh", title="The multi-window model with a tunable network",
        summary="The same physics as family 06, with the depth, width and activation in the config.",
        trainer="training/07_train_parametric_multi_window_tanh.py",
        inference="inference/07_inference_parametric_multi_window_tanh.py",
        config="config_multi_window_tanh.yaml",
        inputs="<code>x</code>, <code>y</code>, <code>z</code>, <code>t</code>, <code>V_1..V_8</code> "
               "and <code>N_people</code>.",
        outputs="<code>u</code>, <code>v</code>, <code>w</code>, <code>p</code> and <code>c</code>.",
        horizon="The horizon is 120 s.",
        losses=(("physics", "The continuity, momentum and transport residuals."),
                ("walls", "Zero speed on the solid walls."),
                ("windows", "The inlet speed of each window and its inlet concentration."),
                ("doors", "Zero relative pressure on the doors."),
                ("initial condition", "The field at <i>t</i> = 0.")),
        boundaries=(("walls", "No slip."),
                    ("windows", "One inlet speed for each window, along &minus;Y."),
                    ("doors", "Outlet with <i>p</i> = 0."),
                    ("initial condition", "The flow starts at rest.")),
        notes=("The learning rate is flat: no scheduler is constructed.",
               "The per-term weights and the raw losses are both logged, so runs with different "
               "weights stay comparable.",
               "The first Ctrl+C writes a resumable checkpoint; the second aborts."),
        equations="transient", output_dir=RUN_DIR,
    ),
    Family(
        number="09", slug="openings-finetune", title="The staged openings model",
        summary="Family 08 trained in two stages: a base run, then a fine-tune from its checkpoint.",
        trainer="training/09_train_parametric_openings_finetune.py",
        inference="inference/08_inference_openings.py", config="config_openings_finetune.yaml",
        inputs="The 39 inputs of family 08: four coordinates and the 35 measured opening columns.",
        outputs="<code>u</code>, <code>v</code>, <code>w</code>, <code>p</code>, CO2 in ppm, "
                "temperature in &deg;C and the humidity ratio.",
        horizon="The horizon is 300 s, from <code>physics.t_max</code>.",
        losses=(("physics", "Continuity, momentum, CO2, energy and humidity residuals."),
                ("walls", "Normal and tangential no-slip terms, split."),
                ("windows", "Inlet speed, inlet CO2 and the sealed-window diffusive term."),
                ("doors", "Outlet speed, zero relative pressure."),
                ("initial condition", "The nine probes at <i>t</i> = 0."),
                ("sealed", "Zero diffusive CO2 flux at a shut window.")),
        boundaries=(("walls", "No penetration and no slip."),
                    ("windows", "Inlet speed and inlet CO2, gated by the speed."),
                    ("doors", "Outlet with <i>p</i> = 0; no imposed concentration."),
                    ("initial condition", "The measured value at each of the nine probes.")),
        notes=("The two stages share one output directory; the second resumes the first.",
               "A run named in <code>schedule.from_checkpoint</code> skips the base stage.",
               "The loss weights of the fine-tune are merged over the base weights."),
        equations="transient", output_dir=RUN_DIR,
    ),
    Family(
        number="11", slug="openings-ventilation", title="The ventilated openings model",
        summary="Family 10 plus a room that loses heat at the measured air-change rate.",
        trainer="training/11_train_parametric_openings_ventilation.py",
        inference="inference/08_inference_openings.py",
        config="config_openings_ventilation.yaml",
        inputs="The 40 inputs of family 10: four coordinates, the 35 measured opening columns and "
               "the people count.",
        outputs="<code>u</code>, <code>v</code>, <code>w</code>, <code>p</code>, CO2 in ppm, "
                "temperature in &deg;C and the humidity ratio.",
        horizon="The horizon is 300 s, from <code>physics.t_max</code>.",
        losses=(("physics", "Continuity, momentum, CO2, energy (with the exchange term) and humidity."),
                ("walls", "Normal and tangential no-slip terms, split."),
                ("windows", "Inlet speed, inlet CO2, inlet temperature and the sealed term."),
                ("doors", "Outlet speed, zero relative pressure; one direction only."),
                ("initial condition", "The nine probes at <i>t</i> = 0."),
                ("sealed", "Zero diffusive CO2 flux at a shut window.")),
        boundaries=(("walls", "No penetration and no slip."),
                    ("windows", "Inlet speed, inlet CO2 and inlet temperature, gated by the speed."),
                    ("doors", "Outlet with <i>p</i> = 0; no imposed concentration."),
                    ("sealed room", "Every window and both doors at zero speed."),
                    ("initial condition", "The measured value at each of the nine probes.")),
        notes=("A door speed of zero means the room is sealed, and a sealed case closes every window.",
               "The sealed state is drawn at <code>sampling.sealed_probability</code> and recorded in "
               "<code>sealed_histogram.csv</code>; the fine-tune inverts those frequencies.",
               "The 40/7 layout is family 10's, so the twin serves a checkpoint with no code change."),
        equations="ventilated", output_dir=RUN_DIR,
    ),
)


def equation_block(kind: str) -> str:
    """The shared equations. 'steady' drops every time derivative."""
    d = "" if kind == "steady" else "&part;"
    dt = "" if kind == "steady" else "<i>t</i>"
    du = "" if kind == "steady" else f"{d}<i>u</i>/&part;{dt} + "
    dv = "" if kind == "steady" else f"{d}<i>v</i>/&part;{dt} + "
    dw = "" if kind == "steady" else f"{d}<i>w</i>/&part;{dt} + "
    dc = "" if kind == "steady" else f"{d}<i>c</i>/&part;{dt} + "
    block = f"""
<h3>3.1 The balance at one point</h3>
<p>The trainer moves every term of an equation to the left side. The result must be zero at each
point. The prediction is put into that expression. What remains is the residual. A residual of zero
means the prediction obeys the law at that point.</p>

<div class="eq"><span class="tag">1 &middot; continuity</span>
&part;<i>u</i>/&part;<i>x</i> + &part;<i>v</i>/&part;<i>y</i> + &part;<i>w</i>/&part;<i>z</i> = 0
</div>

<div class="eq"><span class="tag">2 &middot; momentum, X and Y</span>
{du}<i>u</i>&nbsp;&part;<i>u</i>/&part;<i>x</i> +
<i>v</i>&nbsp;&part;<i>u</i>/&part;<i>y</i> + <i>w</i>&nbsp;&part;<i>u</i>/&part;<i>z</i>
+ (1/&rho;)&nbsp;&part;<i>p</i>/&part;<i>x</i> &minus; &nu;&nabla;&sup2;<i>u</i> = 0<br>
{dv}<i>u</i>&nbsp;&part;<i>v</i>/&part;<i>x</i> +
<i>v</i>&nbsp;&part;<i>v</i>/&part;<i>y</i> + <i>w</i>&nbsp;&part;<i>v</i>/&part;<i>z</i>
+ (1/&rho;)&nbsp;&part;<i>p</i>/&part;<i>y</i> &minus; &nu;&nabla;&sup2;<i>v</i> = 0
</div>

<div class="eq"><span class="tag">3 &middot; momentum, Z</span>
{dw}<i>u</i>&nbsp;&part;<i>w</i>/&part;<i>x</i> +
<i>v</i>&nbsp;&part;<i>w</i>/&part;<i>y</i> + <i>w</i>&nbsp;&part;<i>w</i>/&part;<i>z</i>
+ (1/&rho;)&nbsp;&part;<i>p</i>/&part;<i>z</i> &minus; &nu;&nabla;&sup2;<i>w</i> = 0
</div>

<div class="eq"><span class="tag">4 &middot; CO2 transport</span>
{dc}<i>u</i>&nbsp;&part;<i>c</i>/&part;<i>x</i> +
<i>v</i>&nbsp;&part;<i>c</i>/&part;<i>y</i> + <i>w</i>&nbsp;&part;<i>c</i>/&part;<i>z</i>
&minus; <i>D</i>&nabla;&sup2;<i>c</i> = <i>S</i>(<b>x</b>)
</div>

<p>The transport equation has a source only in the legacy occupancy model (family 05). In the other
families the source is zero, and the field only moves and spreads from the window inlet. The families
that stop at the five velocity and CO2 fields do not predict temperature; family 08 adds the energy and
moisture equations on its own page.</p>
"""
    if kind == "ventilated":
        block += """
<div class="eq"><span class="tag">5 &middot; energy</span>
&part;<i>T</i>/&part;<i>t</i> + <i>u</i>&nbsp;&part;<i>T</i>/&part;<i>x</i> +
<i>v</i>&nbsp;&part;<i>T</i>/&part;<i>y</i> + <i>w</i>&nbsp;&part;<i>T</i>/&part;<i>z</i>
&minus; &alpha;&nabla;&sup2;<i>T</i> = <i>S</i>(<b>x</b>) + (Q/V)(<i>T</i><sub>in</sub> &minus; <i>T</i>)
</div>
<p>The energy balance has the people's sensible heat as its source and one sink: the room-scale
exchange with the incoming air, at the air-change rate <i>Q</i>/<i>V</i> that the window speeds
measure. The inlet temperature <i>T</i><sub>in</sub> is the flow-weighted window probe. A sealed room
has <i>Q</i> = 0 and loses nothing by ventilation.</p>

<p>The window itself also carries the measured temperature as an inlet condition, gated by the
window speed exactly like the co2. The moisture balance is the one family 08 documents.</p>
"""
    return block


def function_cards(path: Path) -> list[tuple[str, str]]:
    """(signature, first docstring paragraph) for every public function in one file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cards: list[tuple[str, str]] = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name.startswith("_"):
            continue
        doc = ast.get_docstring(node) or ""
        first = doc.strip().split("\n\n")[0] if doc else "No docstring."
        cards.append((f"{node.name}({ast.unparse(node.args)})", re.sub(r"\s+", " ", first)))
    return cards


def table(caption: str, headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    head = "".join(f"<th>{cell}</th>" for cell in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return (
        f"<table><caption>{caption}</caption>"
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
    )


def render(family: Family) -> str:
    trainer = REPO_ROOT / family.trainer
    cards = function_cards(trainer)
    nav = "".join(f'<a href="#{anchor}">{label}</a>' for anchor, label in SECTIONS)
    losses = "".join(f"<tr><td><b>{name}</b></td><td>{meaning}</td></tr>" for name, meaning in family.losses)
    boundaries = "".join(
        f"<tr><td><b>{surface}</b></td><td>{condition}</td></tr>" for surface, condition in family.boundaries
    )
    notes = "".join(f"<li>{note}</li>" for note in family.notes)
    card_markup = "".join(
        f'<div class="fn"><h4>{html.escape(sig)}</h4><p>{does}</p></div>' for sig, does in cards
    )
    inference = (
        f"<p>The inference script is <code>{family.inference}</code>.</p>"
        if family.inference
        else "<p>This family has no inference script of its own.</p>"
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{family.title}</title>
<style>{CSS}</style>
</head>
<body>
<div class="wrap">
<nav>
<div class="brand">Family {family.number}</div>
{nav}
</nav>
<main>

<h1>{family.title}</h1>
<p class="sub">{family.summary}</p>

<h2 id="terms">Terms</h2>
{table("The words this document uses", ("Term", "Meaning"), list(TERMS))}

<h2 id="overview">1. What the trainer trains</h2>
<p>The trainer is <code>{family.trainer}</code>. The configuration is
<code>{family.config}</code>. {inference} Each run writes a checkpoint into
{family.output_dir}.</p>
<div class="pipe"><span>measured inputs</span><b>&rarr;</b><span>network</span><b>&rarr;</b>
<span>predicted fields</span><b>&rarr;</b><span>loss terms</span><b>&rarr;</b>
<span>one optimiser step</span></div>

<h2 id="contract">2. Inputs and outputs</h2>
<p>{family.inputs}</p>
<p>The network predicts {family.outputs}</p>
<p>{family.horizon}</p>

<h2 id="equations">3. Equations</h2>
{equation_block(family.equations)}

<h2 id="boundaries">4. Boundary and initial conditions</h2>
{table("One condition for each surface", ("Surface", "Condition"), list(family.boundaries))}

<h2 id="loss">5. Loss terms</h2>
<p>Each term is the mean of a squared residual over its batch of points. The trainer multiplies each
term by its weight and adds the results into one number.</p>
{table("The terms of the objective", ("Term", "What it measures"), list(family.losses))}

<h2 id="iteration">6. One iteration</h2>
<ol>
<li>Draw a batch of interior points, wall points, opening points and initial-condition points.</li>
<li>Build the input row of each point. Apply the recorded input scaling.</li>
<li>Evaluate the network. Differentiate the outputs for the physics residuals.</li>
<li>Form each loss term, apply its weight and sum.</li>
<li>Back-propagate, step the optimiser, advance the iteration counter.</li>
<li>Every <code>snapshot_every</code> iterations, write a numbered checkpoint and a snapshot.</li>
</ol>

<h2 id="functions">7. Function reference</h2>
<p>These functions are in {family.trainer}. The list comes from the module itself, so a renamed function
cannot leave a stale card behind.</p>
{card_markup}

<h2 id="checkpoint">8. Checkpoint contents</h2>
<p>A checkpoint holds <code>iteration</code>, <code>model_state_dict</code>,
<code>optimizer_state_dict</code>, <code>scheduler_state_dict</code> and the metadata keys beside them
at the top level. The metadata carries the architecture, the input and output layouts, the room bounds,
the probe positions and the training ranges. A consumer reads the names, never an index.</p>

<h2 id="limits">9. Limits</h2>
<ul>
<li>The model answers only inside the ranges recorded in the checkpoint. Outside them it extrapolates.</li>
<li>The field is a smooth approximation. A cell wider than a boundary layer cannot show that layer.</li>
<li>The physics residual measures the equations. It does not measure the real air.</li>
{notes}
</ul>

</main>
</div>
</body>
</html>
"""


class Balanced(HTMLParser):
    VOID = {"meta", "br", "img", "hr", "input", "link"}

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.bad: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if self.stack and self.stack[-1] == tag:
            self.stack.pop()
        elif tag in self.stack:
            self.bad.append(tag)


def main() -> None:
    written = 0
    for family in FAMILIES:
        page = render(family)
        parser = Balanced()
        parser.feed(page)
        assert not parser.stack and not parser.bad, (family.slug, parser.stack, parser.bad)
        assert "Simplified Technical English" not in page
        assert "technical English" not in page
        assert page.count("<table") == page.count("</table>")
        cards = page.count('class="fn"')
        expected = len(function_cards(REPO_ROOT / family.trainer))
        assert cards == expected, (family.slug, cards, expected)
        target = DOCS / f"{family.number}-{family.slug}.html"
        target.write_text(page, encoding="utf-8")
        print(f"wrote {target.relative_to(REPO_ROOT)} ({len(page)} bytes, {cards} function cards)")
        written += 1
    assert written == 9, written
    print(f"ok: {written} pages, tags balanced, no style note")


if __name__ == "__main__":
    main()
