"""Build self-contained HTML pages for the three current digital-twin models.

Run from the repository root:

    uv run python docs/build_model_docs.py

Each page is standalone (inline CSS, no external asset), in the same style as the parked family
pages in training/old_protocols/docs/. The protocol and equation text summarises
training/{rans_train,train_rans_temperature,train_scalars_pinn}.py and docs/RANS_MODEL_SUMMARY.md.
When a trainer changes, edit its entry in MODEL_PAGES and rerun: tests/test_model_docs.py fails
until the committed pages match.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path

DOCS = Path(__file__).resolve().parent
DEFAULT_OUTPUT = DOCS

CSS = """
:root{--ink:#16202b;--muted:#55636f;--line:#dde4eb;--bg:#fff;--panel:#f5f8fa;--accent:#0f6b62;
--accent-soft:#e7f3f1;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;}
*{box-sizing:border-box}
body{margin:0 auto;max-width:960px;padding:30px 26px 90px;background:var(--bg);color:var(--ink);
font:15.5px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
h1{font-size:28px;line-height:1.22;margin:0 0 8px}
.sub{color:var(--muted);font-size:14.5px;margin:0 0 22px}
h2{font-size:20px;margin:36px 0 8px;padding-top:8px;border-top:1px solid var(--line)}
h3{font-size:15.5px;margin:22px 0 6px}
code{font-family:var(--mono);font-size:.87em;background:var(--panel);border:1px solid var(--line);
border-radius:4px;padding:1px 4px}
table{border-collapse:collapse;width:100%;margin:12px 0;font-size:13.6px}
th,td{text-align:left;vertical-align:top;padding:6px 9px;border-bottom:1px solid var(--line)}
th{font-weight:600;color:var(--muted);font-size:11.5px;text-transform:uppercase;letter-spacing:.05em}
.eq{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:13px 16px;
margin:12px 0;font-family:"Iowan Old Style",Georgia,serif;font-size:15.5px;line-height:1.9;
overflow-x:auto}
.eq .tag{display:block;font-family:var(--mono);font-size:11px;color:var(--muted);
letter-spacing:.04em;text-transform:uppercase;margin-bottom:2px}
.note{border-left:3px solid var(--accent);background:var(--accent-soft);padding:9px 13px;
border-radius:0 6px 6px 0;margin:12px 0;font-size:14px}
a{color:var(--accent)}
"""

TWIN_STATUS = (
    "<b>The twin does not serve this family.</b> <code>dt_models.model_type</code> has no kind for "
    "it, the checkpoint carries no <code>model_config</code>/<code>input_layout</code>/"
    "<code>output_layout</code>, and it is not a <code>weights_only</code> payload, so an upload "
    "on the Models page is refused. The served kinds today are <code>openings</code>, "
    "<code>openings_ventilation</code>, <code>openings_ventilation_time_induced</code> and "
    "<code>decoupled_openings</code>."
)


@dataclass(frozen=True)
class Command:
    line: str
    does: str


@dataclass(frozen=True)
class Equation:
    tag: str
    body: str


@dataclass(frozen=True)
class ModelPage:
    slug: str
    title: str
    subtitle: str
    overview: str
    commands: tuple[Command, ...]
    inputs: str
    outputs: str
    checkpoint: str
    equations: tuple[Equation, ...]
    symbols: tuple[tuple[str, str], ...]
    conditions: tuple[tuple[str, str], ...]
    limits: tuple[str, ...]


MODEL_PAGES: tuple[ModelPage, ...] = (
    ModelPage(
        slug="rans-flow",
        title="Airflow RANS model",
        subtitle=(
            "training/rans_train.py &mdash; 3D incompressible RANS airflow in one room, six "
            "window opening fractions to (u, v, w, p). Data-free."
        ),
        overview=(
            "<p>One Fourier-lifted MLP maps a point in the room, the local time and six window "
            "opening fractions to the velocity and pressure fields. Velocity is zero on every "
            "wall by construction (a mask, not a penalty): the no-slip condition is built into "
            "the forward pass. Training uses only the STL geometry and the opening fractions; "
            "the audit measures internal consistency, not agreement with measured air.</p>"
        ),
        commands=(
            Command(
                "uv run python training/rans_train.py --dry-run",
                "Geometry, distance grid, mask and the setup figure; no training.",
            ),
            Command(
                "uv run python training/rans_train.py --smoke",
                "10 iterations per stage on a 96x64x32 grid (cheap contract check, minutes).",
            ),
            Command(
                "uv run python training/rans_train.py --tag baseline",
                "The real schedule: four stages, 32 000 iterations (hours).",
            ),
            Command(
                "uv run python training/rans_train.py --resume "
                "outputs/<date>/<tag>/model_latest.pth",
                "Continue the checkpoint's own stage exactly (optimiser, balancer, frozen IC).",
            ),
            Command(
                "uv run python training/rans_train.py --warm-start "
                "outputs/<date>/<tag>/model_final.pth",
                "New run from stage 1 seeded by another checkpoint's weights.",
            ),
        ),
        inputs=(
            "<code>[x&#771;, y&#771;, z&#771;, &tau;, &mu;<sub>1</sub> &hellip; "
            "&mu;<sub>6</sub>]</code> &mdash; 10 dimensionless columns: room coordinates scaled "
            "by <code>L_ref = 7.7359 m</code>, local time <code>&tau; &isin; [0, 1]</code> "
            "inside the current time window, and the six window opening fractions in "
            "<code>[0, 1]</code>."
        ),
        outputs=(
            "<code>[u&#771;, v&#771;, w&#771;, p&#771;]</code> &mdash; velocity (multiplied by "
            "the wall mask) and pressure. Physical units: <code>u = U_ref u&#771;</code>, "
            "<code>p = &rho; U_ref&sup2; p&#771;</code>, <code>U_ref = 12.5101 m/s</code>, "
            "<code>&rho; = 1.204 kg/m&sup3;</code>."
        ),
        checkpoint=(
            "Written by <code>save_checkpoint</code>, key <code>model_arch</code> = "
            "<code>fourier_mlp_v3</code>. Keys: <code>model</code> (state dict), "
            "<code>model_arch</code>, <code>model_shape</code> (n_f, width, layers, "
            "in_features), <code>mask</code> (distance volume, origin, spacing, dims, "
            "delta_wall, sealed panes), <code>config</code> (the whole RunConfig), "
            "<code>scales</code> (centre, l_ref, u_ref, re_0, u_max, window_edges, d_tau, "
            "h_room, delta_wall, delta_frame), <code>stage_index</code>, "
            "<code>stage_step</code>, <code>iteration</code>, <code>previous_state</code>, "
            "<code>optimiser</code>, <code>balancer_weights</code>, <code>history</code>. It is "
            "a resume file, not a serving file."
        ),
        equations=(
            Equation(
                "1 &middot; continuity",
                "&nabla;&#771;&middot;u&#771; = &part;u&#771;<sub>j</sub>/&part;"
                "x&#771;<sub>j</sub> = 0",
            ),
            Equation(
                "2 &middot; momentum (i = x, y, z; first term in transient windows only)",
                "(1/&Delta;&tau;) &part;u&#771;<sub>i</sub>/&part;&tau; + "
                "u&#771;<sub>j</sub> &part;u&#771;<sub>i</sub>/&part;x&#771;<sub>j</sub> + "
                "&frac12; u&#771;<sub>i</sub> &part;u&#771;<sub>j</sub>/&part;"
                "x&#771;<sub>j</sub> + &part;p&#771;/&part;x&#771;<sub>i</sub> &minus; 2 "
                "(&part;&nu;&#771;<sub>eff</sub>/&part;x&#771;<sub>j</sub>) "
                "S&#771;<sub>ij</sub> &minus; &nu;&#771;<sub>eff</sub> "
                "(&part;&sup2;u&#771;<sub>i</sub>/&part;x&#771;<sub>j</sub>&sup2; + "
                "&part;/&part;x&#771;<sub>i</sub> (&part;u&#771;<sub>j</sub>/&part;"
                "x&#771;<sub>j</sub>)) = 0",
            ),
            Equation(
                "3 &middot; strain and eddy viscosity",
                "S&#771;<sub>ij</sub> = &frac12; (&part;u&#771;<sub>i</sub>/&part;"
                "x&#771;<sub>j</sub> + &part;u&#771;<sub>j</sub>/&part;x&#771;<sub>i</sub>)<br>"
                "&nu;&#771;<sub>eff</sub> = 1/Re<sub>0</sub> + &nu;&#771;<sub>t</sub>, "
                "&nu;&#771;<sub>t</sub> = 0.03874 |u&#771;|<sub>&epsilon;</sub> "
                "l<sub>m</sub> / L_ref, l<sub>m</sub> = (H/10) tanh(0.41 d<sub>wall</sub> / "
                "(H/10)), H = 3.136 m, &epsilon; = 1e-3",
            ),
            Equation(
                "4 &middot; hard wall mask and quiescent gate (inside the forward pass)",
                "u&#771; = &psi;(&mu;) &#8467;(x) &middot; raw_uvw; "
                "&#8467;(x) = tanh(d<sub>wall</sub> / 0.12 m); "
                "&psi;(&mu;) = tanh(&Sigma;<sub>k</sub> &mu;<sub>k</sub> / 0.02)",
            ),
            Equation(
                "5 &middot; window inlet (Dirichlet, normal to the aperture)",
                "u&#771;<sub>win</sub> = (u_max/U_ref) &mu;<sub>k</sub> frame(x) ramp(&tau;) "
                "n<sub>in</sub>; frame(x) = tanh(d<sub>edge</sub> / 0.05 m); "
                "ramp(&tau;) = tanh(5&tau;) in window 1, 1 in windows 2-3 and steady",
            ),
            Equation(
                "6 &middot; time windows and local time",
                "&Delta;&tau; = (t<sub>hi</sub> &minus; t<sub>lo</sub>) U_ref / L_ref; "
                "windows [0, 15], [15, 75], [75, 300] s &rarr; &Delta;&tau; = 24.26, 97.03, "
                "363.86; steady stage has no transient term",
            ),
        ),
        symbols=(
            (
                "x&#771;, y&#771;, z&#771;",
                (
                    "Point in the room: metres from the box centre divided by <code>L_ref</code> "
                    "(dimensionless)."
                ),
            ),
            (
                "&tau;",
                (
                    "Local time inside the current time window: 0 at its start, 1 at its end "
                    "(dimensionless)."
                ),
            ),
            (
                "&mu;<sub>k</sub>",
                (
                    "Opening fraction of window <i>k</i> (k = 1 &hellip; 6): 0 is shut, 1 fully open. "
                    "The six opening fractions are the only scenario inputs."
                ),
            ),
            (
                "u&#771;, v&#771;, w&#771;",
                (
                    "Velocity components divided by <code>U_ref</code>; physical "
                    "<code>u = U_ref &middot; u&#771;</code> in m/s. Zero on walls by the mask."
                ),
            ),
            (
                "p&#771;",
                (
                    "Pressure divided by <code>&rho; U_ref&sup2;</code>; physical "
                    "<code>p = &rho; U_ref&sup2; &middot; p&#771;</code> in Pa. Not masked."
                ),
            ),
            (
                "L_ref",
                "7.7359 m, half the long dimension of the room; the length scale.",
            ),
            (
                "U_ref",
                (
                    "12.5101 m/s, reference speed <code>u_max &middot; A_inlet / A_door</code>: the "
                    "same air leaves the doors as enters the windows."
                ),
            ),
            (
                "u_max",
                (
                    "5.0 m/s, the highest mean speed one window may carry at &mu; = 1, before the "
                    "frame taper."
                ),
            ),
            (
                "Re_0",
                (
                    "6.41e6, Reynolds number <code>U_ref &middot; L_ref / &nu;</code> with "
                    "<code>&nu; = 1.51e-5 m&sup2;/s</code>."
                ),
            ),
            (
                "&nu;",
                "1.51e-5 m&sup2;/s, laminar kinematic viscosity of air at 20 &deg;C.",
            ),
            (
                "&nu;&#771;<sub>t</sub>",
                (
                    "Dimensionless eddy viscosity of the mixing-length closure; physical "
                    "<code>&nu;<sub>t</sub> = &nu;&#771;<sub>t</sub> &middot; U_ref &middot; "
                    "L_ref</code> in m&sup2;/s."
                ),
            ),
            (
                "&nu;&#771;<sub>eff</sub>",
                (
                    "<code>1/Re_0 + &nu;&#771;<sub>t</sub></code>, the total dimensionless viscosity "
                    "in the momentum stress."
                ),
            ),
            (
                "S&#771;<sub>ij</sub>",
                (
                    "Strain-rate tensor "
                    "<code>&frac12; (&part;u&#771;<sub>i</sub>/&part;x&#771;<sub>j</sub> + "
                    "&part;u&#771;<sub>j</sub>/&part;x&#771;<sub>i</sub>)</code>."
                ),
            ),
            (
                "d<sub>wall</sub>",
                (
                    "Metres from the point to the nearest wall or sealed pane, interpolated from the "
                    "distance grid."
                ),
            ),
            (
                "&delta;<sub>wall</sub>",
                "0.12 m, thickness of the hard no-slip layer.",
            ),
            (
                "&#8467;(x)",
                (
                    "Wall mask <code>tanh(d<sub>wall</sub> / &delta;<sub>wall</sub>)</code>: 0 on "
                    "the wall, &rarr; 1 in the core."
                ),
            ),
            (
                "&psi;(&mu;)",
                (
                    "Quiescent gate <code>tanh(&Sigma;<sub>k</sub> &mu;<sub>k</sub> / 0.02)</code>: "
                    "exactly 0 when all six windows are shut."
                ),
            ),
            (
                "d<sub>edge</sub>",
                "In-plane metres from the point to the nearest edge of its window aperture.",
            ),
            (
                "&delta;<sub>frame</sub>",
                "0.05 m, frame taper length.",
            ),
            (
                "frame(x)",
                (
                    "<code>tanh(d<sub>edge</sub> / &delta;<sub>frame</sub>)</code>: 1 in the open "
                    "core, 0 on the sash."
                ),
            ),
            (
                "ramp(&tau;)",
                (
                    "<code>tanh(5&tau;)</code> in window 1 (start from rest), 1 in windows 2-3 and "
                    "the steady stage."
                ),
            ),
            (
                "n<sub>in</sub>",
                "Unit vector normal to the window aperture, pointing into the room.",
            ),
            (
                "H",
                (
                    "3.136 m, room height; the mixing length <code>l<sub>m</sub></code> saturates at "
                    "<code>H/10</code>."
                ),
            ),
            (
                "&kappa;",
                "0.41, von K&aacute;rm&aacute;n constant.",
            ),
            (
                "&epsilon;",
                (
                    "1e-3, floor in <code>|u&#771;|<sub>&epsilon;</sub> = sqrt(|u&#771;|&sup2; + "
                    "&epsilon;&sup2;)</code> so the closure is differentiable at zero speed."
                ),
            ),
            (
                "&Delta;&tau;",
                (
                    "Convective length of a window, <code>(t<sub>hi</sub> &minus; "
                    "t<sub>lo</sub>) &middot; U_ref / L_ref</code>: 24.26, 97.03, 363.86 for the "
                    "windows [0, 15], [15, 75], [75, 300] s."
                ),
            ),
            (
                "t<sub>lo</sub>, t<sub>hi</sub>",
                "Start and end of a time window in seconds: 0, 15, 75, 300.",
            ),
            (
                "&rho;",
                "1.204 kg/m&sup3;, air density; used only to export Pa.",
            ),
            (
                "q<sub>in</sub>, q<sub>ref</sub>",
                (
                    "Imposed dimensionless window inflow, and the plug inflow with every window "
                    "fully open; normalisers of the flux terms (flux, slab_flux, door_flux)."
                ),
            ),
        ),
        conditions=(
            (
                "walls and sealed panes",
                (
                    "u&#771; = 0 by the mask &#8467;(x); the two sealed panes also carry an "
                    "explicit &ldquo;sealed&rdquo; loss term."
                ),
            ),
            (
                "six windows (y = 8.836 m)",
                "Dirichlet inflow along n<sub>in</sub> at the speed above; tangential target 0.",
            ),
            (
                "two doors (y = 0.095 m)",
                (
                    "p&#771; = 0 and &part;u&#771;<sub>i</sub>/&part;n<sub>out</sub> = 0 (the "
                    "gradient row scaled 0.05)."
                ),
            ),
            (
                "inlet mass balance",
                (
                    "q<sub>in</sub> = imposed window inflow; six interior y planes and the door "
                    "throat must carry the same q<sub>in</sub> (terms flux, slab_flux, door_flux)."
                ),
            ),
            (
                "initial condition (windows 2, 3)",
                (
                    "field at &tau; = 0 equals the frozen field at &tau; = 1 of the previous "
                    "window; window 1 starts from zero."
                ),
            ),
        ),
        limits=(
            "Data-free: the audit checks continuity, flux and wall asymptotics, not the real air.",
            "Inputs outside &mu; &isin; [0, 1] are extrapolation.",
            (
                "A boundary layer thinner than a grid cell (192x128x64, cell &asymp; 8 cm) is not "
                "representable; the wall layer is a modelled ramp, not a resolved layer."
            ),
            (
                "The quiescent gate makes the all-closed case exactly zero flow; a barely open "
                "window is still a full flow problem."
            ),
        ),
    ),
    ModelPage(
        slug="rans-thermal",
        title="Thermal RANS model",
        subtitle=(
            "training/train_rans_temperature.py &mdash; 3D RANS airflow and temperature in one "
            "room, six window opening fractions and the inlet and room temperatures to "
            "(u, v, w, p, &theta;). Data-free."
        ),
        overview=(
            "<p>One Fourier-lifted MLP maps a point in the room, the local time, six window "
            "opening fractions and the inlet and room temperatures to the velocity, pressure and "
            "temperature fields. Velocity is zero on every wall by construction (a mask inside "
            "the forward pass, not a penalty) and exactly zero when every window is shut (a gate "
            "on the opening fractions). The temperature head is a bounded sigmoid, and the "
            "temperature field feeds back into the vertical momentum through the Richardson "
            "number (buoyancy). Training uses only the STL geometry and the sampled conditions: "
            "no measured data enters the loss, and the audit measures internal physical "
            "consistency.</p>"
        ),
        commands=(
            Command(
                "uv run python training/train_rans_temperature.py --dry-run",
                "Geometry, mask and setup figure; no training.",
            ),
            Command(
                "uv run python training/train_rans_temperature.py --smoke",
                "10 iterations per stage on a 96x64x32 grid.",
            ),
            Command(
                "uv run python training/train_rans_temperature.py --tag thermal",
                "The thermal schedule (4 stages, 20 000 iterations in the shipped config).",
            ),
            Command(
                "uv run python training/train_rans_temperature.py --resume "
                "outputs/<date>/<tag>/model_latest.pth",
                "Continue exactly; the architecture string is checked first.",
            ),
            Command(
                "uv run python training/train_rans_temperature.py --warm-start "
                "outputs/<date>/rans_ns/model_final.pth",
                "Seed the trunk from an airflow checkpoint (fourier_mlp_v3 accepted for warm "
                "start only); fresh optimiser, stage 1.",
            ),
        ),
        inputs=(
            "<code>[x&#771;, y&#771;, z&#771;, &tau;, &mu;<sub>1</sub> &hellip; "
            "&mu;<sub>6</sub>, &theta;<sub>in</sub>, &theta;<sub>room</sub>]</code> &mdash; 12 "
            "dimensionless columns: room coordinates scaled by <code>L_ref = 7.7359 m</code>, "
            "local time <code>&tau; &isin; [0, 1]</code> inside the current time window, the "
            "six window opening fractions in <code>[0, 1]</code>, and the inlet and room "
            "temperatures as <code>&theta; = (T &minus; 10 &deg;C)/30 &deg;C</code> (20 &deg;C "
            "is 1/3, 40 &deg;C is 1)."
        ),
        outputs=(
            "<code>[u&#771;, v&#771;, w&#771;, p&#771;, &theta;]</code> &mdash; velocity "
            "(multiplied by the wall mask and the quiescent gate), pressure, and temperature "
            "from the bounded head. Physical units: <code>u = U_ref u&#771;</code> "
            "(<code>U_ref = 12.5101 m/s</code>), <code>p = &rho; U_ref&sup2; p&#771;</code> "
            "(<code>&rho; = 1.204 kg/m&sup3;</code>), <code>T = 10 &deg;C + 30 &deg;C "
            "&middot; &theta;</code>."
        ),
        checkpoint=(
            "Written by <code>save_checkpoint</code>, key <code>model_arch</code> = "
            "<code>fourier_mlp_v5_thermal_branch</code>. Keys: <code>model</code> (state dict), "
            "<code>model_arch</code>, <code>model_shape</code> (<code>n_f</code>, "
            "<code>width</code>, <code>layers</code>, <code>in_features</code> = 12, "
            "<code>out_features</code> = 5), <code>mask</code> (distance volume, origin, "
            "spacing, dims, delta_wall, sealed_low, sealed_high), <code>config</code> (the "
            "whole RunConfig: u_max, nu, t_min, t_max, t_ref_kelvin, gravity, pr_laminar, "
            "pr_turbulent, window_edges, grid_dims, network sizes, stage lengths, floors, "
            "seed, tag), <code>scales</code> (centre, l_ref, u_ref, re_0, u_max, window_edges, "
            "d_tau, h_room, delta_wall, delta_frame, t_min, t_span, ri_0, pr_laminar, "
            "pr_turbulent), <code>stage_index</code>, <code>stage_step</code>, "
            "<code>iteration</code>, <code>previous_state</code> (the frozen field at the end "
            "of the previous window), <code>optimiser</code>, <code>balancer_weights</code>, "
            "<code>history</code>. It is a resume file, not a serving file."
        ),
        equations=(
            Equation(
                "1 &middot; continuity",
                "&nabla;&#771;&middot;u&#771; = &part;u&#771;<sub>j</sub>/&part;"
                "x&#771;<sub>j</sub> = 0",
            ),
            Equation(
                "2 &middot; momentum (i = x, y, z; transient term in windows 1-3 only, "
                "buoyancy in z only)",
                "(1/&Delta;&tau;) &part;u&#771;<sub>i</sub>/&part;&tau; + "
                "u&#771;<sub>j</sub> &part;u&#771;<sub>i</sub>/&part;x&#771;<sub>j</sub> + "
                "&frac12; u&#771;<sub>i</sub> &part;u&#771;<sub>j</sub>/&part;"
                "x&#771;<sub>j</sub> + &part;p&#771;/&part;x&#771;<sub>i</sub> &minus; 2 "
                "(&part;&nu;&#771;<sub>eff</sub>/&part;x&#771;<sub>j</sub>) "
                "S&#771;<sub>ij</sub> &minus; &nu;&#771;<sub>eff</sub> "
                "(&part;&sup2;u&#771;<sub>i</sub>/&part;x&#771;<sub>j</sub>&sup2; + "
                "&part;/&part;x&#771;<sub>i</sub> (&part;u&#771;<sub>j</sub>/&part;"
                "x&#771;<sub>j</sub>)) &minus; Ri<sub>0</sub> (&theta; &minus; "
                "&theta;<sub>room</sub>) &delta;<sub>iz</sub> = 0",
            ),
            Equation(
                "3 &middot; strain and eddy viscosity",
                "S&#771;<sub>ij</sub> = &frac12; (&part;u&#771;<sub>i</sub>/&part;"
                "x&#771;<sub>j</sub> + &part;u&#771;<sub>j</sub>/&part;x&#771;<sub>i</sub>)"
                "<br>&nu;&#771;<sub>eff</sub> = 1/Re<sub>0</sub> + &nu;&#771;<sub>t</sub>, "
                "&nu;&#771;<sub>t</sub> = 0.03874 |u&#771;|<sub>&epsilon;</sub> "
                "l<sub>m</sub> / L_ref, l<sub>m</sub> = (H/10) tanh(0.41 d<sub>wall</sub> / "
                "(H/10)), H = 3.136 m, &epsilon; = 1e-3",
            ),
            Equation(
                "4 &middot; hard wall mask and quiescent gate (inside the forward pass)",
                "u&#771; = &psi;(&mu;) &#8467;(x) &middot; raw_uvw; "
                "&#8467;(x) = tanh(d<sub>wall</sub> / 0.12 m); "
                "&psi;(&mu;) = tanh(&Sigma;<sub>k</sub> &mu;<sub>k</sub> / 0.02); "
                "p&#771; is not masked",
            ),
            Equation(
                "5 &middot; energy (temperature transport)",
                "&part;&theta;/&part;&tau; / &Delta;&tau; + u&#771;<sub>j</sub> "
                "&part;&theta;/&part;x&#771;<sub>j</sub> + &frac12; (&theta; &minus; "
                "&theta;<sub>room</sub>) &part;u&#771;<sub>j</sub>/&part;x&#771;<sub>j</sub> "
                "&minus; (&part;&alpha;&#771;<sub>eff</sub>/&part;x&#771;<sub>j</sub>) "
                "&part;&theta;/&part;x&#771;<sub>j</sub> &minus; &alpha;&#771;<sub>eff</sub> "
                "&part;&sup2;&theta;/&part;x&#771;<sub>j</sub>&sup2; = 0",
            ),
            Equation(
                "6 &middot; thermal diffusivity",
                "&alpha;&#771;<sub>eff</sub> = &alpha;&#771;<sub>lam</sub> + "
                "&nu;&#771;<sub>t</sub>/Pr<sub>turb</sub>, "
                "&alpha;&#771;<sub>lam</sub> = &nu;&#771;<sub>lam</sub>/Pr<sub>lam</sub>, "
                "Pr<sub>lam</sub> = 0.71, Pr<sub>turb</sub> = 0.85",
            ),
            Equation(
                "7 &middot; window inlet velocity (Dirichlet, normal to the aperture)",
                "u&#771;<sub>win</sub> = (u_max/U_ref) &mu;<sub>k</sub> frame(x) ramp(&tau;) "
                "n<sub>in</sub>; frame(x) = tanh(d<sub>edge</sub> / 0.05 m); "
                "ramp(&tau;) = tanh(5&tau;) in window 1, 1 in windows 2-3 and steady",
            ),
            Equation(
                "8 &middot; window inlet temperature (self-switching blend)",
                "&theta;<sub>win</sub> = &gamma;<sub>k</sub> &theta;<sub>in</sub> + "
                "(1 &minus; &gamma;<sub>k</sub>) &theta;<sub>room</sub>, "
                "&gamma;<sub>k</sub> = tanh(drive &middot; ramp(&tau;)/0.02) frame(x); the "
                "same frame taper gives &gamma;<sub>k</sub> = 0 on the sash and when shut",
            ),
            Equation(
                "9 &middot; bounded temperature head",
                "&theta; = 0.05 + 1.10 &middot; sigmoid(logit) &isin; (&minus;0.05, 1.05); "
                "the head reads the first hidden layer and the nine parameter columns, so a "
                "warm-started trunk begins at &theta; = &theta;<sub>room</sub>",
            ),
            Equation(
                "10 &middot; buoyancy number and time windows",
                "Ri<sub>0</sub> = g &beta; &Delta;T L_ref / U_ref&sup2; (shipped value "
                "0.0488); &Delta;&tau; = (t<sub>hi</sub> &minus; t<sub>lo</sub>) U_ref / "
                "L_ref; windows [0, 15], [15, 75], [75, 300] s &rarr; &Delta;&tau; = 24.26, "
                "97.03, 363.86; the steady stage has no transient term",
            ),
        ),
        symbols=(
            (
                "x&#771;, y&#771;, z&#771;",
                (
                    "Point in the room: metres from the box centre divided by <code>L_ref</code> "
                    "(dimensionless)."
                ),
            ),
            (
                "&tau;",
                (
                    "Local time inside the current time window: 0 at its start, 1 at its end "
                    "(dimensionless)."
                ),
            ),
            (
                "&mu;<sub>k</sub>",
                (
                    "Opening fraction of window <i>k</i> (k = 1 &hellip; 6): 0 is shut, 1 fully open. "
                    "The six opening fractions are the only scenario inputs."
                ),
            ),
            (
                "u&#771;, v&#771;, w&#771;",
                (
                    "Velocity components divided by <code>U_ref</code>; physical "
                    "<code>u = U_ref &middot; u&#771;</code> in m/s. Zero on walls by the mask."
                ),
            ),
            (
                "p&#771;",
                (
                    "Pressure divided by <code>&rho; U_ref&sup2;</code>; physical "
                    "<code>p = &rho; U_ref&sup2; &middot; p&#771;</code> in Pa. Not masked."
                ),
            ),
            (
                "L_ref",
                "7.7359 m, half the long dimension of the room; the length scale.",
            ),
            (
                "U_ref",
                (
                    "12.5101 m/s, reference speed <code>u_max &middot; A_inlet / A_door</code>: the "
                    "same air leaves the doors as enters the windows."
                ),
            ),
            (
                "u_max",
                (
                    "5.0 m/s, the highest mean speed one window may carry at &mu; = 1, before the "
                    "frame taper."
                ),
            ),
            (
                "Re_0",
                (
                    "6.41e6, Reynolds number <code>U_ref &middot; L_ref / &nu;</code> with "
                    "<code>&nu; = 1.51e-5 m&sup2;/s</code>."
                ),
            ),
            (
                "&nu;",
                "1.51e-5 m&sup2;/s, laminar kinematic viscosity of air at 20 &deg;C.",
            ),
            (
                "&nu;&#771;<sub>t</sub>",
                (
                    "Dimensionless eddy viscosity of the mixing-length closure; physical "
                    "<code>&nu;<sub>t</sub> = &nu;&#771;<sub>t</sub> &middot; U_ref &middot; "
                    "L_ref</code> in m&sup2;/s."
                ),
            ),
            (
                "&nu;&#771;<sub>eff</sub>",
                (
                    "<code>1/Re_0 + &nu;&#771;<sub>t</sub></code>, the total dimensionless viscosity "
                    "in the momentum stress."
                ),
            ),
            (
                "S&#771;<sub>ij</sub>",
                (
                    "Strain-rate tensor "
                    "<code>&frac12; (&part;u&#771;<sub>i</sub>/&part;x&#771;<sub>j</sub> + "
                    "&part;u&#771;<sub>j</sub>/&part;x&#771;<sub>i</sub>)</code>."
                ),
            ),
            (
                "d<sub>wall</sub>",
                (
                    "Metres from the point to the nearest wall or sealed pane, interpolated from the "
                    "distance grid."
                ),
            ),
            (
                "&delta;<sub>wall</sub>",
                "0.12 m, thickness of the hard no-slip layer.",
            ),
            (
                "&#8467;(x)",
                (
                    "Wall mask <code>tanh(d<sub>wall</sub> / &delta;<sub>wall</sub>)</code>: 0 on "
                    "the wall, &rarr; 1 in the core."
                ),
            ),
            (
                "&psi;(&mu;)",
                (
                    "Quiescent gate <code>tanh(&Sigma;<sub>k</sub> &mu;<sub>k</sub> / 0.02)</code>: "
                    "exactly 0 when all six windows are shut."
                ),
            ),
            (
                "d<sub>edge</sub>",
                "In-plane metres from the point to the nearest edge of its window aperture.",
            ),
            (
                "&delta;<sub>frame</sub>",
                "0.05 m, frame taper length.",
            ),
            (
                "frame(x)",
                (
                    "<code>tanh(d<sub>edge</sub> / &delta;<sub>frame</sub>)</code>: 1 in the open "
                    "core, 0 on the sash."
                ),
            ),
            (
                "ramp(&tau;)",
                (
                    "<code>tanh(5&tau;)</code> in window 1 (start from rest), 1 in windows 2-3 and "
                    "the steady stage."
                ),
            ),
            (
                "n<sub>in</sub>",
                "Unit vector normal to the window aperture, pointing into the room.",
            ),
            (
                "H",
                (
                    "3.136 m, room height; the mixing length <code>l<sub>m</sub></code> saturates at "
                    "<code>H/10</code>."
                ),
            ),
            (
                "&kappa;",
                "0.41, von K&aacute;rm&aacute;n constant.",
            ),
            (
                "&epsilon;",
                (
                    "1e-3, floor in <code>|u&#771;|<sub>&epsilon;</sub> = sqrt(|u&#771;|&sup2; + "
                    "&epsilon;&sup2;)</code> so the closure is differentiable at zero speed."
                ),
            ),
            (
                "&Delta;&tau;",
                (
                    "Convective length of a window, <code>(t<sub>hi</sub> &minus; "
                    "t<sub>lo</sub>) &middot; U_ref / L_ref</code>: 24.26, 97.03, 363.86 for the "
                    "windows [0, 15], [15, 75], [75, 300] s."
                ),
            ),
            (
                "t<sub>lo</sub>, t<sub>hi</sub>",
                "Start and end of a time window in seconds: 0, 15, 75, 300.",
            ),
            (
                "&rho;",
                "1.204 kg/m&sup3;, air density; used only to export Pa.",
            ),
            (
                "q<sub>in</sub>, q<sub>ref</sub>",
                (
                    "Imposed dimensionless window inflow, and the plug inflow with every window "
                    "fully open; normalisers of the flux terms (flux, slab_flux, door_flux)."
                ),
            ),
            (
                "&theta;",
                (
                    "Dimensionless temperature <code>(T &minus; 10 &deg;C) / 30 &deg;C</code>: 0 is "
                    "10 &deg;C, 1 is 40 &deg;C."
                ),
            ),
            (
                "&theta;<sub>in</sub>, &theta;<sub>room</sub>",
                (
                    "Inlet-air temperature (the air entering an open window) and room baseline "
                    "temperature (the room's initial air), on the same &theta; scale."
                ),
            ),
            (
                "T",
                (
                    "Temperature in &deg;C: <code>T = 10 &deg;C + 30 &deg;C &middot; &theta;</code>, "
                    "defined on 10 to 40 &deg;C."
                ),
            ),
            (
                "&alpha;&#771;<sub>lam</sub>",
                (
                    "Dimensionless laminar thermal diffusivity "
                    "<code>&nu;&#771;<sub>lam</sub>/Pr<sub>lam</sub></code> with "
                    "<code>&nu;&#771;<sub>lam</sub> = 1/Re_0</code>."
                ),
            ),
            (
                "&alpha;&#771;<sub>eff</sub>",
                (
                    "<code>&alpha;&#771;<sub>lam</sub> + &nu;&#771;<sub>t</sub>/Pr<sub>turb</sub>"
                    "</code>, the total dimensionless thermal diffusivity in the energy equation."
                ),
            ),
            (
                "Pr<sub>lam</sub>, Pr<sub>turb</sub>",
                "0.71 and 0.85, laminar and turbulent Prandtl numbers.",
            ),
            (
                "Ri<sub>0</sub>",
                (
                    "Richardson number <code>g &beta; &Delta;T L_ref / U_ref&sup2;</code> (shipped "
                    "value 0.0488): strength of buoyancy in the z-momentum."
                ),
            ),
            (
                "g",
                "9.81 m/s&sup2;, gravitational acceleration.",
            ),
            (
                "&beta;",
                "Thermal expansion coefficient <code>1/T_ref_K</code> = 1/298.15 K.",
            ),
            (
                "&Delta;T",
                "30 &deg;C, the temperature span of &theta; (<code>t_max &minus; t_min</code>).",
            ),
            (
                "&gamma;<sub>k</sub>",
                (
                    "Opening-gated window temperature weight: "
                    "<code>tanh(&mu;<sub>k</sub> &middot; ramp(&tau;)/0.02) &middot; frame(x)</code> "
                    "&mdash; 1 in the open core, 0 on the sash or when the window is shut."
                ),
            ),
            (
                "logit",
                "The raw output of the temperature head before the sigmoid.",
            ),
            (
                "&delta; = 0.02",
                (
                    "The drive scale inside &gamma;<sub>k</sub>: the opening fraction at which the "
                    "window temperature has switched halfway to &theta;<sub>in</sub>."
                ),
            ),
        ),
        conditions=(
            (
                "walls and sealed panes",
                (
                    "u&#771; = 0 by the mask &#8467;(x); the two sealed panes also carry an "
                    "explicit &ldquo;sealed&rdquo; loss term."
                ),
            ),
            (
                "near-wall temperature band (0.04 m)",
                "&theta; = &theta;<sub>room</sub> (term walls_t).",
            ),
            (
                "six windows (y = 8.836 m)",
                (
                    "velocity: Dirichlet inflow along n<sub>in</sub> at the speed of equation 7, "
                    "tangential target 0; temperature: the blend of equation 8 (full "
                    "&theta;<sub>in</sub> in the open core, &theta;<sub>room</sub> on the sash and "
                    "when the window is shut)."
                ),
            ),
            (
                "two doors (y = 0.095 m)",
                (
                    "p&#771; = 0 and &part;u&#771;<sub>i</sub>/&part;n<sub>out</sub> = 0 (the "
                    "gradient row scaled 0.05)."
                ),
            ),
            (
                "inlet mass balance",
                (
                    "q<sub>in</sub> = imposed window inflow; six interior y planes and the door "
                    "throat must carry the same q<sub>in</sub> (terms flux, slab_flux, door_flux)."
                ),
            ),
            (
                "initial condition",
                (
                    "velocity: window 1 starts from zero, windows 2 and 3 from the frozen field at "
                    "&tau; = 1 of the previous window; temperature: window 1 starts at &theta; = "
                    "&theta;<sub>room</sub>, windows 2 and 3 from the frozen previous-window "
                    "&theta; at &tau; = 1 (term ic / ic_t over all five outputs)."
                ),
            ),
            (
                "maximum principle",
                (
                    "penalise &theta; outside [min(&theta;<sub>in</sub>, &theta;<sub>room</sub>), "
                    "max(&theta;<sub>in</sub>, &theta;<sub>room</sub>)] (term thermal_bounds)."
                ),
            ),
            (
                "isothermal rows",
                (
                    "when &theta;<sub>in</sub> = &theta;<sub>room</sub>, &theta; must stay at "
                    "&theta;<sub>room</sub> (term isothermal): the temperature must not respond to "
                    "flow alone."
                ),
            ),
        ),
        limits=(
            (
                "Data-free: the audit checks continuity, mass flux, wall asymptotics, the "
                "temperature bounds and parameter sensitivity, not measured air or temperature."
            ),
            "Temperature is one scalar field; humidity (water vapour) is not predicted here.",
            (
                "The near-wall band sets wall temperature to the room baseline; a real window or "
                "floor temperature difference is not modelled."
            ),
            (
                "A boundary layer thinner than a grid cell (192x128x64, cell &asymp; 8 cm) is not "
                "representable; the wall layer is a modelled ramp, not a resolved layer."
            ),
            (
                "The quiescent gate makes the all-closed case exactly zero flow; a barely open "
                "window is still a full flow problem."
            ),
            (
                "Admissible inputs: &mu; &isin; [0, 1]<sup>6</sup> and &theta;<sub>in</sub>, "
                "&theta;<sub>room</sub> &isin; [0, 1] (10 to 40 &deg;C); outside them the model "
                "extrapolates."
            ),
            (
                "Checkpoints with model_arch fourier_mlp_v4_thermal or fourier_mlp_v3 are refused "
                "by --resume; --warm-start accepts them for weights only."
            ),
        ),
    ),
    ModelPage(
        slug="coupled-scalars",
        title="Coupled scalar model (CO&#8322;, moisture, temperature)",
        subtitle=(
            "training/train_scalars_pinn.py &mdash; CO&#8322;, water vapour and temperature "
            "on a frozen thermal airflow backbone, from a nine-sensor initial field."
        ),
        overview=(
            "<p>A scalar network solves the three transported quantities over a 300 s horizon "
            "on a <b>frozen</b> thermal RANS checkpoint (the velocity and eddy viscosity are "
            "inputs, not outputs, so the scalar field cannot invent air). Conditions: nine "
            "probe values at t = 0, an occupancy count 0-40 that drives the spot sources, and "
            "six window inlet speeds. The model is trained against physics, not measurements; "
            "its gates S1-S6 compare it with a well-mixed box model.</p>"
        ),
        commands=(
            Command(
                "uv run python training/train_scalars_pinn.py "
                "--flow-checkpoint outputs/<date>/thermal/model_final.pth --smoke",
                "Cheap contract check on a tiny batch (needs a thermal flow checkpoint).",
            ),
            Command(
                "uv run python training/train_scalars_pinn.py "
                "--flow-checkpoint outputs/<date>/thermal/model_final.pth --tag scalars_pinn",
                "The scalar schedule; the flow checkpoint's sha256 is recorded in the "
                "checkpoint.",
            ),
            Command(
                "uv run python training/train_scalars_pinn.py "
                "--flow-checkpoint ... --resume outputs/<date>/<tag>/model_latest.pth",
                "Continue exactly.",
            ),
            Command(
                "uv run python inference/14_inference_scalars.py "
                "--flow-checkpoint <flow.pth> --scalars-checkpoint <scalars.pth> "
                "--sensors-json sensors.json --window-velocities 1.2 1.2 0 0 1.2 0",
                "Autoregressive 5-minute rollout: predictions.csv, fields.npz, manifest.json.",
            ),
        ),
        inputs=(
            "Point coordinates (x&#771;, y&#771;, z&#771;), &tau;, the frozen flow's "
            "velocity and eddy viscosity, the nine-sensor initial field (per sensor CO&#8322;, "
            "temperature, RH), the occupancy count <code>n_people &isin; [0, 40]</code>, the "
            "six window speeds and the outdoor boundary values (CO&#8322; 420 ppm, temperature, "
            "RH)."
        ),
        outputs=(
            "Three scalar fields on the 300 s horizon: dry CO&#8322; in ppm "
            "(<code>c = 420 + 1000 &middot; c&#770;</code>), water-vapour mole fraction "
            "<code>x<sub>H2O</sub> = 0.010 + 0.015 x&#770;</code>, and temperature "
            "<code>T = 10 + 30 &theta;</code> &deg;C. The inference script also exports RH "
            "(Magnus-Tetens from T and x) and a wet CO&#8322; view."
        ),
        checkpoint=(
            "Written by <code>save_scalar_checkpoint</code>, key <code>model_arch</code> = "
            "<code>scalars_rff_mlp_v1</code>. Keys: <code>model_arch</code>, "
            "<code>model</code>, <code>model_shape</code> (cond_dim, n_rff, width, layers, "
            "seed), <code>config</code>, <code>basis</code> (initial-field basis), "
            "<code>scales</code> (the three field scales), <code>flow</code> (path, sha256, "
            "scales of the frozen backbone), <code>spots</code>, <code>anchor_coords</code>, "
            "<code>sensor_coords</code>, <code>iteration</code>, <code>stage_index</code>, "
            "<code>history</code>, <code>data_free</code>."
        ),
        equations=(
            Equation(
                "1 &middot; scalar transport (per field &phi;: CO&#8322;, H&#8322;O, T)",
                "&part;&phi;&#770;/&part;&tau; + (t<sub>ref</sub>/L<sub>ref</sub>) "
                "u&#770;&middot;&nabla;&#771;&phi;&#770; &minus; "
                "(t<sub>ref</sub>/L<sub>ref</sub>&sup2;) &nabla;&#771;&middot;(D&#770; "
                "&nabla;&#771;&phi;&#770;) = t<sub>ref</sub> S&#770; + n<sub>people</sub> "
                "S<sub>person</sub>&#770;, t<sub>ref</sub> = 300 s",
            ),
            Equation(
                "2 &middot; anisotropic diffusivity (vertical damping by Richardson number)",
                "D&#770;<sub>par</sub> = (D<sub>mol</sub> + "
                "&nu;<sub>t</sub>/Sc<sub>turb</sub>) / (L<sub>ref</sub>&sup2; U<sub>ref</sub>), "
                "D&#770;<sub>z</sub> = D&#770;<sub>par</sub> / (1 + 5 max(0, Ri)), "
                "Ri = (g/T<sub>v</sub>) (&part;T<sub>v</sub>/&part;z)/"
                "((&part;u/&part;z)&sup2; + (&part;v/&part;z)&sup2; + 1e-4); "
                "Sc<sub>turb</sub> = 0.70 for CO&#8322; and H&#8322;O, Pr<sub>turb</sub> = "
                "0.85 for T",
            ),
            Equation(
                "3 &middot; window inlet (Danckwerts, self-switching)",
                "(t<sub>ref</sub>/L<sub>ref</sub>) u<sub>n</sub> (&phi;&#770; &minus; "
                "&phi;<sub>in</sub>&#770;) &minus; (t<sub>ref</sub>/L<sub>ref</sub>&sup2;) "
                "D<sub>par</sub> &part;&phi;&#770;/&part;n = 0, u<sub>n</sub> = "
                "max(0, u&middot;n<sub>in</sub>); a shut window reduces to zero flux",
            ),
            Equation(
                "4 &middot; walls and doors",
                "CO&#8322; and H&#8322;O: n&middot;&nabla;&#771;&phi;&#770; = 0. "
                "Temperature: Robin wall, (t<sub>ref</sub>/L<sub>ref</sub>&sup2;) "
                "&alpha;<sub>par</sub> &part;T/&part;n + (t<sub>ref</sub>/L<sub>ref</sub>) "
                "&gamma;<sub>wall</sub> (T &minus; T<sub>wall</sub>) = 0, "
                "&gamma;<sub>wall</sub> = h/(&rho; c<sub>p</sub>), h = 4 W/m&sup2;K",
            ),
            Equation(
                "5 &middot; room-mean conservation (global budget, per scenario)",
                "t<sub>ref</sub> d&lt;&phi;&gt;/dt = (t<sub>ref</sub>/V) (n<sub>people</sub> "
                "S<sub>person</sub> + Q<sub>win</sub>(&phi;<sub>in</sub> &minus; "
                "&lt;&phi;&gt;) &minus; wall loss), V = 444.8 m&sup3;, normalised by "
                "max(1, t<sub>ref</sub> Q<sub>in</sub>/V)",
            ),
            Equation(
                "6 &middot; per-person sources",
                "CO&#8322; 5.5 ppm&middot;m&sup3;/s, sensible heat 70 W, water vapour 50 g/h, "
                "0 &le; n<sub>people</sub> &le; 40, at the seating spots",
            ),
        ),
        symbols=(
            (
                "&phi;",
                (
                    "One transported field: dry CO&#8322; (ppm), water-vapour mole fraction, or "
                    "temperature. Each is solved by the same transport equation."
                ),
            ),
            (
                "&phi;&#770;",
                (
                    "The dimensionless value of &phi;: <code>(&phi; &minus; &phi;<sub>ref</sub>) / "
                    "&Delta;&phi;</code>, using the three reference/span pairs below."
                ),
            ),
            (
                "c, c&#770;",
                (
                    "Dry CO&#8322; in ppm: <code>c = 420 + 1000 &middot; c&#770;</code> "
                    "(<code>c<sub>ref</sub> = 420 ppm</code>, <code>&Delta;c = 1000 ppm</code>)."
                ),
            ),
            (
                "x<sub>H2O</sub>, x&#770;",
                (
                    "Water-vapour mole fraction: <code>x = 0.010 + 0.015 &middot; x&#770;</code> "
                    "(<code>x<sub>ref</sub> = 0.010</code>, <code>&Delta;x = 0.015</code>)."
                ),
            ),
            (
                "T, &theta;",
                (
                    "Temperature: <code>T = 10 &deg;C + 30 &deg;C &middot; &theta;</code> "
                    "(<code>&theta; = (T &minus; 10)/30</code>, 0 to 1)."
                ),
            ),
            (
                "t<sub>ref</sub>",
                "300 s, the horizon over which every field is solved.",
            ),
            (
                "L<sub>ref</sub>",
                "7.7359 m, the room's length scale: half the long dimension of the room.",
            ),
            (
                "u, &nu;<sub>t</sub>",
                (
                    "Velocity (m/s) and eddy viscosity (m&sup2;/s) of the frozen flow checkpoint: "
                    "inputs, not outputs, so the scalar network cannot change the flow."
                ),
            ),
            (
                "D<sub>mol</sub>",
                (
                    "Molecular diffusivity: 1.60e-5 m&sup2;/s for CO&#8322;, 2.42e-5 m&sup2;/s for "
                    "water vapour, <code>&nu;/Pr<sub>lam</sub></code> for heat."
                ),
            ),
            (
                "D&#770;<sub>par</sub>, D&#770;<sub>z</sub>",
                (
                    "Dimensionless horizontal (in-plane) and vertical diffusivities: "
                    "<code>D&#770;<sub>par</sub> = (D<sub>mol</sub> + &nu;<sub>t</sub>/"
                    "Sc<sub>turb</sub>) / (L<sub>ref</sub>&sup2; U<sub>ref</sub>)</code>, "
                    "<code>D&#770;<sub>z</sub> = D&#770;<sub>par</sub> / (1 + 5 max(0, Ri))</code>."
                ),
            ),
            (
                "Sc<sub>turb</sub>",
                "0.70, turbulent Schmidt number for CO&#8322; and water vapour.",
            ),
            (
                "Pr<sub>lam</sub>, Pr<sub>turb</sub>",
                "0.71 and 0.85, laminar and turbulent Prandtl numbers (used for heat).",
            ),
            (
                "Ri",
                (
                    "Gradient Richardson number "
                    "<code>(g/T<sub>v</sub>)(&part;T<sub>v</sub>/&part;z) / "
                    "((&part;u/&part;z)&sup2; + (&part;v/&part;z)&sup2; + 1e-4)</code>: stable "
                    "stratification damps vertical mixing."
                ),
            ),
            (
                "T<sub>v</sub>",
                (
                    "Virtual temperature in kelvin (the temperature a dry parcel needs to have the "
                    "same density as the moist air)."
                ),
            ),
            (
                "g",
                "9.81 m/s&sup2;, gravitational acceleration (in Ri).",
            ),
            (
                "S&#770;, S<sub>person</sub>",
                (
                    "Source per unit volume and the per-person source rate: CO&#8322; 5.5 "
                    "ppm&middot;m&sup3;/s, sensible heat 70 W, water vapour 50 g/h."
                ),
            ),
            (
                "n<sub>people</sub>",
                (
                    "Occupancy count, 0 to 40, a scenario input (no sensor reports it); it scales "
                    "the spot sources."
                ),
            ),
            (
                "&phi;<sub>in</sub>",
                (
                    "Inlet (outdoor) value of the field: CO&#8322; 420 ppm; temperature and relative "
                    "humidity from the scenario."
                ),
            ),
            (
                "u<sub>n</sub>",
                (
                    "Normal inflow speed <code>max(0, u &middot; n<sub>in</sub>)</code>; zero for a "
                    "shut or outflowing window."
                ),
            ),
            (
                "n, n<sub>in</sub>",
                "Unit normals: outward on walls and door outlets, inward at the windows.",
            ),
            (
                "Q<sub>win</sub>, Q<sub>in</sub>",
                "Volume flow through the windows in m&sup3;/s, used by the room-mean budget.",
            ),
            (
                "V",
                "444.8 m&sup3;, the room volume.",
            ),
            (
                "&gamma;<sub>wall</sub>",
                (
                    "Wall heat-exchange rate <code>h / (&rho; c<sub>p</sub>)</code> in "
                    "s<sup>-1</sup>, with h = 4 W/m&sup2;K, &rho; = 1.204 kg/m&sup3;, "
                    "c<sub>p</sub> = 1005 J/kgK."
                ),
            ),
            (
                "RH",
                (
                    "Relative humidity in percent, derived from T and x with Magnus-Tetens: "
                    "<code>p<sub>ws</sub>(T) = 6.1094 exp(17.625 T / (T + 243.04))</code> hPa, "
                    "<code>RH = 100 x p<sub>atm</sub> / p<sub>ws</sub></code>, "
                    "p<sub>atm</sub> = 1013.25 hPa."
                ),
            ),
        ),
        conditions=(
            (
                "initial condition (t = 0)",
                (
                    "Nine probe values anchor the initial field through the checkpoint's basis; the "
                    "basis and sensor coordinates are stored in the checkpoint."
                ),
            ),
            (
                "windows",
                "Danckwerts inflow above, or zero flux when the window speed is zero.",
            ),
            (
                "walls and door outlets",
                "Zero normal gradient for CO&#8322; and H&#8322;O; Robin for temperature.",
            ),
            (
                "occupancy",
                (
                    "Count is a scenario parameter (no sensor reports it); sources are spots weighted "
                    "by the count."
                ),
            ),
            (
                "room-mean budget",
                "Global conservation term per scenario (term global_conservation).",
            ),
        ),
        limits=(
            (
                "The flow is frozen: scalar feedback on buoyancy is only the Richardson-number "
                "diffusivity damping, not a re-solved velocity field."
            ),
            (
                "The spatial gradient of the effective diffusivity is not differentiated "
                "(recorded approximation)."
            ),
            (
                "The nine-point initial field does not constrain the room interior; the global "
                "conservation term is the bulk constraint."
            ),
            (
                "Trained only over the sampled envelope (n_people 0-40, the recorded humidity and "
                "temperature ranges); values outside it are extrapolation."
            ),
        ),
    ),
)


def _rows(pairs: tuple[tuple[str, str], ...]) -> str:
    return "".join(f"<tr><td>{key}</td><td>{value}</td></tr>" for key, value in pairs)


def render_page(page: ModelPage) -> str:
    commands = "".join(
        f"<tr><td><code>{html.escape(item.line)}</code></td><td>{item.does}</td></tr>"
        for item in page.commands
    )
    equations = "".join(
        f'<div class="eq"><span class="tag">{item.tag}</span>{item.body}</div>'
        for item in page.equations
    )
    limits = "".join(f"<li>{item}</li>" for item in page.limits)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{page.title}</title>
<style>{CSS}</style>
</head>
<body>
<p><a href="index.html">&larr; All models</a></p>
<h1>{page.title}</h1>
<p class="sub">{page.subtitle}</p>

<h2 id="overview">Overview</h2>
{page.overview}

<h2 id="protocol">Protocol</h2>
<h3>Train</h3>
<p>Run from the <code>pinn_training</code> repository root:</p>
<table><thead><tr><th>Command</th><th>What it does</th></tr></thead>
<tbody>{commands}</tbody></table>
<h3>Inputs and outputs</h3>
<p><b>In:</b> {page.inputs}</p>
<p><b>Out:</b> {page.outputs}</p>
<h3>Checkpoint</h3>
<p>{page.checkpoint}</p>
<div class="note">{TWIN_STATUS}</div>

<h2 id="equations">Equations</h2>
{equations}

<h2 id="symbols">Symbols and parameters</h2>
<table><thead><tr><th>Symbol</th><th>Meaning</th></tr></thead>
<tbody>{_rows(page.symbols)}</tbody></table>

<h2 id="conditions">Boundary and initial conditions</h2>
<table><thead><tr><th>Surface / statement</th><th>Condition</th></tr></thead>
<tbody>{_rows(page.conditions)}</tbody></table>

<h2 id="limits">Limits</h2>
<ul>{limits}</ul>
<p><a href="index.html">&larr; All models</a></p>
</body>
</html>
"""


def render_index() -> str:
    items = "".join(
        f'<li><a href="{page.slug}.html">{page.title}</a> &mdash; '
        f"<code>{page.commands[0].line.split()[1]}</code></li>"
        for page in MODEL_PAGES
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Digital-twin models</title>
<style>{CSS}</style>
</head>
<body>
<h1>Digital-twin models</h1>
<p class="sub">The three model families trained by <code>training/</code>: the protocol
(commands, inputs, outputs, checkpoint), the equations and the limits.</p>
<ul>{items}</ul>
<p>These pages are generated by <code>docs/build_model_docs.py</code>; edit the script, not the
HTML. The parked families 01-13 are documented under
<code>training/old_protocols/docs/</code>.</p>
<p><a href="PINN_LEARNINGS.md">PINN_LEARNINGS.md</a> &mdash; what the first approach
taught.</p>
</body>
</html>
"""


def build(output: Path = DEFAULT_OUTPUT) -> list[Path]:
    """Write index.html and one page per model; return every written path."""
    output.mkdir(parents=True, exist_ok=True)
    written = [output / "index.html"]
    written[0].write_text(render_index(), encoding="utf-8")
    for page in MODEL_PAGES:
        target = output / f"{page.slug}.html"
        target.write_text(render_page(page), encoding="utf-8")
        written.append(target)
    return written


def main() -> int:
    for path in build():
        print(f"wrote {path.relative_to(DOCS.parent)} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
