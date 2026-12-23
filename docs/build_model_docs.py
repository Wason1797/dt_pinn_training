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
math{font-size:1.08em}
.eq math{font-size:1.06em;padding:2px 0}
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


GREEK = {
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "Delta": "Δ",
    "epsilon": "ε",
    "theta": "θ",
    "kappa": "κ",
    "lambda": "λ",
    "mu": "μ",
    "nu": "ν",
    "pi": "π",
    "rho": "ρ",
    "sigma": "σ",
    "tau": "τ",
    "phi": "φ",
    "varphi": "φ",
}

OPERATORS = {
    "partial": "∂",
    "nabla": "∇",
    "cdot": "·",
    "times": "×",
    "le": "≤",
    "ge": "≥",
    "in": "∈",
    "to": "→",
    "rightarrow": "→",
    "approx": "≈",
    "pm": "±",
    "langle": "⟨",
    "rangle": "⟩",
}

FUNCTIONS = ("max", "min", "tanh", "exp", "log", "sin", "cos")

ACCENTS = {"tilde": "~", "hat": "^"}

SPACES = {"quad": "1em", ",": "0.167em"}


def _tokens(source: str) -> list[str]:
    """Split LaTeX source into command tokens, numbers, letters and single symbols."""
    tokens: list[str] = []
    i = 0
    while i < len(source):
        ch = source[i]
        if ch.isspace():
            i += 1
        elif ch == "\\":
            j = i + 1
            while j < len(source) and source[j].isalpha():
                j += 1
            if j == i + 1:
                j = i + 2
            tokens.append(source[i:j])
            i = j
        elif ch.isdigit():
            j = i
            while j < len(source) and (source[j].isdigit() or source[j] == "."):
                j += 1
            tokens.append(source[i:j])
            i = j
        else:
            tokens.append(ch)
            i += 1
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.i = 0

    def sequence(self) -> str:
        parts: list[str] = []
        while self.i < len(self.tokens) and self.tokens[self.i] != "}":
            parts.append(self.atom())
        return "".join(parts)

    def group(self) -> str:
        if self.tokens[self.i] != "{":
            return self.atom()
        self.i += 1
        inner = self.sequence()
        self.i += 1
        return f"<mrow>{inner}</mrow>"

    def raw_group(self) -> str:
        self.i += 1
        parts: list[str] = []
        while self.tokens[self.i] != "}":
            parts.append(self.tokens[self.i].lstrip("\\"))
            self.i += 1
        self.i += 1
        return "".join(parts)

    def atom(self) -> str:
        token = self.tokens[self.i]
        self.i += 1
        if token == "{":
            inner = self.sequence()
            self.i += 1
            node = f"<mrow>{inner}</mrow>"
        elif token.startswith("\\"):
            node = self.command(token[1:])
        elif token[0].isdigit():
            node = f"<mn>{token}</mn>"
        elif token.isalpha():
            node = f"<mi>{token}</mi>"
        else:
            node = "<mo>" + token.replace("&", "&amp;").replace("<", "&lt;") + "</mo>"
        sub = sup = None
        while self.i < len(self.tokens) and self.tokens[self.i] in ("_", "^"):
            kind = self.tokens[self.i]
            self.i += 1
            argument = self.group()
            if kind == "_":
                sub = argument
            else:
                sup = argument
        if sub is not None and sup is not None:
            node = f"<msubsup>{node}{sub}{sup}</msubsup>"
        elif sub is not None:
            node = f"<msub>{node}{sub}</msub>"
        elif sup is not None:
            node = f"<msup>{node}{sup}</msup>"
        return node

    def command(self, name: str) -> str:
        if name == "frac":
            return f"<mfrac>{self.group()}{self.group()}</mfrac>"
        if name in ACCENTS:
            return (
                f'<mover accent="true">{self.group()}<mo>{ACCENTS[name]}</mo></mover>'
            )
        if name == "sqrt":
            return f"<msqrt>{self.group()}</msqrt>"
        if name == "mathrm":
            return f'<mi mathvariant="normal">{self.raw_group()}</mi>'
        if name == "mathbf":
            return f'<mi mathvariant="bold">{self.raw_group()}</mi>'
        if name == "text":
            return f"<mtext>{self.raw_group()}</mtext>"
        if name == "left" or name == "right":
            delimiter = self.tokens[self.i]
            self.i += 1
            delimiter = delimiter.removeprefix("\\")
            return f"<mo>{delimiter}</mo>"
        if name in SPACES:
            return f'<mspace width="{SPACES[name]}"/>'
        if name in GREEK:
            return f"<mi>{GREEK[name]}</mi>"
        if name in OPERATORS:
            return f"<mo>{OPERATORS[name]}</mo>"
        if name in FUNCTIONS:
            return f"<mi>{name}</mi>"
        return f"<mi>{name}</mi>"


def mathml(source: str, display: bool = True) -> str:
    """LaTeX subset -> MathML markup (native in every modern browser, no assets)."""
    parser = _Parser(_tokens(source))
    body = parser.sequence()
    attribute = ' display="block"' if display else ""
    return f"<math{attribute}>{body}</math>"


def with_inline_math(text: str) -> str:
    """Replace each $...$ segment of a string with inline MathML."""
    parts = text.split("$")
    if len(parts) % 2 == 0:
        raise ValueError(f"unbalanced $ in {text!r}")
    out = [parts[0]]
    for index in range(1, len(parts), 2):
        out.append(mathml(parts[index], display=False))
        out.append(parts[index + 1])
    return "".join(out)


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
                r"\nabla\cdot\tilde{\mathbf{u}} = "
                r"\frac{\partial \tilde{u}_j}{\partial \tilde{x}_j} = 0",
            ),
            Equation(
                "2 &middot; momentum (i = x, y, z; first term in transient windows only)",
                r"\frac{1}{\Delta\tau}\frac{\partial \tilde{u}_i}{\partial \tau} + "
                r"\tilde{u}_j \frac{\partial \tilde{u}_i}{\partial \tilde{x}_j} + "
                r"\frac{1}{2}\tilde{u}_i \frac{\partial \tilde{u}_j}{\partial \tilde{x}_j} + "
                r"\frac{\partial \tilde{p}}{\partial \tilde{x}_i} - "
                r"2 \frac{\partial \tilde{\nu}_{\mathrm{eff}}}{\partial \tilde{x}_j} "
                r"\tilde{S}_{ij} - \tilde{\nu}_{\mathrm{eff}} \left( "
                r"\frac{\partial^2 \tilde{u}_i}{\partial \tilde{x}_j^2} + "
                r"\frac{\partial}{\partial \tilde{x}_i} "
                r"\frac{\partial \tilde{u}_j}{\partial \tilde{x}_j} \right) = 0",
            ),
            Equation(
                "3 &middot; strain and eddy viscosity",
                r"\tilde{S}_{ij} = \frac{1}{2} \left( "
                r"\frac{\partial \tilde{u}_i}{\partial \tilde{x}_j} + "
                r"\frac{\partial \tilde{u}_j}{\partial \tilde{x}_i} \right)",
            ),
            Equation(
                "4 &middot; eddy viscosity (mixing-length closure)",
                r"\tilde{\nu}_{\mathrm{eff}} = \frac{1}{\mathrm{Re}_0} + \tilde{\nu}_t, "
                r"\quad \tilde{\nu}_t = 0.03874 \, |\tilde{u}|_{\epsilon} \, "
                r"\frac{l_m}{L_{\mathrm{ref}}}, \quad "
                r"l_m = \frac{H}{10} \tanh \left( 0.41 \frac{d_{\mathrm{wall}}}{H/10} \right), "
                r"\quad H = 3.136\,\mathrm{m}, \quad \epsilon = 10^{-3}",
            ),
            Equation(
                "5 &middot; hard wall mask and quiescent gate (inside the forward pass)",
                r"\tilde{\mathbf{u}} = \psi(\mu) \, \ell(x) \, \mathbf{u}_{\mathrm{raw}}, "
                r"\quad \ell(x) = \tanh \left( \frac{d_{\mathrm{wall}}}{0.12\,\mathrm{m}} \right), "
                r"\quad \psi(\mu) = \tanh \left( \frac{\sum_k \mu_k}{0.02} \right)",
            ),
            Equation(
                "6 &middot; window inlet (Dirichlet, normal to the aperture)",
                r"\tilde{\mathbf{u}}_{\mathrm{win}} = \frac{u_{\max}}{U_{\mathrm{ref}}} \, "
                r"\mu_k \, \mathrm{frame}(x) \, \mathrm{ramp}(\tau) \, \mathbf{n}_{\mathrm{in}}, "
                r"\quad \mathrm{frame}(x) = \tanh \left( \frac{d_{\mathrm{edge}}}{0.05\,\mathrm{m}} \right), "
                r"\quad \mathrm{ramp}(\tau) = \tanh(5\tau)",
            ),
            Equation(
                "7 &middot; time windows and local time",
                r"\Delta\tau = \frac{(t_{\mathrm{hi}} - t_{\mathrm{lo}}) \, U_{\mathrm{ref}}}"
                r"{L_{\mathrm{ref}}}; \quad [0, 15],\ [15, 75],\ [75, 300]\,\mathrm{s} "
                r"\;\to\; \Delta\tau = 24.26,\ 97.03,\ 363.86",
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
            "<p>A Fourier-lifted MLP maps a point in the room, one global time, six window "
            "opening fractions and the inlet and room temperatures to the velocity, pressure and "
            "temperature fields. The network is the v10 architecture "
            "(<code>fourier_mlp_v10_msrff_silu</code>): the spatial lift is a fixed, seeded, "
            "two-band Gaussian random Fourier feature matrix (<code>n_f</code> = 128 frequencies, "
            "standard deviations 1.0 and 4.0, a non-trainable buffer in the state dict, so the "
            "lift cannot shrink away) and the trunk is five 320-wide SiLU layers: 636 745 "
            "trainable parameters, 1.50&times; fewer forward multiplies than the earlier "
            "6 &times; 384 adaptive-GELU trunk. The time column is the single monotone coordinate "
            "<code>s(t) = ln(1 + t/5 s)/ln(1 + 300 s/5 s)</code> over the whole 300 s horizon, "
            "not a window-local tau that reset at every window edge. The velocity is the "
            "impulsive-start potential flow plus a gated rotational correction: "
            "<code>u = &#8467;(x) &middot; (u<sub>pot</sub>(x; &mu;) + &psi;(&mu;) "
            "g<sub>c</sub>(s) correction)</code>, where <code>u<sub>pot</sub>(x; &mu;) = "
            "&Sigma;<sub>k</sub> &mu;<sub>k</sub> u<sub>pot</sub><sup>(k)</sup>(x)</code> is a "
            "six-field basis solved once on the fluid voxel lattice (incompressible potential flow "
            "with the tapered window inflow and uniform pressure on the doors) and stored on the "
            "wall mask, and <code>g<sub>c</sub>(s) = 1 &minus; exp(&minus;4 s)</code> is exactly 0 "
            "at t = 0 so the correction vanishes there while the potential fan carries the full "
            "inflow at t = 0+. The temperature keeps the start-up gate "
            "<code>g(t) = tanh(t / 1 s)</code>, so <code>&theta; = &theta;<sub>room</sub></code> "
            "holds exactly at t = 0 and a later stage cannot overwrite the filling front. "
            "Velocity is zero on every wall by construction (a mask inside the forward pass) and "
            "exactly zero when every window is shut, because both velocity terms are linear in "
            "&mu;. The four time-derivative interior PDE losses (momentum x/y/z and energy) are "
            "causally time-weighted per time bin with a floor of 0.15 so late times cannot train "
            "before early ones and the late bins are never starved to zero; continuity is not "
            "time-weighted (incompressibility is an instantaneous constraint). The temperature "
            "head is a bounded mixing "
            "fraction, and the temperature field feeds back into the vertical momentum through "
            "the Richardson number (buoyancy). Training uses only the STL geometry and the "
            "sampled conditions: no measured data enters the loss, and the audit measures "
            "internal physical consistency. The progress figure draws the plan view at t = 0, "
            "10 and 300 s on one speed and one temperature scale.</p>"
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
                "outputs/<date>/<tag>/model_final.pth",
                "Seed the weights from another v10 thermal checkpoint "
                "(fourier_mlp_v10_msrff_silu) is the only accepted source: the v10 network has "
                "a fixed Fourier lift and a SiLU trunk, and a v9 full-field weight set does not "
                "fit that shape (the frequency matrix is a buffer). Fresh optimiser, stage 1.",
            ),
        ),
        inputs=(
            "<code>[x&#771;, y&#771;, z&#771;, s, &mu;<sub>1</sub> &hellip; "
            "&mu;<sub>6</sub>, &theta;<sub>in</sub>, &theta;<sub>room</sub>]</code> &mdash; 12 "
            "dimensionless columns: room coordinates scaled by <code>L_ref = 7.7359 m</code>, "
            "the global time <code>s = ln(1 + t/t<sub>0</sub>) / ln(1 + T/t<sub>0</sub>) "
            "&isin; [0, 1]</code> with <code>t<sub>0</sub> = 5 s</code> and "
            "<code>T = 300 s</code> (so [0, 15] s maps to [0, 0.337], [15, 75] s to "
            "[0.337, 0.674] and [75, 300] s to [0.674, 1]), the six window opening fractions "
            "in <code>[0, 1]</code>, and the inlet and room temperatures as "
            "<code>&theta; = (T &minus; 10 &deg;C)/30 &deg;C</code> (20 &deg;C is 1/3, "
            "40 &deg;C is 1)."
        ),
        outputs=(
            "<code>[u&#771;, v&#771;, w&#771;, p&#771;, &theta;]</code> &mdash; velocity "
            "(the wall mask times the sum of the potential basis and the gated correction, "
            "the quiescent gate on the correction), pressure, and temperature from the bounded "
            "mixing fraction. "
            "Physical units: <code>u = U_ref u&#771;</code> "
            "(<code>U_ref = 12.5101 m/s</code>), <code>p = &rho; U_ref&sup2; p&#771;</code> "
            "(<code>&rho; = 1.204 kg/m&sup3;</code>), <code>T = 10 &deg;C + 30 &deg;C "
            "&middot; &theta;</code>."
        ),
        checkpoint=(
            "Written by <code>save_checkpoint</code>, key <code>model_arch</code> = "
            "<code>fourier_mlp_v10_msrff_silu</code>. Keys: <code>model</code> (state dict, "
            "including the fixed <code>frequencies</code> buffer of shape "
            "<code>(3, 128)</code>), "
            "<code>model_arch</code>, <code>model_shape</code> (<code>n_f</code> = 128, "
            "<code>width</code> = 320, <code>layers</code> = 5, "
            "<code>fourier_scales</code> = [1.0, 4.0], "
            "<code>in_features</code> = 12, "
            "<code>out_features</code> = 5), <code>mask</code> (distance volume, origin, "
            "spacing, dims, delta_wall, sealed_low, sealed_high, potential_basis "
            "<code>(6, nx, ny, nz, 3)</code> float32, 113 MB at 192&times;128&times;64), "
            "<code>config</code> (the "
            "whole RunConfig: u_max, nu, t_min, t_max, t_ref_kelvin, gravity, pr_laminar, "
            "pr_turbulent, window_edges, grid_dims, network sizes, stage lengths, floors, "
            "seed, tag), <code>scales</code> (centre, l_ref, u_ref, re_0, u_max, window_edges, "
            "d_tau, h_room, delta_wall, delta_frame, t_min, t_span, ri_0, pr_laminar, "
            "pr_turbulent, log_time_t0_s, ramp_time_s, correction_ramp_rate), "
            "<code>stage_index</code>, "
            "<code>stage_step</code>, <code>iteration</code>, <code>optimiser</code>, "
            "<code>balancer_weights</code>, <code>history</code>. The run manifest gains "
            "<code>network</code> (model_arch, n_f 128, width 320, layers 5, "
            "fourier_scales [1.0, 4.0]), "
            "<code>potential_basis</code> (version, dims, sha256, faces per window), "
            "<code>causal_bins</code>, <code>causal_loss_ref</code> (5e-3), "
            "<code>causal_weight_floor</code> (0.15) and "
            "<code>causal_epsilon_by_stage</code> (0.5, 1, 1.5, 1). It is a resume "
            "file, not a serving file."
        ),
        equations=(
            Equation(
                "1 &middot; continuity",
                r"\nabla\cdot\tilde{\mathbf{u}} = "
                r"\frac{\partial \tilde{u}_j}{\partial \tilde{x}_j} = 0",
            ),
            Equation(
                "2 &middot; momentum (i = x, y, z; the transient term is active in every "
                "stage at the sampled instant, buoyancy in z only)",
                r"\frac{\partial \tilde{u}_i}{\partial \tilde{t}} + "
                r"\tilde{u}_j \frac{\partial \tilde{u}_i}{\partial \tilde{x}_j} + "
                r"\frac{1}{2}\tilde{u}_i \frac{\partial \tilde{u}_j}{\partial \tilde{x}_j} + "
                r"\frac{\partial \tilde{p}}{\partial \tilde{x}_i} - "
                r"2 \frac{\partial \tilde{\nu}_{\mathrm{eff}}}{\partial \tilde{x}_j} "
                r"\tilde{S}_{ij} - \tilde{\nu}_{\mathrm{eff}} \left( "
                r"\frac{\partial^2 \tilde{u}_i}{\partial \tilde{x}_j^2} + "
                r"\frac{\partial}{\partial \tilde{x}_i} "
                r"\frac{\partial \tilde{u}_j}{\partial \tilde{x}_j} \right) - "
                r"\mathrm{Ri}_0 (\theta - \theta_{\mathrm{room}}) \, \delta_{iz} = 0, "
                r"\quad \tilde{t} = \frac{t \, U_{\mathrm{ref}}}{L_{\mathrm{ref}}}",
            ),
            Equation(
                "3 &middot; strain and eddy viscosity",
                r"\tilde{S}_{ij} = \frac{1}{2} \left( "
                r"\frac{\partial \tilde{u}_i}{\partial \tilde{x}_j} + "
                r"\frac{\partial \tilde{u}_j}{\partial \tilde{x}_i} \right), "
                r"\quad \tilde{\nu}_{\mathrm{eff}} = \frac{1}{\mathrm{Re}_0} + \tilde{\nu}_t, "
                r"\quad \tilde{\nu}_t = 0.03874 \, |\tilde{u}|_{\epsilon} \, "
                r"\frac{l_m}{L_{\mathrm{ref}}}",
            ),
            Equation(
                "4 &middot; potential IC, velocity ansatz, wall mask, quiescent gate and "
                "correction gate (inside the forward pass)",
                r"l_m = \frac{H}{10} \tanh \left( 0.41 \frac{d_{\mathrm{wall}}}{H/10} \right), "
                r"\quad \tilde{\mathbf{u}} = \ell(x) \left( \mathbf{u}_{\mathrm{pot}}(x; \mu) + "
                r"\psi(\mu) \, g_c(s) \, \mathbf{u}_{\mathrm{raw}} \right), "
                r"\quad \mathbf{u}_{\mathrm{pot}}(x; \mu) = \sum_k \mu_k "
                r"\mathbf{u}_{\mathrm{pot}}^{(k)}(x), "
                r"\quad \ell(x) = \tanh \left( \frac{d_{\mathrm{wall}}}{0.12\,\mathrm{m}} \right), "
                r"\quad \psi(\mu) = \tanh \left( \frac{\sum_k \mu_k}{0.02} \right), "
                r"\quad g_c(s) = 1 - \exp(-4 s)",
            ),
            Equation(
                "4b &middot; the potential basis fields (solved once per window on the voxel "
                "lattice, dimensionless tilde units)",
                r"\mathbf{u}_{\mathrm{pot}}^{(k)} = \nabla \tilde{\phi}_k, \quad "
                r"\nabla^2 \tilde{\phi}_k = 0 \ \mathrm{in\ the\ fluid}, \quad "
                r"\frac{\partial \tilde{\phi}_k}{\partial n_{\mathrm{out}}} = "
                r"-\frac{u_{\max}}{U_{\mathrm{ref}}} \mu_k \, \mathrm{frame}(x) \ "
                r"\mathrm{on\ window\ } k, \quad "
                r"\tilde{\phi}_k = 0 \ \mathrm{on\ the\ doors}, \quad "
                r"\frac{\partial \tilde{\phi}_k}{\partial n} = 0 \ "
                r"\mathrm{on\ walls\ and\ closed\ panes}",
            ),
            Equation(
                "5 &middot; energy (temperature transport)",
                r"\frac{\partial \theta}{\partial \tilde{t}} + "
                r"\tilde{u}_j \frac{\partial \theta}{\partial \tilde{x}_j} + "
                r"\frac{1}{2} (\theta - \theta_{\mathrm{room}}) "
                r"\frac{\partial \tilde{u}_j}{\partial \tilde{x}_j} - "
                r"\frac{\partial \tilde{\alpha}_{\mathrm{eff}}}{\partial \tilde{x}_j} "
                r"\frac{\partial \theta}{\partial \tilde{x}_j} - "
                r"\tilde{\alpha}_{\mathrm{eff}} "
                r"\frac{\partial^2 \theta}{\partial \tilde{x}_j^2} = 0",
            ),
            Equation(
                "6 &middot; thermal diffusivity",
                r"\tilde{\alpha}_{\mathrm{eff}} = \tilde{\alpha}_{\mathrm{lam}} + "
                r"\frac{\tilde{\nu}_t}{\mathrm{Pr}_{\mathrm{turb}}}, \quad "
                r"\tilde{\alpha}_{\mathrm{lam}} = "
                r"\frac{\tilde{\nu}_{\mathrm{lam}}}{\mathrm{Pr}_{\mathrm{lam}}}, \quad "
                r"\mathrm{Pr}_{\mathrm{lam}} = 0.71, \quad "
                r"\mathrm{Pr}_{\mathrm{turb}} = 0.85",
            ),
            Equation(
                "7 &middot; window inlet velocity (Dirichlet, normal to the aperture, a step "
                "at t = 0+ carried by the potential IC)",
                r"\tilde{\mathbf{u}}_{\mathrm{win}} = \frac{u_{\max}}{U_{\mathrm{ref}}} \, "
                r"\mu_k \, \mathrm{frame}(x) \, \mathbf{n}_{\mathrm{in}}, "
                r"\quad \mathrm{frame}(x) = \tanh \left( \frac{d_{\mathrm{edge}}}{0.05\,\mathrm{m}} \right)",
            ),
            Equation(
                "8 &middot; window inlet temperature (self-switching blend)",
                r"\theta_{\mathrm{win}} = \gamma_k \theta_{\mathrm{in}} + "
                r"(1 - \gamma_k) \theta_{\mathrm{room}}, \quad "
                r"\gamma_k = \tanh \left( \frac{\mu_k}{0.02} \right) g(t) "
                r"\mathrm{frame}(x)",
            ),
            Equation(
                "9 &middot; temperature head (bounded mixing fraction)",
                r"\theta = \theta_{\mathrm{room}} + "
                r"(\theta_{\mathrm{in}} - \theta_{\mathrm{room}}) \, "
                r"\psi(\mu) \, g(t) \, \sigma(\mathrm{logit})",
            ),
            Equation(
                "10 &middot; buoyancy number and the time windows as sampling strata",
                r"\mathrm{Ri}_0 = \frac{g \beta \, \Delta T \, L_{\mathrm{ref}}}"
                r"{U_{\mathrm{ref}}^2} = 0.0488, \quad "
                r"\Delta\tau = \frac{(t_{\mathrm{hi}} - t_{\mathrm{lo}}) \, U_{\mathrm{ref}}}"
                r"{L_{\mathrm{ref}}}; \quad [0, 15],\ [15, 75],\ [75, 300]\,\mathrm{s} "
                r"\;\to\; \Delta\tau = 24.26,\ 97.03,\ 363.86",
            ),
            Equation(
                "11 &middot; global time coordinate and chain rule",
                r"s(t) = \frac{\log(1 + t / t_0)}{\log(1 + T / t_0)}, \quad "
                r"t_0 = 5\,\mathrm{s}, \quad T = 300\,\mathrm{s}; \quad "
                r"\frac{\partial}{\partial \tilde{t}} = "
                r"\frac{\mathrm{d} s}{\mathrm{d} \tilde{t}} \, "
                r"\frac{\partial}{\partial s}, \quad "
                r"\frac{\mathrm{d} s}{\mathrm{d} \tilde{t}} = "
                r"\frac{1}{\log(1 + T/t_0) \, \tilde{t}_0 \, e^{s \log(1 + T/t_0)}}",
            ),
            Equation(
                "12 &middot; causal time weighting of the four time-derivative interior terms "
                "(continuity is never weighted)",
                r"w_m = \max \left( 0.15, \exp \left( -\epsilon_{\mathrm{causal}} "
                r"\frac{\sum_{k < m} L_k}{M_{\mathrm{pop}} \, L_{\mathrm{ref}}} \right) "
                r"\right), \quad "
                r"\mathrm{min\_w\_causal} = \min_{m \in \mathrm{pop}} w_m, \quad "
                r"\mathrm{CAUSAL\_BINS} = 16, \quad "
                r"L_{\mathrm{ref}} = 5 \times 10^{-3}, \quad "
                r"\epsilon_{\mathrm{causal}} = 0.5,\ 1,\ 1.5,\ 1",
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
                "s(t)",
                (
                    "Global time column: <code>s = ln(1 + t/t<sub>0</sub>) / "
                    "ln(1 + T/t<sub>0</sub>)</code> &isin; [0, 1] over the whole "
                    "<code>T = 300 s</code> horizon (dimensionless); 0 at t = 0, 1 at t = 300 s."
                ),
            ),
            (
                "t<sub>0</sub>",
                (
                    "5 s, the log-time scale of s(t): [0, 15] s maps to [0, 0.337], "
                    "[15, 75] s to [0.337, 0.674], [75, 300] s to [0.674, 1]."
                ),
            ),
            (
                "g(t)",
                (
                    "Thermal start-up gate <code>tanh(t / 1 s)</code> inside the forward pass: "
                    "exactly 0 at t = 0 (&theta; = &theta;<sub>room</sub>), 0.76 at 1 s, 0.995 at "
                    "3 s, 1.0 exactly at t = 300 s. It multiplies the temperature mixing and the "
                    "window inlet temperature only; the velocity has the potential IC and "
                    "<code>g<sub>c</sub>(s)</code> instead."
                ),
            ),
            (
                "t&#771;",
                (
                    "Convective time <code>t &middot; U_ref / L_ref</code>; the residuals "
                    "differentiate with respect to it via the chain rule "
                    "<code>&part;/&part;t&#771; = (ds/dt&#771;) &part;/&part;s</code>."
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
                "g(t) (ramp)",
                (
                    "<code>tanh(t / 1 s)</code> in every stage on the temperature side: the room "
                    "starts at &theta;<sub>room</sub> at t = 0 and the inlet air blends in with "
                    "the same gate; the window velocity target is a step at t = 0+ (the "
                    "potential IC carries it) and has no ramp."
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
                    "Convective length of a time window, <code>(t<sub>hi</sub> &minus; "
                    "t<sub>lo</sub>) &middot; U_ref / L_ref</code>: 24.26, 97.03, 363.86 for the "
                    "windows [0, 15], [15, 75], [75, 300] s. Recorded in the manifest, "
                    "checkpoint and run_config; the residuals use <code>t&#771;</code> directly."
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
                    "<code>tanh(&mu;<sub>k</sub>/0.02) &middot; g(t) &middot; frame(x)</code> "
                    "&mdash; 1 in the open core, 0 on the sash, when the window is shut or at "
                    "t = 0."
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
            (
                "u<sub>pot</sub>, u<sub>pot</sub><sup>(k)</sup>",
                (
                    "Impulsive-start potential-flow basis on the fluid voxel lattice: "
                    "<code>u<sub>pot</sub>(x; &mu;) = &Sigma;<sub>k</sub> &mu;<sub>k</sub> "
                    "u<sub>pot</sub><sup>(k)</sup>(x)</code>, one field per window at "
                    "&mu;<sub>k</sub> = 1, dimensionless (<code>u / U_ref</code>), stored as the "
                    "<code>potential_basis</code> buffer of the wall mask."
                ),
            ),
            (
                "&phi;<sub>k</sub>",
                (
                    "Potential of window <i>k</i>: <code>u<sub>pot</sub><sup>(k)</sup> = "
                    "&nabla;&phi;<sub>k</sub></code> with <code>&nabla;&sup2;&phi;<sub>k</sub> = "
                    "0</code> in the fluid, the tapered inflow profile on window "
                    "<i>k</i>, <code>&phi;<sub>k</sub> = 0</code> on the doors (uniform outlet "
                    "pressure at the impulsive start) and a zero normal derivative on walls and "
                    "closed panes."
                ),
            ),
            (
                "g<sub>c</sub>(s)",
                (
                    "Velocity correction gate <code>1 &minus; exp(&minus;4 s)</code>: 0 exactly "
                    "at s = 0 (t = 0, where the field is the potential flow alone), 0.982 at "
                    "s = 1 (t = 300 s). Separate from the thermal gate g(t)."
                ),
            ),
            (
                "CORRECTION_RAMP_RATE",
                (
                    "4.0, the rate of g<sub>c</sub>(s) = 1 &minus; exp(&minus;rate &middot; s); "
                    "changing it needs a new model_arch."
                ),
            ),
            (
                "CAUSAL_BINS",
                "16, the number of equal-width s bins the causal time weighting averages over.",
            ),
            (
                "&epsilon;<sub>causal</sub>",
                (
                    "Causal time-weight sharpness per stage (CAUSAL_EPSILON_BY_STAGE = 0.5, 1, "
                    "1.5, 1); 0 disables the weighting and reproduces the unweighted means. The "
                    "weights apply to the four time-derivative interior terms (momentum x/y/z and "
                    "energy); continuity is an instantaneous constraint and is never weighted."
                ),
            ),
            (
                "CAUSAL_LOSS_REF",
                (
                    "5 &times; 10<sup>&minus;3</sup>, the target interior PDE MSE at which the "
                    "late-time causal weights unlock toward 1; with the number of populated bins "
                    "M<sub>pop</sub> it fixes the denominator so the weights depend on "
                    "convergence rather than on the residual scale (calibrated on the measured "
                    "interior MSEs of the 2026-12-23 run, where 10<sup>&minus;3</sup> sat "
                    "20&ndash;120&times; below them and underflowed every bin after the first)."
                ),
            ),
            (
                "CAUSAL_WEIGHT_FLOOR",
                (
                    "0.15, the lower bound of every populated causal bin weight: no time bin is "
                    "ever starved below 15 % of full weight. A run whose minimum sits on the "
                    "floor for 200 consecutive steps logs one warning that only the earliest bin "
                    "is training."
                ),
            ),
            (
                "min_w_causal",
                (
                    "Smallest causal bin weight over the populated bins across the four weighted "
                    "interior PDE terms (momentum x/y/z, energy); logged per step (console "
                    "<code>minw</code>, loss_history.csv column) and recorded in the manifest as "
                    "the causal-front instrument. The per-term last-bin weights are logged on "
                    "the console and in four CSV columns (min_w_momentum_x/y/z, min_w_energy)."
                ),
            ),
            (
                "A15_t0_inlet_ratio",
                (
                    "Audit gate at s = 0 (t = 0, SNAPSHOT_PARAMS): measured mean normal speed at "
                    "the six apertures over the imposed <code>0.5 &middot; (u_max/U_ref) "
                    "&middot; frame</code>, computed like A7. Tests the potential IC's inlet "
                    "delivery against the lattice discretisation."
                ),
            ),
            (
                "A15_t0_flux_ratio",
                (
                    "Audit gate at s = 0: door outflow over window inflow (Q<sub>door</sub> / "
                    "Q<sub>win</sub>), computed like A1; nan when there is no inflow. Continuity "
                    "of the potential IC says it is 1."
                ),
            ),
        ),
        conditions=(
            (
                "walls and sealed panes",
                (
                    "u&#771; = 0 by the mask &#8467;(x); the two sealed panes also carry an "
                    "explicit &ldquo;sealed&rdquo; loss term, logged as an A2 cross-check: the "
                    "exact-pane cap holds them still structurally, so the term is zero and "
                    "carries no balancer weight."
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
                    "structural, not a loss: at s(t) = 0 (t = 0) the velocity is exactly the "
                    "potential flow <code>&#8467;(x) u<sub>pot</sub>(x; &mu;)</code> (the "
                    "correction vanishes through g<sub>c</sub>(0) = 0, whatever the weights), the "
                    "temperature is &theta;<sub>room</sub> and the thermal "
                    "pressure perturbation is 0, in every stage. There is no ic term; the "
                    "13 logged loss keys are momentum (3), continuity, energy, windows, "
                    "windows_t, "
                    "doors, walls_t, flux, slab_flux, door_flux and sealed; the balancer "
                    "excludes sealed (structurally zero), so 12 keys carry weights."
                ),
            ),
            (
                "causal time weighting",
                (
                    "the four time-derivative interior terms (momentum_x/y/z, energy) are "
                    "weighted per time bin: w<sub>m</sub> = max(0.15, exp(&minus;&epsilon; "
                    "&Sigma;<sub>k&lt;m</sub> L<sub>k</sub> / (M<sub>pop</sub> &middot; "
                    "L<sub>ref</sub>))) with the fixed target interior MSE L<sub>ref</sub> = "
                    "5 &times; 10<sup>&minus;3</sup>, &epsilon; = 0.5 / 1 / 1.5 / 1 by stage, "
                    "16 bins, "
                    "detached weights. Continuity is not weighted (it is an instantaneous "
                    "constraint: a bin-0-only continuity term was the single largest failure "
                    "of the v9 run). Boundary "
                    "terms are unweighted. min_w_causal on the log line shows how strongly the "
                    "late bins are held back; it rises toward 1 as the early bins converge, and "
                    "a 200-step stay on the 0.15 floor logs a warning."
                ),
            ),
            (
                "time sampling (every stage trains the transient)",
                (
                    "interior rows, sealed panes and wall nodes draw their time from the stage's "
                    "strata, and the window/ door/ slab rows share one time per parameter "
                    "vector. Stage 1 (8 000 steps) samples [0, 15] s only; stage 2 (4 000) "
                    "60 % [15, 75] s + 40 % [0, 15] s; stage 3 (4 000) 55 % [75, 300] s + 15 % "
                    "[15, 75] s + 30 % [0, 15] s; stage 4 (4 000) 65 % t = 300 s + 10 % "
                    "[15, 300] s + 25 % [0, 15] s. The replay share keeps a later stage from "
                    "overwriting the filling front."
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
                "The audit also records three transient numbers at the snapshot parameters (mu = "
                "0.3, 16 &deg;C inlet, 22 &deg;C room): A15_t0_inlet_ratio (measured aperture "
                "speed over the imposed, at t = 0), A15_t0_flux_ratio (door outflow over window "
                "inflow at t = 0), both measuring the potential initial condition, and "
                "A15_t10_to_t300_cooling_ratio, the share of "
                "the room-mean temperature change from t = 0 to t = 300 s already present at "
                "t = 10 s (1 = collapsed, 0 = frozen), so consecutive audit files show whether "
                "the transient survived each stage."
            ),
            (
                "Checkpoints with model_arch fourier_mlp_v8_global_time or older are refused by "
                "--resume and by --warm-start: v9 adds the potential-flow basis, so an earlier "
                "full-field weight set is not a correction for it."
            ),
            (
                "The thermal start-up gate assumes the room starts at &theta;<sub>room</sub> "
                "with the inlet air blending in from t = 0; its strength is "
                "LOG_TIME_T0_S / RAMP_TIME_S and the velocity correction's is "
                "CORRECTION_RAMP_RATE (changing either needs a new model_arch)."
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
            "velocity and eddy viscosity <b>evaluated at the scalar time</b> (the backbone's "
            "time column is the flow model's global time s(t) at the same physical instant, not "
            "a fixed steady slice), the nine-sensor initial field (per sensor CO&#8322;, "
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
            "<code>scalars_rff_mlp_v2</code>. Keys: <code>model_arch</code>, "
            "<code>model</code>, <code>model_shape</code> (cond_dim, n_rff, width, layers, "
            "seed), <code>config</code>, <code>basis</code> (initial-field basis), "
            "<code>scales</code> (the three field scales), <code>flow</code> (path, sha256, "
            "model_arch, scales of the frozen backbone), <code>spots</code>, "
            "<code>anchor_coords</code>, <code>sensor_coords</code>, <code>iteration</code>, "
            "<code>stage_index</code>, <code>stage_step</code>, <code>optimiser</code> state, "
            "<code>balancer_weights</code>, <code>history</code>, <code>data_free</code>. "
            "<code>--resume</code> restores all of it and refuses a checkpoint whose flow sha256 "
            "or room basis differs."
        ),
        equations=(
            Equation(
                "1 &middot; scalar transport (per field: CO2, H2O, T)",
                r"\frac{\partial \hat{\phi}}{\partial \tau} + "
                r"\frac{t_{\mathrm{ref}}}{L_{\mathrm{ref}}} \, "
                r"\tilde{\mathbf{u}} \cdot \nabla \hat{\phi} - "
                r"\frac{t_{\mathrm{ref}}}{L_{\mathrm{ref}}^2} \, "
                r"\nabla \cdot (\hat{\mathbf{D}} \nabla \hat{\phi}) = "
                r"t_{\mathrm{ref}} \hat{S} + n_{\mathrm{people}} \hat{S}_{\mathrm{person}}, "
                r"\quad t_{\mathrm{ref}} = 300\,\mathrm{s}",
            ),
            Equation(
                "2 &middot; anisotropic diffusivity",
                r"\hat{D}_{\mathrm{par}} = \frac{D_{\mathrm{mol}} + "
                r"\nu_t / \mathrm{Sc}_{\mathrm{turb}}}"
                r"{L_{\mathrm{ref}}^2 \, U_{\mathrm{ref}}}, \quad "
                r"\hat{D}_z = \frac{\hat{D}_{\mathrm{par}}}{1 + 5 \max(0, \mathrm{Ri})}",
            ),
            Equation(
                "3 &middot; Richardson number (stable stratification damps vertical mixing)",
                r"\mathrm{Ri} = \frac{g}{T_v} \, "
                r"\frac{\partial T_v / \partial z}{(\partial u / \partial z)^2 + "
                r"(\partial v / \partial z)^2 + 10^{-4}}",
            ),
            Equation(
                "4 &middot; window inlet (Danckwerts, self-switching)",
                r"\frac{t_{\mathrm{ref}}}{L_{\mathrm{ref}}} u_n "
                r"(\hat{\phi} - \hat{\phi}_{\mathrm{in}}) - "
                r"\frac{t_{\mathrm{ref}}}{L_{\mathrm{ref}}^2} D_{\mathrm{par}} "
                r"\frac{\partial \hat{\phi}}{\partial n} = 0, \quad "
                r"u_n = \max(0, \mathbf{u} \cdot \mathbf{n}_{\mathrm{in}})",
            ),
            Equation(
                "5 &middot; walls and door outlets, CO2 and H2O (zero normal flux)",
                r"\mathbf{n} \cdot \nabla \hat{\phi} = 0",
            ),
            Equation(
                "6 &middot; walls and door outlets, temperature (Robin condition)",
                r"\frac{t_{\mathrm{ref}}}{L_{\mathrm{ref}}^2} \alpha_{\mathrm{par}} "
                r"\frac{\partial T}{\partial n} + "
                r"\frac{t_{\mathrm{ref}}}{L_{\mathrm{ref}}} \gamma_{\mathrm{wall}} "
                r"(T - T_{\mathrm{wall}}) = 0, \quad "
                r"\gamma_{\mathrm{wall}} = \frac{h}{\rho c_p}, \quad "
                r"h = 4\,\mathrm{W/m^2 K}",
            ),
            Equation(
                "7 &middot; room-mean conservation (global budget, per scenario)",
                r"t_{\mathrm{ref}} \frac{d\langle \phi \rangle}{dt} = "
                r"\frac{t_{\mathrm{ref}}}{V} \left( n_{\mathrm{people}} S_{\mathrm{person}} + "
                r"Q_{\mathrm{win}} (\phi_{\mathrm{in}} - \langle \phi \rangle) - "
                r"\mathrm{loss}_{\mathrm{wall}} \right), \quad V = 444.8\,\mathrm{m^3}",
            ),
            Equation(
                "8 &middot; per-person sources",
                r"\mathrm{CO}_2:\ 5.5\,\mathrm{ppm\,m^3/s}, \quad "
                r"\mathrm{heat}:\ 70\,\mathrm{W}, \quad "
                r"\mathrm{H_2O}:\ 50\,\mathrm{g/h}, \quad "
                r"0 \le n_{\mathrm{people}} \le 40",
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
    return "".join(
        f"<tr><td>{key}</td><td>{with_inline_math(value)}</td></tr>"
        for key, value in pairs
    )


def render_page(page: ModelPage) -> str:
    commands = "".join(
        f"<tr><td><code>{html.escape(item.line)}</code></td><td>{item.does}</td></tr>"
        for item in page.commands
    )
    equations = "".join(
        f'<div class="eq"><span class="tag">{item.tag}</span>{mathml(item.body)}</div>'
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
