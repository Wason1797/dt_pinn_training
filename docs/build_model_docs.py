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
    "psi": "ψ",
    "Sigma": "Σ",
    "ell": "ℓ",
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
    "sum": "∑",
    "prod": "∏",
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
            "training/train_rans_temperature.py &mdash; steady 3D RANS airflow and temperature in "
            "one room, six window opening fractions and the inlet and room temperatures to "
            "(u, v, w, p, &theta;). Data-free."
        ),
        overview=(
            "<p>A Fourier-lifted MLP maps a point in the room, six window opening fractions and "
            "the inlet and room temperatures to the steady velocity, pressure and temperature "
            "fields. There is no time coordinate: the model is the equilibrium field of one "
            "opening/temperature combination, and the transient is left to the scalar model. "
            "The network is the v12 architecture "
            "(<code>fourier_mlp_v12_steady_msrff</code>): a fixed, seeded, two-band Gaussian "
            "random Fourier feature lift (<code>n_f</code> = 128 frequencies, standard deviations "
            "1.0 and 2.0, a non-trainable buffer in the state dict, so the lift cannot shrink "
            "away), the six opening fractions appended raw (encoded width 2&middot;128 + 6 = 262) "
            "and a trunk of five 320-wide SiLU layers; 628 622 trainable parameters, the "
            "temperature head reading the lift directly (270 inputs) instead of the trunk. "
            "The velocity "
            "is the v7 buoyancy/pressure ansatz: "
            "<code>u&#771; = &psi;(&mu;) &#8467;(x) (u<sub>raw</sub> + &Delta;&theta;<sub>in</sub> "
            "b<sub>u</sub>)</code> and "
            "<code>p&#771; = p<sub>raw</sub> + &psi;(&mu;) &Delta;&theta;<sub>in</sub> "
            "b<sub>p</sub></code>, with a four-output buoyancy branch <code>(b<sub>u</sub>, "
            "b<sub>p</sub>)</code> that is multiplied by the temperature contrast so an isothermal "
            "input is exactly the isothermal model and a shut room is exactly at rest. Velocity is "
            "zero on every wall by construction (a mask inside the forward pass). The temperature "
            "head is a bounded mixing fraction between &theta;<sub>room</sub> and "
            "&theta;<sub>in</sub>: one mixing logit per window, each gated by that window's own "
            "shut factor, combined as 1 - &prod;<sub>k</sub> (1 - &mu;<sub>gate,k</sub> "
            "&sigma;(z<sub>k</sub>)) (equation 9), so a shut window contributes exactly zero "
            "everywhere, and the quiescent envelope sends a shut room to &theta;<sub>room</sub> "
            "exactly. The temperature field "
            "feeds back into the vertical momentum through the Richardson number (buoyancy). "
            "Training uses only the STL geometry and the sampled conditions: no measured data "
            "enters the loss, and the audit measures internal physical consistency. The progress "
            "figure draws three steady scenarios (all windows at 0.3, window 2 alone at 0.8, and "
            "the low-speed buoyant corner at 0.08) on one speed and one temperature scale.</p>"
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
                "The thermal schedule (3 steady stages, 36 000 iterations in the shipped "
                "config).",
            ),
            Command(
                "uv run python training/train_rans_temperature.py --resume "
                "outputs/<date>/<tag>/model_latest.pth",
                "Continue exactly; the architecture string is checked first.",
            ),
            Command(
                "uv run python training/train_rans_temperature.py --warm-start "
                "outputs/<date>/<tag>/model_final.pth",
                "Seed the weights from another v12 thermal checkpoint "
                "(fourier_mlp_v12_steady_msrff) is the only accepted source: the network has "
                "a fixed Fourier lift, an 11-column input, a SiLU trunk and a six-channel "
                "thermal head, and an earlier weight set does not fit that shape (the frequency "
                "matrix is a buffer). Fresh optimiser, stage 1.",
            ),
        ),
        inputs=(
            "<code>[x&#771;, y&#771;, z&#771;, &mu;<sub>1</sub> &hellip; "
            "&mu;<sub>6</sub>, &theta;<sub>in</sub>, &theta;<sub>room</sub>]</code> &mdash; 11 "
            "dimensionless columns: room coordinates scaled by <code>L_ref = 7.7359 m</code> "
            "from the box centre, the six window opening fractions in <code>[0, 1]</code>, and "
            "the inlet and room temperatures as "
            "<code>&theta; = (T &minus; 10 &deg;C)/30 &deg;C</code> (20 &deg;C is 1/3, "
            "40 &deg;C is 1)."
        ),
        outputs=(
            "<code>[u&#771;, v&#771;, w&#771;, p&#771;, &theta;]</code> &mdash; velocity "
            "(the quiescent gate times the wall mask times the base head plus the thermal "
            "velocity branch), pressure (the base head plus the gated thermal-pressure branch), "
            "and temperature from the bounded mixing fraction. "
            "Physical units: <code>u = U_ref u&#771;</code> "
            "(<code>U_ref = 12.5101 m/s</code>), <code>p = &rho; U_ref&sup2; p&#771;</code> "
            "(<code>&rho; = 1.204 kg/m&sup3;</code>), <code>T = 10 &deg;C + 30 &deg;C "
            "&middot; &theta;</code>."
        ),
        checkpoint=(
            "Written by <code>save_checkpoint</code>, key <code>model_arch</code> = "
            "<code>fourier_mlp_v12_steady_msrff</code>. Keys: <code>model</code> (state dict, "
            "including the fixed <code>frequencies</code> buffer of shape "
            "<code>(3, 128)</code>), "
            "<code>model_arch</code>, <code>model_shape</code> (<code>n_f</code> = 128, "
            "<code>width</code> = 320, <code>layers</code> = 5, "
            "<code>fourier_scales</code> = [1.0, 2.0], "
            "<code>in_features</code> = 11, "
            "<code>out_features</code> = 5), <code>mask</code> (distance volume, origin, "
            "spacing, dims, delta_wall, sealed_low, sealed_high, inlet_low, inlet_high), "
            "<code>config</code> (the "
            "whole RunConfig: u_max, nu, t_min, t_max, t_ref_kelvin, gravity, pr_laminar, "
            "pr_turbulent, window_edges, grid_dims, network sizes, stage lengths, floors, "
            "seed, tag), <code>scales</code> (centre, l_ref, u_ref, re_0, u_max, window_edges, "
            "h_room, delta_wall, delta_frame, t_min, t_span, ri_0, pr_laminar, pr_turbulent), "
            "<code>stage_index</code>, "
            "<code>stage_step</code>, <code>iteration</code>, <code>optimiser</code>, "
            "<code>balancer_weights</code>, <code>history</code>. The run manifest carries "
            "<code>network</code> (model_arch, n_f 128, width 320, layers 5, "
            "fourier_scales [1.0, 2.0]) and the room's scales. It is a resume "
            "file, not a serving file."
        ),
        equations=(
            Equation(
                "1 &middot; continuity",
                r"\nabla\cdot\tilde{\mathbf{u}} = "
                r"\frac{\partial \tilde{u}_j}{\partial \tilde{x}_j} = 0",
            ),
            Equation(
                "2 &middot; steady momentum (i = x, y, z; buoyancy in z only)",
                r"\tilde{u}_j \frac{\partial \tilde{u}_i}{\partial \tilde{x}_j} + "
                r"\frac{1}{2}\tilde{u}_i \frac{\partial \tilde{u}_j}{\partial \tilde{x}_j} + "
                r"\frac{\partial \tilde{p}}{\partial \tilde{x}_i} - "
                r"2 \frac{\partial \tilde{\nu}_{\mathrm{eff}}}{\partial \tilde{x}_j} "
                r"\tilde{S}_{ij} - \tilde{\nu}_{\mathrm{eff}} \left( "
                r"\frac{\partial^2 \tilde{u}_i}{\partial \tilde{x}_j^2} + "
                r"\frac{\partial}{\partial \tilde{x}_i} "
                r"\frac{\partial \tilde{u}_j}{\partial \tilde{x}_j} \right) - "
                r"\mathrm{Ri}_0 (\theta - \theta_{\mathrm{room}}) \, \delta_{iz} = 0",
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
                "4 &middot; mixing length, wall mask and quiescent gate (inside the forward pass)",
                r"l_m = \frac{H}{10} \tanh \left( 0.41 \frac{d_{\mathrm{wall}}}{H/10} \right), "
                r"\quad \ell(x) = \tanh \left( \frac{d_{\mathrm{wall}}}{0.12\,\mathrm{m}} \right), "
                r"\quad \psi(\mu) = \tanh \left( \frac{\sum_k \mu_k}{0.004} \right)",
            ),
            Equation(
                "5 &middot; energy (steady temperature transport)",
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
                r"\frac{\tilde{\nu}_{t,\mathrm{en}}}{\mathrm{Pr}_{\mathrm{turb}}}, \quad "
                r"\tilde{\nu}_{t,\mathrm{en}} = 0.03874 \, "
                r"|\tilde{u}|_{\epsilon_{\mathrm{en}}} \frac{l_m}{L_{\mathrm{ref}}}, \quad "
                r"\epsilon_{\mathrm{en}} = 0.05,\ 0.025,\ 0.015 \ \text{(stages 1, 2, 3)}, \quad "
                r"\tilde{\alpha}_{\mathrm{lam}} = "
                r"\frac{\tilde{\nu}_{\mathrm{lam}}}{\mathrm{Pr}_{\mathrm{lam}}}, \quad "
                r"\mathrm{Pr}_{\mathrm{lam}} = 0.71, \quad "
                r"\mathrm{Pr}_{\mathrm{turb}} = 0.85",
            ),
            Equation(
                "7 &middot; window inlet velocity (Dirichlet, normal to the aperture)",
                r"\tilde{\mathbf{u}}_{\mathrm{win}} = \frac{u_{\max}}{U_{\mathrm{ref}}} \, "
                r"\mu_k \, \mathrm{frame}(x) \, \mathbf{n}_{\mathrm{in}}, "
                r"\quad \mathrm{frame}(x) = \tanh \left( \frac{d_{\mathrm{edge}}}{0.05\,\mathrm{m}} \right)",
            ),
            Equation(
                "8 &middot; window inlet temperature (self-switching blend)",
                r"\theta_{\mathrm{win}} = \gamma_k \theta_{\mathrm{in}} + "
                r"(1 - \gamma_k) \theta_{\mathrm{room}}, \quad "
                r"\gamma_k = \tanh \left( \frac{\mu_k}{0.004} \right) \mathrm{frame}(x)",
            ),
            Equation(
                "9 &middot; temperature head (bounded six-channel mixing fraction)",
                r"\theta = \theta_{\mathrm{room}} + "
                r"(\theta_{\mathrm{in}} - \theta_{\mathrm{room}}) \, "
                r"\psi(\mu) \left[ 1 - \prod_{k=1}^{6} \left( 1 - "
                r"\tanh\left(\frac{\mu_k}{0.004}\right) \sigma(z_k) \right) \right]",
            ),
            Equation(
                "10 &middot; velocity and pressure ansatz with the buoyancy branch (v7)",
                r"\tilde{\mathbf{u}} = \psi(\mu) \ell(x) \left( "
                r"\mathbf{u}_{\mathrm{raw}} + (\theta_{\mathrm{in}} - \theta_{\mathrm{room}}) "
                r"\mathbf{b}_u \right), \quad "
                r"\tilde{p} = p_{\mathrm{raw}} + "
                r"\psi(\mu) (\theta_{\mathrm{in}} - \theta_{\mathrm{room}}) b_p",
            ),
            Equation(
                "11 &middot; buoyancy number",
                r"\mathrm{Ri}_0 = \frac{g \beta \, \Delta T \, L_{\mathrm{ref}}}"
                r"{U_{\mathrm{ref}}^2} = 0.0488",
            ),
            Equation(
                "12 &middot; loss floors over the 12 balanced keys (continuity, momentum x/y/z, "
                "energy, windows, windows_t, doors, walls_t, flux, slab_flux, door_flux)",
                r"\text{floor sum} = 2.0 + 2.0 + 2.0 + 0.5 + 0.5 + 1.5 + 1.5 + 0.25 + "
                r"0.75 + 0.75 + 0.25 = 12.0 \le 12",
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
                    "<code>u = U_ref &middot; u&#771;</code> in m/s. Zero on walls by the mask "
                    "and zero everywhere when every window is shut."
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
                "u<sub>raw</sub>, p<sub>raw</sub>",
                (
                    "The base heads of the network: <code>Linear(320, 3)</code> and "
                    "<code>Linear(320, 64) &rarr; SiLU &rarr; Linear(64, 1)</code> on the trunk "
                    "trunk output."
                ),
            ),
            (
                "b<sub>u</sub>, b<sub>p</sub>",
                (
                    "The four-output buoyancy branch on the trunk output plus the temperature "
                    "columns: three velocity corrections and one thermal-pressure perturbation, "
                    "zero at initialisation and multiplied by the temperature contrast "
                    "&theta;<sub>in</sub> &minus; &theta;<sub>room</sub>."
                ),
            ),
            (
                "&Delta;&theta;<sub>in</sub>",
                (
                    "<code>&theta;<sub>in</sub> &minus; &theta;<sub>room</sub></code>: the "
                    "temperature contrast that gates the buoyancy branch; 0 on an isothermal "
                    "input."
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
                    "Metres from the point to the nearest wall, sealed pane or shut inlet "
                    "aperture, interpolated from the distance grid and capped analytically by "
                    "the two closed end panes and the apertures of the six inlets that are shut."
                ),
            ),
            (
                "&delta;<sub>wall</sub>",
                "0.12 m, thickness of the hard no-slip layer.",
            ),
            (
                "&delta;<sub>inlet</sub>",
                (
                    "10<sup>&minus;3</sup>, width of the shut-inlet gate "
                    "(<code>INLET_MASK_DELTA</code>): the wall distance of inlet k is the "
                    "aperture distance when &mu;<sub>k</sub> = 0 (a wall: &ell; = 0, "
                    "&#363; = 0 on the pane) and the uncapped distance by "
                    "&mu;<sub>k</sub> = 0.01 (<code>tanh(10) = 1</code> in float32), so the "
                    "low-speed sparse rows are not attenuated."
                ),
            ),
            (
                "&#8467;(x)",
                (
                    "Wall mask <code>tanh(d<sub>wall</sub> / &delta;<sub>wall</sub>)</code>: 0 on "
                    "the wall and on a shut inlet aperture, &rarr; 1 in the core."
                ),
            ),
            (
                "&psi;(&mu;)",
                (
                    "Quiescent gate <code>tanh(&Sigma;<sub>k</sub> &mu;<sub>k</sub> / 0.004)</code> "
                    "(<code>QUIESCENT_DELTA</code> = 0.004): exactly 0 when all six windows are "
                    "shut, 0.987 at a single window opened to 0.01."
                ),
            ),
            (
                "z<sub>k</sub>",
                (
                    "Logit the temperature head emits for window k (<code>self.temperature</code>, "
                    "six outputs, reading <code>encoded</code> plus &theta;<sub>in</sub>, "
                    "&theta;<sub>room</sub> and &mu;<sub>gate</sub> = 270 inputs). Zero weights, "
                    "bias -4: &sigma;(-4) = 0.018 per window, so the all-open step-0 mixing "
                    "fraction is 1 - (1 - 0.018)<sup>6</sup> = 0.103."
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
                    "&epsilon;&sup2;)</code> of the momentum closure, so it is differentiable at "
                    "zero speed. The energy equation uses &epsilon;<sub>en</sub>."
                ),
            ),
            (
                "&epsilon;<sub>en</sub>",
                (
                    "stage-annealed background speed floor of the energy equation "
                    "(<code>ENERGY_EPS_U_STAGES</code> = 0.05, 0.025, 0.015; 0.015 alone under "
                    "<code>--fine-only</code>): a stagnant pocket carries "
                    "&alpha;&#771;<sub>eff</sub> &asymp; 3.7&times;10<sup>&minus;5</sup> "
                    "(0.0036 m&sup2;/s) at the 0.02 reference and relaxes to "
                    "&theta;<sub>room</sub>; &alpha;&#771;<sub>eff</sub> is linear in "
                    "&epsilon;<sub>en</sub> at standstill, so stage 1 is 2.5&times; the 0.02 "
                    "reference and stage 3 is 0.75&times;. "
                    "<code>l<sub>m</sub></code> keeps the wall damping, so at a wall "
                    "&alpha;&#771;<sub>eff</sub> falls back to its laminar value."
                ),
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
                    "temperature, on the same &theta; scale."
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
                    "<code>&alpha;&#771;<sub>lam</sub> + "
                    "&nu;&#771;<sub>t,en</sub>/Pr<sub>turb</sub></code>, the total dimensionless "
                    "thermal diffusivity in the energy equation. Its gradient is evaluated once "
                    "and detached, and the velocity it advects is detached too, so the thermal "
                    "term cannot pull the velocity field. The residual is divided by "
                    "<code>clamp(sqrt(|u&#771;|&sup2; + &epsilon;<sub>en</sub>&sup2;) / "
                    "(5 &epsilon;<sub>en</sub>), "
                    "max 1)</code> (<code>ENERGY_TRANSPORT_RATIO</code> = 5, the same 0.2 "
                    "standstill divisor at every stage), 1.0 on the all-shut row."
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
                    "<code>tanh(&mu;<sub>k</sub>/0.004) &middot; frame(x)</code> "
                    "&mdash; 1 in the open core, 0 on the sash or when the window is shut."
                ),
            ),
            (
                "logit",
                "The raw output of the temperature head before the sigmoid.",
            ),
            (
                "&sigma;",
                "The logistic sigmoid of the temperature head: the mixing fraction lies in (0, 1).",
            ),
            (
                "`--smoke`",
                (
                    "10 iterations per stage on a 96x64x32 grid with two parameter vectors: the "
                    "cheap contract check, not a probe of the field."
                ),
            ),
            (
                "`--fine-only`",
                (
                    "One fine stage with no refinement and no coarse spin-up: "
                    "<code>--stage-fine</code> steps at <code>--lr</code>, one cosine to "
                    "&eta;<sub>min</sub> = 1.5 &times; 10<sup>&minus;5</sup>, an audit and "
                    "a progress figure every 4 000 steps. Its defaults are the warm-start "
                    "regime &mdash; 16 000 steps at 1 &times; 10<sup>&minus;4</sup> &mdash; so "
                    "<code>--warm-start &lt;checkpoint&gt; --fine-only</code> needs no numeric "
                    "flag. Persistent residual refinement is off in this stage because the "
                    "interior sampler already draws jet, door, aperture-edge and bulk points "
                    "fresh every step; on the fourth warm-start run the 1 320 persistent "
                    "anchors collected on the 0.12 m shut-pane no-slip rind and the continuity "
                    "residual tripled by step 12 000. It is the schedule a warm start uses, "
                    "and <code>--resume</code> must repeat it to match the checkpoint."
                ),
            ),
            (
                "`--points-per-slab`",
                (
                    "Points per slab plane per parameter vector (default 1 024, smoke 64): each "
                    "plane's flux is a sampled mean, so the term carries a 1/M variance floor; "
                    "1 024 points sit 4&times; below the 256-point floor, which was mostly what "
                    "the term measured at 256."
                ),
            ),
            (
                "`--audit-every`",
                (
                    "Steps between audits (default 10 000, 4 000 under <code>--fine-only</code>): "
                    "set it to the stage length so every stage boundary writes one."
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
                    "tangential target 0, at full speed in every stage; temperature: the blend of "
                    "equation 8 (full &theta;<sub>in</sub> in the open core, &theta;<sub>room</sub> "
                    "on the sash and when the window is shut). On a shut window the temperature is "
                    "structural, not a residual: the same inlet gate that makes the pane a wall "
                    "multiplies (&theta; &minus; &theta;<sub>room</sub>), so it is exactly "
                    "&theta;<sub>room</sub> on and in front of the pane."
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
                "loss keys",
                (
                    "there is no initial-condition term and no time term: the 13 logged loss keys "
                    "are momentum (x, y, z), continuity, energy, windows, windows_t, doors, "
                    "walls_t, flux, slab_flux, door_flux and sealed. The ReLoBraLo balancer "
                    "excludes sealed (structurally zero), so 12 keys carry weights. Two "
                    "ReLoBraLo groups are balanced separately (nine airflow terms: momentum "
                    "x/y/z, continuity, windows, doors, flux, slab_flux, door_flux; three "
                    "thermal terms: energy, windows_t, walls_t), so a thermal spike cannot take "
                    "the airflow budget. Every floor is the one listed in equation 12."
                ),
            ),
            (
                "the three steady stages",
                (
                    "stage 1: 12 000 steps at 8 &times; 10<sup>&minus;4</sup>, coarse budget "
                    "(5 280 interior points, no refinement); stage 2: 12 000 steps at "
                    "3 &times; 10<sup>&minus;4</sup>, full budget (8 800 interior points), no "
                    "refinement; stage 3: 12 000 steps at "
                    "8 &times; 10<sup>&minus;5</sup>, full budget, no refinement. No stage runs "
                    "persistent residual refinement: the interior sampler draws jet, door, "
                    "aperture-edge and bulk points fresh every step, and on the from-scratch "
                    "parent run 1 320 persistent anchors collected on the shut-pane rind "
                    "tripled the continuity residual while the divergence ratio stayed flat. Each "
                    "cosine ends at 5 % of its stage rate unless <code>Stage.eta_min</code> sets a "
                    "floor. <code>--fine-only</code> drops the coarse stage and runs one fine "
                    "stage with no refinement: 16 000 steps at 1 &times; "
                    "10<sup>&minus;4</sup> with a cosine floor of 1.5 &times; "
                    "10<sup>&minus;5</sup> and an audit every 4 000 steps; that is the "
                    "schedule a warm start uses and the defaults <code>--fine-only</code> "
                    "carries. All "
                    "stages train the same steady PDE on the same parameter distribution and "
                    "share one Adam; only the learning rate, the point budget and the balancer "
                    "are reset at a stage boundary."
                ),
            ),
            (
                "parameter sampling",
                (
                    "every step draws eight parameter vectors: two from a scrambled Sobol set "
                    "(non-isothermal), a single-window row at 0.2-1.0, a low-speed buoyant row "
                    "(one or two windows at 0.03-0.15), one all-shut isothermal row, one "
                    "all-open high-speed corner (0.80-1.00), one all-open low-speed row (a shared "
                    "base in 0.04-0.30 times a per-window factor in 0.75-1.25, clipped to "
                    "0.03-0.35) and one partial-open row (two to five windows, 0.15-1.0), so the "
                    "closed-room limit, the single-window response, the low-speed all-open corner "
                    "and the partially open room are always supervised."
                ),
            ),
        ),
        limits=(
            (
                "Data-free: the audit checks continuity, mass flux, wall asymptotics, the "
                "temperature bounds and parameter sensitivity, not measured air or temperature."
            ),
            (
                "The model is steady: it predicts the equilibrium field for one opening and "
                "temperature combination, not the room's filling transient after a window opens."
            ),
            "Temperature is one scalar field; humidity (water vapour) is not predicted here.",
            (
                "The near-wall band sets wall temperature to the room baseline; a real window or "
                "floor temperature difference is not modelled."
            ),
            (
                "The momentum residual reads &theta; detached: the energy and boundary thermal "
                "terms train the temperature head, not the momentum balance, so a cold plume "
                "cannot be erased by the vertical-momentum residual."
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
                "The audit records A1 (window inflow against door outflow), A2 (sealed-pane "
                "leakage), A3 (the all-shut field), A4 (volume integral of |div u| over "
                "U_ref/L_ref), A5 (the near-wall speed slope), A6 (single-window sensitivity), "
                "A7 (inlet delivery against the imposed profile), A8 (door split), A9 (door "
                "throughflow against the imposed inflow), A10 (monotonicity per window), A11 "
                "(temperature bounds), A12 (isothermal invariance), A13 (the buoyant vertical "
                "velocity difference) and A14 (the non-isothermal temperature deviation)."
            ),
            (
                "Checkpoints whose model_arch is not fourier_mlp_v12_steady_msrff are refused by "
                "--resume and by --warm-start: v12 is steady with an 11-column input and a "
                "six-channel thermal head, so an earlier weight set (the v8-v11 families) does "
                "not fit."
            ),
            (
                "The slab-flux planes are sampled, not integrated: <code>--points-per-slab</code> "
                "points per plane per parameter vector give the term a Monte Carlo floor that "
                "falls only as 1/M, which the balancer then has to work around."
            ),
            (
                "The interior continuity residual is divided by the row's mean opening "
                "(&mu;<sub>mean</sub>) clamped to [0.25, 0.50] over 0.50, so every row at or "
                "above &mu;<sub>mean</sub> 0.50 carries unit weight and a sparse row is "
                "boosted at most 4&times; (0.10 gave a single-window row 25&times; and took "
                "58.8 % of the continuity loss). The mass-balance residuals use the same "
                "upper clamp on q<sub>in</sub>/q<sub>ref</sub> with their own floors (0.08 and "
                "0.15), so a row at &mu; = 1.0 is not divided down either. The open-pane "
                "velocity boundary residual is divided by the row's widest opening "
                "(&mu;<sub>max</sub>) clamped to [0.10, 0.50] over 0.50 times "
                "&radic;(N<sub>open</sub>/6): an open pane's target speed scales with its own "
                "&mu;<sub>k</sub>, so a fixed relative error carries the same boundary loss "
                "(1/4 of the unit reference weight) on every open count and every opening up "
                "to 0.50. A shut pane is sealed structurally by the wall mask "
                "(&mu;<sub>k</sub> = 0 &rarr; &#8467; = 0), so its velocity residual is "
                "identically zero. The window temperature residual has no hard shut gate: its "
                "target is the self-switching blend of equation 8, so a shut pane (drive 0) "
                "targets &theta;<sub>room</sub>, and a mixed row splits its squared weight "
                "50/50 between the open and the shut panes "
                "(<code>balanced_window_weights</code>)."
            ),
            (
                "The energy equation's eddy diffusivity uses its own background speed floor "
                "&epsilon;<sub>en</sub> = 0.05, 0.025, 0.015 over the three stages (not the "
                "momentum closure's 1e-3), so stagnant air "
                "has the diffusivity needed to relax to &theta;<sub>room</sub>; the momentum "
                "viscosity is unchanged. The residual is normalised on local transport, at most "
                "5&times; (25&times; squared) in a dead zone. Because the flow is steady and "
                "low-speed, a shut window's ghost lobe 0.6-2 m into the room is a training "
                "artefact of that closure, not a resolved transient."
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
            "its gates S1-S6 compare it with closed-form expectations (S1 temperature against "
            "a 1-D Robin slab), and the audit's S7 block records the progress scenario's "
            "outdoor bounds at t = 300 s.</p>"
            "<p>The trained field is <code>phi0 + g(tau) * scale * delta_net</code>: one "
            "network, no frozen ventilation prior. The three head last layers are "
            "zero-initialised, so a fresh checkpoint returns the nine-sensor initial field "
            "<code>phi0</code> exactly at every <code>tau</code> and the field leaves it under "
            "the PDE loss. The network input is <code>[2 * 48 RFF features, tau, 89 "
            "conditioning features]</code> (186 columns); the random Fourier lift has the same "
            "1.5 frequency scale on x, y and z, feeds a modified MLP (width 256, 4 blocks), "
            "and the output adds the scaled deltas (1000 ppm, 0.015, 30 K) to phi0. All "
            "390 531 parameters are trainable. <code>g(tau) = 1 - exp(-(2 + 30 Q*) tau)</code> "
            "is the time gate: 0.065 at t = 10 s and 0.865 at t = 300 s in a shut room, 0.433 "
            "and 1.0 for one open window (Q* = 0.5).</p>"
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
            "<code>scalars_rff_mlp_v5</code>. Keys: <code>model_arch</code>, "
            "<code>model</code> (the single network: 390 531 parameters, all trainable, the "
            "three head last layers zero-initialised), "
            "<code>model_shape</code> (cond_dim, n_rff, width, layers, seed), <code>config</code>, "
            "<code>basis</code> (initial-field basis), <code>scales</code> (the three field "
            "scales), <code>flow</code> (path, sha256, "
            "model_arch, scales of the frozen backbone), <code>spots</code>, "
            "<code>anchor_coords</code>, <code>sensor_coords</code>, <code>iteration</code>, "
            "<code>stage_index</code>, <code>stage_step</code>, <code>optimiser</code> state, "
            "<code>balancer_weights</code>, <code>history</code>, <code>data_free</code>. "
            "The state dict holds only the trained network, so a scalar checkpoint predicts "
            "without the flow file. "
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
                r"Q_{\mathrm{in}} (\phi_{\mathrm{in}} - \langle \phi \rangle) - "
                r"\mathrm{loss}_{\mathrm{wall}} \right), \quad V = 413.44\,\mathrm{m^3}",
            ),
            Equation(
                "8 &middot; per-person sources",
                r"\mathrm{CO}_2:\ 5.5\,\mathrm{ppm\,m^3/s}, \quad "
                r"\mathrm{heat}:\ 70\,\mathrm{W}, \quad "
                r"\mathrm{H_2O}:\ 50\,\mathrm{g/h}, \quad "
                r"0 \le n_{\mathrm{people}} \le 40",
            ),
            Equation(
                "9 &middot; time gate, shut-room source parity and the global residual",
                r"g(\tau) = 1 - \exp(-(2 + 30 Q^*) \tau), \quad "
                r"E = \frac{t_{\mathrm{ref}}}{V} \frac{n_{\mathrm{people}} S_{\mathrm{person}}}"
                r"{\Delta \phi}, \quad "
                r"\kappa = \min\left(1, \max\left(0.22, \frac{E}{0.12}\right)\right), \quad "
                r"R = \frac{1}{\kappa \max\left(1, t_{\mathrm{ref}} Q_{\mathrm{in}} / V\right)}"
                r"\left( t_{\mathrm{ref}} \frac{d\langle \phi \rangle}{dt} - "
                r"\frac{t_{\mathrm{ref}}}{V} \left( n_{\mathrm{people}} S_{\mathrm{person}} + "
                r"Q_{\mathrm{in}} (\phi_{\mathrm{in}} - \langle \phi \rangle) - "
                r"\mathrm{loss}_{\mathrm{wall}} \right) \right) / \Delta \phi",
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
                "Q<sub>in</sub>, Q<sub>out</sub>",
                "Volume flow into the windows and out of the two doors in m&sup3;/s, used by "
                "the room-mean budget.",
            ),
            (
                "&phi;<sub>door</sub>",
                "Scalar mean on the door patches. <b>Not used</b>: the global budget is closed "
                "with the room mean &lang;&phi;&rang; of the bulk sample, so the outflow "
                "leaves at the mean the room is at.",
            ),
            (
                "Q*, g(&tau;)",
                (
                    "Dimensionless window flow <code>Q* = Q<sub>in</sub> / Q<sub>ref</sub></code> "
                    "and the time gate <code>g(&tau;) = 1 &minus; exp(&minus;(2 + 30 Q*) "
                    "&tau;)</code>: zero at t = 0, 0.865 at t = 300 s in a shut room, 1.0 for "
                    "one open window."
                ),
            ),
            (
                "E, &kappa;",
                (
                    "Shut-room source-parity divisor. <code>E = (t<sub>ref</sub>/V) "
                    "n<sub>people</sub> S<sub>person</sub> / &Delta;&phi;</code> is 0.1197 "
                    "(CO&#8322;), 0.0274 (H&#8322;O) and 0.0420 (T) at 30 people; "
                    "<code>&kappa; = min(1, max(0.22, E / 0.12))</code> divides the global "
                    "residual in every shut room (q<sub>in</sub> &le; 1e-6 m&sup3;/s), the "
                    "empty anchor row included: there E = 0 sits on the 0.22 floor, so a drift "
                    "out of a flat empty room is weighted 20.7&times; in L&sup2;. All three "
                    "budgets normalise to 0.12."
                ),
            ),
            (
                "&sigma;<sub>RFF</sub>",
                (
                    "Random Fourier feature scale: 1.5 on x, y and z (48 features per axis pair), "
                    "fixed at construction from seed 0."
                ),
            ),
            (
                "V",
                "413.44 m&sup3;, the fluid volume (fluid voxel count &times; cell volume) used by "
                "the room-mean budget; the bounding box is 444.8 m&sup3;.",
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
                "Global conservation term per scenario; the exchange is the room-mean "
                "form Q<sub>in</sub> (&phi;<sub>in</sub> &minus; &lang;&phi;&rang;), normalised "
                "by max(1, t<sub>ref</sub> Q<sub>in</sub> / V) and, in a shut room, "
                "divided by &kappa;.",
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
            (
                "The extremum bound (no point below the inflow or the initial minimum) is a "
                "soft hinge, not a hard clamp: one pooled penalty, the mean of u + u&sup2; with "
                "u the floor violation divided by the field span (linear, so the restoring "
                "gradient does not vanish at small violations), added to the interior PDE "
                "terms at weight 2.0 for interior, bulk and door-patch points; the empty shut anchor "
                "row is drawn flat (no spatial perturbation), so its N = 0 clamp is exact. The "
                "psychrometric condition is a squared soft penalty."
            ),
            (
                "Sampling: interior, window, door and wall times are warped to early "
                "transients (&tau; = U<sup>1.3</sup>); the global-budget point is uniform "
                "U(0, 1) so late-time equilibrium is covered."
            ),
            (
                "The S1 temperature gate compares with a 1-D Robin slab (0.7813 K at 30 "
                "people, alpha_eff = 7.29e-3 m&sup2;/s, Bi = 0.385, Fo = 3.03), against the "
                "0-D well-mixed 0.7430 K and adiabatic 1.2593 K; the three values are logged "
                "in the audit."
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
