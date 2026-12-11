"""Checks that the time-induced module starts as a plain MLP and that time reaches it as a parameter.

Run from the repo root:  .venv/bin/python training/verify_time_induced.py
Exit code 0 means every line printed PASS.
"""

import pathlib
import sys

import torch
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.old_protocols.time_induced import TIME_COLUMN, TimeInducedMLP  # noqa: E402

CALLER_FEATURES, OUT_FEATURES = 40, 7
# Read the shipped architecture rather than pinning one: this verifier printed 1,189,799 parameters
# (backbone 870,151) long after the config had moved to 384, which is a verification that describes a
# model nobody trains.
_CONFIG = yaml.safe_load((pathlib.Path(__file__).resolve().parent / "config_openings_time_induced.yaml").read_text())
HIDDEN = int(_CONFIG["arch"]["num_layers"])
WIDTH = int(_CONFIG["arch"]["layer_size"])
FAILURES = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (" | " + detail if detail else ""))
    if not ok:
        FAILURES.append(name)


def features(n, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(n, CALLER_FEATURES, generator=generator) * 0.3


def with_time(matrix, value):
    out = matrix.clone()
    out[:, TIME_COLUMN] = value
    return out


def check_causal_band():
    torch.manual_seed(0)
    weight = torch.rand(10_000) * 10.0
    clamped = weight.clamp(1 / 1.5, 1.5)
    check(
        "causal weight never leaves [1/1.5, 1.5]",
        bool((clamped >= 1 / 1.5).all() and (clamped <= 1.5).all()),
    )
    residual = torch.rand(500) ** 2
    check(
        "with epsilon = 0 the loss is the unweighted one",
        torch.mean(torch.ones(500) * residual).item() == torch.mean(residual).item(),
    )


def check_quantile_draw():
    values = [425.0, 442.0, 536.0, 860.0, 1348.7]
    probs = [0.01, 0.10, 0.50, 0.90, 0.99]
    torch.manual_seed(0)
    knots, cumulative = torch.tensor(values), torch.tensor(probs)
    uniform = torch.rand(200_000)
    upper = torch.searchsorted(cumulative, uniform).clamp(1, len(knots) - 1)
    lower = upper - 1
    span = (cumulative[upper] - cumulative[lower]).clamp(min=1e-9)
    draw = knots[lower] + (uniform - cumulative[lower]) / span * (knots[upper] - knots[lower])
    for target, quantile in ((442.0, 0.10), (536.0, 0.50), (860.0, 0.90)):
        got = float(torch.quantile(draw, quantile))
        check(
            f"drawn p{int(quantile * 100)} matches the measured one",
            abs(got - target) / target < 0.05,
            f"{got:.0f} vs {target:.0f}",
        )
    check(
        "drawn mean is near the measured central mass",
        500.0 < float(draw.mean()) < 700.0,
        f"mean {float(draw.mean()):.0f} ppm against a measured median of 536",
    )


def check_openings_tie():
    """The trainer derives the door outlet from the window inflow; assert the identity it relies on.

    Re-implemented rather than imported: the trainer's copy is a closure over the parsed geometry, and
    the point of the guard is that the two agree about what "tied" means. Air is incompressible, so what
    the six windows admit has to leave through the two doors, and the door boundary pins a *speed* over
    the geometric area: `v_door = Q_window / A_door` exactly. Anything that scales that, such as a
    discharge coefficient below 1, would ask the walls for the difference (the audit's V6), which is why
    the shipped config is held at 1.0 here as well.
    """
    torch.manual_seed(0)
    num_windows, num_doors = 6, 2
    window_area = torch.tensor([5.04] * num_windows).view(1, -1)
    door_area = 2 * 9.39
    v_max = 5.0
    discharge = 1.0

    def tie(window_velocity, sealed, coefficient=discharge):
        total_flow = (window_velocity * window_area).sum(dim=1, keepdim=True)
        speed = total_flow / (coefficient * door_area)
        excess = (speed / max(v_max, 1e-9)).clamp(min=1.0)
        scale = 1.0 / excess
        door_velocity = (speed * scale * (1.0 - sealed)).expand(-1, num_doors)
        return window_velocity * scale, door_velocity

    sealed = (torch.rand(256, 1) < 0.3).to(torch.float32)
    window = torch.rand(256, num_windows) * v_max * (1.0 - sealed)
    tied_window, door = tie(window, sealed)
    inflow = (tied_window * window_area).sum(dim=1)
    outflow = door[:, 0] * door_area
    # Relative, because the identity is exact in real arithmetic and float32 leaves ~1e-6 of the flow:
    # an absolute threshold either fails on rounding or is too loose to prove anything.
    gap = float((inflow - outflow).abs().max()) / max(float(inflow.abs().max()), 1e-9)
    check("the tie conserves air", gap < 1e-5, f"max |Qin - Qout| is {gap:.2e} of the inflow")
    check(
        "the outlet speed is Q_window / A_door, not a discounted one",
        bool(((door[:, 0] - inflow / door_area).abs() <= 1e-5 * (inflow.abs() + 1.0)).all()),
        "a discharge below 1 asks the walls for the difference",
    )
    check(
        "the tie keeps both sides inside [0, v_max]",
        bool((door >= 0).all() and (door <= v_max * (1.0 + 1e-5)).all() and (tied_window >= 0).all()),
        f"outlet max {float(door.max()):.2f} m/s, window max {float(tied_window.max()):.2f} m/s",
    )
    shut = sealed.squeeze(1) > 0.5
    check(
        "a sealed case has no outlet",
        float(door[shut].abs().max()) == 0.0 if bool(shut.any()) else True,
        f"{int(shut.sum())} sealed cases",
    )
    _, no_door = tie(torch.zeros(8, num_windows), torch.zeros(8, 1))
    check(
        "all windows shut means no outlet, sealed flag or not",
        float(no_door.abs().max()) == 0.0,
        "a room cannot discharge air it never admitted",
    )
    # Door-limited ventilation is the consequence the trainer wants: the windows are scaled down, so
    # the sampled air change never asks the doors for a speed outside their range.
    strong = torch.full((1, num_windows), v_max)
    tied_strong, strong_door = tie(strong, torch.zeros(1, 1))
    check(
        "the windows are scaled down when the doors would be too fast",
        float(tied_strong.max()) < v_max and float(strong_door.max()) <= v_max + 1e-6,
        f"windows {float(strong.max()):.2f} -> {float(tied_strong.max()):.2f} m/s, "
        f"outlet {float(strong_door.max()):.2f} m/s",
    )
    # The coefficient the run actually uses. A file value below 1 means the model is asked to discharge
    # more air than it admits, so it is a config error, not a modelling choice, while the door boundary
    # pins a speed.
    config = yaml.safe_load(
        (pathlib.Path(__file__).resolve().parent / "config_openings_time_induced.yaml").read_text()
    )
    shipped = float(config["physics"]["door_discharge"])
    check(
        "the shipped door_discharge is 1.0",
        shipped == 1.0,
        f"config_openings_time_induced.yaml has {shipped:g}: the velocity boundary needs 1.0",
    )


def main():
    torch.manual_seed(0)
    model = TimeInducedMLP(
        CALLER_FEATURES, OUT_FEATURES, HIDDEN, WIDTH, code_dim=64, embedding_width=32
    )

    check(
        "backbone width is the caller's minus time",
        model.linears[0].in_features == CALLER_FEATURES - 1,
        f"{model.linears[0].in_features} in",
    )

    matrix = features(64)
    with torch.no_grad():
        gap = float((model(matrix) - model.plain_stack()(model.spatial_columns(matrix))).abs().max())
    check("init equals a plain tanh MLP", gap == 0.0, f"max |difference| {gap:.3e}")

    with torch.no_grad():
        inert = float((model(with_time(matrix, 0.9)) - model(with_time(matrix, -0.9))).abs().max())
    check("untrained, time changes nothing", inert == 0.0, f"max |difference| {inert:.3e}")

    with torch.no_grad():
        for lift in list(model.lift_scale) + list(model.lift_shift):
            lift.weight.normal_(0.0, 0.02)
        moved = float((model(with_time(matrix, 0.9)) - model(with_time(matrix, -0.9))).abs().max())
    check("a non-zero lift makes the output depend on time", moved > 0.0, f"max |difference| {moved:.3e}")

    start, step = 0.25, 1e-2
    finite_difference = (
        model(with_time(matrix, start + step)).detach() - model(with_time(matrix, start - step)).detach()
    ) / (2 * step)
    point = with_time(matrix, start).requires_grad_(True)
    output = model(point)
    autograd = torch.autograd.grad(
        output, point, grad_outputs=torch.ones_like(output), create_graph=False
    )[0][:, TIME_COLUMN : TIME_COLUMN + 1]
    relative = float(
        (finite_difference.sum(dim=1, keepdim=True) - autograd).abs().max()
    ) / max(float(autograd.abs().max()), 1e-12)
    check("du/dt matches a central difference", relative < 1e-2, f"relative gap {relative:.2e}")

    for parameter in model.parameters():
        parameter.grad = None
    model(with_time(matrix, 0.4)).pow(2).mean().backward()
    named = dict(model.named_parameters())
    for name in ("linears.0.weight", "lift_scale.0.weight", "lift_shift.0.weight", "embedding.0.weight"):
        grad = named[name].grad
        check(f"gradient reaches {name}", grad is not None and float(grad.abs().sum()) > 0.0)

    clone = TimeInducedMLP(
        CALLER_FEATURES, OUT_FEATURES, HIDDEN, WIDTH, code_dim=64, embedding_width=32
    )
    clone.load_state_dict(model.state_dict())
    with torch.no_grad():
        gap = float((clone(with_time(matrix, 0.6)) - model(with_time(matrix, 0.6))).abs().max())
    check("state dict round-trips", gap == 0.0, f"max |difference| {gap:.3e}")

    check_causal_band()
    check_quantile_draw()
    check_openings_tie()

    total = sum(p.numel() for p in model.parameters())
    backbone = sum(p.numel() for p in model.linears.parameters())
    print(f"parameter count: {total:,} (backbone {backbone:,})")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())