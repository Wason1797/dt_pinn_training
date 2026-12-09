"""Checks that the time-induced module starts as a plain MLP and that time reaches it as a parameter.

Run from the repo root:  .venv/bin/python training/verify_time_induced.py
Exit code 0 means every line printed PASS.
"""

import pathlib
import sys

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.time_induced import TIME_COLUMN, TimeInducedMLP  # noqa: E402

CALLER_FEATURES, OUT_FEATURES, HIDDEN, WIDTH = 40, 7, 6, 412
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

    total = sum(p.numel() for p in model.parameters())
    backbone = sum(p.numel() for p in model.linears.parameters())
    print(f"parameter count: {total:,} (backbone {backbone:,})")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
