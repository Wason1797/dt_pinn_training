"""The optimiser's view: the eight scalar terms, the balancer, and one end-to-end step."""

from functools import lru_cache

from typing import Dict

import numpy as np
import torch

from training.rans_train import (
    Batch,
    GEOMETRY_DIR,
    LOSS_KEYS,
    LossBalancer,
    FourierMLP,
    SampleConfig,
    Stage,
    TermValues,
    batch_geometry,
    build_grids,
    fluid_seeds,
    fluid_voxels,
    load_geometry,
    reference_scales,
    sample_interior,
    sample_patch,
    scalar_losses,
    to_features,
    training_step,
)

DTYPE = torch.float64


def _need(value: float) -> torch.Tensor:
    return torch.tensor(value, dtype=DTYPE, requires_grad=True)


# --------------------------------------------------------------------------- balancer


def test_equal_terms_get_equal_weights():
    balancer = LossBalancer(["a", "b", "c"], warmup_steps=0)
    equal = {"a": _need(1e-2), "b": _need(1e-2), "c": _need(1e-2)}
    balancer.update(equal)  # first call only records L_init
    weights = balancer.update(equal)
    assert all(abs(weights[key] - 1.0) < 1e-9 for key in "abc"), weights


def test_a_stagnating_term_is_up_weighted():
    """One term holds its value while the others keep falling -- it gets pushed.

    The plan expected a flat loss set ([1e-2, 1e-4, 1e-4] for 50 steps) to push the stuck term above
    2. Measured: it does not, and that is the formula being right rather than the test being unlucky.
    ReLoBraLo weights *relative progress*: once all three are flat, ``r_prev = 1`` for all of them and
    the steady weights are equal. The up-weight appears while the others are still improving, which is
    the situation the scheme was designed for -- so the test now keeps them improving and pins the
    value the formula delivers (measured 1.58 with a 5x/step decay).
    """
    balancer = LossBalancer(["stuck", "a", "b"], warmup_steps=0)
    balancer.update({"stuck": _need(1e-2), "a": _need(1e-2), "b": _need(1e-2)})
    decay = 1.0
    for _ in range(50):
        decay *= 0.2
        weights = balancer.update(
            {"stuck": _need(1e-2), "a": _need(1e-2 * decay), "b": _need(1e-2 * decay)}
        )
    assert weights["stuck"] > 1.4, weights
    assert weights["stuck"] > 1.5 * weights["a"], weights
    assert abs(sum(weights.values()) - 3.0) < 1e-9


def test_weights_are_scale_invariant():
    """Scaling every term by the same factor must not move the weights.

    Both balancers carry the same generator seed: the random lookback draws from its own stream, and
    without that the two runs would take different rho decisions and the comparison would measure the
    RNG rather than the scaling.
    """
    one = LossBalancer(
        ["a", "b", "c"], warmup_steps=0, generator=torch.Generator().manual_seed(0)
    )
    ten = LossBalancer(
        ["a", "b", "c"], warmup_steps=0, generator=torch.Generator().manual_seed(0)
    )
    one.update({"a": _need(1e-2), "b": _need(3e-2), "c": _need(5e-3)})
    ten.update({"a": _need(1e-1), "b": _need(3e-1), "c": _need(5e-2)})
    for index in range(5):
        left = one.update(
            {
                "a": _need(1e-2 * 0.9**index),
                "b": _need(3e-2 * 0.8**index),
                "c": _need(5e-3 * 0.7**index),
            }
        )
        right = ten.update(
            {
                "a": _need(1e-1 * 0.9**index),
                "b": _need(3e-1 * 0.8**index),
                "c": _need(5e-2 * 0.7**index),
            }
        )
        assert np.allclose(
            [left[key] for key in "abc"], [right[key] for key in "abc"], atol=1e-9
        )


def test_weights_sum_to_the_number_of_terms():
    balancer = LossBalancer(["a", "b", "c", "d"], warmup_steps=0)
    balancer.update(
        {"a": _need(1.0), "b": _need(1.0), "c": _need(1.0), "d": _need(1.0)}
    )
    for scale in (1.0, 0.5, 2.0, 0.01):
        weights = balancer.update(
            {
                "a": _need(scale),
                "b": _need(scale * 2),
                "c": _need(scale / 3),
                "d": _need(scale * 5),
            }
        )
        assert abs(sum(weights.values()) - 4.0) < 1e-9, weights
        assert min(weights.values()) > 0.0


def test_a_static_balancer_is_all_ones():
    """--static-weights is the A/B arm, and it has to be exactly 1.0, not nearly-1."""
    balancer = LossBalancer(["a", "b"], enabled=False)
    balancer.update({"a": _need(1.0), "b": _need(1e-9)})
    assert balancer.update({"a": _need(1.0), "b": _need(1e-9)}) == {"a": 1.0, "b": 1.0}


def test_the_balancer_waits_for_warmup_before_recording_its_initial_reference():
    balancer = LossBalancer(["a", "b"], warmup_steps=2)
    first = balancer.update({"a": torch.tensor(1.0), "b": torch.tensor(1.0)})
    second = balancer.update({"a": torch.tensor(1.0), "b": torch.tensor(1e-9)})
    assert first == {"a": 1.0, "b": 1.0}
    assert second == {"a": 1.0, "b": 1.0}
    assert balancer.initial is None


def test_a_static_balancer_respects_its_floors():
    balancer = LossBalancer(["a", "b"], enabled=False, floors={"a": 2.0})
    weights = balancer.update({"a": torch.tensor(1.0), "b": torch.tensor(1.0)})
    assert weights == {"a": 2.0, "b": 1.0}


# --------------------------------------------------------------------------- losses


def test_scalar_losses_are_the_norms_they_claim_to_be():
    momentum = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], dtype=DTYPE)
    continuity = torch.tensor([[0.5], [0.5]], dtype=DTYPE)
    windows = torch.tensor([[1.0, -1.0, 0.0], [0.0, 2.0, 0.0]], dtype=DTYPE)
    doors = torch.zeros(2, 4, dtype=DTYPE)
    flux = torch.tensor([[0.3], [0.3]], dtype=DTYPE)
    stage = Stage(
        label="w1",
        window=1,
        iterations=10,
        lr=1e-3,
        transient=True,
        parameterised=True,
        points=SampleConfig(1, 1, 1, 1),
    )
    losses = scalar_losses(
        {
            "momentum": momentum,
            "continuity": continuity,
            "windows": windows,
            "doors": doors,
            "flux": flux,
            "ic": torch.zeros(2, 3, dtype=DTYPE),
        },
        stage,
    )
    assert list(losses) == [
        "momentum_x",
        "momentum_y",
        "momentum_z",
        "continuity",
        "windows",
        "doors",
        "flux",
        "ic",
    ]
    assert abs(float(losses["momentum_x"]) - 1.0) < 1e-12  # mean square of 1, 1
    assert abs(float(losses["momentum_y"]) - 4.0) < 1e-12
    assert abs(float(losses["continuity"]) - 0.25) < 1e-12
    assert abs(float(losses["windows"]) - 3.0) < 1e-12, (
        "squared row sums 1+1+0 = 2 and 0+4+0 = 4, mean 3; the L1 mean was 2"
    )
    assert abs(float(losses["flux"]) - 0.09) < 1e-12


def test_the_window_term_is_a_squared_error_scaled_to_unit_velocity():
    """An L1 gradient is +/-1 at 0.05 m/s and at 4.5 m/s, which is why `windows` never moved."""
    stage = Stage(
        label="s",
        window=0,
        iterations=1,
        lr=5e-4,
        transient=False,
        parameterised=True,
        points=SampleConfig(8, 8, 6, 0),
    )
    residual = torch.tensor([[0.4, 0.0, 0.0], [0.2, 0.0, 0.0]], dtype=DTYPE)
    plain = scalar_losses({"windows": residual}, stage)
    scaled = scalar_losses({"windows": residual}, stage, window_scale=6.260)
    assert abs(float(plain["windows"]) - (0.16 + 0.04) / 2) < 1e-12
    assert abs(float(scaled["windows"]) - 6.260 * (0.16 + 0.04) / 2) < 1e-12


def test_the_steady_stage_has_no_ic_term():
    stage = Stage(
        label="steady",
        window=0,
        iterations=10,
        lr=1e-3,
        transient=False,
        parameterised=True,
        points=SampleConfig(1, 1, 1, 1),
    )
    zeros = torch.zeros(2, 3, dtype=DTYPE)
    losses = scalar_losses(
        {
            "momentum": zeros,
            "continuity": torch.zeros(2, 1, dtype=DTYPE),
            "windows": zeros,
            "doors": zeros,
            "flux": torch.zeros(2, 1, dtype=DTYPE),
        },
        stage,
    )
    assert "ic" not in losses
    assert len(losses) == 7


# --------------------------------------------------------------------------- one step


@lru_cache(maxsize=1)
def _scene():
    geo = load_geometry(GEOMETRY_DIR)
    grids = build_grids(geo, dims=(96, 64, 32))
    fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geo))
    scales = reference_scales(
        geo, u_max=5.0, nu=1.51e-5, window_edges=(0.0, 15.0, 75.0, 300.0)
    )
    return geo, grids, fluid, scales


def _batch(batch_mu: int = 2, interior: int = 120) -> Batch:
    geo, grids, fluid, scales = _scene()
    rng = np.random.default_rng(0)
    geometry_arrays = batch_geometry(geo)
    mu = np.full((batch_mu, 6), 0.5)
    per_window, per_door = 8, 6

    sampled = sample_interior(interior, grids.mask, fluid, geo, rng)
    # every parameter vector gets its own copy of the interior points, so rows and mu agree
    interior_points = np.tile(sampled.points, (batch_mu, 1))

    window_rows, door_rows = [], []
    for patch in geo.inlets:
        window_rows.append(
            sample_patch(patch, batch_mu * per_window, rng).reshape(
                batch_mu, per_window, 3
            )
        )
    for patch in geo.doors:
        door_rows.append(
            sample_patch(patch, batch_mu * per_door, rng).reshape(batch_mu, per_door, 3)
        )
    window_points = np.stack(window_rows, axis=1)  # (B, 6, M, 3)
    door_points = np.stack(door_rows, axis=1)  # (B, 2, Q, 3)

    def features(
        points_m: np.ndarray, tau_value: float, points_per_mu: int
    ) -> torch.Tensor:
        """``points_per_mu`` is how many rows of ``points_m`` share one parameter vector."""
        shape = points_m.shape[:-1]
        flat = points_m.reshape(-1, 3)
        tau = np.full((len(flat), 1), tau_value)
        mu_rows = np.repeat(mu, points_per_mu, axis=0)
        return to_features(flat, tau, mu_rows, scales).reshape(*shape, 10)

    initial = to_features(
        sampled.points,
        np.zeros((len(sampled.points), 1)),
        np.repeat(mu[:1], len(sampled.points), axis=0),
        scales,
    )
    return Batch(
        interior=features(interior_points, 0.2, interior),
        windows=features(window_points, 0.2, 6 * per_window),
        doors=features(door_points, 0.2, 2 * per_door),
        initial=initial,
        previous=torch.zeros(len(sampled.points), 3, dtype=DTYPE),
        mu=torch.as_tensor(mu, dtype=DTYPE),
        point_counts=(per_window, per_door),
        **geometry_arrays,
    )


def test_a_few_steps_reduce_the_boundary_loss():
    """With only the window term weighted, Adam must drive it down -- the whole chain in one test."""
    geo, grids, fluid, scales = _scene()
    batch = _batch()
    torch.manual_seed(0)
    model = FourierMLP(n_f=16, width=32, layers=3).to(DTYPE)
    mask = None
    from training.rans_train import FluidMask

    mask = FluidMask(grids.mask, delta_wall=0.12).to(DTYPE)
    stage = Stage(
        label="w1",
        window=1,
        iterations=40,
        lr=5e-3,
        transient=True,
        parameterised=True,
        points=SampleConfig(120, 8, 6, 0),
    )
    weights: TermValues = {
        "momentum_x": 0.0,
        "momentum_y": 0.0,
        "momentum_z": 0.0,
        "continuity": 0.0,
        "windows": 1.0,
        "doors": 0.0,
        "flux": 0.0,
        "sealed": 0.0,
        "ic": 0.0,
    }
    optimiser = torch.optim.Adam(model.parameters(), lr=stage.lr)
    balancer = LossBalancer(list(weights), enabled=False)

    first = None
    for _ in range(40):
        optimiser.zero_grad()
        loss, row = training_step(model, mask, batch, scales, stage, balancer, weights)
        loss.backward()
        optimiser.step()
        if first is None:
            first = row["windows"]
    assert row["windows"] < 0.5 * first, (first, row["windows"])


def test_the_step_uses_this_windows_dt_tau():
    """Window 1 divides the transient term by 24.26 and window 3 by 363.87 -- never one value."""
    geo, grids, fluid, scales = _scene()
    from training.rans_train import FluidMask

    mask = FluidMask(grids.mask, delta_wall=0.12).to(DTYPE)
    batch = _batch(batch_mu=1, interior=40)
    model = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    # weight the momentum term: the transient coefficient is inside it, and nowhere else
    weights: TermValues = {
        "momentum_x": 1.0,
        "momentum_y": 0.0,
        "momentum_z": 0.0,
        "continuity": 0.0,
        "windows": 0.0,
        "doors": 0.0,
        "flux": 0.0,
        "sealed": 0.0,
        "ic": 0.0,
    }
    balancer = LossBalancer(list(weights), enabled=False)

    rows = {}
    for window in (1, 3):
        stage = Stage(
            label=f"w{window}",
            window=window,
            iterations=1,
            lr=1e-3,
            transient=True,
            parameterised=True,
            points=SampleConfig(40, 8, 6, 4),
        )
        _, row = training_step(model, mask, batch, scales, stage, balancer, weights)
        rows[window] = row
    assert abs(rows[1]["dt_tau"] - 24.257) < 5e-2
    assert abs(rows[3]["dt_tau"] - 363.855) < 5e-1
    assert rows[1]["momentum_x"] > 0.0 and rows[3]["momentum_x"] > 0.0
    # The two windows are different equations, and the difference is measurable -- but small, and
    # that is a property of the split lift, not a defect in the wiring: with tau entering the gates
    # linearly instead of through sin(2*pi*0.5*tau), du/dtau at initialisation is ~1 % of the
    # velocity's spatial variation, so the transient term is ~2e-5 of the residual (measured:
    # momentum_x 1.9447e-01 against 1.9447e-01, ratio 1.000023). Before the lift changed, the same
    # ratio differed in the second digit. The exact statement is that dt_tau enters:
    difference = rows[1]["momentum_x"] - rows[3]["momentum_x"]
    assert difference > 0.0, (rows[1]["momentum_x"], rows[3]["momentum_x"])
    assert difference > 1e-9 * rows[3]["momentum_x"], difference


def test_chunked_accumulation_reproduces_the_full_batch_gradient():
    """Three chunks must give the same gradient as one graph, or chunking changes the model."""
    geo, grids, fluid, scales = _scene()
    from training.rans_train import FluidMask, accumulate_step, training_step

    mask = FluidMask(grids.mask, delta_wall=0.12).to(DTYPE)
    stage = Stage(
        label="w1",
        window=1,
        iterations=1,
        lr=1e-3,
        transient=True,
        parameterised=False,
        points=SampleConfig(60, 8, 6, 4),
    )
    weights: TermValues = {
        "momentum_x": 1.0,
        "momentum_y": 1.0,
        "momentum_z": 1.0,
        "continuity": 1.0,
        "windows": 1.0,
        "doors": 1.0,
        "flux": 1.0,
        "sealed": 1.0,
        "ic": 1.0,
    }
    batch = _batch(batch_mu=1, interior=60)

    def gradients(chunks: int, seed: int) -> Dict[str, torch.Tensor]:
        torch.manual_seed(seed)
        model = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
        model.zero_grad(set_to_none=True)
        balancer = LossBalancer(list(weights), enabled=False)
        if chunks == 1:
            loss, _ = training_step(
                model, mask, batch, scales, stage, balancer, weights
            )
            loss.backward()
        else:
            accumulate_step(
                model, mask, batch, scales, stage, balancer, weights, chunks
            )
        return {
            name: parameter.grad.clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }

    whole = gradients(1, seed=0)
    for chunks in (2, 3, 6):
        split = gradients(chunks, seed=0)
        assert set(whole) == set(split)
        for name in whole:
            assert torch.allclose(whole[name], split[name], rtol=1e-10, atol=1e-12), (
                f"{chunks} chunks changed the gradient of {name}"
            )


def test_a_chunked_step_reports_the_full_batch_terms():
    """The row the balancer sees must be the whole-batch mean, not the last chunk's."""
    geo, grids, fluid, scales = _scene()
    from training.rans_train import FluidMask, accumulate_step, training_step

    mask = FluidMask(grids.mask, delta_wall=0.12).to(DTYPE)
    stage = Stage(
        label="w1",
        window=1,
        iterations=1,
        lr=1e-3,
        transient=True,
        parameterised=False,
        points=SampleConfig(60, 8, 6, 4),
    )
    weights: TermValues = {
        "momentum_x": 1.0,
        "momentum_y": 1.0,
        "momentum_z": 1.0,
        "continuity": 1.0,
        "windows": 1.0,
        "doors": 1.0,
        "flux": 1.0,
        "sealed": 1.0,
        "ic": 1.0,
    }
    batch = _batch(batch_mu=1, interior=60)

    torch.manual_seed(0)
    model = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    whole_loss, whole_row = training_step(
        model,
        mask,
        batch,
        scales,
        stage,
        LossBalancer(list(weights), enabled=False),
        weights,
    )

    torch.manual_seed(0)
    model = FourierMLP(n_f=8, width=16, layers=2).to(DTYPE)
    model.zero_grad(set_to_none=True)
    total, row, _ = accumulate_step(
        model,
        mask,
        batch,
        scales,
        stage,
        LossBalancer(list(weights), enabled=False),
        weights,
        3,
    )
    assert abs(total - float(whole_loss.detach())) < 1e-9, (
        total,
        float(whole_loss.detach()),
    )
    # compare every term both rows carry, taken from LOSS_KEYS rather than a hardcoded list: "sealed"
    # is absent from this batch (no closed-panel points) and a fixed tuple would KeyError on it
    common = [key for key in LOSS_KEYS if key in whole_row and key in row]
    assert len(common) >= 8, common
    for key in common:
        assert abs(row[key] - whole_row[key]) < 1e-9, key


def test_conservation_floors_bind_from_the_first_step():
    """update() returns early on its first call, before any end-of-update clamp.

    A floor applied only at the end would therefore leave the first step of every stage unfloored --
    including the first step of window 1, where the interior field is established.
    """
    import torch

    from training.rans_train import LossBalancer

    balancer = LossBalancer(
        ["continuity", "flux", "windows"],
        generator=torch.Generator().manual_seed(0),
        floors={"continuity": 5.0, "flux": 3.0},
    )
    first = balancer.update(
        {
            "continuity": torch.tensor(1.0),
            "flux": torch.tensor(1.0),
            "windows": torch.tensor(1.0),
        }
    )
    assert first["continuity"] >= 5.0, first
    assert first["flux"] >= 3.0, first
    for step in range(60):
        weights = balancer.update(
            {
                "continuity": torch.tensor(1e-6),
                "flux": torch.tensor(1e-6),
                "windows": torch.tensor(1.0 - 1e-7 * step),
            }
        )
        assert weights["continuity"] >= 5.0, (step, weights)


def test_a_balancer_without_floors_still_sums_to_k():
    """The documented invariant survives: floors default to empty, so nothing existing regresses."""
    import torch

    from training.rans_train import LossBalancer

    balancer = LossBalancer(
        ["a", "b", "c"], warmup_steps=0, generator=torch.Generator().manual_seed(0)
    )
    for _ in range(5):
        weights = balancer.update(
            {"a": torch.tensor(2.0), "b": torch.tensor(1.0), "c": torch.tensor(0.5)}
        )
    assert abs(sum(weights.values()) - 3.0) < 1e-9


def test_the_budget_goes_to_the_filling_phases():
    """The steady stage inherits the transients' structure, so under-training them caps it."""
    from training.rans_train import RunConfig, plan_stages

    stages = plan_stages(RunConfig())
    assert [stage.iterations for stage in stages] == [12_000, 6_000, 6_000, 8_000]
    assert sum(stage.iterations for stage in stages) == 32_000
    assert sum(s.iterations for s in stages if s.transient) / 32_000 > 0.70


def test_the_coarse_stages_stay_coarse_and_the_chunk_sets_memory():
    """Peak memory follows points_interior/interior_chunks, so the chunk is the thing to watch."""
    from training.rans_train import RunConfig, stage_points

    config = RunConfig()
    coarse, fine, steady = stage_points(config)
    assert coarse.n_interior == 6_150, (
        "the coarse stages are the same fraction of points_interior they always were"
    )
    assert fine.n_interior == 10_250
    assert steady.n_interior == 10_250
    assert fine.n_interior // config.interior_chunks == 10_250


def test_only_a_stage_that_asks_for_viscosity_gets_one():
    """The default is the exact RANS equation: 1/Re_0 with no artificial floor."""
    from training.rans_train import RunConfig, plan_stages

    stages = plan_stages(RunConfig())
    assert [stage.nu_floor for stage in stages] == [0.0, 0.0, 0.0, 0.0]


def test_the_rar_pool_is_scored_over_parameters_and_kept_spatial():
    """A pool carrying one mu bakes one inlet into the refinement: the mesh becomes a one-inlet mesh."""
    from training.rans_train import refine_by_residual

    rng = np.random.default_rng(0)
    pool = np.random.default_rng(1).random((500, 3))
    keep = np.random.default_rng(2).random((100, 3))

    def score(points):
        # a point's residual depends on mu as much as on x: the trainer's closure scores each point
        # at two parameter vectors and averages, so the stand-in here is a plain spatial function
        return 0.5 * (points[:, 0] ** 2 + 0.5 * points[:, 1] ** 2)

    refined = refine_by_residual(score, pool, keep, 0.15, rng)
    assert refined.shape == keep.shape, "spatial points: (N, 3) in, (N, 3) out"
    assert refined.shape[1] == 3
    replaced = int((refined != keep).any(axis=1).sum())
    assert replaced == round(0.15 * len(keep)), replaced
    # every replaced row must be one of the pool's highest-scoring members
    best = pool[np.argsort(score(pool))[::-1][:replaced]]
    for row in refined[(refined != keep).any(axis=1)]:
        assert (best == row).all(axis=1).any(), row
