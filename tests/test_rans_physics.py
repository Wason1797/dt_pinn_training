"""The physics: the masked field, its derivatives, and the residuals checked against hand derivatives."""

import math

import numpy as np
import pytest
import torch

from training.rans_train import (
    DOOR_GRAD_SCALE,
    Field,
    ModifiedFourierNet,
    Scales,
    continuity,
    door_residual,
    eddy_viscosity,
    evaluate,
    flux_residual,
    initial_condition,
    jacobian,
    laplacian_from_jacobian,
    momentum_residual,
    window_residual,
)

DTYPE = torch.float64


def _scales() -> Scales:
    return Scales(
        centre=np.zeros(3),
        l_ref=1.0,
        u_ref=1.0,
        re_0=1.0,
        u_max=1.0,
        window_edges=(0.0, 15.0, 75.0, 300.0),
        d_tau=(24.26, 97.03, 363.87),
    )


def _trig_field(nu: float = 0.3, compressible: bool = False):
    """u = (sin y cos z, 0, 0): divergence-free, advection-free, laplacian = -2 sin y cos z."""
    points = torch.rand(40, 3, dtype=DTYPE) * 2.0 - 1.0
    x = points.detach().clone().requires_grad_(True)
    uvw = torch.zeros(points.shape[0], 3, dtype=DTYPE)
    uvw = uvw.clone()
    sine = torch.sin(x[:, 1]) * torch.cos(x[:, 2])
    first = sine if not compressible else sine + x[:, 0]
    uvw = torch.stack([first, torch.zeros_like(first), torch.zeros_like(first)], dim=1)
    jac = jacobian(uvw, x)
    lap = laplacian_from_jacobian(jac, x)
    # a live graph, for two reasons: autograd refuses a constant, and a nonzero gradient is the only
    # way a wrong dp/dx term shows up at all
    pressure = 0.5 * x[:, 0:1]
    nu_eff = nu * torch.ones_like(pressure)
    return uvw, pressure, x, nu_eff, jac, lap


def test_momentum_residual_matches_the_hand_derivative():
    """Constant nu, zero pressure, div-free: R = -nu * laplacian(u), and the laplacian is analytic."""
    nu = 0.3
    uvw, pressure, x, nu_eff, jac, lap = _trig_field(nu)
    residual = momentum_residual(uvw, pressure, x, nu_eff, jac=jac, lap=lap)
    sine = torch.sin(x[:, 1]) * torch.cos(x[:, 2])
    # dp/dx = 0.5, and it belongs in the x component only: dp/dy and dp/dz are zero
    expected = torch.stack(
        [2.0 * nu * sine + 0.5, torch.zeros_like(sine), torch.zeros_like(sine)], dim=1
    )
    assert torch.allclose(residual, expected, atol=1e-10)
    # and it is not zero: a test on a field where every term vanishes proves nothing
    assert float(residual.abs().max()) > 1e-3


def test_the_divergence_term_is_present_and_priced():
    """On a field whose divergence varies, dropping nu*dR_cont/dx changes the residual by exactly nu.

    u = (x**2/2, 0, 0) gives div = x, d(div)/dx = 1 and laplacian(u_x) = 1, so the viscous term is
    -nu*(1 + 1) with the divergence kept and -nu*1 without it -- a difference of nu in the x component
    and nothing anywhere else. This is the term an earlier draft dropped as "small"; on a
    compressible field it was 71 % of the residual.
    """
    nu = 0.3
    points = torch.rand(40, 3, dtype=DTYPE) * 2.0 - 1.0
    x = points.detach().clone().requires_grad_(True)
    zeros = torch.zeros(points.shape[0], dtype=DTYPE)
    uvw = torch.stack([0.5 * x[:, 0] ** 2, zeros, zeros], dim=1)
    jac = jacobian(uvw, x)
    lap = laplacian_from_jacobian(jac, x)
    pressure = 0.5 * x[:, 0:1]
    nu_eff = nu * torch.ones_like(pressure)

    kept = momentum_residual(
        uvw, pressure, x, nu_eff, jac=jac, lap=lap, keep_divergence=True
    )
    dropped = momentum_residual(
        uvw, pressure, x, nu_eff, jac=jac, lap=lap, keep_divergence=False
    )
    # the advection is (u.grad)u + u*div/2 = x**3/2 + x**3/4: the skew-symmetric form, not the
    # textbook one, and it does NOT vanish for this field
    advection = 0.75 * x[:, 0] ** 3
    assert torch.allclose(kept[:, 0], advection + 0.5 - 2.0 * nu, atol=1e-10)
    assert torch.allclose(dropped[:, 0], advection + 0.5 - nu, atol=1e-10)
    difference = (kept - dropped).abs()
    assert torch.allclose(
        difference[:, 0], torch.full_like(difference[:, 0], nu), atol=1e-10
    )
    assert float(difference[:, 1:].max()) < 1e-10


def test_continuity_is_the_trace_of_the_jacobian():
    uvw, _, x, _, jac, _ = _trig_field()
    assert torch.allclose(
        continuity(
            Field(
                coords=x,
                uvw=uvw,
                pressure=torch.zeros(40, 1, dtype=DTYPE),
                jacobian=jac,
                laplacian=None,
                mask=torch.ones(40, 1, dtype=DTYPE),
                wall_distance=torch.ones(40, 1, dtype=DTYPE),
            )
        ).flatten(),
        jac.diagonal(dim1=1, dim2=2).sum(dim=1),
        atol=1e-12,
    )


def test_transient_coefficient_needs_both_halves():
    uvw, pressure, x, nu_eff, jac, lap = _trig_field()
    with pytest.raises(ValueError):
        momentum_residual(
            uvw, pressure, x, nu_eff, dt_tau=24.26, du_dtau=None, jac=jac, lap=lap
        )
    du = torch.ones_like(uvw)
    steady = momentum_residual(uvw, pressure, x, nu_eff, jac=jac, lap=lap)
    unsteady = momentum_residual(
        uvw, pressure, x, nu_eff, dt_tau=24.26, du_dtau=du, jac=jac, lap=lap
    )
    assert torch.allclose(
        unsteady - steady, torch.full_like(steady, 1.0 / 24.26), atol=1e-12
    )


def test_eddy_viscosity_vanishes_on_the_wall_and_is_finite_at_zero_speed():
    speed = torch.zeros(2, 3, dtype=DTYPE, requires_grad=True)
    distance = torch.tensor([[0.0], [1.0]], dtype=DTYPE, requires_grad=True)
    value = eddy_viscosity(speed, distance, h_room=3.1, l_ref=7.74)
    assert float(value[0].detach()) < 1e-12
    assert float(value[1].detach()) > 0.0
    gradient = torch.autograd.grad(value.sum(), speed)[0]
    assert torch.isfinite(gradient).all()


def test_window_residual_is_zero_on_the_target_and_minus_it_at_rest():
    field = Field(
        coords=torch.zeros(3, 3, dtype=DTYPE),
        uvw=torch.tensor([[0.0, -2.0, 0.0]] * 3, dtype=DTYPE),
        pressure=torch.zeros(3, 1, dtype=DTYPE),
        jacobian=None,
        laplacian=None,
        mask=torch.ones(3, 1, dtype=DTYPE),
        wall_distance=torch.ones(3, 1, dtype=DTYPE),
    )
    patch_index = torch.zeros(3, dtype=torch.long)
    mu = torch.tensor([[0.5, 0.0, 0.0, 0.0, 0.0, 0.0]] * 3, dtype=DTYPE)
    frame = torch.ones(3, 1, dtype=DTYPE)
    inward = torch.tensor([[0.0, -1.0, 0.0]] * 3, dtype=DTYPE)
    ramp = torch.ones(3, 1, dtype=DTYPE)
    residual = window_residual(
        field, patch_index, mu, frame, inward, u_max_over_u_ref=1.5, ramp=ramp
    )
    # target = 1.5 * 0.5 * 1 * 1 * (0,-1,0); field = (0,-2,0) -> residual = (0, -1.25, 0)
    assert torch.allclose(
        residual, torch.tensor([[0.0, -1.25, 0.0]] * 3, dtype=DTYPE), atol=1e-12
    )

    at_rest = Field(
        coords=field.coords,
        uvw=torch.zeros(3, 3, dtype=DTYPE),
        pressure=field.pressure,
        jacobian=None,
        laplacian=None,
        mask=field.mask,
        wall_distance=field.wall_distance,
    )
    rest = window_residual(
        at_rest, patch_index, mu, frame, inward, u_max_over_u_ref=1.5, ramp=ramp
    )
    assert torch.allclose(
        rest, -torch.tensor([[0.0, -0.75, 0.0]] * 3, dtype=DTYPE), atol=1e-12
    )


def test_a_door_is_a_gauge_and_a_normal_gradient_and_nothing_else():
    """The door condition is linear: p = 0, then 0.05 du/dn = 0. No backflow panel by decision."""
    outward = torch.tensor([[0.0, -1.0, 0.0]], dtype=DTYPE)
    jac = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.0, -0.4, 0.0], [0.0, 0.0, 0.0]]], dtype=DTYPE
    )
    field = Field(
        coords=torch.zeros(1, 3, dtype=DTYPE),
        uvw=torch.tensor([[0.0, 0.9, 0.0]], dtype=DTYPE),  # air pushing back in
        pressure=torch.zeros(1, 1, dtype=DTYPE),
        jacobian=jac,
        laplacian=torch.zeros(1, 3, dtype=DTYPE),
        mask=torch.ones(1, 1, dtype=DTYPE),
        wall_distance=torch.zeros(1, 1, dtype=DTYPE),
    )
    residual = door_residual(field, outward)
    assert residual.shape == (1, 4)
    assert float(residual[0, 0]) == 0.0, (
        "p = 0, and inflow through a door is not penalised"
    )
    # du/dn_out = jac . n_out with n_out = (0, -1, 0): the y row of the jacobian meets n_y, and the
    # columns of the residual are [p, du/dn_x, du/dn_y, du/dn_z] -- so the stretch lands in column 2
    assert abs(float(residual[0, 2]) - DOOR_GRAD_SCALE * 0.4) < 1e-12
    assert float(residual[0, 1]) == 0.0 and float(residual[0, 3]) == 0.0


def _along(
    normal_each_patch: torch.Tensor, batch: int, points: int, speed: float
) -> torch.Tensor:
    """(B, n_patches, points, 3) with every row moving along its patch's normal at ``speed``."""
    direction = normal_each_patch.reshape(1, -1, 1, 3)
    return (
        torch.full((batch, normal_each_patch.shape[0], points, 3), speed, dtype=DTYPE)
        * direction
    )


def test_flux_residual_is_dimensionless_in_the_areas():
    # windows' inward normal and doors' outward normal are both -y in this room, and outflow at a
    # door means u.n > 0 with the OUTWARD normal, i.e. u_y < 0
    inward = torch.tensor([[0.0, -1.0, 0.0]] * 6, dtype=DTYPE)
    outward = torch.tensor([[0.0, -1.0, 0.0]] * 2, dtype=DTYPE)
    windows = _along(inward, 3, 5, 1.0)
    doors = _along(outward, 3, 4, 1.0)
    areas = torch.tensor([1.7587] * 6 + [2.1088] * 2, dtype=DTYPE)
    # q_ref = 1.0 here: this test is about the area normalisation, which is 1/L_ref^2
    value = flux_residual(
        windows, doors, areas, inward, outward, l_ref=7.7355, q_ref=1.0
    )
    expected = (6 * 1.7587 - 2 * 2.1088) / 7.7355**2
    assert value.shape == (3, 1)
    assert abs(float(value[0]) - expected) < 1e-9


def test_initial_condition_is_the_difference_of_velocities():
    field = Field(
        coords=torch.zeros(2, 3, dtype=DTYPE),
        uvw=torch.tensor([[0.1, 0.2, 0.3], [0.0, 0.0, 0.0]], dtype=DTYPE),
        pressure=torch.zeros(2, 1, dtype=DTYPE),
        jacobian=None,
        laplacian=None,
        mask=torch.ones(2, 1, dtype=DTYPE),
        wall_distance=torch.ones(2, 1, dtype=DTYPE),
    )
    residual = initial_condition(
        field, torch.tensor([[0.1, 0.1, 0.1], [0.0, 0.0, 0.0]], dtype=DTYPE)
    )
    assert torch.allclose(
        residual, torch.tensor([[0.0, 0.1, 0.2], [0.0, 0.0, 0.0]], dtype=DTYPE)
    )


def test_evaluate_honours_the_flags_and_refuses_the_contradiction():
    from training.rans_train import DistanceGrid, FluidMask

    grid = DistanceGrid(
        values=np.full((8, 8, 8), 1.0, dtype=np.float32),
        origin=(0.0, 0.0, 0.0),
        spacing=(1.0, 1.0, 1.0),
    )
    mask = FluidMask(grid, delta_wall=0.12)
    net = ModifiedFourierNet(n_f=8, width=16, layers=2).to(DTYPE)
    features = torch.rand(5, 10, dtype=DTYPE) * 2 - 1

    field = evaluate(
        net,
        mask,
        features,
        _scales(),
        transient=False,
        need_jacobian=False,
        need_laplacian=False,
    )
    assert field.jacobian is None and field.laplacian is None
    assert field.uvw.shape == (5, 3) and field.mask.shape == (5, 1)

    with pytest.raises(ValueError):
        evaluate(
            net,
            mask,
            features,
            _scales(),
            transient=False,
            need_jacobian=False,
            need_laplacian=True,
        )

    full = evaluate(net, mask, features, _scales(), transient=False)
    assert full.jacobian is not None and full.laplacian is not None
    assert full.jacobian.shape == (5, 3, 3) and full.laplacian.shape == (5, 3)
    assert torch.isfinite(full.laplacian).all()


def test_evaluate_zeroes_the_field_on_the_wall():
    """The mask multiplies the network's output: on the wall the velocity has to be exactly 0."""
    from training.rans_train import DistanceGrid, FluidMask

    grid = DistanceGrid(
        values=np.zeros((8, 8, 8), dtype=np.float32),
        origin=(0.0, 0.0, 0.0),
        spacing=(1.0, 1.0, 1.0),
    )
    mask = FluidMask(grid, delta_wall=0.12)
    net = ModifiedFourierNet(n_f=8, width=16, layers=2).to(DTYPE)
    features = torch.zeros(4, 10, dtype=DTYPE)
    features[:, 3] = 0.5
    field = evaluate(
        net,
        mask,
        features,
        _scales(),
        transient=False,
        need_jacobian=False,
        need_laplacian=False,
    )
    assert float(field.uvw.abs().max()) < 1e-12
    assert field.wall_distance.abs().max() < 1e-12


def test_transient_time_is_a_leaf():
    """d u/d tau must exist: without a leaf tau, autograd raises instead of returning zeros."""
    from training.rans_train import DistanceGrid, FluidMask

    grid = DistanceGrid(
        values=np.full((8, 8, 8), 2.0, dtype=np.float32),
        origin=(-3.0, -3.0, -3.0),
        spacing=(1.0, 1.0, 1.0),
    )
    mask = FluidMask(grid, delta_wall=0.12)
    net = ModifiedFourierNet(n_f=8, width=16, layers=2).to(DTYPE)
    features = torch.rand(6, 10, dtype=DTYPE) * 0.5
    field = evaluate(
        net,
        mask,
        features,
        _scales(),
        transient=True,
        need_jacobian=False,
        need_laplacian=False,
    )
    assert field.du_dtau is not None and field.du_dtau.shape == (6, 3)
    assert torch.isfinite(field.du_dtau).all()
    assert field.du_dtau.abs().max() > 0.0
    assert math.isfinite(float(field.du_dtau.sum()))


def _gate_fixture():
    """A model with non-zero weights over a mask that is 1 everywhere: only the gate can zero it."""
    from training.rans_train import DistanceGrid, FluidMask, ModifiedFourierNet

    grid = DistanceGrid(
        values=np.full((16, 16, 16), 1.0, dtype=np.float32),
        origin=(-1.0, -1.0, -1.0),
        spacing=(0.125, 0.125, 0.125),
    )
    mask = FluidMask(grid, delta_wall=0.12)
    torch.manual_seed(0)
    model = ModifiedFourierNet(n_f=8, width=16, layers=2)
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.5)
    # the physics tests differentiate in float64; runs are float32, but this test is about the gate
    return model.to(DTYPE), mask


def test_zero_parameters_give_identically_zero_velocity():
    """mu = 0 must be exact, not small: audit A3 measures it in m/s against 0.0."""
    from training.rans_train import evaluate, to_features

    model, mask = _gate_fixture()
    points = torch.rand(64, 3, dtype=DTYPE) * 2.0 - 1.0
    shut = to_features(points, np.zeros((64, 1)), np.zeros((64, 6)), _scales())
    field = evaluate(
        model,
        mask,
        shut.to(DTYPE),
        _scales(),
        transient=False,
        need_jacobian=False,
        need_laplacian=False,
    )
    assert float(field.uvw.abs().max()) == 0.0
    # and the field is not zero for its own reasons: one open window must move air
    half = np.zeros((64, 6))
    half[:, 2] = 0.5
    open_features = to_features(points, np.zeros((64, 1)), half, _scales())
    field = evaluate(
        model,
        mask,
        open_features.to(DTYPE),
        _scales(),
        transient=False,
        need_jacobian=False,
        need_laplacian=False,
    )
    assert float(field.uvw.abs().max()) > 1e-3


def test_the_gate_barely_touches_a_single_low_flow_window():
    """At mu = 0.05 with delta = 0.02 the attenuation is 0.987; a 0.05 delta would give 0.762."""
    from training.rans_train import quiescent_gate

    assert float(quiescent_gate(torch.zeros(1, 6))) == 0.0
    low = torch.zeros(1, 6)
    low[0, 1] = 0.05
    assert float(quiescent_gate(low)) > 0.98
    one = torch.zeros(1, 6)
    one[0, 2] = 0.5
    assert float(quiescent_gate(one)) > 0.99999


def test_slab_flux_residual_is_zero_for_a_field_that_carries_the_inflow():
    from training.rans_train import slab_flux_residual

    uvw = torch.zeros(2, 3, 4, 3, dtype=DTYPE)
    areas = torch.full((2, 1), 1.0, dtype=DTYPE)
    imposed = torch.tensor([0.3, 0.0, 0.6], dtype=DTYPE)
    # (S,1) area and (B,) inflow broadcast to (S,B,1): v_y = -Q/A on every point of every plane
    uvw[:, :, :, 1] = -(imposed.reshape(1, -1, 1) / areas.reshape(-1, 1, 1))
    assert float(slab_flux_residual(uvw, areas, imposed, 1.0).abs().max()) < 1e-9


def test_slab_flux_residual_catches_a_dead_field():
    from training.rans_train import slab_flux_residual

    residual = slab_flux_residual(
        torch.zeros(1, 1, 4, 3, dtype=DTYPE),
        torch.ones(1, 1, dtype=DTYPE),
        torch.tensor([0.5], dtype=DTYPE),
        1.0,
    )
    assert abs(float(residual[0, 0]) + 0.5) < 1e-9


def test_each_slab_point_carries_its_own_mu_and_tau():
    """The tile is mu-major: block b of B*M rows is mu_b at tau_b, the tau the windows use.

    A point-major tile reshaped to (B, M, 10) mixes all B parameter vectors into every slice, and the
    residual then enforces an average over mu instead of one equation per mu. It is silent.
    """
    batch_mu, per_plane = 8, 5
    mu = np.arange(batch_mu * 6, dtype=float).reshape(batch_mu, 6) / 100.0
    tau_window = np.linspace(0.1, 0.8, batch_mu).reshape(-1, 1)
    plane = np.zeros((per_plane, 3))

    pts = np.tile(plane, (batch_mu, 1))  # (B*M, 3)
    rows = np.repeat(mu, per_plane, axis=0)  # (B*M, 6)
    taus = np.repeat(tau_window, per_plane, axis=0)  # (B*M, 1)

    assert len(pts) == len(rows) == len(taus) == batch_mu * per_plane
    assert np.allclose(
        rows.reshape(batch_mu, per_plane, 6),
        np.repeat(mu[:, None, :], per_plane, axis=1),
    )
    assert np.allclose(
        taus.reshape(batch_mu, per_plane), np.repeat(tau_window, per_plane, axis=1)
    )


def test_door_throughflow_is_zero_when_the_doors_carry_the_inflow():
    """A door field that passes exactly q_in must give a zero residual, for every mu."""
    import torch

    from training.rans_train import door_throughflow

    batch_mu, n_doors, per_door = 3, 2, 8
    areas = torch.tensor([1.0] * 6 + [0.5, 0.5])
    outward = torch.tensor([[0.0, -1.0, 0.0], [0.0, -1.0, 0.0]])
    l_ref = 2.0
    q_in = torch.tensor([0.25, 0.5, 0.75])
    tilde = areas[-n_doors:] / l_ref**2
    q_ref = float(tilde.sum())
    uvw = torch.zeros(batch_mu, n_doors, per_door, 3)
    uvw[..., 1] = -(q_in / tilde.sum()).reshape(-1, 1, 1)
    zero = door_throughflow(uvw, outward, areas, l_ref, q_in, q_ref)
    assert zero.shape == (batch_mu, 1)
    assert torch.allclose(zero, torch.zeros_like(zero), atol=1e-6), zero
    # Half the throughflow is a one-signed deficit of half the IMPOSED inflow, which is the statement
    # the term makes. The expectation is computed from q_in and q_ref, not typed: the plan's "about
    # -0.5" band assumed one q_in for every mu, and this test's three mu vectors span 0.25 .. 0.75
    # (a factor of three), so -0.5 / -1.0 / -1.5 is the same arithmetic read correctly.
    half = door_throughflow(uvw * 0.5, outward, areas, l_ref, q_in, q_ref)
    expected = -0.5 * q_in.reshape(-1, 1) / float(q_ref)
    assert torch.allclose(half, expected, atol=1e-6), (half, expected)
    assert bool((half < 0).all()), (
        "a deficit is one-signed, never an overshoot of the other sign"
    )


def test_window_inflow_counts_every_window_and_scales_with_mu():
    """q_in is the imposed inflow: q_ref is the closed form, and the inflow is linear in mu."""
    import numpy as np
    import torch
    from dataclasses import replace

    from training.rans_train import (
        FluidMask,
        ModifiedFourierNet,
        RunConfig,
        build_grids,
        fluid_seeds,
        fluid_voxels,
        load_geometry,
        make_batch,
        plan_stages,
        reference_scales,
        window_inflow,
    )

    config = RunConfig()
    geometry = load_geometry(config.geometry_dir)
    scales = reference_scales(geometry, config.u_max, config.nu, config.window_edges)
    grids = build_grids(geometry, dims=(96, 64, 32), pad=0.05, smooth_voxels=1.0)
    fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geometry))
    stage = plan_stages(config)[3]  # the steady, parameterised stage
    batch = make_batch(
        ModifiedFourierNet(width=16, layers=2),
        FluidMask(grids.mask, 0.12),
        geometry,
        grids,
        fluid,
        scales,
        stage,
        np.random.default_rng(0),
        None,
        batch_mu=4,
    )
    # a flat taper, so c_k = 1 and the test reads mu and the areas alone
    frame = torch.ones(batch.windows.shape[:3]).unsqueeze(-1)
    ramp = torch.ones(batch.windows.shape[0])
    q_in, q_ref = window_inflow(batch, scales, frame, ramp)
    assert q_in.shape == (4,) and q_ref > 0.0
    # Q_REF has the closed form A_OUT / L_REF**2: U_MAX/U_REF == A_OUT/A_IN identically
    a_out = sum(patch.area for patch in geometry.doors)
    assert abs(q_ref - a_out / scales.l_ref**2) < 1e-9, (q_ref, a_out / scales.l_ref**2)
    # linear in mu: doubling every parameter vector doubles the inflow
    doubled, same_ref = window_inflow(
        replace(batch, mu=2.0 * batch.mu), scales, frame, ramp
    )
    assert torch.allclose(doubled, 2.0 * q_in), (q_in, doubled)
    assert abs(same_ref - q_ref) < 1e-12, "q_ref carries no mu, by construction"
    # and zero at mu = 0, which is the quiescent anchor the audit scores as A3
    silent, _ = window_inflow(
        replace(batch, mu=torch.zeros_like(batch.mu)), scales, frame, ramp
    )
    assert torch.allclose(silent, torch.zeros_like(silent))


def test_the_advection_is_skew_symmetric_when_the_field_is_not_divergence_free():
    """u = (x^2/2, 0, 0): div u = x, so the skew form is (u.grad)u + u*div/2 = 3x^3/4, not x^3/2.

    The plain (u.grad)u injects -0.5|u|^2 div u of kinetic energy wherever the flow converges, which
    is exactly the throat ahead of door_0; on a divergence-free field the two forms are identical,
    which is why every other gate in the suite cannot see the difference.
    """
    points = torch.rand(40, 3, dtype=DTYPE) * 2.0 - 1.0
    x = points.detach().clone().requires_grad_(True)
    zeros = torch.zeros(points.shape[0], dtype=DTYPE)
    uvw = torch.stack([0.5 * x[:, 0] ** 2, zeros, zeros], dim=1)
    jac = jacobian(uvw, x)
    # p must carry a gradient: `momentum_residual` differentiates it, and a constant tensor makes
    # that call raise "element 0 of tensors does not require grad". dp/dx = 0.5 is added below.
    residual = momentum_residual(
        uvw,
        x[:, 0:1] * 0.5,
        x,
        torch.zeros(points.shape[0], 1, dtype=DTYPE),
        jac=jac,
        lap=torch.zeros_like(uvw),
    )
    assert torch.allclose(residual[:, 0], 0.75 * x[:, 0] ** 3 + 0.5, atol=1e-9)
    assert float(residual[:, 1:].abs().max()) < 1e-9
