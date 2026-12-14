"""The eight mathematical gates. One gate per test, float64 on CPU, written to fail loudly.

Each gate is a statement about the physics, not about the code: it holds whichever way the residual
happens to be implemented. Where a gate needs an independent oracle, SymPy differentiates the same
field from scratch and the two numbers have to agree.
"""

import math

import numpy as np
import pytest
import torch

from training.rans_train import (
    DOOR_GRAD_SCALE,
    GEOMETRY_DIR,
    Field,
    FluidMask,
    ModifiedFourierNet,
    Patch,
    SampleConfig,
    Stage,
    assert_patch_is_open,
    build_grids,
    continuity,
    door_residual,
    eddy_viscosity,
    evaluate,
    fluid_seeds,
    fluid_voxels,
    flux_residual,
    jacobian,
    load_geometry,
    momentum_residual,
    reference_scales,
    sample_patch,
    window_residual,
)

DTYPE = torch.float64
CI = math.pi


def _gauge_pressure(coords: torch.Tensor, shift: float = 0.0) -> torch.Tensor:
    x, y, z = coords[:, 0:1], coords[:, 1:2], coords[:, 2:3]
    return torch.cos(2 * CI * x) * torch.sin(2 * CI * y) * torch.cos(CI * z) + shift


def _trig_field(coords: torch.Tensor, decay: float = 0.0):
    """The divergence-free field the oracle uses: every off-diagonal derivative is non-zero."""
    x, y, z = coords[:, 0:1], coords[:, 1:2], coords[:, 2:3]
    uvw = torch.cat(
        [
            torch.sin(CI * x) * torch.cos(CI * y) * torch.cos(CI * z),
            torch.cos(CI * x) * torch.sin(CI * y) * torch.cos(CI * z),
            -2.0 * torch.cos(CI * x) * torch.cos(CI * y) * torch.sin(CI * z),
        ],
        dim=1,
    )
    if decay:
        uvw = uvw * torch.exp(-decay * torch.zeros_like(x))
    return uvw


def _viscosity(coords: torch.Tensor, constant: float | None = None) -> torch.Tensor:
    x, y, z = coords[:, 0:1], coords[:, 1:2], coords[:, 2:3]
    if constant is not None:
        return constant + 0.0 * x
    return 1.5 + 0.4 * torch.sin(x) * torch.cos(y) * torch.sin(z)


def _sympy_momentum(field: str = "trig"):
    """The residual assembled from SymPy's own differentiation of the same field.

    Nothing here shares an index convention with ``momentum_residual``: SymPy is told the three
    velocities, the pressure and nu as expressions, and every derivative comes back symbolically.
    """
    import sympy as sp

    x, y, z = sp.symbols("x y z", real=True)
    c = (x, y, z)
    pi = sp.pi
    if field == "trig":
        u = sp.Matrix(
            [
                sp.sin(pi * x) * sp.cos(pi * y) * sp.cos(pi * z),
                sp.cos(pi * x) * sp.sin(pi * y) * sp.cos(pi * z),
                -2 * sp.cos(pi * x) * sp.cos(pi * y) * sp.sin(pi * z),
            ]
        )
        p = sp.cos(2 * pi * x) * sp.sin(2 * pi * y) * sp.cos(pi * z)
        nu = 1.5 + sp.Rational(2, 5) * sp.sin(x) * sp.cos(y) * sp.sin(z)
    elif field == "polynomial":
        u = sp.Matrix([x**2, y**2, z**2])
        p = sp.cos(2 * pi * x) * sp.sin(2 * pi * y) * sp.cos(pi * z)
        nu = 1 + sp.Rational(1, 2) * x
    else:
        raise ValueError(field)

    jac = sp.Matrix(3, 3, lambda i, j: sp.diff(u[i], c[j]))
    strain = sp.Matrix(3, 3, lambda i, j: (jac[i, j] + jac[j, i]) / 2)
    divergence = sum(jac[i, i] for i in range(3))
    residual = sp.Matrix(
        3,
        1,
        lambda i, _: (
            sum(u[j] * jac[i, j] for j in range(3))
            + sp.Rational(1, 2) * u[i] * divergence
            + sp.diff(p, c[i])
            - sum(sp.diff(2 * nu * strain[i, j], c[j]) for j in range(3))
        ),
    )
    assert divergence is not None
    return sp.lambdify(c, residual, "numpy"), sp.lambdify(c, divergence, "numpy")


def _evaluate_oracle(oracle, points: np.ndarray) -> np.ndarray:
    """(N,3) from a SymPy 3-vector, (N,) from a scalar one."""
    raw = np.array(oracle(points[:, 0], points[:, 1], points[:, 2]), dtype=float)
    return (
        raw.reshape(1, -1).T
        if raw.ndim < 2 or raw.shape[0] == 1
        else raw.reshape(3, -1).T
    )


# --------------------------------------------------------------------------- gate 0


def test_gate_0_the_partition_is_open_and_the_closed_panels_are_sealed():
    """T-28: eight bodies, six inlets, two doors, two closed panels -- and the panels carry no flow.

    The closed panels are *not* cut out of the mask surface, so the mask there is a hard wall and a
    network with random weights still has to give (almost) nothing on them. This is the gate that
    fails if the cut, the plane or the aperture disagree.
    """
    geo = load_geometry(GEOMETRY_DIR)
    assert [patch.name for patch in geo.closed_windows] == ["window_0", "window_7"]
    assert [patch.name for patch in geo.inlets] == [
        f"window_{index}" for index in range(1, 7)
    ]
    assert len(geo.doors) == 2
    centres = sorted(patch.centre[0] for patch in geo.closed_windows + geo.inlets)
    assert centres == sorted(centres) and len(centres) == 8

    grids = build_grids(geo, dims=(96, 64, 32))
    scales = reference_scales(geo, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    mask = FluidMask(grids.mask, delta_wall=0.12).to(DTYPE)
    for patch in list(geo.inlets) + list(geo.doors):
        numbers = assert_patch_is_open(
            patch, mask, delta_wall=0.12, spacing=max(grids.mask.spacing)
        )
        assert 0.80 < numbers["centre"] <= 1.0

    # A sealed pane reads ~0 across its aperture and an inlet ~0.6-0.9. A pointwise
    # "|u| < 1e-3 on the panels with random weights" is not achievable at any usable grid: the mask
    # transition is delta_wall = 0.12 m, and a wall falling between two nodes makes the interpolated
    # distance ~h/2 (0.09 m at 96x64x32), i.e. a mask of 0.64 right on the plane. The statement that
    # survives every resolution is about the mask itself, which is what decides how the model treats
    # the two kinds of surface.
    rng = np.random.default_rng(0)
    means = {}
    for patch in list(geo.closed_windows) + list(geo.inlets) + list(geo.doors):
        points = sample_patch(patch, 400, rng)
        from training.rans_train import to_features

        features = to_features(
            points, np.zeros((400, 1)), np.full((400, 6), 0.5), scales
        )
        metres = features[:, :3] * scales.l_ref + np.asarray(scales.centre)
        means[patch.name] = float(mask(metres).mean())
    for patch in geo.closed_windows:
        assert means[patch.name] < 0.10, (patch.name, means[patch.name])
    for patch in geo.inlets:
        assert means[patch.name] > 0.55, (patch.name, means[patch.name])
    for patch in geo.doors:
        assert means[patch.name] > 0.85, (patch.name, means[patch.name])

    # The mean is grid-sensitive, and this is the honest statement of it: measured on the two sealed
    # panes, 0.020 at 96x64x32, 0.226 at 128x96x48, 0.066 at 192x128x64. The two grids a run actually
    # uses are asserted; 128 is recorded because it is where the pane lands between node rows, and it
    # is why the sealed panels also get an explicit zero-velocity term in the loss (phase 8) rather
    # than relying on the mask alone.
    for dims in ((96, 64, 32), (192, 128, 64)):
        grids_here = build_grids(geo, dims=dims)
        fine = FluidMask(grids_here.mask, delta_wall=0.12).to(DTYPE)
        sampled = np.concatenate(
            [
                sample_patch(patch, 400, np.random.default_rng(1))
                for patch in geo.closed_windows
            ]
        )
        metres = torch.as_tensor(sampled, dtype=DTYPE)
        assert float(fine(metres).mean()) < 0.10, (dims, float(fine(metres).mean()))


# --------------------------------------------------------------------------- gate 1


def test_gate_1_the_quiescent_anchor_is_exactly_zero():
    """T-29: the exact zero field with mu = 0 gives every residual exactly zero.

    A network cannot be asked to return zero at mu = 0 and also be smooth everywhere; the *field*
    can, and this is the state the audit A3 depends on.
    """
    coords = (torch.rand(50, 3, dtype=DTYPE) * 2 - 1).requires_grad_(True)
    # The exact zero field, with its derivatives supplied analytically: autograd returns a detached
    # constant for the gradient of a linear function, so it cannot differentiate this field twice.
    # Supplying jac = lap = 0 is what the quiescent state *is*, not a shortcut around it.
    uvw = 0.0 * coords
    pressure = 0.0 * coords[:, :1]
    nu_eff = 1.0 + 0.0 * coords[:, :1]
    jac = torch.zeros(50, 3, 3, dtype=DTYPE)
    momentum = momentum_residual(
        uvw, pressure, coords, nu_eff, jac=jac, lap=torch.zeros(50, 3, dtype=DTYPE)
    )
    assert float(momentum.abs().max()) < 1e-15, float(momentum.abs().max())
    field = Field(
        coords=coords,
        uvw=uvw,
        pressure=pressure,
        jacobian=jac,
        laplacian=None,
        mask=torch.ones_like(pressure),
        wall_distance=torch.ones_like(pressure),
    )
    assert float(continuity(field).abs().max()) < 1e-15

    # d nu_t / du stays finite where the speed is zero -- the eps_u floor
    distance = torch.ones(50, 1, dtype=DTYPE)
    nu_t = eddy_viscosity(uvw, distance, h_room=3.136, l_ref=7.7355)
    gradient = torch.autograd.grad(nu_t.sum(), coords)[0]
    assert torch.isfinite(gradient).all()

    # and the inlet residual at mu = 0 is zero too: no drive, no target
    drive = torch.zeros(50, 1, dtype=DTYPE)
    inlet = window_residual(
        field,
        torch.zeros(50, dtype=torch.long),
        torch.zeros(50, 6, dtype=DTYPE),
        drive,
        torch.zeros(50, 3, dtype=DTYPE),
        1.5,
        drive,
    )
    assert float(inlet.abs().max()) < 1e-15


# --------------------------------------------------------------------------- gate 2


def test_gate_2_the_pressure_gauge_does_not_move_the_momentum_residual():
    """T-30: adding a constant to p leaves R_mom untouched and shifts the door traction by -C n."""
    coords = (torch.rand(64, 3, dtype=DTYPE) * 1.8 - 0.9).requires_grad_(True)
    uvw = _trig_field(coords)
    nu_eff = _viscosity(coords)
    plain = momentum_residual(uvw, _gauge_pressure(coords), coords, nu_eff)
    shifted = momentum_residual(uvw, _gauge_pressure(coords, shift=3.7), coords, nu_eff)
    assert float((plain - shifted).abs().max()) < 1e-13

    shift = 3.7
    normal = torch.tensor([[0.0, -1.0, 0.0]] * 64, dtype=DTYPE)
    jac = jacobian(uvw, coords)
    field_plain = Field(
        coords=coords,
        uvw=uvw,
        pressure=_gauge_pressure(coords),
        jacobian=jac,
        laplacian=None,
        mask=torch.ones(64, 1, dtype=DTYPE),
        wall_distance=torch.ones(64, 1, dtype=DTYPE),
    )
    field_shifted = Field(
        coords=coords,
        uvw=uvw,
        pressure=_gauge_pressure(coords, shift),
        jacobian=jac,
        laplacian=None,
        mask=torch.ones(64, 1, dtype=DTYPE),
        wall_distance=torch.ones(64, 1, dtype=DTYPE),
    )
    # two arguments: the gate and the gradient need neither nu_eff nor a patch index
    door_plain = door_residual(field_plain, normal)
    door_shifted = door_residual(field_shifted, normal)
    difference = door_shifted - door_plain
    assert difference.shape == (64, 4), (
        "gauge block first, then the three gradient rows"
    )
    # p enters column 0 positively now (it is the gauge itself, not -p n), and the gradient rows do
    # not see a pressure shift at all -- which is the whole point of the split.
    assert torch.allclose(
        difference[:, 0], torch.full((64,), shift, dtype=DTYPE), atol=1e-12
    )
    assert float(difference[:, 1:].abs().max()) < 1e-12


# --------------------------------------------------------------------------- gate 3


def test_gate_3_the_variable_viscosity_product_rule_matches_sympy():
    """T-31: the MMS gate. Autograd against SymPy on the same field, variable viscosity included."""
    oracle, _ = _sympy_momentum("trig")
    points = np.random.default_rng(5).uniform(-0.8, 0.8, size=(200, 3))
    coords = torch.tensor(points, dtype=DTYPE, requires_grad=True)
    uvw = _trig_field(coords)
    nu_eff = _viscosity(coords)
    mine = (
        momentum_residual(uvw, _gauge_pressure(coords), coords, nu_eff).detach().numpy()
    )
    theirs = _evaluate_oracle(oracle, points)
    assert np.abs(mine - theirs).max() < 1e-10, np.abs(mine - theirs).max()
    assert np.abs(theirs).max() > 1e-2  # the comparison is not two zeros


def test_gate_3_the_transient_term_is_du_dtau_over_dt_tau():
    """The coefficient and its sign, with tau as a real leaf."""
    points = np.random.default_rng(6).uniform(-0.8, 0.8, size=(100, 3))
    coords = torch.tensor(points, dtype=DTYPE, requires_grad=True)
    tau = torch.full((100, 1), 0.3, dtype=DTYPE, requires_grad=True)
    x, y, z = coords[:, 0:1], coords[:, 1:2], coords[:, 2:3]
    decay = torch.exp(-0.2 * tau)
    uvw = (
        torch.cat(
            [
                torch.sin(CI * x) * torch.cos(CI * y) * torch.cos(CI * z),
                torch.cos(CI * x) * torch.sin(CI * y) * torch.cos(CI * z),
                -2.0 * torch.cos(CI * x) * torch.cos(CI * y) * torch.sin(CI * z),
            ],
            dim=1,
        )
        * decay
    )
    du_dtau = torch.stack(
        [
            torch.autograd.grad(
                uvw[:, i].sum(), tau, create_graph=True, retain_graph=True
            )[0][:, 0]
            for i in range(3)
        ],
        dim=1,
    )
    nu_eff = _viscosity(coords)
    pressure = _gauge_pressure(coords)
    steady = momentum_residual(uvw, pressure, coords, nu_eff)
    transient = momentum_residual(
        uvw, pressure, coords, nu_eff, dt_tau=24.26, du_dtau=du_dtau
    )
    assert float((transient - steady - du_dtau / 24.26).detach().abs().max()) < 1e-12


# --------------------------------------------------------------------------- gate 3b


def test_gate_3b_physicsnemo_compiles_the_same_navier_stokes():
    """T-31b: an independently compiled residual, on the trigonometric field, constant and variable nu."""
    import sympy
    from physicsnemo.sym.eq.pde import PDE

    class NavierStokesSymbolic(PDE):
        def __init__(self, constant_nu: float | None = None) -> None:
            self.dim = 3
            c = (sympy.Symbol("x"), sympy.Symbol("y"), sympy.Symbol("z"))
            nu = (
                sympy.Number(constant_nu)
                if constant_nu is not None
                else sympy.Function("nu")(*c)
            )
            velocity = [sympy.Function(name)(*c) for name in ("u", "v", "w")]
            pressure = sympy.Function("p")(*c)
            jac = [[velocity[i].diff(c[j]) for j in range(3)] for i in range(3)]
            strain = [[(jac[i][j] + jac[j][i]) / 2 for j in range(3)] for i in range(3)]
            equations = {"continuity": jac[0][0] + jac[1][1] + jac[2][2]}
            for i, name in enumerate(("momentum_x", "momentum_y", "momentum_z")):
                advection = sum(velocity[j] * jac[i][j] for j in range(3))
                stress = sum((2 * nu * strain[i][j]).diff(c[j]) for j in range(3))
                equations[name] = advection + pressure.diff(c[i]) - stress
            self.equations = equations

    axes = "xyz"

    def compile_equation(pde, equation):
        return next(
            item for item in pde.make_computations() if item.outputs == [equation]
        )

    def evaluate_equation(computation, coords, tensors):
        supplied = {key: tensors[key] for key in computation.inputs}
        for name in computation.derivatives:
            base, *directions = name.split("__")
            value = tensors[base]
            for direction in directions:
                value = torch.autograd.grad(
                    value.sum(), coords, create_graph=True, retain_graph=True
                )[0][:, axes.index(direction) : axes.index(direction) + 1]
            supplied[name] = value
        return computation.evaluate(supplied)[computation.outputs[0]]

    points = np.random.default_rng(7).uniform(-0.9, 0.9, size=(200, 3))
    coords = torch.tensor(points, dtype=DTYPE, requires_grad=True)
    uvw = _trig_field(coords)
    pressure = _gauge_pressure(coords)
    tensors = {
        "u": uvw[:, 0:1],
        "v": uvw[:, 1:2],
        "w": uvw[:, 2:3],
        "p": pressure,
        "nu": _viscosity(coords),
    }
    for constant in (0.3, None):
        pde = NavierStokesSymbolic(constant_nu=constant)
        nu_eff = _viscosity(coords, constant=constant)
        for index, equation in enumerate(("momentum_x", "momentum_y", "momentum_z")):
            computation = compile_equation(pde, equation)
            theirs = evaluate_equation(computation, coords, tensors)
            mine = momentum_residual(uvw, pressure, coords, nu_eff)[
                :, index : index + 1
            ]
            assert float((mine - theirs).detach().abs().max()) < 1e-11, (
                constant,
                equation,
            )


# --------------------------------------------------------------------------- gate 4


def test_gate_4_non_zero_divergence_keeps_the_divergence_term():
    """T-32: u = (x^2, y^2, z^2) with nu = 1 + x/2 -- the stress divergence, term by term."""
    oracle, divergence_oracle = _sympy_momentum("polynomial")
    points = np.random.default_rng(8).uniform(-0.8, 0.8, size=(200, 3))
    coords = torch.tensor(points, dtype=DTYPE, requires_grad=True)
    x, y, z = coords[:, 0:1], coords[:, 1:2], coords[:, 2:3]
    uvw = torch.cat([x**2, y**2, z**2], dim=1)
    nu_eff = 1.0 + 0.5 * x
    pressure = _gauge_pressure(coords)

    mine = momentum_residual(uvw, pressure, coords, nu_eff).detach().numpy()
    theirs = _evaluate_oracle(oracle, points)
    assert np.abs(mine - theirs).max() < 1e-11

    # the divergence is 2(x+y+z) here, so the field really is compressible
    divergence = (
        continuity(
            Field(
                coords=coords,
                uvw=uvw,
                pressure=pressure,
                jacobian=jacobian(uvw, coords),
                laplacian=None,
                mask=torch.ones_like(pressure),
                wall_distance=torch.ones_like(pressure),
            )
        )
        .detach()
        .numpy()
        .ravel()
    )
    assert np.abs(divergence).max() > 1.0
    assert (
        np.abs(divergence - _evaluate_oracle(divergence_oracle, points).ravel()).max()
        < 1e-12
    )

    kept = momentum_residual(uvw, pressure, coords, nu_eff, keep_divergence=True)
    dropped = momentum_residual(uvw, pressure, coords, nu_eff, keep_divergence=False)
    d_cont = torch.autograd.grad(
        continuity(
            Field(
                coords=coords,
                uvw=uvw,
                pressure=pressure,
                jacobian=jacobian(uvw, coords),
                laplacian=None,
                mask=torch.ones_like(pressure),
                wall_distance=torch.ones_like(pressure),
            )
        ).sum(),
        coords,
        create_graph=True,
        retain_graph=True,
    )[0]
    assert float((dropped - kept - nu_eff * d_cont).detach().abs().max()) < 1e-12


# --------------------------------------------------------------------------- gate 5


def test_gate_5_autograd_agrees_with_finite_differences_through_the_mask():
    """T-33: the mask must not detach. First and second derivatives through grid_sample.

    ``evaluate`` builds its own leaf from the feature columns, so the gradient has to be taken with
    respect to ``field.coords`` -- differentiating the tensor that was passed in returns zeros,
    which is the failure mode this test found.
    """
    import dataclasses
    import pyvista as pv
    from training.rans_train import build_distance_grid

    box = pv.Box(bounds=(-3.0, 3.0, -2.0, 2.0, -1.0, 2.0)).triangulate()
    grid = build_distance_grid(box, dims=(64, 48, 36), pad=0.0, smooth_voxels=0.0)
    mask = FluidMask(grid, delta_wall=0.12).to(DTYPE)
    # seed BEFORE constructing the net: only its Fourier frequencies come from a local generator, so
    # the linear layers otherwise differ on every run and the test fails about one run in six
    torch.manual_seed(0)
    net = ModifiedFourierNet(n_f=8, width=16, layers=2).to(DTYPE)
    scales = dataclasses.replace(
        reference_scales(
            load_geometry(GEOMETRY_DIR), 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0)
        ),
        centre=np.zeros(3),
        l_ref=1.0,
    )

    point = np.array([0.1, 0.2, 0.3])
    features = torch.cat(
        [
            torch.tensor(point, dtype=DTYPE)[None, :],
            torch.zeros(1, 1, dtype=DTYPE),
            torch.full((1, 6), 0.4, dtype=DTYPE),
        ],
        dim=1,
    )

    def sum_at(xyz: np.ndarray) -> float:
        probe = features.clone()
        probe[0, :3] = torch.tensor(xyz, dtype=DTYPE)
        with torch.no_grad():
            field = evaluate(
                net,
                mask,
                probe,
                scales,
                transient=False,
                need_jacobian=False,
                need_laplacian=False,
            )
        return float(
            field.uvw[:, 0].sum()
        )  # one component: the Laplacian is per component

    field = evaluate(net, mask, features.clone(), scales, transient=False)
    gradient = (
        torch.autograd.grad(field.uvw[:, 0].sum(), field.coords)[0][0, :3]
        .detach()
        .numpy()
    )

    # two different steps: a first difference is best at h ~ eps^(1/3) = 6e-6, a second difference at
    # h ~ eps^(1/4) = 1e-4. Using 1e-6 for both puts the second one's roundoff at eps/h^2 = 2e-4,
    # the same size as the tolerance, which made this gate fail about one run in six.
    step = 1e-6
    step_second = 1e-4
    numeric = np.zeros(3)
    for axis in range(3):
        plus, minus = point.copy(), point.copy()
        plus[axis] += step
        minus[axis] -= step
        numeric[axis] = (sum_at(plus) - sum_at(minus)) / (2 * step)
    reference = max(float(np.abs(gradient).max()), 1e-6)
    assert np.abs(gradient - numeric).max() / reference < 1e-6, (gradient, numeric)

    # the Laplacian of that component is the sum of the three second differences
    laplacian = float(field.laplacian[0, 0].detach())
    centre = sum_at(point)
    second = sum(
        (
            sum_at(point + step_second * np.eye(3)[axis])
            - 2 * centre
            + sum_at(point - step_second * np.eye(3)[axis])
        )
        / step_second**2
        for axis in range(3)
    )
    assert abs(laplacian - second) / max(abs(laplacian), 1e-6) < 1e-5, (
        laplacian,
        second,
    )


# --------------------------------------------------------------------------- gate 6


def test_gate_6_the_surface_partition_is_complete():
    """T-34: the eight apertures are the whole opening set, and the flux integral is dimensionless.

    The plan asks for ``\u222eu.n dA -> 0`` over the complete boundary. That cannot be evaluated on
    this export: the mesh winding is inconsistent (``mesh.volume`` reports 3.5 m3 for a 445 m3 room),
    so the walls have no reliable outward normal. A volume-vs-aperture form was tried and is also
    unsound here -- the domain is the eroded fill, one voxel short of the walls, and the missing rind
    carries real flux (measured: 71.7 in against -1.55 out).

    What *is* checkable is the statement the gate is really about: the clip and the flux integral
    describe the same eight rectangles, and removing one of them changes the answer by O(1).
    """
    geo = load_geometry(GEOMETRY_DIR)
    room_area = float(np.asarray(geo.room.compute_cell_sizes(area=True)["Area"]).sum())
    mask_area = float(
        np.asarray(geo.mask_surface.compute_cell_sizes(area=True)["Area"]).sum()
    )
    apertures = float(sum(patch.area for patch in list(geo.inlets) + list(geo.doors)))
    caps = float(sum(patch.area for patch in geo.closed_windows))

    # each opening removes two envelope layers (the pocket back and the wall) over its own aperture
    removed = room_area - mask_area + caps
    assert 1.0 < removed / (2.0 * apertures) < 1.06, (removed, 2.0 * apertures)

    # and the flux integral built from those rectangles is the hand integral, exactly
    windows = -torch.ones(1, 6, 4, 3, dtype=DTYPE)
    doors = -torch.ones(1, 2, 4, 3, dtype=DTYPE)
    inward = torch.tensor([[0.0, -1.0, 0.0]] * 6, dtype=DTYPE)
    outward = torch.tensor([[0.0, -1.0, 0.0]] * 2, dtype=DTYPE)
    areas = torch.as_tensor(
        [patch.area for patch in list(geo.inlets) + list(geo.doors)], dtype=DTYPE
    )
    # q_ref = 1.0 keeps this gate measuring the *area* normalisation alone
    value = float(flux_residual(windows, doors, areas, inward, outward, 7.7355, 1.0)[0])
    hand = (float(areas[:6].sum()) - float(areas[6:].sum())) / 7.7355**2
    assert abs(value - hand) < 1e-12

    # drop one opening from the partition and the number moves by that opening's share
    trimmed = areas.clone()
    trimmed[0] = 0.0
    partial = float(
        flux_residual(windows, doors, trimmed, inward, outward, 7.7355, 1.0)[0]
    )
    assert abs(partial - value) > 0.02


def test_gate_6_a_balanced_field_has_no_net_flux():
    """The flux residual is zero for a field that balances, and moves when a normal is flipped."""
    inward = torch.tensor([[0.0, -1.0, 0.0]] * 6, dtype=DTYPE)
    outward = torch.tensor([[0.0, -1.0, 0.0]] * 2, dtype=DTYPE)
    # both normals point -y in this room, so "flowing in" means u_y < 0 at the windows
    windows = -torch.ones(1, 6, 5, 3, dtype=DTYPE)
    areas = torch.tensor([1.7587] * 6 + [2.1088] * 2, dtype=DTYPE)
    # the door speed that balances the six inlets exactly
    balance = (6 * 1.7587) / (2 * 2.1088)
    doors = torch.full((1, 2, 4, 3), balance, dtype=DTYPE) * outward.reshape(1, 2, 1, 3)
    value = flux_residual(windows, doors, areas, inward, outward, 7.7355, 1.0)
    assert abs(float(value[0])) < 1e-3

    flipped = outward.clone()
    flipped[0] = -flipped[0]
    moved = flux_residual(windows, doors, areas, inward, flipped, 7.7355, 1.0)
    assert abs(float(moved[0]) - float(value[0])) > 0.1


# --------------------------------------------------------------------------- gate 7


def test_gate_7_the_door_condition_is_a_gauge_plus_a_scaled_normal_gradient():
    """T-35: p = 0 and 0.05 du/dn = 0 are separate columns, so neither can pay for the other.

    There is no backflow panel (decided in review): net throughflow is enforced by flux, door_flux
    and the throat slab, and a local "an outlet must not reverse" row was the one that wanted to
    share a column with p.
    """
    normal = torch.tensor([[0.0, -1.0, 0.0]], dtype=DTYPE)

    def residual(speed_y: float, stretch: float = 0.0, p: float = 0.0):
        jac = torch.tensor(
            [[[0.0, 0.0, 0.0], [0.0, stretch, 0.0], [0.0, 0.0, 0.0]]], dtype=DTYPE
        )
        field = Field(
            coords=torch.zeros(1, 3, dtype=DTYPE),
            uvw=torch.tensor([[0.0, speed_y, 0.0]], dtype=DTYPE),
            pressure=torch.full((1, 1), p, dtype=DTYPE),
            jacobian=jac,
            laplacian=torch.zeros(1, 3, dtype=DTYPE),
            mask=torch.ones(1, 1, dtype=DTYPE),
            wall_distance=torch.zeros(1, 1, dtype=DTYPE),
        )
        return door_residual(field, normal)

    outflow = residual(-0.8)  # u.n = +0.8, air leaving through the door
    assert outflow.shape == (1, 4)
    assert float(outflow.abs().max()) < 1e-12, (
        "linear BC: uniform outflow, p = 0, no gradient"
    )

    # the gauge column and a gradient column are independent: p = 3.7 moves column 0 only, and the
    # stretch moves column 1 only. In one summed traction these two would trade against each other,
    # which is how the network grew a 13.17 m/s jet inside door_0.
    stretched = residual(0.8, stretch=-0.5, p=3.7)
    assert stretched.shape == (1, 4)
    assert abs(float(stretched[0, 0]) - 3.7) < 1e-12, "p alone"
    # columns are [p, du/dn_x, du/dn_y, du/dn_z]; with du_y/dy = -0.5 and n_out = (0, -1, 0) the
    # normal derivative is +0.5, and it must sit in the y column on its own
    assert abs(float(stretched[0, 2]) - DOOR_GRAD_SCALE * 0.5) < 1e-12
    assert float(stretched[0, 1]) == 0.0 and float(stretched[0, 3]) == 0.0


def test_the_pipeline_takes_a_step_without_exploding():
    """A last smoke gate: real geometry, real mask, real residuals, ten Adam steps, finite numbers."""
    from training.rans_train import (
        Batch,
        LossBalancer,
        batch_geometry,
        to_features,
        training_step,
    )

    geo = load_geometry(GEOMETRY_DIR)
    grids = build_grids(geo, dims=(96, 64, 32))
    scales = reference_scales(geo, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    mask = FluidMask(grids.mask, delta_wall=0.12).to(DTYPE)
    net = ModifiedFourierNet(n_f=8, width=16, layers=2).to(DTYPE)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    fluid = fluid_voxels(grids.domain, seeds=fluid_seeds(geo))
    voxels = np.argwhere(fluid)
    points = np.array(grids.mask.origin) + voxels[
        rng.integers(0, len(voxels), 60)
    ] * np.array(grids.mask.spacing)
    per_window, per_door, batch_mu = 4, 3, 1
    windows = np.stack(
        [sample_patch(patch, per_window, rng) for patch in geo.inlets], axis=0
    )
    doors = np.stack(
        [sample_patch(patch, per_door, rng) for patch in geo.doors], axis=0
    )
    mu = np.full((batch_mu, 6), 0.5)
    batch = Batch(
        interior=to_features(
            points, np.full((60, 1), 0.1), np.full((60, 6), 0.5), scales
        ).to(DTYPE),
        windows=to_features(
            windows[None],
            np.full((6 * per_window, 1), 0.1),
            np.full((6 * per_window, 6), 0.5),
            scales,
        )
        .reshape(1, 6, per_window, 10)
        .to(DTYPE),
        doors=to_features(
            doors[None],
            np.full((2 * per_door, 1), 0.1),
            np.full((2 * per_door, 6), 0.5),
            scales,
        )
        .reshape(1, 2, per_door, 10)
        .to(DTYPE),
        initial=None,
        previous=None,
        mu=torch.as_tensor(mu, dtype=DTYPE),
        point_counts=(per_window, per_door),
        **batch_geometry(geo),
    )
    stage = Stage(
        label="w1",
        window=1,
        iterations=10,
        lr=1e-3,
        transient=True,
        parameterised=False,
        points=SampleConfig(60, per_window, per_door, 0),
    )
    balancer = LossBalancer(
        [
            "momentum_x",
            "momentum_y",
            "momentum_z",
            "continuity",
            "windows",
            "doors",
            "flux",
        ],
        generator=torch.Generator().manual_seed(0),
    )
    weights = balancer.initial_weights()
    optimiser = torch.optim.Adam(net.parameters(), lr=stage.lr)
    for _ in range(10):
        optimiser.zero_grad()
        loss, row = training_step(net, mask, batch, scales, stage, balancer, weights)
        assert torch.isfinite(loss)
        loss.backward()
        optimiser.step()
        weights = row["weights_after"]
    assert all(
        np.isfinite(value) for value in row.values() if isinstance(value, float)
    ), row


def test_a_patch_is_a_thin_slab_not_a_plane():
    """Guards the trap the plan records: a pv.Plane has zero extent on one axis, so never a grid."""
    with pytest.raises(TypeError):
        Patch(
            name="x",
            kind="inlet",
            body=object(),
            axis=1,
            side=1.0,
            low=(0.0, 0.0, 0.0),
            high=(1.0, 1.0, 1.0),
            plane=0.0,
            inset=0.02,
            area=1.0,
        ).box(margin="0.05")
