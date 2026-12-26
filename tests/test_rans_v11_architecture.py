"""v12 network: fixed two-band Gaussian RFF, SiLU trunk, 5 x 320, 628 622 parameters, six-channel thermal head."""

from __future__ import annotations

import pytest
import torch

from training.train_rans_temperature import (
    MODEL_ARCH,
    FourierMLP,
    RunConfig,
    rans_parameter_count,
)


def test_the_default_v11_network_is_a_5x320_msrff_silu_trunk():
    torch.manual_seed(0)
    net = FourierMLP()
    assert MODEL_ARCH == "fourier_mlp_v12_steady_msrff"
    assert (net.layers, net.width, net.n_f) == (5, 320, 128)
    assert net.encoded_width == 2 * 128 + 6
    assert rans_parameter_count(net) == 628_622


def test_the_frequencies_are_a_fixed_seeded_two_band_gaussian_buffer():
    torch.manual_seed(0)
    net = FourierMLP()
    buffers = dict(net.named_buffers())
    parameters = dict(net.named_parameters())
    assert "frequencies" in buffers
    assert "frequencies" not in parameters
    assert net.frequencies.shape == (3, 128)
    first, second = net.frequencies[:, :64], net.frequencies[:, 64:]
    assert float(first.std()) == pytest.approx(1.0, rel=0.25)
    assert float(second.std()) == pytest.approx(2.0, rel=0.25)
    assert torch.equal(FourierMLP(seed=0).frequencies, net.frequencies)
    assert net.fourier_scales == (1.0, 2.0)


def test_the_trunk_has_no_trainable_activation_slopes():
    net = FourierMLP()
    assert not hasattr(net, "activations")
    assert not any("slope" in name for name, _ in net.named_parameters())


def test_scales_must_be_positive_and_split_the_feature_budget():
    with pytest.raises(ValueError, match="positive"):
        FourierMLP(n_f=8, width=16, layers=2, fourier_scales=(1.0, 0.0))
    with pytest.raises(ValueError, match="cannot be split"):
        FourierMLP(n_f=2, width=16, layers=2, fourier_scales=(1.0, 4.0, 8.0))


def test_run_config_defaults_are_the_v11_architecture_and_one_chunk():
    cfg = RunConfig()
    assert (cfg.n_f, cfg.width, cfg.layers) == (128, 320, 5)
    assert cfg.fourier_scales == (1.0, 2.0)
    assert cfg.interior_chunks == 1
    assert not hasattr(cfg, "fourier_spatial")


def test_a_checkpoint_round_trips_fourier_scales(tmp_path):
    from tests.scalars_support import smoke_room
    from training.train_rans_temperature import (
        FluidMask,
        load_checkpoint,
        reference_scales,
        save_checkpoint,
    )

    geometry, grids, _ = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    mask = FluidMask(grids.mask, 0.12)
    model = FourierMLP(n_f=8, width=16, layers=2, fourier_scales=(1.0, 4.0))
    path = save_checkpoint(
        tmp_path / "v11.pth", model, mask, RunConfig(tag="fixture"), scales, 0, 0, []
    )
    loaded, _, _, payload = load_checkpoint(path, device="cpu")
    assert tuple(loaded.fourier_scales) == (1.0, 4.0)
    assert payload["model_shape"]["fourier_scales"] == [1.0, 4.0]
    assert payload["model_shape"]["in_features"] == 11
    assert torch.equal(loaded.frequencies, model.frequencies)


def test_warm_start_refuses_a_different_fourier_scales_tuple(tmp_path):
    from tests.scalars_support import smoke_room
    from training.train_rans_temperature import (
        FluidMask,
        reference_scales,
        save_checkpoint,
        warm_start_from,
    )

    geometry, grids, _ = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    mask = FluidMask(grids.mask, 0.12)
    model = FourierMLP(n_f=8, width=16, layers=2, fourier_scales=(1.0, 4.0))
    path = save_checkpoint(
        tmp_path / "v11.pth", model, mask, RunConfig(tag="fixture"), scales, 0, 0, []
    )
    other = FourierMLP(n_f=8, width=16, layers=2, fourier_scales=(2.0, 4.0))
    with pytest.raises(ValueError, match="fourier_scales"):
        warm_start_from(path, other, mask, scales)


def test_write_manifest_records_the_network(tmp_path):
    import json

    from tests.scalars_support import smoke_room
    from training.train_rans_temperature import (
        reference_scales,
        write_manifest,
    )

    geometry, _, _ = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    path = tmp_path / "geometry_manifest.json"
    write_manifest(
        geometry,
        scales,
        path,
        network={
            "model_arch": MODEL_ARCH,
            "n_f": 128,
            "width": 320,
            "layers": 5,
            "fourier_scales": [1.0, 4.0],
        },
    )
    saved = json.loads(path.read_text())
    assert saved["network"]["fourier_scales"] == [1.0, 4.0]
    assert saved["network"]["model_arch"] == "fourier_mlp_v12_steady_msrff"
    assert "causal_weight_floor" not in saved


def test_a_checkpoint_round_trip_keeps_the_shut_inlet_caps(tmp_path):
    from tests.scalars_support import smoke_room
    from training.train_rans_temperature import (
        FluidMask,
        load_checkpoint,
        reference_scales,
        save_checkpoint,
    )

    geometry, grids, _ = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    mask = FluidMask(
        grids.mask,
        0.12,
        closed_windows=geometry.closed_windows,
        active_inlets=geometry.inlets,
    )
    model = FourierMLP(n_f=8, width=16, layers=2)
    path = save_checkpoint(
        tmp_path / "v11.pth", model, mask, RunConfig(tag="fixture"), scales, 0, 0, []
    )
    _, loaded, _, _ = load_checkpoint(path, device="cpu")
    assert loaded.inlet_low.shape == (6, 3)
    assert torch.allclose(loaded.inlet_low, mask.inlet_low)
    assert torch.allclose(loaded.inlet_high, mask.inlet_high)
    # the rebuild seals the same pane: window_2 at mu = 0 is a wall after the round trip
    point = torch.as_tensor(geometry.inlets[1].centre, dtype=torch.float64).unsqueeze(0)
    mu = torch.tensor([0.5, 0.0, 0.5, 0.5, 0.5, 0.5], dtype=torch.float64)
    assert float(loaded.wall_distance(point, mu=mu)) == 0.0


def test_a_checkpoint_without_the_inlet_caps_loads_with_an_empty_cap(tmp_path):
    from tests.scalars_support import smoke_room
    from training.train_rans_temperature import (
        FluidMask,
        load_checkpoint,
        reference_scales,
        save_checkpoint,
    )

    geometry, grids, _ = smoke_room()
    scales = reference_scales(geometry, 5.0, 1.51e-5, (0.0, 15.0, 75.0, 300.0))
    mask = FluidMask(grids.mask, 0.12)  # a pre-ft4 mask: no inlet buffers at all
    model = FourierMLP(n_f=8, width=16, layers=2)
    path = save_checkpoint(
        tmp_path / "legacy.pth", model, mask, RunConfig(tag="fixture"), scales, 0, 0, []
    )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["mask"].pop("inlet_low", None)
    payload["mask"].pop("inlet_high", None)
    legacy = tmp_path / "no_inlet_keys.pth"
    torch.save(payload, legacy)
    _, loaded, _, _ = load_checkpoint(legacy, device="cpu")
    assert loaded.inlet_low.shape == (0, 3)
    assert loaded.inlet_high.shape == (0, 3)
