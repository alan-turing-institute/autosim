from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from autosim.cli import (
    build_simulator,
    combine_stratified_splits,
    compute_normalization_stats,
    generate_dataset_splits,
    generate_normalization_stats_yaml,
    get_per_strata_counts,
    save_dataset_splits,
    save_example_videos,
)
from autosim.experimental.simulations import Burgers1D, ShallowWater1D, ShallowWater2D
from autosim.simulations.base import SpatioTemporalSimulator


class DummySimulator(SpatioTemporalSimulator):
    def _forward(self, x: torch.Tensor) -> torch.Tensor | None:
        msg = "DummySimulator does not implement _forward."
        raise NotImplementedError(msg)

    def forward_samples_spatiotemporal(
        self,
        n: int,
        random_seed: int | None = None,
        ensure_exact_n: bool = False,
    ) -> dict:
        del ensure_exact_n
        seed_value = -1 if random_seed is None else random_seed
        return {
            "data": torch.full((n, 1, 2, 2, 1), float(seed_value), dtype=torch.float32),
            "constant_scalars": torch.tensor([seed_value]),
            "constant_fields": None,
        }


def test_build_simulator_from_target_core_and_experimental() -> None:
    core_cfg = OmegaConf.create(
        {
            "_target_": "autosim.simulations.spatiotemporal.AdvectionDiffusion",
            "log_level": "warning",
        }
    )
    experimental_cfg = OmegaConf.create(
        {
            "_target_": "autosim.experimental.simulations.ShallowWater2D",
            "log_level": "warning",
        }
    )

    assert build_simulator(core_cfg).__class__.__name__ == "AdvectionDiffusion"
    assert build_simulator(experimental_cfg).__class__.__name__ == "ShallowWater2D"


def test_generate_dataset_splits_uses_non_overlapping_seed_namespaces() -> None:
    splits = generate_dataset_splits(
        sim=DummySimulator({}, []),
        n_train=3,
        n_valid=2,
        n_test=1,
        base_seed=11,
    )

    assert splits["train"]["data"].shape[0] == 3
    assert splits["valid"]["data"].shape[0] == 2
    assert splits["test"]["data"].shape[0] == 1
    assert splits["train"]["constant_scalars"].item() == 11
    assert splits["valid"]["constant_scalars"].item() == 112
    assert splits["test"]["constant_scalars"].item() == 213


def test_build_simulator_rejects_non_spatiotemporal() -> None:
    non_spatiotemporal_cfg = OmegaConf.create(
        {"_target_": "autosim.simulations.Projectile", "log_level": "warning"}
    )

    with pytest.raises(TypeError, match="SpatioTemporalSimulator"):
        build_simulator(non_spatiotemporal_cfg)


def test_save_dataset_splits_writes_expected_structure(tmp_path: Path) -> None:
    splits = generate_dataset_splits(
        sim=DummySimulator({}, []),
        n_train=1,
        n_valid=1,
        n_test=1,
        base_seed=5,
    )

    output_dir = tmp_path / "dataset"
    save_dataset_splits(splits=splits, output_dir=output_dir)

    for split in ("train", "valid", "test"):
        data_path = output_dir / split / "data.pt"
        assert data_path.exists()
        payload = torch.load(data_path)
        assert "data" in payload


def test_save_dataset_splits_respects_overwrite_flag(tmp_path: Path) -> None:
    splits = generate_dataset_splits(
        sim=DummySimulator({}, []),
        n_train=1,
        n_valid=1,
        n_test=1,
    )
    output_dir = tmp_path / "dataset"
    save_dataset_splits(splits=splits, output_dir=output_dir)

    with pytest.raises(FileExistsError):
        save_dataset_splits(splits=splits, output_dir=output_dir, overwrite=False)

    save_dataset_splits(splits=splits, output_dir=output_dir, overwrite=True)


def test_cli_generates_dataset_fast_with_advection_diffusion(tmp_path: Path) -> None:
    output_dir = tmp_path / "generated"
    hydra_run_dir = tmp_path / "hydra_run"
    repo_root = Path(__file__).resolve().parents[1]

    command = [
        sys.executable,
        "-m",
        "autosim.cli",
        f"dataset.output_dir={output_dir.as_posix()}",
        "dataset.n_train=1",
        "dataset.n_valid=1",
        "dataset.n_test=1",
        "overwrite=true",
        "simulator=spatiotemporal/advection_diffusion",
        "simulator.log_level=warning",
        "simulator.return_timeseries=true",
        "simulator.n=8",
        "simulator.L=4.0",
        "simulator.T=0.1",
        "simulator.dt=0.1",
        "visualize.enabled=false",
        f"hydra.run.dir={hydra_run_dir.as_posix()}",
        "hydra.output_subdir=null",
    ]

    subprocess.run(command, check=True, cwd=repo_root)

    for split in ("train", "valid", "test"):
        split_path = output_dir / split / "data.pt"
        assert split_path.exists()
        payload = torch.load(split_path)
        assert payload["data"].shape[0] == 1


def test_cli_list_subcommand_outputs_simulator_names() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "autosim.cli", "list"],
        check=True,
        cwd=repo_root,
        capture_output=True,
        text=True,
    )

    output_lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    assert "spatiotemporal/advection_diffusion" in output_lines
    assert "experimental/shallow_water2d" in output_lines
    assert "experimental/burgers_1d" in output_lines
    assert "experimental/shallow_water_1d" in output_lines
    assert "experimental/burgers_1d_nonlinear" in output_lines
    assert "experimental/shallow_water_1d_nonlinear" in output_lines
    assert "experimental/kuramoto_sivashinsky_1d" in output_lines
    assert "experimental/kuramoto_sivashinsky_1d_chaotic" in output_lines
    assert "experimental/kuramoto_sivashinsky_1d_stable" in output_lines
    assert "experimental/shallow_water2d_forced" in output_lines
    assert "experimental/shallow_water2d_crps_32" in output_lines
    assert "experimental/shallow_water2d_crps_64" in output_lines
    assert "experimental/shallow_water2d_crps_deterministic_32" in output_lines
    assert all("\\" not in line for line in output_lines)


@pytest.mark.parametrize(
    "config_name",
    [
        "burgers_1d",
        "shallow_water_1d",
        "burgers_1d_nonlinear",
        "shallow_water_1d_nonlinear",
        "kuramoto_sivashinsky_1d",
        "kuramoto_sivashinsky_1d_chaotic",
        "kuramoto_sivashinsky_1d_stable",
    ],
)
def test_1d_configs_generate_fields_stats_and_png(
    config_name: str, tmp_path: Path
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    config = OmegaConf.load(
        repo_root / "src/autosim/configs/simulator/experimental" / f"{config_name}.yaml"
    )
    config.nx, config.T, config.dt_save = 32, 0.02, 0.01
    if config_name.startswith("kuramoto_sivashinsky"):
        # Numerical regime/screening is checked at full settings in solver tests.
        config.warmup_time, config.chaos_validation_time = 0.0, 0.0
    sim = build_simulator(config)
    splits = generate_dataset_splits(sim, 1, 1, 1, base_seed=5)
    stats = compute_normalization_stats(
        splits["train"], core_field_names=sim.output_names
    )
    assert list(stats["stats"]["mean"]) == sim.output_names
    save_example_videos(
        splits,
        tmp_path,
        OmegaConf.create({"enabled": True}),
        channel_names=sim.output_names,
    )
    assert (tmp_path / "examples/train/batch_0.png").exists()
    assert not torch.equal(splits["train"]["data"][:, 0], splits["valid"]["data"][:, 0])


@pytest.mark.parametrize(
    ("config_name", "parameter_name"),
    [
        ("burgers_1d_nonlinear", "nu"),
        ("shallow_water_1d_nonlinear", "g"),
    ],
)
def test_1d_nonlinear_configs_sample_variable_physical_parameters(
    config_name: str, parameter_name: str
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    config = OmegaConf.load(
        repo_root / "src/autosim/configs/simulator/experimental" / f"{config_name}.yaml"
    )
    sim = build_simulator(config)
    assert isinstance(sim, Burgers1D | ShallowWater1D)
    values = sim.sample_inputs(32, random_seed=7)[:, 0]
    lower, upper = sim.parameters_range[parameter_name]
    assert lower < upper
    assert torch.all((values >= lower) & (values <= upper))
    # Latin hypercube draws cover every stratum, including both range extremes.
    assert float(values.min()) < lower + (upper - lower) / 32
    assert float(values.max()) > upper - (upper - lower) / 32
    assert torch.equal(values, sim.sample_inputs(32, random_seed=7)[:, 0])

    fields = sim.sample_initial_conditions(32, random_seed=7)
    if parameter_name == "nu":
        peak_speeds = fields[..., 0].abs().amax(dim=-1)
        assert torch.all((peak_speeds >= 0.5) & (peak_speeds <= 1.0))
        reynolds = peak_speeds * sim.L / values
        assert torch.all((reynolds >= 25) & (reynolds <= 200))
    else:
        relative_peaks = fields[..., 0].amax(dim=-1) - 1
        assert torch.all((relative_peaks > 0.29) & (relative_peaks <= 0.8))
        assert torch.all(fields[..., 0] > 0)
        assert torch.count_nonzero(fields[..., 1]) == 0


@pytest.mark.parametrize(
    ("config_name", "resolution", "nu", "forcing_energy_rate"),
    [
        ("shallow_water2d_crps_32", 32, 1.0e-4, 1.5e-3),
        ("shallow_water2d_crps_64", 64, 5.0e-5, 1.5e-3),
    ],
)
def test_swe_crps_simulator_configs(
    config_name: str,
    resolution: int,
    nu: float,
    forcing_energy_rate: float,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    config_path = (
        repo_root / "src/autosim/configs/simulator/experimental" / f"{config_name}.yaml"
    )

    sim = build_simulator(OmegaConf.load(config_path))

    assert isinstance(sim, ShallowWater2D)
    assert (sim.nx, sim.ny) == (resolution, resolution)
    assert (sim.Lx, sim.Ly) == pytest.approx((6.283185307179586,) * 2)
    assert (sim.T, sim.dt_save, sim.skip_nt) == pytest.approx((71.75, 0.25, 160))
    assert sim.initial_condition == "balanced_random_pv"
    assert sim.forcing_type == "vortical"
    assert sim.forcing_wavenumber == pytest.approx(3.0)
    assert sim.forcing_bandwidth == pytest.approx(0.7)
    assert sim.forcing_correlation_time == pytest.approx(0.0)
    assert sim.nu == pytest.approx(nu)
    assert sim.forcing_energy_rate == pytest.approx(forcing_energy_rate)
    assert sim.parameters_range == {"amp": [0.1, 0.1]}
    assert sim.output_names == ["h", "u", "v"]
    assert sim.return_timeseries is True
    assert sim.return_additional_input_fields is False
    assert sim.return_energy_budget is False


def test_swe_crps_deterministic_simulator_config() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    config_dir = repo_root / "src/autosim/configs/simulator/experimental"
    deterministic_cfg = OmegaConf.load(
        config_dir / "shallow_water2d_crps_deterministic_32.yaml"
    )
    aleatoric_cfg = OmegaConf.load(config_dir / "shallow_water2d_crps_32.yaml")
    sim = build_simulator(deterministic_cfg)

    assert isinstance(sim, ShallowWater2D)
    assert (sim.T, sim.dt_save, sim.skip_nt) == pytest.approx((36.75, 0.25, 20))
    assert sim.forcing_type == "none"
    assert sim.parameters_range == {"amp": [0.1, 0.1]}
    assert sim.output_names == ["h", "u", "v"]
    assert sim.return_timeseries is True
    assert sim.return_additional_input_fields is False
    assert sim.return_energy_budget is False

    matching_fields = (
        "nx",
        "ny",
        "Lx",
        "Ly",
        "dt_save",
        "cfl",
        "g",
        "h_mean",
        "f0",
        "beta",
        "nu",
        "drag",
        "coriolis_mode",
        "dealias",
        "initial_condition",
        "initial_wavenumber",
        "initial_bandwidth",
        "forcing_backscatter_fraction",
        "backscatter_include_drag",
        "parameters_range",
    )
    for field in matching_fields:
        assert OmegaConf.select(deterministic_cfg, field) == OmegaConf.select(
            aleatoric_cfg, field
        )


@pytest.mark.parametrize(
    ("regime", "forcing_type", "wavenumber"),
    [("mixed_k3", "mixed", 3.0), ("vortical_k6", "vortical", 6.0)],
)
def test_swe_crps_64_forcing_dataset_config(
    regime: str, forcing_type: str, wavenumber: float
) -> None:
    config_dir = Path(__file__).resolve().parents[1] / "src/autosim/configs"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(config_name=f"generate_data_swe_crps_64_{regime}")

    sim = build_simulator(cfg.simulator)
    assert isinstance(sim, ShallowWater2D)
    assert (sim.nx, sim.ny) == (64, 64)
    assert (sim.T, sim.dt_save, sim.skip_nt) == (120.0, 0.25, 160)
    assert sim.nu == pytest.approx(1.0e-4)
    assert sim.forcing_type == forcing_type
    assert sim.forcing_wavenumber == wavenumber
    assert sim.forcing_energy_rate == pytest.approx(1.5e-3)
    assert sim.forcing_bandwidth == pytest.approx(0.7)
    assert sim.forcing_correlation_time == 0.0
    assert not sim.return_additional_input_fields
    assert not sim.return_energy_budget
    assert (
        cfg.dataset.n_train,
        cfg.dataset.n_valid,
        cfg.dataset.n_test,
    ) == (1000, 100, 100)
    assert cfg.dataset.ensure_exact_n
    assert not cfg.overwrite


@pytest.mark.parametrize(
    ("config_name", "resolution", "split_sizes"),
    [
        ("generate_data_swe_crps_32", 32, (64, 8, 8)),
        ("generate_data_swe_crps_64", 64, (64, 8, 8)),
        ("generate_data_swe_crps_deterministic_32", 32, (64, 8, 8)),
    ],
)
def test_cli_generates_dataset_with_swe_crps_config(
    tmp_path: Path,
    config_name: str,
    resolution: int,
    split_sizes: tuple[int, int, int],
) -> None:
    output_dir = tmp_path / "generated"
    hydra_run_dir = tmp_path / "hydra_run"
    repo_root = Path(__file__).resolve().parents[1]
    generation_cfg = OmegaConf.load(
        repo_root / "src/autosim/configs" / f"{config_name}.yaml"
    )
    assert (
        generation_cfg.dataset.n_train,
        generation_cfg.dataset.n_valid,
        generation_cfg.dataset.n_test,
    ) == split_sizes
    assert generation_cfg.dataset.ensure_exact_n is True
    assert generation_cfg.seed == 0
    assert generation_cfg.visualize.enabled is True
    assert generation_cfg.visualize.split == "test"

    command = [
        sys.executable,
        "-m",
        "autosim.cli",
        f"--config-name={config_name}",
        f"dataset.output_dir={output_dir.as_posix()}",
        "dataset.n_train=1",
        "dataset.n_valid=1",
        "dataset.n_test=1",
        "simulator.T=0.25",
        "simulator.skip_nt=0",
        "overwrite=true",
        "visualize.enabled=false",
        f"hydra.run.dir={hydra_run_dir.as_posix()}",
        "hydra.output_subdir=null",
    ]

    subprocess.run(command, check=True, cwd=repo_root)

    for split in ("train", "valid", "test"):
        payload = torch.load(output_dir / split / "data.pt")
        data = payload["data"]
        assert data.shape == (1, 2, resolution, resolution, 3)
        assert torch.isfinite(data).all()

    stats = OmegaConf.load(output_dir / "stats.yml")
    assert list(stats.core_field_names) == ["h", "u", "v"]
    assert (output_dir / "resolved_config.yaml").exists()


def test_compute_normalization_stats_includes_temporal_deltas() -> None:
    split_payload = {
        "data": torch.tensor(
            [
                [
                    [[[1.0, 10.0]]],
                    [[[3.0, 14.0]]],
                    [[[5.0, 18.0]]],
                ]
            ],
            dtype=torch.float32,
        )
    }
    stats_payload = compute_normalization_stats(
        split_payload=split_payload, core_field_names=["U", "V"]
    )
    stats = stats_payload["stats"]

    assert stats["mean"]["U"] == pytest.approx(3.0)
    assert stats["mean"]["V"] == pytest.approx(14.0)
    assert stats["std"]["U"] == pytest.approx((8.0 / 3.0) ** 0.5)
    assert stats["std"]["V"] == pytest.approx((32.0 / 3.0) ** 0.5)
    assert stats["mean_delta"]["U"] == pytest.approx(2.0)
    assert stats["mean_delta"]["V"] == pytest.approx(4.0)
    assert stats["std_delta"]["U"] == pytest.approx(0.0)
    assert stats["std_delta"]["V"] == pytest.approx(0.0)
    assert stats_payload["core_field_names"] == ["U", "V"]
    assert stats_payload["constant_field_names"] == []


def test_compute_normalization_stats_supports_shared_groups() -> None:
    split_payload = {
        "data": torch.tensor(
            [
                [
                    [[[1.0, 2.0, 3.0]]],
                    [[[2.0, 4.0, 6.0]]],
                    [[[3.0, 6.0, 9.0]]],
                ]
            ],
            dtype=torch.float32,
        )
    }
    names = ["density", "real", "imag"]
    independent = compute_normalization_stats(
        split_payload=split_payload,
        core_field_names=names,
    )
    shared = compute_normalization_stats(
        split_payload=split_payload,
        core_field_names=names,
        shared_core_field_groups=[(["density", "real", "imag"], None)],
    )

    independent_mean = independent["stats"]["mean"]
    assert independent_mean["density"] != pytest.approx(independent_mean["real"])

    for stat_key in ("mean", "std", "mean_delta", "std_delta"):
        values = shared["stats"][stat_key]
        assert values["density"] == pytest.approx(values["real"])
        assert values["density"] == pytest.approx(values["imag"])


def test_compute_normalization_stats_pool_from_subset() -> None:
    """Stats computed from pool_from channels only; same stats applied to apply_to."""
    # Density on different scale so pooling all three would differ from real+imag only
    split_payload = {
        "data": torch.tensor(
            [
                [
                    [[[10.0, 1.0, 1.0]]],  # t=0: density=10, real=1, imag=1
                    [[[20.0, 2.0, 2.0]]],  # t=1: density=20, real=2, imag=2
                ]
            ],
            dtype=torch.float32,
        )
    }
    names = ["density", "real", "imag"]
    # Compute from real+imag only; apply to density, real, imag
    with_pool_from = compute_normalization_stats(
        split_payload=split_payload,
        core_field_names=names,
        shared_core_field_groups=[(["density", "real", "imag"], ["real", "imag"])],
    )
    mean = with_pool_from["stats"]["mean"]
    # Mean over real and imag only: (1+2+1+2)/4 = 1.5
    assert mean["density"] == pytest.approx(1.5)
    assert mean["real"] == pytest.approx(1.5)
    assert mean["imag"] == pytest.approx(1.5)
    # If we had included density, mean would be (10+20+1+2+1+2)/6 = 6
    assert mean["density"] != pytest.approx(6.0)


def test_generate_normalization_stats_yaml_from_existing_dataset(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "dataset"
    train_dir = dataset_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "data": torch.tensor(
                [
                    [
                        [[[1.0, 2.0]]],
                        [[[2.0, 4.0]]],
                    ],
                    [
                        [[[3.0, 6.0]]],
                        [[[4.0, 8.0]]],
                    ],
                ],
                dtype=torch.float32,
            )
        },
        train_dir / "data.pt",
    )
    output_path = generate_normalization_stats_yaml(
        dataset_dir=dataset_dir, core_field_names=["U", "V"]
    )

    assert output_path.exists()
    stats_cfg = OmegaConf.load(output_path)
    assert isinstance(stats_cfg, DictConfig)
    assert stats_cfg["core_field_names"] == ["U", "V"]
    assert stats_cfg["stats"]["mean"]["U"] == pytest.approx(2.5)
    assert stats_cfg["stats"]["mean_delta"]["V"] == pytest.approx(2.0)


def test_cli_stats_subcommand_writes_yaml(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    train_dir = dataset_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "data": torch.tensor(
                [
                    [
                        [[[1.0, 10.0]]],
                        [[[2.0, 12.0]]],
                    ]
                ],
                dtype=torch.float32,
            )
        },
        train_dir / "data.pt",
    )
    repo_root = Path(__file__).resolve().parents[1]

    subprocess.run(
        [
            sys.executable,
            "-m",
            "autosim.cli",
            "stats",
            dataset_dir.as_posix(),
            "--field-names",
            "U,V",
        ],
        check=True,
        cwd=repo_root,
    )

    stats_path = dataset_dir / "stats.yml"
    assert stats_path.exists()
    stats_cfg = OmegaConf.load(stats_path)
    assert isinstance(stats_cfg, DictConfig)
    assert stats_cfg["stats"]["mean_delta"]["U"] == pytest.approx(1.0)
    assert stats_cfg["stats"]["std_delta"]["V"] == pytest.approx(0.0)


def test_cli_help_outputs_usage() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "autosim.cli", "--help"],
        check=True,
        cwd=repo_root,
        capture_output=True,
        text=True,
    )

    assert "usage:" in result.stdout.lower()
    assert "list" in result.stdout
    assert "stats" in result.stdout


def test_get_per_strata_counts_requires_exact_divisibility() -> None:
    with pytest.raises(ValueError, match="must be divisible"):
        get_per_strata_counts(n_train=10, n_valid=4, n_test=4, n_strata=3)

    train, valid, test = get_per_strata_counts(
        n_train=12, n_valid=6, n_test=3, n_strata=3
    )
    assert (train, valid, test) == (4, 2, 1)


def test_combine_stratified_splits_preserves_strata_order() -> None:
    group_a = {
        "train": {
            "data": torch.full((2, 1, 1, 1, 1), 1.0),
            "constant_scalars": torch.full((2, 1), 1.0),
            "constant_fields": None,
        },
        "valid": {
            "data": torch.full((1, 1, 1, 1, 1), 1.0),
            "constant_scalars": torch.full((1, 1), 1.0),
            "constant_fields": None,
        },
        "test": {
            "data": torch.full((1, 1, 1, 1, 1), 1.0),
            "constant_scalars": torch.full((1, 1), 1.0),
            "constant_fields": None,
        },
    }
    group_b = {
        "train": {
            "data": torch.full((2, 1, 1, 1, 1), 2.0),
            "constant_scalars": torch.full((2, 1), 2.0),
            "constant_fields": None,
        },
        "valid": {
            "data": torch.full((1, 1, 1, 1, 1), 2.0),
            "constant_scalars": torch.full((1, 1), 2.0),
            "constant_fields": None,
        },
        "test": {
            "data": torch.full((1, 1, 1, 1, 1), 2.0),
            "constant_scalars": torch.full((1, 1), 2.0),
            "constant_fields": None,
        },
    }

    combined = combine_stratified_splits([group_a, group_b])

    assert combined["train"]["data"].shape[0] == 4
    assert torch.all(combined["train"]["data"][:2] == 1.0)
    assert torch.all(combined["train"]["data"][2:] == 2.0)


def _strata_on_grids(grid_types: list[str]) -> list[dict[str, dict]]:
    return [
        {
            split: {
                "data": torch.full((1, 1, 1, 1, 1), float(index)),
                "constant_scalars": None,
                "constant_fields": None,
                "grid_type": grid_type,
            }
            for split in ("train", "valid", "test")
        }
        for index, grid_type in enumerate(grid_types)
    ]


def test_combine_stratified_splits_keeps_one_grid_type() -> None:
    combined = combine_stratified_splits(_strata_on_grids(["legendre-gauss"] * 2))

    for split in ("train", "valid", "test"):
        assert combined[split]["grid_type"] == "legendre-gauss"
        assert combined[split]["data"].shape[0] == 2


def test_combine_stratified_splits_rejects_different_grid_types() -> None:
    strata = _strata_on_grids(["legendre-gauss", "equiangular"])

    with pytest.raises(ValueError, match="grid_type"):
        combine_stratified_splits(strata)


def test_saved_grid_type_loads_as_a_string_with_weights_only(tmp_path: Path) -> None:
    payload = {
        "data": torch.zeros((1, 1, 1, 1, 1)),
        "constant_scalars": None,
        "constant_fields": None,
        "grid_type": "legendre-gauss",
    }
    output_dir = tmp_path / "dataset"
    save_dataset_splits(
        splits=dict.fromkeys(("train", "valid", "test"), payload),
        output_dir=output_dir,
    )

    loaded = torch.load(output_dir / "train" / "data.pt", weights_only=True)

    assert type(loaded["grid_type"]) is str
    assert loaded["grid_type"] == "legendre-gauss"


@pytest.fixture
def dummy_splits() -> dict:
    return {
        "train": {
            "data": torch.zeros((3, 2, 4, 4, 2), dtype=torch.float32),
            "constant_scalars": torch.zeros((3, 1), dtype=torch.float32),
            "constant_fields": None,
        },
        "valid": {
            "data": torch.zeros((1, 2, 4, 4, 2), dtype=torch.float32),
            "constant_scalars": torch.zeros((1, 1), dtype=torch.float32),
            "constant_fields": None,
        },
        "test": {
            "data": torch.zeros((1, 2, 4, 4, 2), dtype=torch.float32),
            "constant_scalars": torch.zeros((1, 1), dtype=torch.float32),
            "constant_fields": None,
        },
    }


def test_save_example_videos_disabled_is_noop(tmp_path: Path, dummy_splits) -> None:
    cfg = OmegaConf.create({"enabled": False})
    save_example_videos(splits=dummy_splits, output_dir=tmp_path, visualize_cfg=cfg)
    assert not (tmp_path / "examples").exists()


def test_save_example_videos_empty_batch_indices_is_noop(
    tmp_path: Path, dummy_splits, monkeypatch
) -> None:
    import autosim.cli as cli_module  # noqa: PLC0415

    calls: list = []
    monkeypatch.setattr(
        cli_module, "plot_spatiotemporal_video", lambda **kw: calls.append(kw)
    )

    cfg = OmegaConf.create({"enabled": True, "split": "train", "batch_indices": []})
    save_example_videos(splits=dummy_splits, output_dir=tmp_path, visualize_cfg=cfg)
    assert calls == []


def test_save_example_videos_out_of_range_raises(tmp_path: Path, dummy_splits) -> None:
    cfg = OmegaConf.create(
        {
            "enabled": True,
            "split": "train",
            "batch_indices": [99],
            "fps": 5,
            "file_ext": "gif",
            "overwrite": True,
        }
    )
    with pytest.raises(ValueError, match="out of range"):
        save_example_videos(splits=dummy_splits, output_dir=tmp_path, visualize_cfg=cfg)


def test_save_example_videos_defaults_to_available_examples(
    tmp_path: Path, dummy_splits, monkeypatch
) -> None:
    import autosim.cli as cli_module  # noqa: PLC0415

    calls: list[dict] = []

    def _fake(**kwargs):
        save_path = Path(str(kwargs["save_path"]))
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text("stub")
        calls.append(kwargs)

    monkeypatch.setattr(cli_module, "plot_spatiotemporal_video", _fake)

    cfg = OmegaConf.create(
        {
            "enabled": True,
            "split": "valid",
            "batch_indices": None,
            "max_examples": 4,
            "fps": 5,
            "file_ext": "gif",
            "overwrite": True,
        }
    )

    save_example_videos(splits=dummy_splits, output_dir=tmp_path, visualize_cfg=cfg)

    assert len(calls) == 1
    assert calls[0]["batch_idx"] == 0
    assert Path(str(calls[0]["save_path"])) == (
        tmp_path / "examples" / "valid" / "batch_0.gif"
    )


def test_save_example_videos_uses_batch_indices_and_split(
    tmp_path: Path, dummy_splits, monkeypatch
) -> None:
    import autosim.cli as cli_module  # noqa: PLC0415

    calls: list[dict] = []

    def _fake(**kwargs):
        save_path = Path(str(kwargs["save_path"]))
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text("stub")
        calls.append(kwargs)

    monkeypatch.setattr(cli_module, "plot_spatiotemporal_video", _fake)

    cfg = OmegaConf.create(
        {
            "enabled": True,
            "split": "train",
            "batch_indices": [0, 2],
            "fps": 7,
            "file_ext": "gif",
            "overwrite": True,
        }
    )

    save_example_videos(
        splits=dummy_splits,
        output_dir=tmp_path,
        visualize_cfg=cfg,
        channel_names=["h", "u"],
    )

    assert len(calls) == 2
    assert all(call["channel_names"] == ["h", "u"] for call in calls)
    saved_paths = sorted(Path(str(call["save_path"])) for call in calls)
    assert saved_paths[0] == tmp_path / "examples" / "train" / "batch_0.gif"
    assert saved_paths[1] == tmp_path / "examples" / "train" / "batch_2.gif"
