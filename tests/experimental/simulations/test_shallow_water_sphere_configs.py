"""Tests of the dataset configs of the spherical shallow water benchmark."""

from __future__ import annotations

import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import datasets
import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

if sys.version_info < (3, 11) or sys.platform == "win32":
    pytest.skip(
        "torch-harmonics requires Python >= 3.11 and does not build on Windows",
        allow_module_level=True,
    )

from autosim.cli import build_simulator
from autosim.experimental.simulations.shallow_water_sphere import (
    SphericalShallowWater,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CONFIG_DIR = files("autosim") / "configs"
DATASET_CONFIGS = [
    "shallow_water_sphere_ds1_galewsky",
    "shallow_water_sphere_ds2_galewsky_large",
    "shallow_water_sphere_ds3_galewsky_small",
    "shallow_water_sphere_ds4_mountain",
]
# Configs of the "era5" family, which read the WeatherBench2 store
ERA5_CONFIGS = [
    "shallow_water_sphere_ds5_era5_weather",
    "shallow_water_sphere_ds6_era5_climate",
]


@pytest.mark.parametrize(
    "name",
    DATASET_CONFIGS
    + [pytest.param(name, marks=pytest.mark.network) for name in ERA5_CONFIGS],
)
def test_dataset_config_runs_at_a_small_size(name):
    path = CONFIG_DIR / "simulator" / "experimental" / f"{name}.yaml"
    config = OmegaConf.load(str(path))
    assert isinstance(config, DictConfig)
    assert config.lmax == 256  # benchmark size
    assert 2 * config.nlat >= 3 * config.lmax - 2  # products free of aliasing

    # the same dataset at a small size and for two saved intervals
    config.lmax = 22
    config.nlat = 32
    config.nlon = 64
    config.T = 2 * config.dt_save
    config.skip_nt = 0
    config.batch_size = 2
    config.device = DEVICE
    config.log_level = "warning"
    if config.get("output_lmax") is not None:
        config.output_lmax = 11
        config.output_nlat = 16
        config.output_nlon = 32
    skebs = config.get("skebs")
    if skebs is not None and skebs.get("degree_max") is not None:
        # the forced band scaled with the band limit, from 256 to 22
        lowest = max(1, round(skebs.get("degree_min", 1) * 22 / 256))
        highest = min(21, round(skebs.degree_max * 22 / 256))
        skebs.degree_min = lowest
        skebs.degree_max = max(lowest, highest)

    sim = build_simulator(config)
    assert isinstance(sim, SphericalShallowWater)
    payload = sim.forward_samples_spatiotemporal(n=2, random_seed=0)
    assert payload["data"].shape == (2, 3, *sim.output_grid.shape, 3)
    assert torch.isfinite(payload["data"]).all()
    assert payload["constant_fields"].shape == (2, *sim.output_grid.shape, 2)
    assert payload["grid_type"] == config.grid
    if config.get("output_lmax") is not None:
        assert payload["baseline"].shape == payload["data"].shape
    if config.get("return_periodic_forcing", False):
        shape = (2, 3, *sim.output_grid.shape, 1)
        assert payload["periodic_forcing"].shape == shape


def test_cli_writes_a_dataset_config_as_parquet(tmp_path: Path) -> None:
    output_dir = tmp_path / "ds1_small"
    repo_root = Path(__file__).resolve().parents[3]
    command = [
        sys.executable,
        "-m",
        "autosim.cli",
        "simulator=experimental/shallow_water_sphere_ds1_galewsky",
        f"dataset.output_dir={output_dir.as_posix()}",
        "dataset.n_train=2",
        "dataset.n_valid=1",
        "dataset.n_test=1",
        "seed=0",
        "visualize.enabled=false",
        "simulator.lmax=22",
        "simulator.nlat=32",
        "simulator.nlon=64",
        "simulator.T=2.0",
        "simulator.batch_size=2",
        f"simulator.device={DEVICE}",
        "simulator.log_level=warning",
        f"hydra.run.dir={(tmp_path / 'hydra_run').as_posix()}",
        "hydra.output_subdir=null",
    ]
    subprocess.run(command, check=True, cwd=repo_root)

    for split, n_runs in (("train", 2), ("valid", 1), ("test", 1)):
        assert not (output_dir / split / "data.pt").exists()
        loaded = datasets.load_dataset(
            "parquet",
            data_files=str(output_dir / split / "data.parquet"),
            split="train",
            cache_dir=str(tmp_path / "cache"),
        )
        assert isinstance(loaded, datasets.Dataset)
        assert loaded.column_names == [
            "fields",
            "constant_fields",
            "constant_scalars",
            "grid_type",
            "grid_shape",
            "field_names",
            "constant_field_names",
            "constant_scalar_names",
            "source",
            "run",
        ]
        assert loaded.features["fields"] == datasets.Array3D(
            shape=(3, 32 * 64, 3), dtype="float32"
        )
        assert loaded.features["constant_fields"] == datasets.Array2D(
            shape=(32 * 64, 2), dtype="float32"
        )
        assert loaded.num_rows == n_runs
        for run in range(n_runs):
            row = loaded[run]
            assert np.isfinite(np.asarray(row["fields"], dtype=np.float32)).all()
            assert row["grid_type"] == "legendre-gauss"
            assert row["grid_shape"] == [32, 64]
            assert row["field_names"] == ["h", "u_phi", "u_theta"]
            assert row["constant_field_names"] == ["f", "h_s"]
            assert row["constant_scalar_names"] == [
                "jet_speed",
                "height_perturbation_m",
                "perturbation_lon",
                "perturbation_lat",
            ]
            assert row["source"] == "ds1_small"
            assert row["run"] == run
    assert (output_dir / "stats.yml").exists()
