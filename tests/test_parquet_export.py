"""Tests of the parquet files written by autosim.parquet_export."""

from __future__ import annotations

import json
from pathlib import Path

import datasets
import numpy as np
import pyarrow.parquet as pq
import torch

from autosim.parquet_export import save_trajectories_parquet


def test_save_trajectories_parquet_writes_the_hub_layout(tmp_path: Path) -> None:
    generator = torch.Generator().manual_seed(0)
    n_runs, n_frames, nlat, nlon = 2, 3, 4, 8
    n_points = nlat * nlon
    payload = {
        "data": torch.randn(n_runs, n_frames, nlat, nlon, 3, generator=generator),
        "constant_scalars": torch.randn(n_runs, 4, generator=generator),
        "constant_fields": torch.randn(n_runs, nlat, nlon, 2, generator=generator),
        "grid_type": "legendre-gauss",
        "forcing_state": torch.randn(
            n_runs, n_frames, nlat, nlon, 2, generator=generator
        ),
        "periodic_forcing": torch.randn(
            n_runs, n_frames, nlat, nlon, 1, generator=generator
        ),
        "energy_budget": torch.randn(n_runs, n_frames, 9, generator=generator),
    }
    path = tmp_path / "data.parquet"
    save_trajectories_parquet(
        payload=payload,
        path=path,
        field_names=["h", "u_phi", "u_theta"],
        constant_field_names=["f", "h_s"],
        constant_scalar_names=["a", "b", "c", "d"],
        auxiliary_field_names={
            "forcing_state": ["forcing_state_u_phi", "forcing_state_u_theta"],
            "periodic_forcing": ["periodic_forcing"],
        },
        auxiliary_scalar_names={"energy_budget": [f"e{i}" for i in range(9)]},
        source="ds_folder",
    )

    # Features of the files of alan-turing-aiphys/aiphys-datasets, then the
    # auxiliary columns.
    names = {"feature": {"dtype": "string", "_type": "Value"}, "_type": "List"}
    expected_features = {
        "fields": {
            "shape": [n_frames, n_points, 3],
            "dtype": "float32",
            "_type": "Array3D",
        },
        "constant_fields": {
            "shape": [n_points, 2],
            "dtype": "float32",
            "_type": "Array2D",
        },
        "constant_scalars": {
            "feature": {"dtype": "float32", "_type": "Value"},
            "_type": "List",
        },
        "grid_type": {"dtype": "string", "_type": "Value"},
        "grid_shape": {
            "feature": {"dtype": "int32", "_type": "Value"},
            "length": 2,
            "_type": "List",
        },
        "field_names": names,
        "constant_field_names": names,
        "constant_scalar_names": names,
        "source": {"dtype": "string", "_type": "Value"},
        "run": {"dtype": "int32", "_type": "Value"},
        "auxiliary_fields": {
            "shape": [n_frames, n_points, 3],
            "dtype": "float32",
            "_type": "Array3D",
        },
        "auxiliary_field_names": names,
        "auxiliary_scalars": {
            "shape": [n_frames, 9],
            "dtype": "float32",
            "_type": "Array2D",
        },
        "auxiliary_scalar_names": names,
    }
    parquet = pq.ParquetFile(path)
    metadata = parquet.schema_arrow.metadata
    assert metadata is not None
    features = json.loads(metadata[b"huggingface"])["info"]["features"]
    assert list(features) == list(expected_features)
    assert features == expected_features
    assert parquet.metadata.num_row_groups == n_runs
    for group in range(n_runs):
        row_group = parquet.metadata.row_group(group)
        assert row_group.num_rows == 1
        for column in range(row_group.num_columns):
            assert row_group.column(column).compression == "ZSTD"
            assert not row_group.column(column).has_dictionary_page

    loaded = datasets.load_dataset(
        "parquet",
        data_files=str(path),
        split="train",
        cache_dir=str(tmp_path / "cache"),
    )
    assert isinstance(loaded, datasets.Dataset)
    assert loaded.features["fields"] == datasets.Array3D(
        shape=(n_frames, n_points, 3), dtype="float32"
    )
    for run in range(n_runs):
        row = loaded[run]
        np.testing.assert_array_equal(
            np.asarray(row["fields"], dtype=np.float32),
            payload["data"][run].reshape(n_frames, n_points, 3).numpy(),
        )
        np.testing.assert_array_equal(
            np.asarray(row["constant_fields"], dtype=np.float32),
            payload["constant_fields"][run].reshape(n_points, 2).numpy(),
        )
        np.testing.assert_array_equal(
            np.asarray(row["constant_scalars"], dtype=np.float32),
            payload["constant_scalars"][run].numpy(),
        )
        np.testing.assert_array_equal(
            np.asarray(row["auxiliary_fields"], dtype=np.float32),
            torch.cat(
                [
                    payload["forcing_state"][run].reshape(n_frames, n_points, 2),
                    payload["periodic_forcing"][run].reshape(n_frames, n_points, 1),
                ],
                dim=-1,
            ).numpy(),
        )
        np.testing.assert_array_equal(
            np.asarray(row["auxiliary_scalars"], dtype=np.float32),
            payload["energy_budget"][run].numpy(),
        )
        assert row["grid_type"] == "legendre-gauss"
        assert row["grid_shape"] == [nlat, nlon]
        assert row["field_names"] == ["h", "u_phi", "u_theta"]
        assert row["constant_field_names"] == ["f", "h_s"]
        assert row["constant_scalar_names"] == ["a", "b", "c", "d"]
        assert row["auxiliary_field_names"] == [
            "forcing_state_u_phi",
            "forcing_state_u_theta",
            "periodic_forcing",
        ]
        assert row["auxiliary_scalar_names"] == [f"e{i}" for i in range(9)]
        assert row["source"] == "ds_folder"
        assert row["run"] == run


def test_save_trajectories_parquet_leaves_out_absent_columns(tmp_path: Path) -> None:
    payload = {
        "data": torch.zeros(1, 2, 12, 3),
        "constant_scalars": torch.zeros(1, 1),
        "constant_fields": None,
        "grid_type": "healpix",
    }
    path = tmp_path / "data.parquet"
    save_trajectories_parquet(
        payload=payload,
        path=path,
        field_names=["h", "u_phi", "u_theta"],
        constant_field_names=["f", "h_s"],
        constant_scalar_names=["a"],
        auxiliary_field_names={},
        auxiliary_scalar_names={},
        source="ds_folder",
    )

    schema = pq.read_schema(path)
    assert schema.names == [
        "fields",
        "constant_scalars",
        "grid_type",
        "grid_shape",
        "field_names",
        "constant_scalar_names",
        "source",
        "run",
    ]
    row = pq.read_table(path, columns=["grid_shape"]).to_pylist()[0]
    assert row["grid_shape"] == [12]
