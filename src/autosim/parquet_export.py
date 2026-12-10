"""Parquet files of runs in the layout of autocast's Hugging Face datasets.

A file holds one row per run, with the grid flattened to G points: ``fields`` (T, G,
C), ``constant_fields`` (G, C_c), ``constant_scalars``, ``grid_type`` and
``grid_shape``, the names of the channels and of the scalars, and ``source`` and
``run``, the origin of the row. Arrays that vary in time and are not predicted go to
``auxiliary_fields`` (T, G, C_a) and ``auxiliary_scalars`` (T, S). The layout is that
of ``docs/reference/data/hf_dataset.md`` in autocast and of the files of
``alan-turing-aiphys/aiphys-datasets``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch


def save_trajectories_parquet(
    payload: dict[str, Any],
    path: str | Path,
    field_names: list[str],
    constant_field_names: list[str],
    constant_scalar_names: list[str],
    auxiliary_field_names: Mapping[str, Sequence[str]],
    auxiliary_scalar_names: Mapping[str, Sequence[str]],
    source: str,
) -> None:
    """Write every run of ``payload`` as one row of the parquet file ``path``.

    Each row forms its own row group, so a reader loads one run without the others.
    The columns use ZSTD at level 1 without dictionary encoding, as in autocast's
    example writer, and the schema metadata holds the ``datasets`` features, which
    ``load_dataset`` reads back.

    Args:
        payload: Output of ``forward_samples_spatiotemporal``: ``data`` (n, T, *grid,
            C), ``constant_scalars`` (n, P), ``constant_fields`` (n, *grid, C_c) or
            None, ``grid_type``, and the keys of ``auxiliary_field_names`` and
            ``auxiliary_scalar_names``.
        path: Parquet file to write.
        field_names: Names of the C channels of ``data``.
        constant_field_names: Names of the C_c channels of ``constant_fields``.
        constant_scalar_names: Names of the P columns of ``constant_scalars``.
        auxiliary_field_names: Payload key of each array (n, T, *grid, C_k) stored in
            ``auxiliary_fields``, with the names of its channels. The arrays are
            concatenated along the channels in the order of the keys.
        auxiliary_scalar_names: Payload key of each array (n, T, S_k) stored in
            ``auxiliary_scalars``, with the names of its columns, concatenated in the
            order of the keys.
        source: Origin of the runs, stored in every row; ``run`` is the row index.
    """
    # Imported here so that the CLI imports without the "spherical" extra.
    import datasets  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    data = payload["data"]
    constant_fields = payload["constant_fields"]
    n_runs, n_frames = data.shape[0], data.shape[1]
    grid_shape = [int(size) for size in data.shape[2:-1]]
    n_points = math.prod(grid_shape)
    auxiliary_field_channels = [
        name for names in auxiliary_field_names.values() for name in names
    ]
    auxiliary_scalar_columns = [
        name for names in auxiliary_scalar_names.values() for name in names
    ]

    # Column order of the files of alan-turing-aiphys/aiphys-datasets, with the
    # auxiliary columns last.
    columns: dict[str, Any] = {
        "fields": datasets.Array3D(
            shape=(n_frames, n_points, len(field_names)), dtype="float32"
        )
    }
    if constant_fields is not None:
        columns["constant_fields"] = datasets.Array2D(
            shape=(n_points, len(constant_field_names)), dtype="float32"
        )
    columns["constant_scalars"] = datasets.List(datasets.Value("float32"))
    columns["grid_type"] = datasets.Value("string")
    columns["grid_shape"] = datasets.List(
        datasets.Value("int32"), length=len(grid_shape)
    )
    columns["field_names"] = datasets.List(datasets.Value("string"))
    if constant_fields is not None:
        columns["constant_field_names"] = datasets.List(datasets.Value("string"))
    columns["constant_scalar_names"] = datasets.List(datasets.Value("string"))
    columns["source"] = datasets.Value("string")
    columns["run"] = datasets.Value("int32")
    if auxiliary_field_names:
        columns["auxiliary_fields"] = datasets.Array3D(
            shape=(n_frames, n_points, len(auxiliary_field_channels)),
            dtype="float32",
        )
        columns["auxiliary_field_names"] = datasets.List(datasets.Value("string"))
    if auxiliary_scalar_names:
        columns["auxiliary_scalars"] = datasets.Array2D(
            shape=(n_frames, len(auxiliary_scalar_columns)), dtype="float32"
        )
        columns["auxiliary_scalar_names"] = datasets.List(datasets.Value("string"))
    features = datasets.Features(columns)

    with pq.ParquetWriter(
        path,
        features.arrow_schema,
        compression="zstd",
        compression_level=1,
        use_dictionary=False,
    ) as writer:
        for run in range(n_runs):
            row: dict[str, Any] = {
                "fields": data[run].reshape(n_frames, n_points, -1).numpy()
            }
            if constant_fields is not None:
                row["constant_fields"] = (
                    constant_fields[run].reshape(n_points, -1).numpy()
                )
            row["constant_scalars"] = payload["constant_scalars"][run].tolist()
            row["grid_type"] = payload["grid_type"]
            row["grid_shape"] = grid_shape
            row["field_names"] = field_names
            if constant_fields is not None:
                row["constant_field_names"] = constant_field_names
            row["constant_scalar_names"] = constant_scalar_names
            row["source"] = source
            row["run"] = run
            if auxiliary_field_names:
                row["auxiliary_fields"] = torch.cat(
                    [
                        payload[key][run].reshape(n_frames, n_points, -1)
                        for key in auxiliary_field_names
                    ],
                    dim=-1,
                ).numpy()
                row["auxiliary_field_names"] = auxiliary_field_channels
            if auxiliary_scalar_names:
                row["auxiliary_scalars"] = torch.cat(
                    [payload[key][run] for key in auxiliary_scalar_names], dim=-1
                ).numpy()
                row["auxiliary_scalar_names"] = auxiliary_scalar_columns
            table = datasets.Dataset.from_dict(
                {key: [value] for key, value in row.items()}, features=features
            ).data.table
            writer.write_table(table, row_group_size=1)
