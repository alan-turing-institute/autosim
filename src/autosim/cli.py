"""Command-line interface for generating and inspecting AutoSim datasets."""

from __future__ import annotations

import argparse
import inspect
import sys
import uuid
from pathlib import Path
from typing import Any, cast

import hydra
import torch
from hydra.utils import get_original_cwd, instantiate
from matplotlib import pyplot as plt
from omegaconf import DictConfig, OmegaConf

from autosim.experimental.simulations import SphericalShallowWater
from autosim.parallel import validate_num_workers
from autosim.parquet_export import save_trajectories_parquet
from autosim.simulations.base import SpatioTemporalSimulator
from autosim.simulations.synthetic import GaussianField
from autosim.utils import plot_spatiotemporal_1d, plot_spatiotemporal_video
from autosim.zarr_export import export_chunked_dataset

if not OmegaConf.has_resolver("shortuuid"):
    OmegaConf.register_new_resolver(
        "shortuuid", lambda n=7: uuid.uuid4().hex[: int(n)], use_cache=True
    )


def build_simulator(simulator_cfg: Any) -> SpatioTemporalSimulator:
    """Instantiate and validate a spatiotemporal simulator from Hydra config."""
    simulator = instantiate(simulator_cfg)
    if not isinstance(simulator, SpatioTemporalSimulator):
        msg = (
            "Configured simulator must inherit from SpatioTemporalSimulator for "
            "dataset generation. For non-spatiotemporal simulators, use their "
            "forward/forward_batch API directly."
        )
        raise TypeError(msg)
    return simulator


def generate_dataset_splits(
    sim: SpatioTemporalSimulator,
    n_train: int,
    n_valid: int,
    n_test: int,
    base_seed: int | None = None,
    ensure_exact_n: bool = False,
    num_workers: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Generate train/valid/test splits from a simulator."""
    validate_num_workers(num_workers)
    execution: dict[str, Any] = {}
    if num_workers is not None:
        if (
            "num_workers"
            not in inspect.signature(sim.forward_samples_spatiotemporal).parameters
        ):
            msg = (
                f"{type(sim).__name__} does not support independent-sample execution; "
                "leave dataset.num_workers unset for its native batch implementation."
            )
            raise ValueError(msg)
        execution = {"num_workers": num_workers}
    # Reserve disjoint seed ranges so retries in one split cannot collide with
    # initial or retry seeds in another.
    split_seed_stride = (
        SpatioTemporalSimulator._retry_budget(max(n_train, n_valid, n_test)) + 1
    )

    def get_seed(offset: int) -> int | None:
        if base_seed is None:
            return None
        return base_seed + offset * split_seed_stride

    train = sim.forward_samples_spatiotemporal(
        n=n_train,
        random_seed=get_seed(0),
        ensure_exact_n=ensure_exact_n,
        **execution,
    )
    valid = sim.forward_samples_spatiotemporal(
        n=n_valid,
        random_seed=get_seed(1),
        ensure_exact_n=ensure_exact_n,
        **execution,
    )
    test = sim.forward_samples_spatiotemporal(
        n=n_test,
        random_seed=get_seed(2),
        ensure_exact_n=ensure_exact_n,
        **execution,
    )
    return {"train": train, "valid": valid, "test": test}


def _check_pt_destinations(output_path: Path, overwrite: bool) -> None:
    """Reject conflicting output formats before generation or metadata writes.

    The split files are ``data.pt``, or ``data.parquet`` for SphericalShallowWater.
    """
    for split in ("train", "valid", "test"):
        if (output_path / split / "data.zarr").exists():
            msg = f"Refusing to mix tensor output with existing {split}/data.zarr."
            raise FileExistsError(msg)
    expected_files = [
        output_path / split / name
        for split in ("train", "valid", "test")
        for name in ("data.pt", "data.parquet")
    ]
    if not overwrite and any(path.exists() for path in expected_files):
        msg = (
            f"Refusing to overwrite existing dataset files in '{output_path}'. "
            "Set overwrite=true to replace them."
        )
        raise FileExistsError(msg)


def save_dataset_splits(
    splits: dict[str, dict[str, Any]],
    output_dir: str | Path,
    overwrite: bool = False,
) -> None:
    """Persist split dictionaries to `output_dir/{split}/data.pt`."""
    output_path = Path(output_dir)
    _check_pt_destinations(output_path, overwrite)
    for split_name, payload in splits.items():
        split_dir = output_path / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        torch.save(payload, split_dir / "data.pt")


def save_resolved_config(cfg: Any, output_dir: str | Path) -> None:
    """Persist the fully resolved Hydra config next to generated datasets."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    resolved_cfg_path = output_path / "resolved_config.yaml"
    resolved_yaml = OmegaConf.to_yaml(cfg, resolve=True)
    resolved_cfg_path.write_text(resolved_yaml, encoding="utf-8")


def _resolve_visualize_batch_indices(
    visualize_cfg: Any,
    batch_size: int,
    split_name: str,
) -> list[int]:
    """Resolve configured video batch indices for a generated split."""
    batch_indices_cfg = visualize_cfg.get("batch_indices", None)
    if batch_indices_cfg is None:
        max_examples = int(visualize_cfg.get("max_examples", 4))
        if max_examples < 0:
            msg = "visualize.max_examples must be non-negative."
            raise ValueError(msg)
        return list(range(min(max_examples, batch_size)))

    batch_indices = [int(idx) for idx in batch_indices_cfg]
    for idx in batch_indices:
        if idx < 0 or idx >= batch_size:
            msg = (
                f"visualize batch index {idx} is out of range for split "
                f"'{split_name}' with batch size {batch_size}."
            )
            raise ValueError(msg)
    return batch_indices


def save_example_videos(
    splits: dict[str, dict[str, Any]],
    output_dir: str | Path,
    visualize_cfg: Any | None,
    channel_names: list[str] | None = None,
) -> None:
    """Render example videos, or PNG space-time plots for 1D trajectories.

    Expected data shape is ``[batch, time, x, y, channels]``.
    """
    if visualize_cfg is None or not bool(visualize_cfg.get("enabled", False)):
        return

    split_name = str(visualize_cfg.get("split", "train"))
    if split_name not in splits:
        msg = f"visualize.split='{split_name}' not found in generated splits."
        raise ValueError(msg)

    split_payload = splits[split_name]
    data = split_payload.get("data")
    if not isinstance(data, torch.Tensor) or data.ndim != 5:
        msg = (
            "visualization expects split payload 'data' as a 5D torch.Tensor "
            "with shape [batch,time,x,y,channels]."
        )
        raise ValueError(msg)

    batch_indices = _resolve_visualize_batch_indices(
        visualize_cfg=visualize_cfg,
        batch_size=data.shape[0],
        split_name=split_name,
    )
    if not batch_indices:
        return

    is_1d = (data.shape[2] > 1 and data.shape[3] == 1) or (
        data.shape[2] == 1 and data.shape[3] > 1
    )
    fps = int(visualize_cfg.get("fps", 5))
    if not is_1d and fps <= 0:
        msg = "visualize.fps must be positive."
        raise ValueError(msg)

    file_ext = str(visualize_cfg.get("file_ext", "gif")).lstrip(".").lower()
    if not is_1d and file_ext not in {"gif", "mp4"}:
        msg = "visualize.file_ext must be one of ['gif', 'mp4']."
        raise ValueError(msg)

    videos_dir = Path(output_dir) / "examples" / split_name
    videos_dir.mkdir(parents=True, exist_ok=True)

    overwrite = bool(visualize_cfg.get("overwrite", True))
    preserve_aspect = bool(visualize_cfg.get("preserve_aspect", False))

    configured_channel_names = visualize_cfg.get("channel_names", None)
    resolved_channel_names = channel_names
    if configured_channel_names is not None:
        resolved_channel_names = [str(name) for name in configured_channel_names]

    for idx in batch_indices:
        save_path = videos_dir / f"batch_{idx}.{'png' if is_1d else file_ext}"
        if save_path.exists() and not overwrite:
            continue
        if is_1d:
            xs, times = split_payload.get("x"), split_payload.get("times")
            figure = plot_spatiotemporal_1d(
                true=data,
                batch_idx=idx,
                x=xs[idx] if xs is not None else None,
                times=times[idx] if times is not None else None,
                save_path=str(save_path),
                channel_names=resolved_channel_names,
            )
            plt.close(figure)
            continue
        plot_spatiotemporal_video(
            true=data,
            batch_idx=idx,
            fps=fps,
            save_path=str(save_path),
            channel_names=resolved_channel_names,
            preserve_aspect=preserve_aspect,
        )


def _parse_field_names_csv(field_names_csv: str | None) -> list[str] | None:
    """Parse a comma-separated field-name string into a cleaned list."""
    if field_names_csv is None:
        return None
    names = [name.strip() for name in field_names_csv.split(",") if name.strip()]
    return names if names else None


def _infer_core_field_names_from_resolved_config(
    dataset_dir: Path, n_channels: int
) -> list[str] | None:
    """Infer channel names from `resolved_config.yaml` when available."""
    resolved_cfg_path = dataset_dir / "resolved_config.yaml"
    if not resolved_cfg_path.exists():
        return None
    try:
        cfg = OmegaConf.load(resolved_cfg_path)
        assert isinstance(cfg, DictConfig)
        simulator_cfg = cfg.get("simulator")
        if simulator_cfg is None:
            return None
        sim = build_simulator(simulator_cfg)
        inferred_names = [str(name) for name in sim.output_names]
    except Exception:
        return None

    if len(inferred_names) != n_channels:
        return None
    return inferred_names


def _resolve_shared_group_indices(
    shared_core_field_groups: list[tuple[list[str], list[str] | None]] | None,
    core_field_names: list[str],
) -> list[tuple[list[int], list[int]]]:
    """Resolve named shared-stat groups into (apply_to_indices, pool_indices).

    Stats are computed from pool_indices and assigned to apply_to_indices.
    """
    if shared_core_field_groups is None:
        return []

    field_to_idx = {name: idx for idx, name in enumerate(core_field_names)}
    resolved: list[tuple[list[int], list[int]]] = []
    assigned_group_by_name: dict[str, int] = {}

    for group_idx, (apply_to_names, pool_from_names) in enumerate(
        shared_core_field_groups
    ):
        if not apply_to_names:
            msg = (
                "Each shared normalization group apply_to must include at least one "
                "field name."
            )
            raise ValueError(msg)

        names = [str(n) for n in apply_to_names]
        duplicate_names = sorted({n for n in names if names.count(n) > 1})
        if duplicate_names:
            msg = (
                "Shared normalization groups cannot repeat names inside apply_to. "
                f"Repeated in group {group_idx}: {duplicate_names}"
            )
            raise ValueError(msg)

        unknown = sorted(set(names) - set(field_to_idx))
        if unknown:
            msg = (
                "Shared normalization groups reference unknown core field names. "
                f"Unknown in group {group_idx}: {unknown}. Known: {core_field_names}"
            )
            raise ValueError(msg)

        for name in names:
            prior = assigned_group_by_name.get(name)
            if prior is not None:
                msg = (
                    "Shared normalization groups cannot overlap. "
                    f"Field '{name}' appears in groups {prior} and {group_idx}."
                )
                raise ValueError(msg)
            assigned_group_by_name[name] = group_idx

        apply_to_indices = [field_to_idx[n] for n in names]
        pool_indices = (
            [field_to_idx[n] for n in pool_from_names]
            if pool_from_names is not None
            else list(apply_to_indices)
        )
        resolved.append((apply_to_indices, pool_indices))

    return resolved


def _parse_shared_core_field_groups(
    normalization_cfg: Any | None,
) -> list[tuple[list[str], list[str] | None]] | None:
    """Parse optional shared normalization groups from config.

    Each group is (apply_to, pool_from). Stats are computed from pool_from
    (or apply_to if pool_from is None) and assigned to apply_to.
    Config items may be:
    - A list of field names: pool and apply both use that list.
    - A dict with "apply_to" (list) and optional "pool_from" (list, must be
      a subset of apply_to): stats computed from pool_from only, applied to apply_to.
    """
    if normalization_cfg is None:
        return None

    groups_cfg = normalization_cfg.get("shared_core_field_groups")
    if groups_cfg is None:
        return None
    if OmegaConf.is_config(groups_cfg):
        groups_cfg = OmegaConf.to_container(groups_cfg, resolve=True)
    if not isinstance(groups_cfg, list):
        msg = "normalization.shared_core_field_groups must be a list."
        raise ValueError(msg)

    result: list[tuple[list[str], list[str] | None]] = []
    for group_idx, group in enumerate(groups_cfg):
        if isinstance(group, list | tuple):
            names = [str(n) for n in group]
            result.append((names, None))  # pool from and apply to same
        elif isinstance(group, dict):
            apply_to = group.get("apply_to")
            pool_from = group.get("pool_from")
            if apply_to is None:
                msg = (
                    "normalization.shared_core_field_groups: dict entry must have "
                    f"'apply_to'. Group {group_idx}."
                )
                raise ValueError(msg)
            apply_to = [
                str(n)
                for n in (
                    apply_to if isinstance(apply_to, list | tuple) else [apply_to]
                )
            ]
            if pool_from is not None:
                pool_from = [
                    str(n)
                    for n in (
                        pool_from
                        if isinstance(pool_from, list | tuple)
                        else [pool_from]
                    )
                ]
                extra = set(pool_from) - set(apply_to)
                if extra:
                    msg = (
                        "normalization.shared_core_field_groups: 'pool_from' must be "
                        f"a subset of 'apply_to'. "
                        f"Group {group_idx} pool_from has: {sorted(extra)}."
                    )
                    raise ValueError(msg)
            else:
                pool_from = None
            result.append((apply_to, pool_from))
        else:
            msg = (
                "normalization.shared_core_field_groups entries must be a list of "
                f"names or a dict with apply_to (and optional pool_from)."
                f"Group {group_idx}."
            )
            raise ValueError(msg)
    return result


def compute_normalization_stats(
    split_payload: dict[str, Any],
    core_field_names: list[str] | None = None,
    constant_field_names: list[str] | None = None,
    shared_core_field_groups: list[tuple[list[str], list[str] | None]] | None = None,
) -> dict[str, Any]:
    """Compute normalization statistics for one split payload."""
    data = split_payload.get("data")
    if not isinstance(data, torch.Tensor) or data.ndim != 5:
        msg = (
            "Normalization stats require split payload 'data' as a 5D torch.Tensor "
            "with shape [batch,time,x,y,channels]."
        )
        raise ValueError(msg)

    _, n_time, _, _, n_channels = data.shape
    if n_time < 2:
        msg = (
            "Normalization delta stats require at least 2 time steps in "
            "split payload 'data'."
        )
        raise ValueError(msg)

    resolved_core_field_names = core_field_names
    if resolved_core_field_names is None:
        resolved_core_field_names = [f"field_{idx}" for idx in range(n_channels)]
    if len(resolved_core_field_names) != n_channels:
        msg = (
            "Number of core field names must match data channel count. "
            f"Received {len(resolved_core_field_names)} names "
            f"for {n_channels} channels."
        )
        raise ValueError(msg)

    deltas = data[:, 1:, ...] - data[:, :-1, ...]

    flattened_data = data.reshape(-1, n_channels)
    flattened_deltas = deltas.reshape(-1, n_channels)
    mean = flattened_data.mean(dim=0)
    std = flattened_data.std(dim=0, unbiased=False)
    mean_delta = flattened_deltas.mean(dim=0)
    std_delta = flattened_deltas.std(dim=0, unbiased=False)

    shared_group_indices = _resolve_shared_group_indices(
        shared_core_field_groups=shared_core_field_groups,
        core_field_names=resolved_core_field_names,
    )
    if shared_group_indices:
        mean = mean.clone()
        std = std.clone()
        mean_delta = mean_delta.clone()
        std_delta = std_delta.clone()
        for apply_to_indices, pool_indices in shared_group_indices:
            group_data = flattened_data[:, pool_indices].reshape(-1)
            group_deltas = flattened_deltas[:, pool_indices].reshape(-1)
            shared_mean = group_data.mean()
            shared_std = group_data.std(unbiased=False)
            shared_mean_delta = group_deltas.mean()
            shared_std_delta = group_deltas.std(unbiased=False)
            mean[apply_to_indices] = shared_mean
            std[apply_to_indices] = shared_std
            mean_delta[apply_to_indices] = shared_mean_delta
            std_delta[apply_to_indices] = shared_std_delta

    def _stats_by_channel(values: torch.Tensor) -> dict[str, float]:
        return {
            name: float(values[idx].detach().cpu().item())
            for idx, name in enumerate(resolved_core_field_names or [])
        }

    return {
        "stats": {
            "mean": _stats_by_channel(mean),
            "std": _stats_by_channel(std),
            "mean_delta": _stats_by_channel(mean_delta),
            "std_delta": _stats_by_channel(std_delta),
        },
        "core_field_names": resolved_core_field_names,
        "constant_field_names": constant_field_names or [],
    }


def _round_sigfigs(value: float, sig_figs: int) -> float:
    """Round a float to a fixed number of significant figures."""
    if sig_figs <= 0:
        msg = "sig_figs must be positive."
        raise ValueError(msg)
    if value == 0.0:
        return 0.0
    # General format preserves significant figures; may emit scientific notation.
    return float(f"{value:.{sig_figs}g}")


def _rounded_normalization_stats_payload(
    stats_payload: dict[str, Any], sig_figs: int
) -> dict[str, Any]:
    """Return a copy of stats_payload with rounded float stat values."""
    rounded = cast(
        dict[str, Any],
        OmegaConf.to_container(OmegaConf.create(stats_payload), resolve=True),
    )

    stats = rounded.get("stats")
    if not isinstance(stats, dict):
        return rounded

    for key in ("mean", "std", "mean_delta", "std_delta"):
        bucket = stats.get(key)
        if not isinstance(bucket, dict):
            continue
        for field_name, field_value in list(bucket.items()):
            if isinstance(field_value, int | float):
                bucket[field_name] = _round_sigfigs(float(field_value), sig_figs)

    return rounded


def save_normalization_stats(
    stats_payload: dict[str, Any],
    output_path: Path,
    sig_figs: int = 4,
) -> None:
    """Persist normalization statistics as YAML."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rounded_payload = _rounded_normalization_stats_payload(
        stats_payload=stats_payload, sig_figs=sig_figs
    )
    yaml_payload = OmegaConf.to_yaml(OmegaConf.create(rounded_payload), resolve=True)
    output_path.write_text(yaml_payload, encoding="utf-8")


def generate_normalization_stats_yaml(
    dataset_dir: Path,
    split: str = "train",
    output_path: Path | None = None,
    core_field_names: list[str] | None = None,
    sig_figs: int = 4,
) -> Path:
    """Generate normalization-stats YAML from an existing dataset directory."""
    split_data_path = dataset_dir / split / "data.pt"
    if not split_data_path.exists():
        msg = f"Could not find split file '{split_data_path}'."
        raise FileNotFoundError(msg)
    split_payload = torch.load(split_data_path, map_location="cpu")
    if not isinstance(split_payload, dict):
        msg = f"Expected dict payload in '{split_data_path}'."
        raise ValueError(msg)

    payload_data = split_payload.get("data")
    if not isinstance(payload_data, torch.Tensor) or payload_data.ndim != 5:
        msg = (
            "Expected split payload 'data' as a 5D torch.Tensor with shape "
            "[batch,time,x,y,channels]."
        )
        raise ValueError(msg)

    resolved_field_names = core_field_names
    if resolved_field_names is None:
        resolved_field_names = _infer_core_field_names_from_resolved_config(
            dataset_dir=dataset_dir,
            n_channels=payload_data.shape[-1],
        )
    stats_payload = compute_normalization_stats(
        split_payload=split_payload,
        core_field_names=resolved_field_names,
    )

    resolved_output_path = (
        output_path if output_path is not None else dataset_dir / "stats.yml"
    )
    save_normalization_stats(
        stats_payload=stats_payload,
        output_path=resolved_output_path,
        sig_figs=sig_figs,
    )
    return resolved_output_path


def get_per_strata_counts(
    n_train: int,
    n_valid: int,
    n_test: int,
    n_strata: int,
) -> tuple[int, int, int]:
    """Get per-strata split sizes, requiring exact divisibility."""
    if n_strata <= 0:
        msg = "Number of strata must be positive."
        raise ValueError(msg)

    for split_name, total in (
        ("train", n_train),
        ("valid", n_valid),
        ("test", n_test),
    ):
        if total % n_strata != 0:
            msg = (
                f"dataset.n_{split_name}={total} must be divisible by "
                f"number of strata ({n_strata})."
            )
            raise ValueError(msg)

    return n_train // n_strata, n_valid // n_strata, n_test // n_strata


def combine_stratified_splits(
    ordered_strata_splits: list[dict[str, dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Combine per-strata splits preserving strata order in batch dimension.

    Tensors are concatenated along the batch dimension. A ``grid_type`` string
    must be the same in every stratum and is kept once.
    """
    if not ordered_strata_splits:
        msg = "No strata outputs to combine."
        raise ValueError(msg)

    combined: dict[str, dict[str, Any]] = {}
    split_names = ("train", "valid", "test")
    for split in split_names:
        first_payload = ordered_strata_splits[0][split]
        merged_payload: dict[str, Any] = {}

        for key in first_payload:
            values = [group[split][key] for group in ordered_strata_splits]
            if all(isinstance(value, torch.Tensor) for value in values):
                merged_payload[key] = torch.cat(values, dim=0)
            elif all(value is None for value in values):
                merged_payload[key] = None
            elif key == "provenance" and all(
                isinstance(value, dict) for value in values
            ):
                merged_payload[key] = values
            elif key == "grid_type" and all(isinstance(value, str) for value in values):
                if len(set(values)) > 1:
                    msg = f"Strata disagree on grid_type: {sorted(set(values))}."
                    raise ValueError(msg)
                merged_payload[key] = values[0]
            else:
                msg = (
                    f"Cannot combine non-tensor field '{key}' across strata. "
                    "Expected all tensors or all None."
                )
                raise ValueError(msg)

        combined[split] = merged_payload

    return combined


def _generate_zarr_dataset(cfg: Any) -> None:
    """Export synthetic fields with bounded-memory Zarr generation."""
    if bool(cfg.overwrite):
        msg = "Zarr export only creates new datasets; overwrite=true is unsupported."
        raise ValueError(msg)
    if bool(cfg.get("stratify", {}).get("enabled", False)):
        msg = "Zarr generation does not support stratification."
        raise ValueError(msg)
    if bool(cfg.get("visualize", {}).get("enabled", False)):
        msg = "Set visualize.enabled=false for Zarr generation."
        raise ValueError(msg)
    if cfg.dataset.get("num_workers") is not None:
        msg = "Leave dataset.num_workers=null for streamed Zarr generation."
        raise ValueError(msg)
    if _parse_shared_core_field_groups(cfg.get("normalization")):
        msg = "Zarr generation does not yet support shared normalization groups."
        raise ValueError(msg)

    sim = build_simulator(cfg.simulator)
    if not isinstance(sim, GaussianField):
        msg = "Streamed Zarr generation currently requires GaussianField."
        raise TypeError(msg)
    splits = ("train", "valid", "test")
    split_counts = {split: cfg.dataset[f"n_{split}"] for split in splits}
    split_steps = dict(
        cfg.dataset.get("steps_per_split", dict.fromkeys(splits, sim.n_steps))
    )
    output_dir = Path(cfg.dataset.output_dir)
    if not output_dir.is_absolute():
        output_dir = Path(get_original_cwd()) / output_dir

    export_chunked_dataset(
        sim=sim,
        output_dir=output_dir,
        split_counts=split_counts,
        split_steps=split_steps,
        chunk_steps=cfg.dataset.get("chunk_steps", 1),
        shard_steps=cfg.dataset.get("shard_steps", 16),
        base_seed=cfg.seed,
        resolved_config=OmegaConf.to_yaml(cfg, resolve=True),
    )


@hydra.main(version_base=None, config_path="configs", config_name="generate_data")
def _generate_main(cfg: Any) -> None:  # noqa: PLR0912, PLR0915
    """Generate simulation datasets from a Hydra-configured simulator."""
    data_format = cfg.dataset.get("format", "pt")
    if data_format == "zarr":
        _generate_zarr_dataset(cfg)
        return
    if data_format != "pt":
        msg = f"Unsupported dataset format: {data_format!r}. Use 'pt' or 'zarr'."
        raise ValueError(msg)
    output_dir = Path(cfg.dataset.output_dir)
    if not output_dir.is_absolute():
        output_dir = Path(get_original_cwd()) / output_dir
    _check_pt_destinations(output_dir, bool(cfg.overwrite))
    channel_names_for_visualization: list[str] | None = None
    sim: SpatioTemporalSimulator | None = None
    stratify_cfg = cfg.get("stratify")
    if stratify_cfg is not None and bool(stratify_cfg.get("enabled", False)):
        key = stratify_cfg.get("key")
        values = list(stratify_cfg.get("values", []))
        if key is None or str(key).strip() == "":
            msg = "stratify.key must be set when stratify.enabled=true."
            raise ValueError(msg)
        if not values:
            msg = "stratify.values must be a non-empty list when stratify.enabled=true."
            raise ValueError(msg)

        n_train_each, n_valid_each, n_test_each = get_per_strata_counts(
            n_train=cfg.dataset.n_train,
            n_valid=cfg.dataset.n_valid,
            n_test=cfg.dataset.n_test,
            n_strata=len(values),
        )

        key_path = str(key)
        if key_path.startswith("simulator."):
            key_path = key_path[len("simulator.") :]

        per_strata_outputs: list[dict[str, dict[str, Any]]] = []
        for value in values:
            sim_cfg = OmegaConf.create(
                OmegaConf.to_container(cfg.simulator, resolve=True)
            )
            OmegaConf.update(sim_cfg, key_path, value, merge=False)
            sim = build_simulator(sim_cfg)
            if channel_names_for_visualization is None:
                channel_names_for_visualization = list(sim.output_names)
            splits = generate_dataset_splits(
                sim=sim,
                n_train=n_train_each,
                n_valid=n_valid_each,
                n_test=n_test_each,
                base_seed=cfg.seed,
                ensure_exact_n=bool(cfg.dataset.get("ensure_exact_n", False)),
                num_workers=cfg.dataset.get("num_workers"),
            )
            per_strata_outputs.append(splits)

        splits = combine_stratified_splits(per_strata_outputs)
    else:
        sim = build_simulator(cfg.simulator)
        channel_names_for_visualization = list(sim.output_names)

        splits = generate_dataset_splits(
            sim=sim,
            n_train=cfg.dataset.n_train,
            n_valid=cfg.dataset.n_valid,
            n_test=cfg.dataset.n_test,
            base_seed=cfg.seed,
            ensure_exact_n=bool(cfg.dataset.get("ensure_exact_n", False)),
            num_workers=cfg.dataset.get("num_workers"),
        )

    save_resolved_config(cfg=cfg, output_dir=output_dir)

    if isinstance(sim, SphericalShallowWater):
        # One parquet file per split, one row per run, in the layout of autocast's
        # Hugging Face datasets. The extra outputs that vary in time go to the
        # auxiliary columns, in the order of the simulator's row layout.
        for split_name, payload in splits.items():
            split_dir = output_dir / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            save_trajectories_parquet(
                payload=payload,
                path=split_dir / "data.parquet",
                field_names=list(sim.output_names),
                constant_field_names=sim.constant_field_names,
                constant_scalar_names=list(sim.param_names),
                auxiliary_field_names={
                    key: names
                    for key, names in (
                        ("additional_input_fields", sim.additional_input_names),
                        ("forcing_state", sim.forcing_state_names),
                        ("periodic_forcing", sim.periodic_forcing_names),
                        ("baseline", sim.baseline_names),
                    )
                    if key in payload
                },
                auxiliary_scalar_names=(
                    {"energy_budget": sim.energy_budget_names}
                    if "energy_budget" in payload
                    else {}
                ),
                source=output_dir.name,
            )
    else:
        save_dataset_splits(
            splits=splits, output_dir=output_dir, overwrite=cfg.overwrite
        )
    shared_core_field_groups = _parse_shared_core_field_groups(cfg.get("normalization"))
    normalization_stats_payload = compute_normalization_stats(
        split_payload=splits["train"],
        core_field_names=channel_names_for_visualization,
        shared_core_field_groups=shared_core_field_groups,
    )
    save_normalization_stats(
        stats_payload=normalization_stats_payload,
        output_path=output_dir / "stats.yml",
    )
    save_example_videos(
        splits=splits,
        output_dir=output_dir,
        visualize_cfg=cfg.get("visualize"),
        channel_names=channel_names_for_visualization,
    )


def list_simulators() -> list[str]:
    """Return available simulator config names from the package config group."""
    simulator_dir = Path(__file__).parent / "configs" / "simulator"
    if not simulator_dir.exists():
        return []
    return sorted(
        path.relative_to(simulator_dir).with_suffix("").as_posix()
        for path in simulator_dir.rglob("*.yaml")
    )


def main() -> None:
    """Dispatch tiny autosim subcommands.

    - `autosim list` prints simulator config names.
    - `autosim stats` writes normalization stats YAML for an existing dataset.
    - `autosim` (or any Hydra overrides) runs data generation.
    """
    argv = sys.argv[1:]

    if argv and argv[0] in {"-h", "--help"}:
        parser = argparse.ArgumentParser(
            prog="autosim",
            description=(
                "Generate simulation datasets using Hydra overrides, or list "
                "available simulator configs, or compute normalization stats."
            ),
        )
        parser.add_argument(
            "command",
            nargs="?",
            help=(
                "Subcommand: 'list' or 'stats'. Omit to run data generation with Hydra."
            ),
        )
        parser.print_help()
        return

    if argv and argv[0] == "list":
        list_parser = argparse.ArgumentParser(
            prog="autosim list",
            description="List available simulator config names.",
        )
        list_parser.parse_args(argv[1:])
        for name in list_simulators():
            print(name)
        return

    if argv and argv[0] == "stats":
        stats_parser = argparse.ArgumentParser(
            prog="autosim stats",
            description=(
                "Generate normalization_stats YAML for an existing dataset directory."
            ),
        )
        stats_parser.add_argument(
            "dataset_dir",
            help="Dataset root containing split folders such as train/data.pt.",
        )
        stats_parser.add_argument(
            "--split",
            default="train",
            help="Split to use for stats (default: train).",
        )
        stats_parser.add_argument(
            "--output",
            default=None,
            help=("Optional output YAML path (default: <dataset_dir>/stats.yml)."),
        )
        stats_parser.add_argument(
            "--field-names",
            default=None,
            help=(
                "Optional comma-separated core field names, e.g. 'U,V'. "
                "If omitted, names are inferred from resolved_config.yaml "
                "when possible."
            ),
        )
        stats_parser.add_argument(
            "--sig-figs",
            type=int,
            default=4,
            help="Significant figures for float stats in YAML (default: 4).",
        )
        args = stats_parser.parse_args(argv[1:])

        output_path = Path(args.output) if args.output is not None else None
        written_path = generate_normalization_stats_yaml(
            dataset_dir=Path(args.dataset_dir),
            split=str(args.split),
            output_path=output_path,
            core_field_names=_parse_field_names_csv(args.field_names),
            sig_figs=int(args.sig_figs),
        )
        print(written_path.as_posix())
        return

    # Preserve all original arguments for Hydra's own parser.
    sys.argv = [sys.argv[0], *argv]
    _generate_main()


if __name__ == "__main__":
    main()
