"""Read the recorded reward semantics of a local Minari dataset."""

import json
from pathlib import Path

import h5py

from crossmaze.reward import normalize_reward_type


def _hdf5_reward_type(data_path: Path) -> str | None:
    h5_path = data_path / "main_data.hdf5"
    if not h5_path.exists():
        return None
    with h5py.File(h5_path, "r") as file:
        env_spec = file.attrs.get("env_spec")
    if env_spec is None:
        return None
    if isinstance(env_spec, bytes):
        env_spec = env_spec.decode("utf-8")
    try:
        payload = json.loads(str(env_spec))
    except (TypeError, json.JSONDecodeError):
        return None
    reward_type = (payload.get("kwargs") or {}).get("reward_type")
    return normalize_reward_type(reward_type) if reward_type is not None else None


def local_dataset_reward_type(dataset_root: Path) -> str | None:
    summary_reward_type = None
    summary_path = dataset_root / "generation_summary.json"
    if summary_path.exists():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        reward_type = payload.get("reward_type")
        if reward_type is not None:
            summary_reward_type = normalize_reward_type(reward_type)
    hdf5_reward_type = _hdf5_reward_type(dataset_root / "data")
    if (
        summary_reward_type is not None
        and hdf5_reward_type is not None
        and summary_reward_type != hdf5_reward_type
    ):
        raise ValueError(
            f"Local dataset reward metadata conflicts at {dataset_root}: "
            f"generation_summary={summary_reward_type!r}, hdf5={hdf5_reward_type!r}"
        )
    return summary_reward_type or hdf5_reward_type
