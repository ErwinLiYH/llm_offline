"""Transition-aligned success and AntMaze fall events for collection and training."""

from collections.abc import Mapping

import numpy as np


def _get_episode_field(episode, name: str, default=None):
    if isinstance(episode, Mapping):
        return episode.get(name, default)
    return getattr(episode, name, default)


def _get_mapping_value(value, key: str, default=None):
    if isinstance(value, Mapping):
        return value.get(key, default)
    return getattr(value, key, default)


def _success_values_from_infos(infos):
    if infos is None:
        return None
    success = _get_mapping_value(infos, "success")
    if success is not None:
        return success
    if isinstance(infos, (list, tuple)):
        values = []
        found = False
        for item in infos:
            item_success = _get_mapping_value(item, "success")
            if item_success is not None:
                found = True
            values.append(bool(item_success) if item_success is not None else False)
        if found:
            return values
    return None


def _transition_mask_from_values(values, action_len: int) -> np.ndarray:
    mask = np.zeros(action_len, dtype=bool)
    if values is None or action_len < 1:
        return mask
    array = np.asarray(values)
    if array.ndim == 0:
        return np.full(action_len, bool(array), dtype=bool)
    flat = array.reshape(-1)
    if flat.shape[0] >= action_len + 1:
        aligned = flat[1 : action_len + 1]
    elif flat.shape[0] >= action_len:
        aligned = flat[:action_len]
    else:
        aligned = flat
    mask[: aligned.shape[0]] = aligned.astype(bool)
    return mask


def _raw_success_any(episode) -> bool:
    values = _success_values_from_infos(_get_episode_field(episode, "infos"))
    if values is None:
        return False
    return bool(np.asarray(values).astype(bool).any())


def _success_transition_mask(episode, action_len: int) -> np.ndarray:
    values = _success_values_from_infos(_get_episode_field(episode, "infos"))
    return _transition_mask_from_values(values, action_len)


def _aligned_post_action_observations(observation_values, action_len: int) -> np.ndarray | None:
    if observation_values is None or action_len < 1:
        return None
    array = np.asarray(observation_values)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim < 2:
        return None
    if array.shape[0] >= action_len + 1:
        states = array[1 : action_len + 1]
    elif array.shape[0] >= action_len:
        states = array[:action_len]
    else:
        states = array
    if states.shape[0] < action_len:
        padded = np.zeros((action_len, states.shape[1]), dtype=states.dtype)
        padded[: states.shape[0]] = states
        states = padded
    return states


def _fall_transition_mask(episode, action_len: int) -> np.ndarray:
    observations = _get_episode_field(episode, "observations", {})
    observation_values = _get_mapping_value(observations, "observation")
    states = _aligned_post_action_observations(observation_values, action_len)
    fall = np.zeros(action_len, dtype=bool)
    if states is None or states.shape[1] < 1:
        return fall

    z = states[:, 0].astype(float)
    finite_z = np.isfinite(z)
    if states.shape[1] < 5:
        return finite_z & (z < 0.30)

    quat = states[:, 1:5].astype(float)
    quat_norm = np.linalg.norm(quat, axis=1)
    valid_quat = np.isfinite(quat).all(axis=1) & np.isfinite(quat_norm) & (quat_norm > 1e-8)
    fallback = finite_z & (z < 0.30)
    fall[~valid_quat] = fallback[~valid_quat]
    if valid_quat.any():
        quat_unit = quat[valid_quat] / quat_norm[valid_quat, None]
        qx = quat_unit[:, 1]
        qy = quat_unit[:, 2]
        body_up_z = 1.0 - 2.0 * (qx * qx + qy * qy)
        fall[valid_quat] = finite_z[valid_quat] & (z[valid_quat] < 0.35) & (body_up_z < 0.0)
    return fall
