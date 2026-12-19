"""Generate local AntMaze Minari datasets with the official waypoint+SAC stack."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import shutil
import sys
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics  # noqa: F401  registers AntMaze envs
import minari
import numpy as np
from minari import DataCollector, MinariDataset, StepDataCallback
from minari.data_collector.episode_buffer import EpisodeBuffer
from minari.storage.local import get_dataset_path

from crossmaze.eval_position import (
    build_hard_start_goal_pair_space as _build_hard_sample_pair_space,
)
from crossmaze.reward import REWARD_TYPES, normalize_reward_type
from crossmaze.seed_map import (
    build_seed_map_env_paras,
    generate_seed_map,
    normalize_seed_map_spec,
    stable_seed_map_int,
)
from data.wrong_turn import DEFAULT_BRANCH_CELLS
from data.seed_map_corpus import (
    append_minari_shard_to_seed_map_corpus,
    create_seed_map_corpus,
    existing_seed_map_trajectory_indices,
    finalize_seed_map_corpus,
)
from data.antmaze.variants import (
    ANTMAZE_VARIANTS,
    get_antmaze_variant_type,
    resolve_local_dataset_path,
)
from utils.datagen_paths import (
    add_datagen_path_args,
    configure_minari_temporary_root,
    publish_new_dataset,
    remove_temporary_dataset,
    resolve_final_dataset_path,
    resolve_temporary_dataset_root,
    temporary_dataset_merge_path,
)
from utils.hdf5_compression import repack_hdf5_lossless
from utils.seed_map_config import (
    add_seed_map_generation_args,
    resolve_seed_map_generation_path,
    validate_seed_map_generation_args,
)


OFFICIAL_ANTMAZE_DIR = (
    Path(__file__).resolve().parent
    / "third_party"
    / "minari-dataset-generation-scripts"
    / "scripts"
    / "D4RL"
    / "antmaze"
)
OFFICIAL_SCRIPTS_DIR = OFFICIAL_ANTMAZE_DIR.parents[1]
DEFAULT_POLICY_FILE = OFFICIAL_ANTMAZE_DIR / "GoalReachAnt_model.zip"
DEFAULT_HARD_SAMPLE_MAX_PATH_LEN = 25


def _load_official_antmaze_controller():
    if not OFFICIAL_ANTMAZE_DIR.exists():
        raise RuntimeError(
            "Official Farama AntMaze generator submodule is missing. "
            "Run: git submodule update --init --recursive"
        )
    scripts_path = str(OFFICIAL_SCRIPTS_DIR)
    if scripts_path not in sys.path:
        sys.path.insert(0, scripts_path)
    controller_path = OFFICIAL_ANTMAZE_DIR / "controller.py"
    spec = importlib.util.spec_from_file_location(
        "official_antmaze_controller",
        controller_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Failed to load official AntMaze controller from {controller_path}"
        )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_OFFICIAL_CONTROLLER = _load_official_antmaze_controller()
WaypointController = _OFFICIAL_CONTROLLER.WaypointController


class AntMazeStepDataCallback(StepDataCallback):
    """Record AntMaze success info and keep official fixed-horizon episode semantics."""

    def __call__(
        self,
        env,
        obs,
        info,
        action=None,
        rew=None,
        terminated=None,
        truncated=None,
    ):
        step_data = super().__call__(env, obs, info, action, rew, terminated, truncated)
        info_key = "info" if "info" in step_data else "infos"
        success = bool(step_data[info_key].get("success", False))
        step_data[info_key] = {"success": success}
        return step_data


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+")
    parser.add_argument(
        "--failure-kind", choices=("path_failure", "fall_failure"),
        help="Collect a separate corpus of complete failures of this type.",
    )
    parser.add_argument("--num-workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--wrong-branch-cells", type=int, default=DEFAULT_BRANCH_CELLS,
                        help="Stop a path failure after this many distinct wrong-branch cells or at a dead end.")
    parser.add_argument("--target-episodes", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--reward-type",
        choices=REWARD_TYPES,
        default=None,
        help=(
            "Reward stored in generated transitions. Defaults to the registered "
            "variant reward type; alternate rewards use a separate dataset path."
        ),
    )
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=None,
        help="Override each variant's horizon. Failure collection requires this or --use-env-horizon.",
    )
    parser.add_argument(
        "--use-env-horizon",
        action="store_true",
        help="In failure collection, use each map's environment horizon unless --max-episode-steps is given.",
    )
    parser.add_argument(
        "--policy-file",
        type=Path,
        default=DEFAULT_POLICY_FILE,
        help="Stable-Baselines3 SAC goal-reaching policy zip.",
    )
    parser.add_argument(
        "--maze-solver",
        type=str,
        default="QIteration",
        choices=("QIteration", "DFS"),
        help="Discrete planner used to generate local waypoints.",
    )
    parser.add_argument(
        "--action-noise",
        type=float,
        default=0.2,
        help="Gaussian action noise std added to SAC actions before clipping.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="diverse",
        choices=("diverse", "play"),
        help=(
            "Official-style AntMaze collection mode. Both modes keep fixed-horizon "
            "episodes and do not truncate on success."
        ),
    )
    parser.add_argument(
        "--diverse-cell-mode",
        type=str,
        default="all-free",
        choices=("all-free", "representative-c"),
        help=(
            "Reset/goal cell source for --mode diverse. 'all-free' uses no c cells "
            "and samples from every free cell; 'representative-c' marks deterministic "
            "representative free cells as c and samples from those cells."
        ),
    )
    parser.add_argument(
        "--min-success-rate",
        type=float,
        default=0.0,
        help=(
            "Minimum successful-episode ratio for newly generated data. "
            "0 disables success-rate enforcement."
        ),
    )
    parser.add_argument(
        "--max-episode-attempts",
        type=int,
        default=None,
        help=(
            "With --failure-kind, the attempt budget per map (default 100 times its quota). "
            "Maximum episode attempts per variant when --min-success-rate needs "
            "extra sampling. Defaults to target_episodes without a success-rate "
            "constraint, or target_episodes * 5 with one."
        ),
    )
    parser.add_argument(
        "--hard-sample",
        action="store_true",
        help=(
            "In --mode diverse, sample explicit start/goal cell pairs with a "
            "difficulty-biased distribution. Ordinary collection saves successful "
            "episodes. --failure-kind selects the requested outcome."
        ),
    )
    parser.add_argument(
        "--hard-retry",
        type=int,
        default=5,
        help=(
            "Maximum failed retries for each hard-sampled pair. A pair is tried "
            "at most 1 + hard_retry times."
        ),
    )
    parser.add_argument(
        "--hard-sample-alpha",
        type=float,
        default=1.0,
        help=(
            "Rank-linear difficulty bias for --hard-sample. 0 gives uniform "
            "pair sampling; alpha=1 makes the hardest pair twice as likely as "
            "the easiest pair."
        ),
    )
    parser.add_argument(
        "--hard-sample-top-n",
        type=int,
        default=0,
        help=(
            "Only sample from the top N hardest reachable start/goal pairs after "
            "difficulty sorting. 0 keeps all pairs."
        ),
    )
    parser.add_argument(
        "--hard-sample-max-path-len",
        type=int,
        default=DEFAULT_HARD_SAMPLE_MAX_PATH_LEN,
        help=(
            "Exclude hard-sample pairs whose shortest path is longer than this "
            "many grid steps before selecting the top N hardest eligible pairs. "
            "0 disables the limit."
        ),
    )
    add_datagen_path_args(parser)
    add_seed_map_generation_args(parser)
    return parser.parse_args()


def _existing_episode_count(dataset_root: Path) -> int:
    data_path = dataset_root / "data"
    if not data_path.exists():
        return 0
    return int(MinariDataset(data_path).total_episodes)


def _success_rate(successful_episodes: int, episodes: int) -> float:
    if episodes <= 0:
        return 0.0
    return successful_episodes / episodes


def _episode_has_success(episode) -> bool:
    infos = getattr(episode, "infos", None)
    if infos is None:
        infos = getattr(episode, "info", None)
    if isinstance(infos, (list, tuple)):
        return any(
            bool(info.get("success", False))
            for info in infos
            if isinstance(info, dict)
        )
    if not isinstance(infos, dict):
        return False
    success_values = infos.get("success")
    if success_values is None:
        return False
    return bool(np.asarray(success_values, dtype=bool).any())


def _dataset_success_stats(dataset_root: Path) -> tuple[int, int]:
    data_path = dataset_root / "data"
    if not data_path.exists():
        return 0, 0
    dataset = MinariDataset(data_path)
    episodes = 0
    successful_episodes = 0
    for episode in dataset.iterate_episodes():
        episodes += 1
        if _episode_has_success(episode):
            successful_episodes += 1
    return episodes, successful_episodes


def _success_requirement_met(
    *,
    episodes: int,
    successful_episodes: int,
    target_episodes: int,
    min_success_rate: float,
) -> bool:
    return (
        episodes >= target_episodes
        and _success_rate(successful_episodes, episodes) >= min_success_rate
    )


def _episode_data_to_buffer(
    episode: dict,
    *,
    episode_id: int | None = None,
) -> EpisodeBuffer:
    return EpisodeBuffer(
        id=episode_id,
        seed=episode.get("seed"),
        options=episode.get("options"),
        observations=episode["observations"],
        actions=episode["actions"],
        rewards=episode["rewards"],
        terminations=episode["terminations"],
        truncations=episode["truncations"],
        infos=episode.get("infos"),
    )


def _read_collected_episode(collector: DataCollector, episode_index: int) -> EpisodeBuffer:
    episode = next(collector._storage.get_episodes([episode_index]))
    return _episode_data_to_buffer(episode)


def _replace_collector_storage(
    collector: DataCollector,
    selected_episodes: list[EpisodeBuffer],
):
    # DataCollector flushes completed episodes immediately; rebuild the temporary
    # storage so create_dataset persists only the selected episodes.
    collector._reset_storage()
    collector._buffer = None
    collector._episode_id = 0
    collector._storage.update_episodes(
        _episode_data_to_buffer(
            {
                "observations": episode.observations,
                "actions": episode.actions,
                "rewards": episode.rewards,
                "terminations": episode.terminations,
                "truncations": episode.truncations,
                "infos": episode.infos,
                "seed": episode.seed,
                "options": episode.options,
            },
            episode_id=idx,
        )
        for idx, episode in enumerate(selected_episodes)
    )
    collector._episode_id = len(selected_episodes)


def _resolve_attempt_budget(
    *,
    target_episodes: int,
    min_success_rate: float,
    max_episode_attempts: int | None,
) -> int:
    if max_episode_attempts is not None:
        if max_episode_attempts < target_episodes:
            raise ValueError(
                "--max-episode-attempts must be >= the number of episodes that "
                f"need to be generated; got max_episode_attempts={max_episode_attempts}, "
                f"needed={target_episodes}"
            )
        return int(max_episode_attempts)
    if min_success_rate <= 0:
        return target_episodes
    return target_episodes * 5


def _make_env(env_paras: dict, max_episode_steps: int | None):
    env_paras = dict(env_paras)
    env_id = env_paras.pop("id")
    if max_episode_steps is not None:
        env_paras["max_episode_steps"] = int(max_episode_steps)
    return gym.make(env_id, **env_paras)


def _clean_collection_map(maze_map: list[list[object]]) -> list[list[int]]:
    return [[1 if cell == 1 else 0 for cell in row] for row in maze_map]


def _free_cells(maze_map: list[list[object]]) -> list[tuple[int, int]]:
    return [
        (row_idx, col_idx)
        for row_idx, row in enumerate(maze_map)
        for col_idx, cell in enumerate(row)
        if cell != 1
    ]


def _cell_neighbors(
    cell: tuple[int, int],
    free_cell_set: set[tuple[int, int]],
) -> list[tuple[int, int]]:
    row, col = cell
    candidates = (
        (row - 1, col),
        (row + 1, col),
        (row, col - 1),
        (row, col + 1),
    )
    return [candidate for candidate in candidates if candidate in free_cell_set]


def _largest_connected_component(
    cells: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    free_cell_set = set(cells)
    remaining = set(cells)
    largest: list[tuple[int, int]] = []
    while remaining:
        start = min(remaining)
        stack = [start]
        remaining.remove(start)
        component = [start]
        while stack:
            cell = stack.pop()
            for neighbor in _cell_neighbors(cell, free_cell_set):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    stack.append(neighbor)
                    component.append(neighbor)
        if len(component) > len(largest):
            largest = sorted(component)
    return largest


def _bfs_distances(
    start: tuple[int, int],
    free_cell_set: set[tuple[int, int]],
) -> dict[tuple[int, int], int]:
    distances = {start: 0}
    queue = [start]
    for cell in queue:
        next_distance = distances[cell] + 1
        for neighbor in _cell_neighbors(cell, free_cell_set):
            if neighbor not in distances:
                distances[neighbor] = next_distance
                queue.append(neighbor)
    return distances


def _hard_pair_probabilities(pair_space: list[dict]) -> np.ndarray:
    weights = np.asarray(
        [float(pair["sample_weight"]) for pair in pair_space],
        dtype=np.float64,
    )
    total = float(weights.sum())
    if not np.isfinite(total) or total <= 0.0:
        return np.full(len(pair_space), 1.0 / len(pair_space), dtype=np.float64)
    return weights / total


def _hard_pair_probability_summary(pair_space: list[dict]) -> dict:
    if not pair_space:
        return {
            "pair_sample_probability_min": None,
            "pair_sample_probability_max": None,
            "pair_sample_probability_max_over_min": None,
        }
    probabilities = _hard_pair_probabilities(pair_space)
    min_probability = float(probabilities.min())
    max_probability = float(probabilities.max())
    return {
        "pair_sample_probability_min": min_probability,
        "pair_sample_probability_max": max_probability,
        "pair_sample_probability_max_over_min": (
            float(max_probability / min_probability)
            if min_probability > 0.0
            else None
        ),
    }


def _stat_triplet(records: list[dict], key: str, prefix: str) -> dict:
    values = [float(record[key]) for record in records if key in record]
    if not values:
        return {
            f"{prefix}_min": None,
            f"{prefix}_max": None,
            f"{prefix}_mean": None,
        }
    return {
        f"{prefix}_min": min(values),
        f"{prefix}_max": max(values),
        f"{prefix}_mean": float(sum(values) / len(values)),
    }


def _difficulty_record_for_episode(
    pair_record: dict,
    *,
    episode_index: int,
    attempts_for_pair: int,
) -> dict:
    return {
        "episode_index": int(episode_index),
        "start_cell": [
            int(pair_record["start_cell"][0]),
            int(pair_record["start_cell"][1]),
        ],
        "goal_cell": [
            int(pair_record["goal_cell"][0]),
            int(pair_record["goal_cell"][1]),
        ],
        "path_len": int(pair_record["path_len"]),
        "away_steps": int(pair_record["away_steps"]),
        "away_frac": float(pair_record["away_frac"]),
        "difficulty": float(pair_record["difficulty"]),
        "attempts_for_pair": int(attempts_for_pair),
    }


def _farthest_cell(
    distances: dict[tuple[int, int], int],
) -> tuple[int, int]:
    return max(distances, key=lambda cell: (distances[cell], -cell[0], -cell[1]))


def _diverse_cell_count(free_cell_count: int) -> int:
    if free_cell_count <= 0:
        return 0
    if free_cell_count <= 30:
        return min(4, free_cell_count)
    return min(8, free_cell_count)


def _select_diverse_combined_cells(
    maze_map: list[list[object]],
) -> list[tuple[int, int]]:
    cells = _largest_connected_component(_free_cells(maze_map))
    if not cells:
        raise ValueError("Cannot build diverse AntMaze collection map without free cells")
    target_count = _diverse_cell_count(len(cells))
    if target_count >= len(cells):
        return cells

    free_cell_set = set(cells)
    first = _farthest_cell(_bfs_distances(cells[0], free_cell_set))
    first_distances = _bfs_distances(first, free_cell_set)
    second = _farthest_cell(first_distances)
    selected = [first, second]
    selected_set = set(selected)

    all_distances = {
        cell: _bfs_distances(cell, free_cell_set)
        for cell in cells
    }
    while len(selected) < target_count:
        candidates = [cell for cell in cells if cell not in selected_set]
        next_cell = max(
            candidates,
            key=lambda cell: (
                min(all_distances[cell].get(chosen, 0) for chosen in selected),
                -cell[0],
                -cell[1],
            ),
        )
        selected.append(next_cell)
        selected_set.add(next_cell)
    return sorted(selected)


def _mark_combined_cells(
    maze_map: list[list[int]],
    combined_cells: list[tuple[int, int]],
) -> list[list[object]]:
    marked: list[list[object]] = [list(row) for row in maze_map]
    for row, col in combined_cells:
        if marked[row][col] == 1:
            raise ValueError(f"Combined cell {(row, col)} is a wall")
        marked[row][col] = "c"
    return marked


def _collection_env_for_mode(
    collection_env_paras: dict,
    mode: str,
    diverse_cell_mode: str,
) -> tuple[dict, list[tuple[int, int]]]:
    env_paras = dict(collection_env_paras)
    clean_map = _clean_collection_map(env_paras["maze_map"])
    if mode == "play":
        env_paras["maze_map"] = clean_map
        return env_paras, []
    if mode == "diverse":
        if diverse_cell_mode == "all-free":
            env_paras["maze_map"] = clean_map
            return env_paras, []
        if diverse_cell_mode != "representative-c":
            raise ValueError(f"Unsupported diverse cell mode: {diverse_cell_mode!r}")
        combined_cells = _select_diverse_combined_cells(clean_map)
        env_paras["maze_map"] = _mark_combined_cells(clean_map, combined_cells)
        return env_paras, combined_cells
    raise ValueError(f"Unsupported AntMaze generation mode: {mode!r}")


def _official_requirements() -> list[str]:
    requirements_path = OFFICIAL_ANTMAZE_DIR / "requirements.txt"
    return [
        line.strip()
        for line in requirements_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _minari_version_specifier() -> str:
    version_parts = minari.__version__.split(".")
    if len(version_parts) < 2:
        return f"~={minari.__version__}"
    return f"~={version_parts[0]}.{version_parts[1]}"


def _create_dataset(collector: DataCollector, **kwargs):
    supported_keys = inspect.signature(collector.create_dataset).parameters
    return collector.create_dataset(
        **{key: value for key, value in kwargs.items() if key in supported_keys}
    )


def _wrap_maze_obs(obs: dict, waypoint_xy: np.ndarray) -> np.ndarray:
    goal_direction = waypoint_xy - obs["achieved_goal"]
    return np.concatenate([obs["observation"], goal_direction])


def _clip_action(action: np.ndarray) -> np.ndarray:
    return np.clip(action, -1.0, 1.0).astype(np.float32)


def _load_sac_policy(policy_file: str):
    from stable_baselines3 import SAC

    return SAC.load(
        policy_file,
        custom_objects={"lr_schedule": lambda _: 0.0},
    )


def _collect_shard(
    *,
    variant: str,
    env_paras: dict,
    collection_env_paras: dict,
    target_episodes: int,
    seed: int,
    worker_index: int,
    max_episode_steps: int | None,
    policy_file: str,
    maze_solver: str,
    action_noise: float,
    mode: str,
    diverse_cell_mode: str,
    collection_combined_cells: list[tuple[int, int]],
    min_success_rate: float,
    max_episode_attempts: int | None,
    hard_sample: bool,
    hard_retry: int,
    hard_sample_alpha: float,
    hard_pair_space: list[dict],
    temporary_dataset_root: str,
) -> dict:
    configure_minari_temporary_root(temporary_dataset_root)
    reward_type = normalize_reward_type(env_paras.get("reward_type"))
    collection_reward_type = normalize_reward_type(
        collection_env_paras.get("reward_type")
    )
    if collection_reward_type != reward_type:
        raise ValueError(
            "AntMaze collection/eval reward types differ: "
            f"collection={collection_reward_type!r}, eval={reward_type!r}"
        )
    # Keep shard IDs namespace-free so Minari does not recursively scan the
    # shared dataset root while parallel workers create/delete temporary dirs.
    dataset_id = f"antmaze-{variant}-{reward_type}-shard-{uuid.uuid4().hex[:12]}-v0"
    env = _make_env(collection_env_paras, max_episode_steps=max_episode_steps)
    collector = DataCollector(
        env,
        step_data_callback=AntMazeStepDataCallback,
        record_infos=True,
    )
    np.random.seed(seed)
    model = _load_sac_policy(policy_file)

    def action_callback(obs: dict, waypoint_xy: np.ndarray) -> np.ndarray:
        return model.predict(_wrap_maze_obs(obs, waypoint_xy))[0]

    waypoint_controller = WaypointController(
        maze=env.unwrapped.maze,
        model_callback=action_callback,
        maze_solver=maze_solver,
    )
    steps = 0
    attempted_episodes = 0
    attempted_successful_episodes = 0
    selected_episodes: list[EpisodeBuffer] = []
    selected_successes: list[bool] = []
    discarded_post_target_failed_episodes = 0
    replaced_failed_episodes = 0
    replacement_success_episodes = 0
    episode_success = False
    replacement_rng = np.random.default_rng(seed + 17_171)
    hard_rng = np.random.default_rng(seed + 31_337)
    hard_probabilities = (
        _hard_pair_probabilities(hard_pair_space)
        if hard_sample
        else np.asarray([], dtype=np.float64)
    )
    hard_pairs_sampled = 0
    hard_pairs_succeeded = 0
    hard_pairs_exhausted = 0
    hard_failed_attempts = 0
    episode_difficulty: list[dict] = []

    if hard_sample:
        reset_seed = seed
        while len(selected_episodes) < target_episodes:
            pair_index = int(
                hard_rng.choice(len(hard_pair_space), p=hard_probabilities)
            )
            pair_record = hard_pair_space[pair_index]
            hard_pairs_sampled += 1
            pair_succeeded = False

            for pair_attempt in range(1 + hard_retry):
                attempt_seed = reset_seed
                reset_seed += 1
                waypoint_controller.waypoint_targets = None
                waypoint_controller.global_target_xy = np.full(2, np.inf)
                obs, _ = collector.reset(
                    seed=attempt_seed,
                    options={
                        "reset_cell": np.asarray(
                            pair_record["start_cell"],
                            dtype=np.int64,
                        ),
                        "goal_cell": np.asarray(
                            pair_record["goal_cell"],
                            dtype=np.int64,
                        ),
                    },
                )
                episode_success = False

                while True:
                    action = waypoint_controller.compute_action(obs)
                    if action_noise > 0:
                        action = action + np.random.randn(*action.shape) * float(
                            action_noise
                        )
                    action = _clip_action(action)

                    obs, _, terminated, truncated, info = collector.step(action)
                    steps += 1
                    episode_success = episode_success or bool(
                        info.get("success", False)
                    )

                    if not (terminated or truncated):
                        continue

                    completed_success = bool(episode_success)
                    storage_episode_index = collector._episode_id - 1
                    attempted_episodes += 1
                    if completed_success:
                        attempted_successful_episodes += 1
                        selected_episodes.append(
                            _read_collected_episode(
                                collector,
                                storage_episode_index,
                            )
                        )
                        selected_successes.append(True)
                        episode_difficulty.append(
                            _difficulty_record_for_episode(
                                pair_record,
                                episode_index=len(selected_episodes) - 1,
                                attempts_for_pair=pair_attempt + 1,
                            )
                        )
                        hard_pairs_succeeded += 1
                        pair_succeeded = True
                    else:
                        hard_failed_attempts += 1
                    break

                if pair_succeeded:
                    break

            if not pair_succeeded:
                hard_pairs_exhausted += 1
    else:
        obs, _ = collector.reset(seed=seed)
        reset_seed = seed
        while not _success_requirement_met(
            episodes=len(selected_episodes),
            successful_episodes=sum(selected_successes),
            target_episodes=target_episodes,
            min_success_rate=min_success_rate,
        ):
            if attempted_episodes >= max_episode_attempts:
                saved_successful_episodes = sum(selected_successes)
                saved_success_rate = _success_rate(
                    saved_successful_episodes,
                    len(selected_episodes),
                )
                attempted_success_rate = _success_rate(
                    attempted_successful_episodes,
                    attempted_episodes,
                )
                raise RuntimeError(
                    f"{variant} worker={worker_index} failed to reach "
                    f"min_success_rate={min_success_rate:.4f} after "
                    f"{attempted_episodes} attempted episodes "
                    f"(saved_success_rate={saved_success_rate:.4f}, "
                    f"true_success_rate={attempted_success_rate:.4f}). "
                    "Increase --max-episode-attempts, lower --min-success-rate, or "
                    "inspect the layout/controller."
                )

            action = waypoint_controller.compute_action(obs)
            if action_noise > 0:
                action = action + np.random.randn(*action.shape) * float(action_noise)
            action = _clip_action(action)

            obs, _, terminated, truncated, info = collector.step(action)
            steps += 1
            step_success = bool(info.get("success", False))
            episode_success = episode_success or step_success

            if terminated or truncated:
                completed_success = bool(episode_success)
                storage_episode_index = collector._episode_id - 1
                attempted_episodes += 1
                if completed_success:
                    attempted_successful_episodes += 1

                if len(selected_episodes) < target_episodes:
                    selected_episodes.append(
                        _read_collected_episode(collector, storage_episode_index)
                    )
                    selected_successes.append(completed_success)
                elif completed_success:
                    failed_indices = [
                        idx
                        for idx, success in enumerate(selected_successes)
                        if not success
                    ]
                    if not failed_indices:
                        break
                    replace_idx = int(replacement_rng.choice(failed_indices))
                    selected_episodes[replace_idx] = _read_collected_episode(
                        collector,
                        storage_episode_index,
                    )
                    selected_successes[replace_idx] = True
                    replaced_failed_episodes += 1
                    replacement_success_episodes += 1
                else:
                    discarded_post_target_failed_episodes += 1

                reset_seed += 1
                episode_success = False
                if _success_requirement_met(
                    episodes=len(selected_episodes),
                    successful_episodes=sum(selected_successes),
                    target_episodes=target_episodes,
                    min_success_rate=min_success_rate,
                ):
                    break
                obs, _ = collector.reset(seed=reset_seed)

    saved_episodes = len(selected_episodes)
    saved_successful_episodes = sum(selected_successes)
    saved_success_rate = _success_rate(saved_successful_episodes, saved_episodes)
    attempted_success_rate = _success_rate(
        attempted_successful_episodes,
        attempted_episodes,
    )
    _replace_collector_storage(collector, selected_episodes)

    eval_env = _make_env(env_paras, max_episode_steps=max_episode_steps)
    eval_controller = WaypointController(
        maze=eval_env.unwrapped.maze,
        model_callback=action_callback,
        maze_solver=maze_solver,
    )

    _create_dataset(
        collector,
        dataset_id=dataset_id,
        eval_env=eval_env,
        expert_policy=eval_controller.compute_action,
        num_episodes_average_score=1,
        algorithm_name=f"{maze_solver}+SAC",
        code_permalink="https://github.com/Farama-Foundation/minari-dataset-generation-scripts",
        author="local_antmaze_gen.py",
        author_email="",
        description=(
            f"Local AntMaze wrapper variant={variant}, worker={worker_index}, "
            f"reward_type={reward_type}, "
            f"target_episodes={target_episodes}, saved_episodes={saved_episodes}, "
            f"saved_success_episodes={saved_successful_episodes}, "
            f"saved_success_rate={saved_success_rate:.6f}, "
            f"attempted_episodes={attempted_episodes}, "
            f"attempted_success_episodes={attempted_successful_episodes}, "
            f"true_success_rate={attempted_success_rate:.6f}, "
            f"discarded_post_target_failed_episodes="
            f"{discarded_post_target_failed_episodes}, "
            f"replaced_failed_episodes={replaced_failed_episodes}, "
            f"replacement_success_episodes={replacement_success_episodes}, "
            f"collected_steps={steps}, seed={seed}, "
            f"mode={mode}, diverse_cell_mode={diverse_cell_mode}, "
            f"collection_combined_cells={collection_combined_cells}, "
            f"min_success_rate={min_success_rate}, "
            f"max_episode_attempts={max_episode_attempts}, "
            f"hard_sample={hard_sample}, hard_retry={hard_retry}, "
            f"hard_sample_alpha={hard_sample_alpha}, "
            f"hard_pairs_sampled={hard_pairs_sampled}, "
            f"hard_pairs_succeeded={hard_pairs_succeeded}, "
            f"hard_pairs_exhausted={hard_pairs_exhausted}, "
            f"hard_failed_attempts={hard_failed_attempts}, "
            f"action_noise={action_noise}."
        ),
        requirements=_official_requirements(),
        minari_version=_minari_version_specifier(),
    )
    eval_env.close()
    collector.close()
    print(
        f"[local-antmaze-gen] {variant} worker={worker_index}: shard={dataset_id}, "
        f"target_episodes={target_episodes}, saved_episodes={saved_episodes}, "
        f"reward_type={reward_type}, "
        f"saved_successful_episodes={saved_successful_episodes}, "
        f"saved_success_rate={saved_success_rate:.4f}, "
        f"attempted_episodes={attempted_episodes}, "
        f"attempted_successful_episodes={attempted_successful_episodes}, "
        f"true_success_rate={attempted_success_rate:.4f}, "
        f"discarded_failed_episodes="
        f"{discarded_post_target_failed_episodes + replaced_failed_episodes}, "
        f"collected_steps={steps}, seed={seed}, "
        f"mode={mode}, diverse_cell_mode={diverse_cell_mode}, "
        f"min_success_rate={min_success_rate}, max_episode_attempts={max_episode_attempts}, "
        f"hard_sample={hard_sample}, hard_pairs_sampled={hard_pairs_sampled}, "
        f"hard_pairs_succeeded={hard_pairs_succeeded}, "
        f"hard_pairs_exhausted={hard_pairs_exhausted}, "
        f"hard_failed_attempts={hard_failed_attempts}, "
        f"action_noise={action_noise}."
    )
    return {
        "dataset_id": dataset_id,
        "path": str(get_dataset_path(dataset_id)),
        "reward_type": reward_type,
        "target_episodes": target_episodes,
        "saved_episodes": saved_episodes,
        "saved_successful_episodes": saved_successful_episodes,
        "saved_success_rate": saved_success_rate,
        "attempted_episodes": attempted_episodes,
        "attempted_successful_episodes": attempted_successful_episodes,
        "true_success_rate": attempted_success_rate,
        "discarded_post_target_failed_episodes": discarded_post_target_failed_episodes,
        "replaced_failed_episodes": replaced_failed_episodes,
        "replacement_success_episodes": replacement_success_episodes,
        "collected_steps": steps,
        "hard_pairs_sampled": hard_pairs_sampled,
        "hard_pairs_succeeded": hard_pairs_succeeded,
        "hard_pairs_exhausted": hard_pairs_exhausted,
        "hard_failed_attempts": hard_failed_attempts,
        "episode_difficulty": episode_difficulty,
    }


def _collect_shard_from_kwargs(kwargs: dict) -> dict:
    return _collect_shard(**kwargs)


def _copy_dataset_root(src_root: Path, dst_root: Path):
    if dst_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset path: {dst_root}")
    dst_root.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_root, dst_root)


def _merge_minari_dataset(source_root: Path, target_root: Path):
    if not (target_root / "data").exists():
        _copy_dataset_root(source_root, target_root)
        return
    target_dataset = MinariDataset(target_root / "data")
    source_dataset = MinariDataset(source_root / "data")
    target_dataset.storage.update_from_storage(source_dataset.storage)


def _merge_shards_into_temporary_dataset(
    shard_results: list[dict],
    merged_root: Path,
    *,
    label: str,
) -> None:
    for result in shard_results:
        dataset_id = str(result["dataset_id"])
        shard_root = Path(str(result["path"]))
        print(
            f"[local-antmaze-gen] {label}: merging temporary shard "
            f"{dataset_id} into {merged_root}"
        )
        _merge_minari_dataset(shard_root, merged_root)


def _publish_merged_dataset(merged_root: Path, final_root: Path) -> None:
    if (final_root / "data").exists():
        _merge_minari_dataset(merged_root, final_root)
        final_h5 = final_root / "data" / "main_data.hdf5"
        if final_h5.is_file():
            repack_hdf5_lossless(final_h5)
        return
    merged_h5 = merged_root / "data" / "main_data.hdf5"
    if merged_h5.is_file():
        repack_hdf5_lossless(merged_h5)
    publish_new_dataset(merged_root, final_root)


def _cleanup_dataset_id(dataset_id: str, dataset_path: str | Path):
    remove_temporary_dataset(dataset_id, dataset_path)


def _write_generation_summary(
    *,
    dataset_root: Path,
    variant: str,
    reward_type: str,
    target_episodes: int,
    min_success_rate: float,
    max_episode_attempts: int | None,
    seed: int,
    action_noise: float,
    mode: str,
    diverse_cell_mode: str,
    collection_combined_cells: list[tuple[int, int]],
    hard_sample: bool,
    hard_retry: int,
    hard_sample_alpha: float,
    hard_sample_top_n: int,
    hard_sample_max_path_len: int,
    hard_pair_space: list[dict],
    hard_pair_space_total: int,
    shard_results: list[dict],
) -> tuple[int, int, float]:
    final_episodes, final_successful_episodes = _dataset_success_stats(dataset_root)
    final_success_rate = _success_rate(final_successful_episodes, final_episodes)
    attempted_episodes = sum(
        int(result["attempted_episodes"]) for result in shard_results
    )
    attempted_successful_episodes = sum(
        int(result["attempted_successful_episodes"]) for result in shard_results
    )
    discarded_post_target_failed_episodes = sum(
        int(result["discarded_post_target_failed_episodes"])
        for result in shard_results
    )
    replaced_failed_episodes = sum(
        int(result["replaced_failed_episodes"]) for result in shard_results
    )
    replacement_success_episodes = sum(
        int(result["replacement_success_episodes"]) for result in shard_results
    )
    collected_steps = sum(int(result["collected_steps"]) for result in shard_results)
    hard_pairs_sampled = sum(
        int(result.get("hard_pairs_sampled", 0)) for result in shard_results
    )
    hard_pairs_succeeded = sum(
        int(result.get("hard_pairs_succeeded", 0)) for result in shard_results
    )
    hard_pairs_exhausted = sum(
        int(result.get("hard_pairs_exhausted", 0)) for result in shard_results
    )
    hard_failed_attempts = sum(
        int(result.get("hard_failed_attempts", 0)) for result in shard_results
    )
    shard_episode_difficulty = [
        record
        for result in shard_results
        for record in result.get("episode_difficulty", [])
    ]
    generated_episode_offset = max(0, final_episodes - len(shard_episode_difficulty))
    episode_difficulty = []
    for idx, record in enumerate(shard_episode_difficulty):
        episode_difficulty.append(
            {
                **record,
                "episode_index": int(generated_episode_offset + idx),
            }
        )
    true_success_rate = _success_rate(
        attempted_successful_episodes,
        attempted_episodes,
    )
    summary = {
        "variant": variant,
        "reward_type": normalize_reward_type(reward_type),
        "target_episodes": target_episodes,
        "final_episodes": final_episodes,
        "successful_episodes": final_successful_episodes,
        "success_rate": final_success_rate,
        "saved_success_rate": final_success_rate,
        "attempted_episodes": attempted_episodes,
        "attempted_successful_episodes": attempted_successful_episodes,
        "true_success_rate": true_success_rate,
        "discarded_failed_episodes": (
            discarded_post_target_failed_episodes + replaced_failed_episodes
        ),
        "discarded_post_target_failed_episodes": discarded_post_target_failed_episodes,
        "replaced_failed_episodes": replaced_failed_episodes,
        "replacement_success_episodes": replacement_success_episodes,
        "collected_steps": collected_steps,
        "min_success_rate": min_success_rate,
        "max_episode_attempts": max_episode_attempts,
        "seed": seed,
        "action_noise": action_noise,
        "mode": mode,
        "diverse_cell_mode": diverse_cell_mode,
        "collection_combined_cells": [
            [int(row), int(col)] for row, col in collection_combined_cells
        ],
        "hard_sample": bool(hard_sample),
        "hard_retry": int(hard_retry),
        "hard_sample_alpha": float(hard_sample_alpha),
        "hard_sample_top_n": int(hard_sample_top_n),
        "hard_sample_max_path_len": int(hard_sample_max_path_len),
        "hard_pair_space_total": int(hard_pair_space_total),
        "hard_pair_space_used": int(len(hard_pair_space)),
        "hard_pairs_sampled": hard_pairs_sampled,
        "hard_pairs_succeeded": hard_pairs_succeeded,
        "hard_pairs_exhausted": hard_pairs_exhausted,
        "hard_failed_attempts": hard_failed_attempts,
        "episode_difficulty": episode_difficulty,
    }
    summary.update(_stat_triplet(hard_pair_space, "difficulty", "pair_difficulty"))
    summary.update(_stat_triplet(hard_pair_space, "path_len", "pair_path_len"))
    summary.update(_stat_triplet(hard_pair_space, "away_steps", "pair_away_steps"))
    summary.update(_hard_pair_probability_summary(hard_pair_space))
    summary.update(_stat_triplet(episode_difficulty, "difficulty", "saved_difficulty"))
    summary.update(_stat_triplet(episode_difficulty, "path_len", "saved_path_len"))
    summary.update(_stat_triplet(episode_difficulty, "away_steps", "saved_away_steps"))
    (dataset_root / "generation_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return final_episodes, final_successful_episodes, final_success_rate


def generate_variant(
    variant: str,
    *,
    num_workers: int,
    target_episodes: int,
    overwrite: bool,
    seed: int,
    reward_type: str | None,
    max_episode_steps: int | None,
    policy_file: Path,
    maze_solver: str,
    action_noise: float,
    mode: str,
    diverse_cell_mode: str,
    min_success_rate: float,
    max_episode_attempts: int | None,
    hard_sample: bool,
    hard_retry: int,
    hard_sample_alpha: float,
    hard_sample_top_n: int,
    hard_sample_max_path_len: int = DEFAULT_HARD_SAMPLE_MAX_PATH_LEN,
    dataset_root_override: str | Path | None = None,
    temporary_dataset_root: str | Path | None = None,
):
    if variant not in ANTMAZE_VARIANTS:
        raise ValueError(f"Unknown AntMaze variant: {variant!r}")
    meta = ANTMAZE_VARIANTS[variant]
    if get_antmaze_variant_type(meta) != "local":
        raise ValueError(f"Variant {variant!r} is not local and cannot be generated")
    if hard_sample and mode != "diverse":
        raise ValueError("--hard-sample only supports --mode diverse")
    if hard_retry < 0:
        raise ValueError("--hard-retry must be >= 0")
    if hard_sample_alpha < 0:
        raise ValueError("--hard-sample-alpha must be >= 0")
    if hard_sample_top_n < 0:
        raise ValueError("--hard-sample-top-n must be >= 0")
    if hard_sample_max_path_len < 0:
        raise ValueError("--hard-sample-max-path-len must be >= 0")

    default_reward_type = normalize_reward_type(meta["env_paras"].get("reward_type"))
    reward_type = normalize_reward_type(reward_type, default=default_reward_type)
    default_dataset_root = resolve_local_dataset_path(
        meta["dataset_path"],
        reward_type=reward_type,
        default_reward_type=default_reward_type,
    )
    dataset_root = resolve_final_dataset_path(
        default_dataset_root,
        dataset_root_override,
    )
    temporary_dataset_root = resolve_temporary_dataset_root(
        temporary_dataset_root
    )
    if overwrite and dataset_root.exists():
        shutil.rmtree(dataset_root)

    existing_episodes = _existing_episode_count(dataset_root)
    if existing_episodes >= target_episodes:
        if min_success_rate > 0:
            existing_episodes, existing_successful_episodes = _dataset_success_stats(
                dataset_root
            )
            existing_success_rate = _success_rate(
                existing_successful_episodes,
                existing_episodes,
            )
            if existing_success_rate < min_success_rate:
                raise RuntimeError(
                    f"{variant}: existing dataset already has {existing_episodes} "
                    f"episodes but success_rate={existing_success_rate:.4f} is below "
                    f"min_success_rate={min_success_rate:.4f}. Use --overwrite to "
                    "regenerate it under the success-rate constraint."
                )
        print(
            f"[local-antmaze-gen] {variant}: existing_episodes={existing_episodes} "
            f">= target_episodes={target_episodes}; skipping"
        )
        return
    if min_success_rate > 0 and existing_episodes > 0:
        raise RuntimeError(
            f"{variant}: --min-success-rate with append/resume is not supported "
            f"because existing_episodes={existing_episodes} would affect the final "
            "success rate. Use --overwrite to regenerate the dataset."
        )

    deficit = target_episodes - existing_episodes
    worker_count = max(1, min(num_workers, deficit))
    shard_targets = [deficit // worker_count] * worker_count
    for idx in range(deficit % worker_count):
        shard_targets[idx] += 1
    if hard_sample:
        attempt_budget = None
        shard_attempt_limits = [None] * worker_count
    else:
        attempt_budget = _resolve_attempt_budget(
            target_episodes=deficit,
            min_success_rate=min_success_rate,
            max_episode_attempts=max_episode_attempts,
        )
        shard_attempt_limits = list(shard_targets)
        extra_attempts = attempt_budget - deficit
        for idx in range(extra_attempts):
            shard_attempt_limits[idx % worker_count] += 1

    policy_file = policy_file.expanduser()
    if not policy_file.exists():
        raise FileNotFoundError(f"AntMaze SAC policy file not found: {policy_file}")

    collection_env_paras = dict(meta.get("collection_env_paras") or meta["env_paras"])
    collection_env_paras["reward_type"] = reward_type
    collection_env_paras, collection_combined_cells = _collection_env_for_mode(
        collection_env_paras,
        mode,
        diverse_cell_mode,
    )
    eval_env_paras = dict(meta["env_paras"])
    eval_env_paras["reward_type"] = reward_type
    hard_pair_space: list[dict] = []
    hard_pair_space_total = 0
    if hard_sample:
        clean_collection_map = _clean_collection_map(collection_env_paras["maze_map"])
        hard_candidate_cells = (
            collection_combined_cells
            if diverse_cell_mode == "representative-c"
            else _free_cells(clean_collection_map)
        )
        hard_pair_space, hard_pair_space_total = _build_hard_sample_pair_space(
            clean_collection_map,
            hard_candidate_cells,
            hard_sample_alpha,
            hard_sample_top_n,
            hard_sample_max_path_len or None,
        )

    mode_detail = (
        f"combined_cells={collection_combined_cells}"
        if collection_combined_cells
        else "all free cells are reset/goal candidates"
    )
    print(
        f"[local-antmaze-gen] {variant}: existing_episodes={existing_episodes}, "
        f"target_episodes={target_episodes}, deficit={deficit}, workers={worker_count}, "
        f"reward_type={reward_type}, "
        f"min_success_rate={min_success_rate}, max_episode_attempts={attempt_budget}, "
        f"policy_file={policy_file}, maze_solver={maze_solver}, action_noise={action_noise}, "
        f"mode={mode}, diverse_cell_mode={diverse_cell_mode}, "
        f"hard_sample={hard_sample}, hard_retry={hard_retry}, "
        f"hard_sample_alpha={hard_sample_alpha}, "
        f"hard_sample_top_n={hard_sample_top_n}, "
        f"hard_sample_max_path_len={hard_sample_max_path_len}, "
        f"hard_pairs={len(hard_pair_space)}/{hard_pair_space_total}, "
        f"{mode_detail}, dataset_root={dataset_root}, "
        f"temporary_dataset_root={temporary_dataset_root}"
    )

    shard_specs = []
    variant_seed_offset = int.from_bytes(
        hashlib.sha256(variant.encode("utf-8")).digest()[:4],
        "big",
    )
    for worker_index, shard_target in enumerate(shard_targets):
        shard_seed = seed + 1009 * worker_index + variant_seed_offset
        shard_specs.append(
            {
                "variant": variant,
                "env_paras": eval_env_paras,
                "collection_env_paras": collection_env_paras,
                "target_episodes": shard_target,
                "seed": shard_seed,
                "worker_index": worker_index,
                "max_episode_steps": max_episode_steps,
                "policy_file": str(policy_file),
                "maze_solver": maze_solver,
                "action_noise": action_noise,
                "mode": mode,
                "diverse_cell_mode": diverse_cell_mode,
                "collection_combined_cells": collection_combined_cells,
                "min_success_rate": min_success_rate,
                "max_episode_attempts": shard_attempt_limits[worker_index],
                "hard_sample": hard_sample,
                "hard_retry": hard_retry,
                "hard_sample_alpha": hard_sample_alpha,
                "hard_pair_space": hard_pair_space,
                "temporary_dataset_root": str(temporary_dataset_root),
            }
        )

    shard_results = []
    try:
        futures = []
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = [
                executor.submit(_collect_shard_from_kwargs, spec)
                for spec in shard_specs
            ]
            try:
                for future in as_completed(futures):
                    shard_results.append(future.result())
            except Exception:
                for future in futures:
                    future.cancel()
                raise

        with temporary_dataset_merge_path(
            temporary_dataset_root,
            label=f"antmaze-{variant}",
        ) as merged_root:
            _merge_shards_into_temporary_dataset(
                shard_results,
                merged_root,
                label=variant,
            )
            print(
                f"[local-antmaze-gen] {variant}: publishing merged dataset "
                f"from {merged_root} to {dataset_root}"
            )
            _publish_merged_dataset(merged_root, dataset_root)
    except Exception:
        for future in futures:
            if not future.done() or future.cancelled():
                continue
            try:
                result = future.result()
            except Exception:
                continue
            if result not in shard_results:
                shard_results.append(result)
        raise
    finally:
        for result in shard_results:
            _cleanup_dataset_id(
                str(result["dataset_id"]),
                str(result["path"]),
            )

    final_episodes, final_successful_episodes, final_success_rate = (
        _write_generation_summary(
            dataset_root=dataset_root,
            variant=variant,
            reward_type=reward_type,
            target_episodes=target_episodes,
            min_success_rate=min_success_rate,
            max_episode_attempts=attempt_budget,
            seed=seed,
            action_noise=action_noise,
            mode=mode,
            diverse_cell_mode=diverse_cell_mode,
            collection_combined_cells=collection_combined_cells,
            hard_sample=hard_sample,
            hard_retry=hard_retry,
            hard_sample_alpha=hard_sample_alpha,
            hard_sample_top_n=hard_sample_top_n,
            hard_sample_max_path_len=hard_sample_max_path_len,
            hard_pair_space=hard_pair_space,
            hard_pair_space_total=hard_pair_space_total,
            shard_results=shard_results,
        )
    )
    if final_success_rate < min_success_rate:
        raise RuntimeError(
            f"{variant}: final success_rate={final_success_rate:.4f} is below "
            f"min_success_rate={min_success_rate:.4f}. This should not happen for "
            "fresh generation; inspect shard logs and the generated data."
        )
    attempted_episodes = sum(
        int(result["attempted_episodes"]) for result in shard_results
    )
    attempted_successful_episodes = sum(
        int(result["attempted_successful_episodes"]) for result in shard_results
    )
    true_success_rate = _success_rate(
        attempted_successful_episodes,
        attempted_episodes,
    )
    print(
        f"[local-antmaze-gen] {variant}: final_episodes={final_episodes}, "
        f"successful_episodes={final_successful_episodes}, "
        f"success_rate={final_success_rate:.4f}, "
        f"attempted_episodes={attempted_episodes}, "
        f"attempted_successful_episodes={attempted_successful_episodes}, "
        f"true_success_rate={true_success_rate:.4f}, "
        f"dataset_path={dataset_root}"
    )


def _collect_seed_map_shard_from_kwargs(kwargs: dict) -> dict:
    map_seed = int(kwargs.pop("map_seed"))
    seed_map_spec = normalize_seed_map_spec(kwargs.pop("seed_map_spec"))
    reward_type = normalize_reward_type(kwargs.pop("reward_type"))
    requested_max_episode_steps = kwargs.pop("max_episode_steps")
    hard_sample = bool(kwargs.get("hard_sample", False))
    hard_sample_alpha = float(kwargs.get("hard_sample_alpha", 1.0))
    hard_sample_top_n = int(kwargs.pop("hard_sample_top_n", 0))
    hard_sample_max_path_len = int(
        kwargs.pop(
            "hard_sample_max_path_len",
            DEFAULT_HARD_SAMPLE_MAX_PATH_LEN,
        )
    )

    maze_map = generate_seed_map(map_seed, seed_map_spec)
    eval_env_paras = build_seed_map_env_paras(
        "antmaze",
        maze_map=maze_map,
        reward_type=reward_type,
        max_episode_steps=requested_max_episode_steps,
    )
    collection_env_paras, collection_combined_cells = _collection_env_for_mode(
        eval_env_paras,
        str(kwargs["mode"]),
        str(kwargs["diverse_cell_mode"]),
    )

    hard_pair_space: list[dict] = []
    hard_pair_space_total = 0
    if hard_sample:
        hard_candidate_cells = (
            collection_combined_cells
            if kwargs["diverse_cell_mode"] == "representative-c"
            else _free_cells(maze_map)
        )
        hard_pair_space, hard_pair_space_total = _build_hard_sample_pair_space(
            maze_map,
            hard_candidate_cells,
            hard_sample_alpha,
            hard_sample_top_n,
            hard_sample_max_path_len or None,
        )

    result = _collect_shard(
        variant=f"seed-map-{map_seed}",
        env_paras=eval_env_paras,
        collection_env_paras=collection_env_paras,
        collection_combined_cells=collection_combined_cells,
        max_episode_steps=int(eval_env_paras["max_episode_steps"]),
        hard_pair_space=hard_pair_space,
        **kwargs,
    )
    result.update(
        {
            "map_seed": map_seed,
            "maze_map": maze_map,
            "hard_pair_space_total": hard_pair_space_total,
        }
    )
    return result


def generate_seed_map_corpus(args) -> Path:
    seed_map_spec = validate_seed_map_generation_args(args)
    reward_type = normalize_reward_type(args.reward_type, default="sparse")
    temporary_dataset_root = resolve_temporary_dataset_root(
        getattr(args, "temporary_dataset_root", None)
    )
    policy_file = args.policy_file.expanduser().resolve()
    if not policy_file.exists():
        raise FileNotFoundError(f"AntMaze SAC policy file not found: {policy_file}")

    repo_root = Path(__file__).resolve().parent
    dataset_root = resolve_seed_map_generation_path(
        args,
        env_family="antmaze",
        reward_type=reward_type,
        repo_root=repo_root,
        spec=seed_map_spec,
    )
    capacity = int(args.seed_map_trajectories_per_seed)
    per_map_attempt_budget = (
        None
        if args.hard_sample
        else _resolve_attempt_budget(
            target_episodes=capacity,
            min_success_rate=float(args.min_success_rate),
            max_episode_attempts=args.max_episode_attempts,
        )
    )
    collection_config = {
        "collection_seed": int(args.seed),
        "max_episode_steps": (
            None
            if args.max_episode_steps is None
            else int(args.max_episode_steps)
        ),
        "policy_file": str(policy_file),
        "maze_solver": str(args.maze_solver),
        "action_noise": float(args.action_noise),
        "mode": str(args.mode),
        "diverse_cell_mode": str(args.diverse_cell_mode),
        "min_success_rate": float(args.min_success_rate),
        "max_episode_attempts": per_map_attempt_budget,
        "hard_sample": bool(args.hard_sample),
        "hard_retry": int(args.hard_retry),
        "hard_sample_alpha": float(args.hard_sample_alpha),
        "hard_sample_top_n": int(args.hard_sample_top_n),
        "hard_sample_max_path_len": int(args.hard_sample_max_path_len),
    }
    manifest = create_seed_map_corpus(
        dataset_root,
        env_family="antmaze",
        reward_type=reward_type,
        seed_start=int(args.seed_map_start),
        seed_end=int(args.seed_map_end),
        trajectories_per_seed=capacity,
        seed_map_spec=seed_map_spec,
        collection_config=collection_config,
        overwrite=bool(args.overwrite),
    )
    if bool(manifest.get("complete", False)):
        print(
            f"[local-antmaze-gen][seed-map] corpus already complete: {dataset_root}"
        )
        return dataset_root

    tasks = []
    for map_seed in range(int(args.seed_map_start), int(args.seed_map_end)):
        existing = existing_seed_map_trajectory_indices(dataset_root, map_seed)
        expected_existing = list(range(len(existing)))
        if existing != expected_existing:
            raise ValueError(
                f"Seed-map corpus map_seed={map_seed} has non-contiguous "
                f"trajectory indices {existing}; expected {expected_existing}"
            )
        if len(existing) >= capacity:
            continue
        tasks.append(
            {
                "map_seed": map_seed,
                "seed_map_spec": seed_map_spec.to_dict(),
                "reward_type": reward_type,
                "target_episodes": capacity,
                "seed": int(
                    stable_seed_map_int(
                        "antmaze",
                        "seed_map_collection",
                        int(args.seed),
                        map_seed,
                        bits=31,
                    )
                ),
                "worker_index": map_seed,
                "max_episode_steps": args.max_episode_steps,
                "policy_file": str(policy_file),
                "maze_solver": str(args.maze_solver),
                "action_noise": float(args.action_noise),
                "mode": str(args.mode),
                "diverse_cell_mode": str(args.diverse_cell_mode),
                "min_success_rate": float(args.min_success_rate),
                "max_episode_attempts": per_map_attempt_budget,
                "hard_sample": bool(args.hard_sample),
                "hard_retry": int(args.hard_retry),
                "hard_sample_alpha": float(args.hard_sample_alpha),
                "hard_sample_top_n": int(args.hard_sample_top_n),
                "hard_sample_max_path_len": int(args.hard_sample_max_path_len),
                "temporary_dataset_root": str(temporary_dataset_root),
                "existing_count": len(existing),
            }
        )

    if not tasks:
        finalize_seed_map_corpus(dataset_root)
        print(f"[local-antmaze-gen][seed-map] corpus complete: {dataset_root}")
        return dataset_root

    worker_count = min(max(int(args.num_workers), 1), len(tasks))
    print(
        "[local-antmaze-gen][seed-map] "
        f"dataset={dataset_root}, range=[{args.seed_map_start}, {args.seed_map_end}), "
        f"trajectories_per_seed={capacity}, pending_maps={len(tasks)}, "
        f"workers={worker_count}, size_spec={seed_map_spec.to_dict()}, "
        f"mode={args.mode}, hard_sample={args.hard_sample}, "
        f"hard_sample_top_n={args.hard_sample_top_n}, "
        f"hard_sample_max_path_len={args.hard_sample_max_path_len}, "
        f"temporary_dataset_root={temporary_dataset_root}"
    )
    worker_tasks = []
    for task in tasks:
        worker_task = dict(task)
        worker_task.pop("existing_count")
        worker_tasks.append(worker_task)

    completed_results = []
    try:
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            for task, result in zip(
                tasks,
                executor.map(_collect_seed_map_shard_from_kwargs, worker_tasks),
            ):
                completed_results.append(result)
                existing_count = int(task["existing_count"])
                missing_count = capacity - existing_count
                map_seed = int(result["map_seed"])
                with temporary_dataset_merge_path(
                    temporary_dataset_root,
                    label=f"antmaze-seed-map-{map_seed}",
                ) as merged_root:
                    _merge_shards_into_temporary_dataset(
                        [result],
                        merged_root,
                        label=f"seed-map-{map_seed}",
                    )
                    print(
                        "[local-antmaze-gen][seed-map] "
                        f"map_seed={map_seed}: publishing merged map dataset "
                        f"from {merged_root} to {dataset_root}"
                    )
                    append_minari_shard_to_seed_map_corpus(
                        dataset_root,
                        merged_root,
                        map_seed=map_seed,
                        maze_map=result["maze_map"],
                        trajectory_start_index=existing_count,
                        trajectory_count=missing_count,
                        source_episode_start_index=existing_count,
                    )
                print(
                    "[local-antmaze-gen][seed-map] "
                    f"map_seed={map_seed}: appended={missing_count}, "
                    f"dataset={dataset_root}"
                )
                _cleanup_dataset_id(
                    str(result["dataset_id"]),
                    str(result["path"]),
                )
    finally:
        for result in completed_results:
            _cleanup_dataset_id(
                str(result["dataset_id"]),
                str(result["path"]),
            )

    final_manifest = finalize_seed_map_corpus(dataset_root)
    print(
        "[local-antmaze-gen][seed-map] complete: "
        f"maps={final_manifest['generated_map_count']}, "
        f"episodes={final_manifest['total_episodes']}, "
        f"steps={final_manifest['total_steps']}, dataset={dataset_root}"
    )
    return dataset_root


def main():
    args = parse_args()
    dataset_root_override = getattr(args, "dataset_root", None)
    temporary_dataset_root = resolve_temporary_dataset_root(
        getattr(args, "temporary_dataset_root", None)
    )
    args.temporary_dataset_root = temporary_dataset_root
    if args.num_workers < 1:
        raise ValueError("--num-workers must be >= 1")
    if args.action_noise < 0:
        raise ValueError("--action-noise must be >= 0")
    if args.max_episode_steps is not None and args.max_episode_steps < 1:
        raise ValueError("--max-episode-steps must be >= 1")
    if not 0.0 <= args.min_success_rate <= 1.0:
        raise ValueError("--min-success-rate must be in [0, 1]")
    if (
        not args.hard_sample
        and args.max_episode_attempts is not None
        and args.max_episode_attempts < 1
    ):
        raise ValueError("--max-episode-attempts must be >= 1")
    if args.hard_sample and args.mode != "diverse":
        raise ValueError("--hard-sample only supports --mode diverse")
    if args.hard_retry < 0:
        raise ValueError("--hard-retry must be >= 0")
    if args.hard_sample_alpha < 0:
        raise ValueError("--hard-sample-alpha must be >= 0")
    if args.hard_sample_top_n < 0:
        raise ValueError("--hard-sample-top-n must be >= 0")
    if args.hard_sample_max_path_len < 0:
        raise ValueError("--hard-sample-max-path-len must be >= 0")

    if getattr(args, "failure_kind", None):
        from utils.failure_collection import generate_failures

        generate_failures(args, "antmaze")
        return

    if getattr(args, "use_seed_map", False):
        if args.variants:
            print(
                "[local-antmaze-gen][seed-map] --variants is ignored because "
                "--use-seed-map is enabled."
            )
        if args.target_episodes is not None:
            print(
                "[local-antmaze-gen][seed-map] --target-episodes is ignored; "
                "use --seed-map-trajectories-per-seed."
            )
        generate_seed_map_corpus(args)
        return

    if not args.variants:
        raise ValueError("--variants is required unless --use-seed-map is enabled")
    if args.target_episodes is None or args.target_episodes < 1:
        raise ValueError(
            "--target-episodes must be >= 1 unless --use-seed-map is enabled"
        )
    for variant in args.variants:
        generate_variant(
            variant,
            num_workers=args.num_workers,
            target_episodes=args.target_episodes,
            overwrite=args.overwrite,
            seed=args.seed,
            reward_type=args.reward_type,
            max_episode_steps=args.max_episode_steps,
            policy_file=args.policy_file,
            maze_solver=args.maze_solver,
            action_noise=args.action_noise,
            mode=args.mode,
            diverse_cell_mode=args.diverse_cell_mode,
            min_success_rate=args.min_success_rate,
            max_episode_attempts=args.max_episode_attempts,
            hard_sample=args.hard_sample,
            hard_retry=args.hard_retry,
            hard_sample_alpha=args.hard_sample_alpha,
            hard_sample_top_n=args.hard_sample_top_n,
            hard_sample_max_path_len=args.hard_sample_max_path_len,
            dataset_root_override=dataset_root_override,
            temporary_dataset_root=temporary_dataset_root,
        )


if __name__ == "__main__":
    main()
