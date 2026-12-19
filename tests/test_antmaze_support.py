import re
import tempfile
import unittest
import pickle
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import h5py
import gymnasium as gym
import gymnasium_robotics  # noqa: F401  registers AntMaze envs
import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from data.antmaze import formatting
from data.antmaze.dataset import (
    AntMazeDataset,
    _apply_antmaze_data_config,
    _load_local_antmaze_hdf5_episodes,
)
from data.antmaze.variants import ANTMAZE_VARIANTS
from data.antmaze.variants import resolve_local_dataset_path as resolve_antmaze_local_dataset_path
from data.base_dataset import DatasetBuildRequest
from data.pointmaze.dataset import (
    PointMazeDataset,
    _apply_pointmaze_data_config,
    _load_local_hdf5_episodes,
    _normalize_pointmaze_data_config,
)
from data.pointmaze.variants import POINTMAZE_VARIANTS, get_pointmaze_variant_type
from data.pointmaze.variants import resolve_local_dataset_path as resolve_pointmaze_local_dataset_path
from data.registry import get_action_dim, resolve_variant_env_spec
from utils.maze_sensing import (
    NEIGHBOR_STATUS_FREE,
    NEIGHBOR_STATUS_RISK,
    NEIGHBOR_STATUS_WALL,
    _neighbor_status,
)
from utils.prompt_loader import load_template_map, render_template
from utils.sensing_config import normalize_sensing_config
from utils.variant_selection import get_available_variants


def _fake_episodes():
    episodes = []
    for episode_idx in range(2):
        observations = {
            "observation": np.zeros((3, 27), dtype=np.float32),
            "achieved_goal": np.asarray(
                [[episode_idx, 0.0], [episode_idx, 0.5], [episode_idx, 1.0]],
                dtype=np.float32,
            ),
            "desired_goal": np.asarray(
                [[4.0, 4.0], [4.0, 4.0], [4.0, 4.0]],
                dtype=np.float32,
            ),
        }
        actions = np.full((2, 8), 0.1 * (episode_idx + 1), dtype=np.float32)
        episodes.append(SimpleNamespace(observations=observations, actions=actions))
    return episodes


def _fake_antmaze_preprocess_episode(
    *,
    action_len: int = 6,
    success_state_indices: list[int] | None = None,
    fall_state_indices: list[int] | None = None,
):
    success_state_indices = success_state_indices or []
    fall_state_indices = fall_state_indices or []
    observation = np.zeros((action_len + 1, 27), dtype=np.float32)
    observation[:, 0] = 0.55
    observation[:, 1] = 1.0
    for state_idx in fall_state_indices:
        observation[state_idx, 0] = 0.20
        observation[state_idx, 1:5] = np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    success = np.zeros(action_len + 1, dtype=bool)
    for state_idx in success_state_indices:
        success[state_idx] = True

    return SimpleNamespace(
        observations={
            "observation": observation,
            "achieved_goal": np.zeros((action_len + 1, 2), dtype=np.float32),
            "desired_goal": np.ones((action_len + 1, 2), dtype=np.float32),
        },
        actions=np.zeros((action_len, 8), dtype=np.float32),
        rewards=np.zeros(action_len, dtype=np.float32),
        terminations=np.zeros(action_len, dtype=bool),
        truncations=np.zeros(action_len, dtype=bool),
        infos={"success": success},
    )


def _fake_pointmaze_preprocess_episode(
    *,
    action_len: int = 6,
    success_state_indices: list[int] | None = None,
):
    success_state_indices = success_state_indices or []
    success = np.zeros(action_len + 1, dtype=bool)
    for state_idx in success_state_indices:
        success[state_idx] = True

    return SimpleNamespace(
        observations={
            "observation": np.zeros((action_len + 1, 4), dtype=np.float32),
            "achieved_goal": np.zeros((action_len + 1, 2), dtype=np.float32),
            "desired_goal": np.ones((action_len + 1, 2), dtype=np.float32),
        },
        actions=np.zeros((action_len, 2), dtype=np.float32),
        rewards=np.zeros(action_len, dtype=np.float32),
        terminations=np.zeros(action_len, dtype=bool),
        truncations=np.zeros(action_len, dtype=bool),
        infos={"success": success},
    )


def _make_test_tokenizer(path: str):
    backend = Tokenizer(
        WordLevel(
            vocab={
                "<unk>": 0,
                "<pad>": 1,
                "<eos>": 2,
                "user": 3,
                "assistant": 4,
            },
            unk_token="<unk>",
        )
    )
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
    )
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "{{ message['role'] }}: {{ message['content'] }} <eos> "
        "{% endfor %}"
        "{% if add_generation_prompt %}assistant: {% endif %}"
    )
    tokenizer.save_pretrained(path)
    return tokenizer


class AntMazeSupportTest(unittest.TestCase):
    def test_failure_horizons_in_contract_and_rollout(self):
        import local_antmaze_gen
        from utils.failure_collection import generate_failures

        argv = ["local_antmaze_gen.py", "--variants", "local-layout-01", "ultra", "--target-episodes", "1",
                "--failure-kind", "path_failure", "--policy-file", __file__]
        with mock.patch("sys.argv", argv):
            with self.assertRaisesRegex(ValueError, "--max-episode-steps"):
                generate_failures(local_antmaze_gen.parse_args(), "antmaze")

        for extra, expected in (([], [1000, 2000]), (["--max-episode-steps", "700"], [700, 700])):
            with (
                self.subTest(extra=extra),
                mock.patch("sys.argv", [*argv, "--use-env-horizon", *extra]),
                mock.patch("utils.failure_collection.open_writer") as writer,
                mock.patch("utils.failure_collection._collect_maps", return_value=[]) as collect,
            ):
                writer.return_value.__enter__.return_value.complete = False
                generate_failures(local_antmaze_gen.parse_args(), "antmaze")
                stored = [call.args[1]["collection"]["max_episode_steps"] for call in writer.call_args_list]
                executed = [call.args[2]["max_episode_steps"] for call in collect.call_args_list]
                self.assertEqual(stored, expected)
                self.assertEqual(executed, expected)

    def test_data_config_filter_success_removes_raw_failed_episodes_before_truncate(self):
        episodes = [
            _fake_antmaze_preprocess_episode(success_state_indices=[]),
            _fake_antmaze_preprocess_episode(success_state_indices=[4]),
        ]

        processed = _apply_antmaze_data_config(
            episodes,
            {"filter_success": True, "truncate": False, "truncate_holding": 0},
            variant="umaze",
        )

        self.assertEqual(len(processed), 1)
        self.assertTrue(bool(processed[0].infos["success"].any()))

    def test_data_config_truncates_after_first_success_with_holding(self):
        episode = _fake_antmaze_preprocess_episode(
            action_len=6,
            success_state_indices=[3],
        )

        processed = _apply_antmaze_data_config(
            [episode],
            {"filter_success": False, "truncate": True, "truncate_holding": 2},
            variant="umaze",
        )
        truncated = processed[0]

        self.assertEqual(len(truncated.actions), 5)
        self.assertEqual(truncated.observations["observation"].shape[0], 6)
        self.assertEqual(truncated.infos["success"].shape[0], 6)
        self.assertTrue(bool(truncated.truncations[-1]))

    def test_data_config_truncates_on_conservative_fall_detection(self):
        episode = _fake_antmaze_preprocess_episode(
            action_len=6,
            fall_state_indices=[2],
        )

        processed = _apply_antmaze_data_config(
            [episode],
            {"filter_success": False, "truncate": True, "truncate_holding": 0},
            variant="umaze",
        )

        self.assertEqual(len(processed[0].actions), 2)
        self.assertTrue(bool(processed[0].truncations[-1]))

    def test_data_config_filter_drops_episode_when_fall_truncates_before_success(self):
        episode = _fake_antmaze_preprocess_episode(
            action_len=6,
            success_state_indices=[5],
            fall_state_indices=[2],
        )

        with self.assertRaisesRegex(ValueError, "removed all episodes"):
            _apply_antmaze_data_config(
                [episode],
                {"filter_success": True, "truncate": True, "truncate_holding": 0},
                variant="umaze",
            )

    def test_antmaze_data_config_changes_cache_signature(self):
        with tempfile.TemporaryDirectory() as tokenizer_dir:
            tokenizer = _make_test_tokenizer(tokenizer_dir)
            base_request = DatasetBuildRequest(
                variant="umaze",
                split="train",
                tokenizer=tokenizer,
                tokenizer_name_or_path=tokenizer_dir,
                max_length=1024,
                prompt_templete_index=["parallel_full_sensing"],
                action_token_mode="parallel_l1",
                action_dim=8,
            )
            filtered_request = DatasetBuildRequest(
                variant="umaze",
                split="train",
                tokenizer=tokenizer,
                tokenizer_name_or_path=tokenizer_dir,
                max_length=1024,
                prompt_templete_index=["parallel_full_sensing"],
                action_token_mode="parallel_l1",
                action_dim=8,
                family_data_config={
                    "filter_success": True,
                    "truncate": True,
                    "truncate_holding": 1,
                },
            )

            base_config = AntMazeDataset._normalize_request(base_request)
            filtered_config = AntMazeDataset._normalize_request(filtered_request)
            base_payload = AntMazeDataset._cache_signature_payload(base_config)
            filtered_payload = AntMazeDataset._cache_signature_payload(filtered_config)

        self.assertEqual(base_payload["family_data_config"]["filter_success"], False)
        self.assertEqual(filtered_payload["family_data_config"]["filter_success"], True)
        self.assertEqual(AntMazeDataset.CACHE_FORMAT, "antmaze_hash_signature_v7")
        self.assertNotEqual(
            AntMazeDataset._hash_json_payload(base_payload),
            AntMazeDataset._hash_json_payload(filtered_payload),
        )

    def test_local_dataset_root_resolves_under_variant_dataset_name(self):
        with tempfile.TemporaryDirectory() as root_dir:
            ant_path = resolve_antmaze_local_dataset_path(
                "local_datasets/antmaze-local-layout-01-v0",
                local_dataset_root=root_dir,
            )
            point_path = resolve_pointmaze_local_dataset_path(
                "local_datasets/pointmaze-local-layout-01-v0",
                local_dataset_root=root_dir,
            )
            direct_ant_path = resolve_antmaze_local_dataset_path(
                "local_datasets/antmaze-local-layout-01-v0",
                local_dataset_root=str(Path(root_dir) / "antmaze-local-layout-01-v0"),
            )
            dense_ant_root = Path(root_dir) / "antmaze-local-layout-01-dense-v0"
            (dense_ant_root / "data").mkdir(parents=True)
            direct_dense_ant_path = resolve_antmaze_local_dataset_path(
                "local_datasets/antmaze-local-layout-01-v0",
                local_dataset_root=dense_ant_root,
            )
            dense_point_path = resolve_pointmaze_local_dataset_path(
                "local_datasets/pointmaze-local-layout-01-v0",
                local_dataset_root=root_dir,
                reward_type="dense",
            )

        self.assertEqual(ant_path, Path(root_dir) / "antmaze-local-layout-01-v0")
        self.assertEqual(point_path, Path(root_dir) / "pointmaze-local-layout-01-v0")
        self.assertEqual(direct_ant_path, Path(root_dir) / "antmaze-local-layout-01-v0")
        self.assertEqual(direct_dense_ant_path, dense_ant_root)
        self.assertEqual(
            dense_point_path,
            Path(root_dir) / "pointmaze-local-layout-01-dense-v0",
        )

    def test_pointmaze_local_medium_reuses_official_medium_map(self):
        local_meta, env_id, env_kwargs = resolve_variant_env_spec("pointmaze", "local-medium")
        official_meta = POINTMAZE_VARIANTS["medium"]

        self.assertEqual(get_pointmaze_variant_type(local_meta), "local")
        self.assertEqual(local_meta["dataset_path"], "local_datasets/pointmaze-local-medium-v0")
        self.assertEqual(env_id, "PointMaze_UMaze-v3")
        self.assertEqual(env_kwargs["maze_map"], official_meta["prompt_vars"]["maze_map"])
        self.assertEqual(local_meta["prompt_vars"]["maze_map"], official_meta["prompt_vars"]["maze_map"])
        self.assertEqual(env_kwargs["max_episode_steps"], 600)

    def test_local_dataset_root_changes_cache_signature_path(self):
        with tempfile.TemporaryDirectory() as tokenizer_dir:
            tokenizer = _make_test_tokenizer(tokenizer_dir)
            base_request = DatasetBuildRequest(
                variant="local-layout-01",
                split="train",
                tokenizer=tokenizer,
                tokenizer_name_or_path=tokenizer_dir,
                max_length=1024,
                prompt_templete_index=["parallel_full_sensing"],
                action_token_mode="parallel_l1",
                action_dim=2,
            )
            override_request = DatasetBuildRequest(
                variant="local-layout-01",
                split="train",
                tokenizer=tokenizer,
                tokenizer_name_or_path=tokenizer_dir,
                max_length=1024,
                prompt_templete_index=["parallel_full_sensing"],
                action_token_mode="parallel_l1",
                action_dim=2,
                local_dataset_root="/scratch/local_datasets_v2",
            )

            with mock.patch.object(
                PointMazeDataset,
                "_local_data_signature",
                return_value="localsteps2",
            ):
                base_payload = PointMazeDataset._cache_signature_payload(
                    PointMazeDataset._normalize_request(base_request)
                )
                override_payload = PointMazeDataset._cache_signature_payload(
                    PointMazeDataset._normalize_request(override_request)
                )

        self.assertNotEqual(
            PointMazeDataset._hash_json_payload(base_payload),
            PointMazeDataset._hash_json_payload(override_payload),
        )
        self.assertTrue(
            override_payload["variant_metadata"]["dataset_path"].endswith(
                "/scratch/local_datasets_v2/pointmaze-local-layout-01-v0"
            )
        )

    def test_local_minari_dataset_success_path_loads_episodes_before_preprocessing(self):
        episode = _fake_antmaze_preprocess_episode(success_state_indices=[2])
        fake_dataset = mock.Mock()
        fake_dataset.iterate_episodes.return_value = [episode]
        variant_meta = dict(ANTMAZE_VARIANTS["local-layout-01"])

        with tempfile.TemporaryDirectory() as root_dir:
            data_path = Path(root_dir) / "data"
            data_path.mkdir()
            with (
                mock.patch.dict(
                    AntMazeDataset.VARIANTS,
                    {"unit-local": variant_meta},
                ),
                mock.patch(
                    "data.antmaze.dataset.resolve_local_dataset_path",
                    return_value=Path(root_dir),
                ),
                mock.patch(
                    "data.antmaze.dataset.MinariDataset",
                    return_value=fake_dataset,
                ),
            ):
                _meta, episodes, step_counts = AntMazeDataset._load_variant_episodes(
                    "unit-local",
                    {
                        "filter_success": True,
                        "truncate": True,
                        "truncate_holding": 1,
                    },
                )

        self.assertEqual(len(episodes), 1)
        self.assertEqual(step_counts, [3])
        fake_dataset.iterate_episodes.assert_called_once_with()

    def test_pointmaze_request_does_not_include_antmaze_data_config_by_default(self):
        with tempfile.TemporaryDirectory() as tokenizer_dir:
            tokenizer = _make_test_tokenizer(tokenizer_dir)
            request = DatasetBuildRequest(
                variant="open",
                split="train",
                tokenizer=tokenizer,
                tokenizer_name_or_path=tokenizer_dir,
                max_length=1024,
                prompt_templete_index=["0"],
                action_token_mode="text",
                action_dim=2,
            )
            config = PointMazeDataset._normalize_request(request)
            payload = PointMazeDataset._cache_signature_payload(config)

        self.assertNotIn("family_data_config", payload)

    def test_pointmaze_data_config_truncates_after_first_success_with_holding(self):
        episode = _fake_pointmaze_preprocess_episode(
            action_len=6,
            success_state_indices=[3],
        )

        processed = _apply_pointmaze_data_config(
            [episode],
            {"truncate": True, "truncate_holding": 2},
            variant="open",
        )
        truncated = processed[0]

        self.assertEqual(len(truncated.actions), 5)
        self.assertEqual(truncated.observations["observation"].shape[0], 6)
        self.assertEqual(truncated.infos["success"].shape[0], 6)
        self.assertTrue(bool(truncated.truncations[-1]))

    def test_pointmaze_data_config_validation_rejects_unknown_keys(self):
        with self.assertRaisesRegex(ValueError, "Unknown pointmaze_data_config keys"):
            _normalize_pointmaze_data_config({"filter_success": True})

    def test_pointmaze_data_config_changes_cache_signature_when_explicit(self):
        with tempfile.TemporaryDirectory() as tokenizer_dir:
            tokenizer = _make_test_tokenizer(tokenizer_dir)
            base_request = DatasetBuildRequest(
                variant="open",
                split="train",
                tokenizer=tokenizer,
                tokenizer_name_or_path=tokenizer_dir,
                max_length=1024,
                prompt_templete_index=["parallel_full_sensing"],
                action_token_mode="parallel_l1",
                action_dim=2,
            )
            truncate_request = DatasetBuildRequest(
                variant="open",
                split="train",
                tokenizer=tokenizer,
                tokenizer_name_or_path=tokenizer_dir,
                max_length=1024,
                prompt_templete_index=["parallel_full_sensing"],
                action_token_mode="parallel_l1",
                action_dim=2,
                family_data_config={
                    "truncate": True,
                    "truncate_holding": 1,
                },
            )

            base_config = PointMazeDataset._normalize_request(base_request)
            truncate_config = PointMazeDataset._normalize_request(truncate_request)
            base_payload = PointMazeDataset._cache_signature_payload(base_config)
            truncate_payload = PointMazeDataset._cache_signature_payload(truncate_config)

        self.assertNotIn("family_data_config", base_payload)
        self.assertEqual(
            truncate_payload["family_data_config"],
            {"truncate": True, "truncate_holding": 1},
        )
        self.assertEqual(PointMazeDataset.CACHE_FORMAT, "pointmaze_hash_signature_v7")
        self.assertNotEqual(
            PointMazeDataset._hash_json_payload(base_payload),
            PointMazeDataset._hash_json_payload(truncate_payload),
        )

    def test_sensing_config_defaults_and_validation(self):
        config = {}
        normalize_sensing_config(config)
        self.assertEqual(config["wall_sensing_version"], "v3")
        self.assertEqual(config["map_sensing_boundary_risk_threshold"], 0.10)

        config = {
            "wall_sensing_version": None,
            "map_sensing_boundary_risk_threshold": None,
        }
        normalize_sensing_config(config)
        self.assertEqual(config["wall_sensing_version"], "v3")
        self.assertEqual(config["map_sensing_boundary_risk_threshold"], 0.10)

        config = {
            "wall_sensing_version": "v5",
            "map_sensing_boundary_risk_threshold": "0.25",
        }
        normalize_sensing_config(config)
        self.assertEqual(config["wall_sensing_version"], "v5")
        self.assertEqual(config["map_sensing_boundary_risk_threshold"], 0.25)

        with self.assertRaisesRegex(ValueError, "wall_sensing_version"):
            normalize_sensing_config({"wall_sensing_version": "v6"})
        with self.assertRaisesRegex(ValueError, "map_sensing_boundary_risk_threshold"):
            normalize_sensing_config({"map_sensing_boundary_risk_threshold": -0.1})

    def test_sensing_config_changes_cache_signature(self):
        with tempfile.TemporaryDirectory() as tokenizer_dir:
            tokenizer = _make_test_tokenizer(tokenizer_dir)
            base_request = DatasetBuildRequest(
                variant="open",
                split="train",
                tokenizer=tokenizer,
                tokenizer_name_or_path=tokenizer_dir,
                max_length=1024,
                prompt_templete_index=["parallel_full_sensing"],
                action_token_mode="parallel_l1",
                action_dim=2,
            )
            v5_request = DatasetBuildRequest(
                variant="open",
                split="train",
                tokenizer=tokenizer,
                tokenizer_name_or_path=tokenizer_dir,
                max_length=1024,
                prompt_templete_index=["parallel_full_sensing"],
                action_token_mode="parallel_l1",
                action_dim=2,
                wall_sensing_version="v5",
            )
            threshold_request = DatasetBuildRequest(
                variant="open",
                split="train",
                tokenizer=tokenizer,
                tokenizer_name_or_path=tokenizer_dir,
                max_length=1024,
                prompt_templete_index=["parallel_full_sensing"],
                action_token_mode="parallel_l1",
                action_dim=2,
                map_sensing_boundary_risk_threshold=0.25,
            )
            ant_base_request = DatasetBuildRequest(
                variant="umaze",
                split="train",
                tokenizer=tokenizer,
                tokenizer_name_or_path=tokenizer_dir,
                max_length=1024,
                prompt_templete_index=["parallel_full_sensing"],
                action_token_mode="parallel_l1",
                action_dim=8,
            )
            ant_v5_request = DatasetBuildRequest(
                variant="umaze",
                split="train",
                tokenizer=tokenizer,
                tokenizer_name_or_path=tokenizer_dir,
                max_length=1024,
                prompt_templete_index=["parallel_full_sensing"],
                action_token_mode="parallel_l1",
                action_dim=8,
                wall_sensing_version="v5",
            )
            ant_random_request = replace(
                ant_v5_request,
                random_obs_tag=True,
            )

            base_payload = PointMazeDataset._cache_signature_payload(
                PointMazeDataset._normalize_request(base_request)
            )
            v5_payload = PointMazeDataset._cache_signature_payload(
                PointMazeDataset._normalize_request(v5_request)
            )
            threshold_payload = PointMazeDataset._cache_signature_payload(
                PointMazeDataset._normalize_request(threshold_request)
            )
            ant_base_payload = AntMazeDataset._cache_signature_payload(
                AntMazeDataset._normalize_request(ant_base_request)
            )
            ant_v5_payload = AntMazeDataset._cache_signature_payload(
                AntMazeDataset._normalize_request(ant_v5_request)
            )
            ant_random_payload = AntMazeDataset._cache_signature_payload(
                AntMazeDataset._normalize_request(ant_random_request)
            )
            ant_random_config = AntMazeDataset._normalize_request(ant_random_request)
            tokenization_job = AntMazeDataset._create_tokenization_job(
                ant_random_config,
                None,
                {
                    "episodes": _fake_episodes(),
                    "total_episodes": 2,
                    "train_indices": [0],
                    "val_indices": [],
                },
                [0],
            )

        self.assertEqual(base_payload["wall_sensing_version"], "v3")
        self.assertEqual(base_payload["map_sensing_boundary_risk_threshold"], 0.10)
        self.assertEqual(v5_payload["wall_sensing_version"], "v5")
        self.assertEqual(threshold_payload["map_sensing_boundary_risk_threshold"], 0.25)
        self.assertEqual(ant_base_payload["wall_sensing_version"], "v3")
        self.assertEqual(ant_v5_payload["wall_sensing_version"], "v5")
        self.assertTrue(ant_random_payload["random_obs_tag"])
        self.assertEqual(
            ant_random_payload["random_obs_tag_schema"],
            "fixed_derangement_v1",
        )
        self.assertEqual(tokenization_job.worker_config["wall_sensing_version"], "v5")
        self.assertTrue(tokenization_job.worker_config["random_obs_tag"])
        self.assertEqual(
            tokenization_job.worker_config["prompt_vars"]["wall_sensing_version"],
            "v5",
        )
        self.assertTrue(
            tokenization_job.worker_config["prompt_vars"]["random_obs_tag"]
        )
        self.assertNotEqual(
            PointMazeDataset._hash_json_payload(base_payload),
            PointMazeDataset._hash_json_payload(v5_payload),
        )
        self.assertNotEqual(
            PointMazeDataset._hash_json_payload(base_payload),
            PointMazeDataset._hash_json_payload(threshold_payload),
        )
        self.assertNotEqual(
            AntMazeDataset._hash_json_payload(ant_base_payload),
            AntMazeDataset._hash_json_payload(ant_v5_payload),
        )
        self.assertNotEqual(
            AntMazeDataset._hash_json_payload(ant_v5_payload),
            AntMazeDataset._hash_json_payload(ant_random_payload),
        )

    def test_local_antmaze_hdf5_fallback_reads_infos_and_terminal_fields(self):
        with tempfile.TemporaryDirectory() as root_dir:
            data_path = Path(root_dir)
            h5_path = data_path / "main_data.hdf5"
            with h5py.File(h5_path, "w") as f:
                group = f.create_group("episode_0")
                obs_group = group.create_group("observations")
                obs_group.create_dataset("observation", data=np.zeros((3, 27), dtype=np.float32))
                obs_group.create_dataset("achieved_goal", data=np.zeros((3, 2), dtype=np.float32))
                obs_group.create_dataset("desired_goal", data=np.ones((3, 2), dtype=np.float32))
                group.create_dataset("actions", data=np.zeros((2, 8), dtype=np.float32))
                group.create_dataset("rewards", data=np.asarray([0.0, 1.0], dtype=np.float32))
                group.create_dataset("terminations", data=np.asarray([False, True]))
                group.create_dataset("truncations", data=np.asarray([False, False]))
                infos_group = group.create_group("infos")
                infos_group.create_dataset("success", data=np.asarray([False, False, True]))

            episodes = _load_local_antmaze_hdf5_episodes(data_path)

        self.assertEqual(len(episodes), 1)
        self.assertEqual(episodes[0].rewards.shape, (2,))
        self.assertTrue(bool(episodes[0].terminations[-1]))
        self.assertTrue(bool(episodes[0].infos["success"][-1]))

    def test_local_pointmaze_hdf5_fallback_reads_infos_and_terminal_fields(self):
        with tempfile.TemporaryDirectory() as root_dir:
            data_path = Path(root_dir)
            h5_path = data_path / "main_data.hdf5"
            with h5py.File(h5_path, "w") as f:
                group = f.create_group("episode_0")
                obs_group = group.create_group("observations")
                obs_group.create_dataset("observation", data=np.zeros((3, 4), dtype=np.float32))
                obs_group.create_dataset("achieved_goal", data=np.zeros((3, 2), dtype=np.float32))
                obs_group.create_dataset("desired_goal", data=np.ones((3, 2), dtype=np.float32))
                group.create_dataset("actions", data=np.zeros((2, 2), dtype=np.float32))
                group.create_dataset("rewards", data=np.asarray([0.0, 1.0], dtype=np.float32))
                group.create_dataset("terminations", data=np.asarray([False, True]))
                group.create_dataset("truncations", data=np.asarray([False, False]))
                infos_group = group.create_group("infos")
                infos_group.create_dataset("success", data=np.asarray([False, False, True]))

            episodes = _load_local_hdf5_episodes(data_path)

        self.assertEqual(len(episodes), 1)
        self.assertEqual(episodes[0].rewards.shape, (2,))
        self.assertTrue(bool(episodes[0].terminations[-1]))
        self.assertTrue(bool(episodes[0].infos["success"][-1]))

    def test_antmaze_hard_sample_pair_metrics_and_weights(self):
        from crossmaze.eval_position import (
            build_hard_start_goal_pair_space as _build_hard_sample_pair_space,
        )

        maze_map = [
            [1, 1, 1, 1, 1],
            [1, 0, 1, 0, 1],
            [1, 0, 0, 0, 1],
            [1, 1, 1, 1, 1],
        ]
        candidate_cells = [(1, 1), (1, 3), (2, 2)]

        uniform_pairs, uniform_total = _build_hard_sample_pair_space(
            maze_map,
            candidate_cells,
            hard_sample_alpha=0.0,
        )
        weighted_pairs, weighted_total = _build_hard_sample_pair_space(
            maze_map,
            candidate_cells,
            hard_sample_alpha=2.0,
        )
        top_pairs, top_total = _build_hard_sample_pair_space(
            maze_map,
            candidate_cells,
            hard_sample_alpha=2.0,
            hard_sample_top_n=2,
        )
        bounded_top_pairs, bounded_top_total = _build_hard_sample_pair_space(
            maze_map,
            candidate_cells,
            hard_sample_alpha=2.0,
            hard_sample_top_n=2,
            hard_sample_max_path_len=2,
        )

        hard_pair = next(
            pair
            for pair in weighted_pairs
            if pair["start_cell"] == (1, 1) and pair["goal_cell"] == (1, 3)
        )
        easy_pair = next(
            pair
            for pair in weighted_pairs
            if pair["start_cell"] == (1, 1) and pair["goal_cell"] == (2, 2)
        )

        self.assertEqual(hard_pair["path_len"], 4)
        self.assertEqual(hard_pair["away_steps"], 1)
        self.assertAlmostEqual(hard_pair["away_frac"], 0.25)
        self.assertAlmostEqual(hard_pair["difficulty"], 0.625)
        self.assertEqual(easy_pair["path_len"], 2)
        self.assertEqual(easy_pair["away_steps"], 0)
        self.assertAlmostEqual(easy_pair["difficulty"], 0.25)
        self.assertEqual(uniform_total, len(uniform_pairs))
        self.assertEqual(weighted_total, len(weighted_pairs))
        self.assertEqual(top_total, len(weighted_pairs))
        self.assertEqual(len(top_pairs), 2)
        self.assertTrue(
            all(
                pair["difficulty"] >= weighted_pairs[-2]["difficulty"]
                for pair in top_pairs
            )
        )
        self.assertEqual(bounded_top_total, len(weighted_pairs))
        self.assertEqual(len(bounded_top_pairs), 2)
        self.assertTrue(
            all(pair["path_len"] <= 2 for pair in bounded_top_pairs)
        )
        self.assertTrue(all(pair["path_len"] > 2 for pair in top_pairs))
        with self.assertRaisesRegex(
            ValueError,
            "no reachable ordered start/goal pairs with path_len <= 1",
        ):
            _build_hard_sample_pair_space(
                maze_map,
                candidate_cells,
                hard_sample_alpha=2.0,
                hard_sample_top_n=2,
                hard_sample_max_path_len=1,
            )
        self.assertTrue(
            all(pair["sample_weight"] == 1.0 for pair in uniform_pairs)
        )
        self.assertGreater(hard_pair["sample_weight"], easy_pair["sample_weight"])
        self.assertAlmostEqual(
            max(pair["sample_weight"] for pair in weighted_pairs)
            / min(pair["sample_weight"] for pair in weighted_pairs),
            3.0,
        )

    def test_antmaze_hard_sample_cli_validation(self):
        import local_antmaze_gen

        base_args = {
            "variants": ["local-layout-01"],
            "num_workers": 1,
            "target_episodes": 1,
            "overwrite": False,
            "seed": 0,
            "reward_type": "dense",
            "max_episode_steps": None,
            "policy_file": Path("unused.zip"),
            "maze_solver": "QIteration",
            "action_noise": 0.0,
            "mode": "diverse",
            "diverse_cell_mode": "all-free",
            "min_success_rate": 0.0,
            "max_episode_attempts": None,
            "hard_sample": True,
            "hard_retry": 5,
            "hard_sample_alpha": 2.0,
            "hard_sample_top_n": 0,
            "hard_sample_max_path_len": 25,
            "dataset_root": Path("/tmp/ant-final"),
            "temporary_dataset_root": Path("/tmp/ant-shards"),
        }

        invalid_cases = [
            (
                {"mode": "play"},
                "--hard-sample only supports --mode diverse",
            ),
            (
                {"hard_retry": -1},
                "--hard-retry must be >= 0",
            ),
            (
                {"hard_sample_alpha": -0.1},
                "--hard-sample-alpha must be >= 0",
            ),
            (
                {"hard_sample_top_n": -1},
                "--hard-sample-top-n must be >= 0",
            ),
            (
                {"hard_sample_max_path_len": -1},
                "--hard-sample-max-path-len must be >= 0",
            ),
        ]
        for overrides, error in invalid_cases:
            with self.subTest(overrides=overrides):
                args = SimpleNamespace(**{**base_args, **overrides})
                with mock.patch("local_antmaze_gen.parse_args", return_value=args):
                    with self.assertRaisesRegex(ValueError, error):
                        local_antmaze_gen.main()

        with mock.patch(
            "local_antmaze_gen.parse_args",
            return_value=SimpleNamespace(**base_args),
        ), mock.patch("local_antmaze_gen.generate_variant") as generate_variant:
            local_antmaze_gen.main()

        kwargs = generate_variant.call_args.kwargs
        self.assertEqual(kwargs["reward_type"], "dense")
        self.assertEqual(kwargs["hard_sample_max_path_len"], 25)
        self.assertEqual(kwargs["dataset_root_override"], Path("/tmp/ant-final"))
        self.assertEqual(
            kwargs["temporary_dataset_root"],
            Path("/tmp/ant-shards"),
        )

    def test_antmaze_hard_sample_generation_summary_records_difficulty(self):
        import json
        import local_antmaze_gen

        maze_map = [
            [1, 1, 1, 1, 1],
            [1, 0, 1, 0, 1],
            [1, 0, 0, 0, 1],
            [1, 1, 1, 1, 1],
        ]
        pair_space, pair_space_total = local_antmaze_gen._build_hard_sample_pair_space(
            maze_map,
            [(1, 1), (1, 3), (2, 2)],
            hard_sample_alpha=2.0,
        )
        first_pair = pair_space[0]
        second_pair = pair_space[-1]
        shard_results = [
            {
                "attempted_episodes": 3,
                "attempted_successful_episodes": 2,
                "discarded_post_target_failed_episodes": 0,
                "replaced_failed_episodes": 0,
                "replacement_success_episodes": 0,
                "collected_steps": 30,
                "hard_pairs_sampled": 2,
                "hard_pairs_succeeded": 2,
                "hard_pairs_exhausted": 0,
                "hard_failed_attempts": 1,
                "episode_difficulty": [
                    local_antmaze_gen._difficulty_record_for_episode(
                        first_pair,
                        episode_index=0,
                        attempts_for_pair=2,
                    ),
                    local_antmaze_gen._difficulty_record_for_episode(
                        second_pair,
                        episode_index=1,
                        attempts_for_pair=1,
                    ),
                ],
            }
        ]

        with tempfile.TemporaryDirectory() as root_dir, mock.patch(
            "local_antmaze_gen._dataset_success_stats",
            return_value=(3, 3),
        ):
            local_antmaze_gen._write_generation_summary(
                dataset_root=Path(root_dir),
                variant="local-layout-01",
                reward_type="dense",
                target_episodes=3,
                min_success_rate=0.0,
                max_episode_attempts=None,
                seed=0,
                action_noise=0.2,
                mode="diverse",
                diverse_cell_mode="all-free",
                collection_combined_cells=[],
                hard_sample=True,
                hard_retry=1,
                hard_sample_alpha=2.0,
                hard_sample_top_n=0,
                hard_sample_max_path_len=25,
                hard_pair_space=pair_space,
                hard_pair_space_total=pair_space_total,
                shard_results=shard_results,
            )
            summary = json.loads(
                (Path(root_dir) / "generation_summary.json").read_text(
                    encoding="utf-8"
                )
            )

        self.assertTrue(summary["hard_sample"])
        self.assertEqual(summary["reward_type"], "dense")
        self.assertEqual(summary["hard_retry"], 1)
        self.assertEqual(summary["hard_sample_top_n"], 0)
        self.assertEqual(summary["hard_sample_max_path_len"], 25)
        self.assertEqual(summary["hard_pair_space_total"], pair_space_total)
        self.assertEqual(summary["hard_pair_space_used"], len(pair_space))
        self.assertEqual(summary["hard_pairs_sampled"], 2)
        self.assertEqual(summary["hard_failed_attempts"], 1)
        self.assertIn("pair_difficulty_mean", summary)
        self.assertAlmostEqual(
            summary["pair_sample_probability_max_over_min"],
            3.0,
        )
        self.assertIn("saved_path_len_mean", summary)
        self.assertEqual(len(summary["episode_difficulty"]), 2)
        self.assertEqual(summary["episode_difficulty"][0]["episode_index"], 1)
        self.assertEqual(
            summary["episode_difficulty"][0]["attempts_for_pair"],
            2,
        )

    def test_wall_sensing_versions_handle_corner_and_risk_semantics(self):
        row = 3
        col = 3
        cases = [
            ("up-left", -1, 0, 0, -1, -1, -1, -0.45, 0.0),
            ("up-right", -1, 0, 0, 1, -1, 1, 0.45, 0.0),
            ("down-left", 1, 0, 0, -1, 1, -1, -0.45, 0.0),
            ("down-right", 1, 0, 0, 1, 1, 1, 0.45, 0.0),
            ("left-top", 0, -1, -1, 0, -1, -1, 0.0, 0.45),
            ("left-bottom", 0, -1, 1, 0, 1, -1, 0.0, -0.45),
            ("right-top", 0, 1, -1, 0, -1, 1, 0.0, 0.45),
            ("right-bottom", 0, 1, 1, 0, 1, 1, 0.0, -0.45),
        ]

        for (
            name,
            d_row,
            d_col,
            side_d_row,
            side_d_col,
            diagonal_d_row,
            diagonal_d_col,
            x,
            y,
        ) in cases:
            with self.subTest(case=name):
                maze_map = [[0 for _ in range(7)] for _ in range(7)]
                maze_map[row + diagonal_d_row][col + diagonal_d_col] = 1

                self.assertEqual(
                    _neighbor_status(
                        maze_map,
                        row,
                        col,
                        d_row,
                        d_col,
                        x=x,
                        y=y,
                        wall_sensing_version="v1",
                    ),
                    NEIGHBOR_STATUS_FREE,
                )
                self.assertEqual(
                    _neighbor_status(
                        maze_map,
                        row,
                        col,
                        d_row,
                        d_col,
                        x=x,
                        y=y,
                        wall_sensing_version="v2",
                    ),
                    NEIGHBOR_STATUS_WALL,
                )
                self.assertEqual(
                    _neighbor_status(
                        maze_map,
                        row,
                        col,
                        d_row,
                        d_col,
                        x=x,
                        y=y,
                    ),
                    NEIGHBOR_STATUS_WALL,
                )
                self.assertEqual(
                    _neighbor_status(
                        maze_map,
                        row,
                        col,
                        d_row,
                        d_col,
                        x=x,
                        y=y,
                        wall_sensing_version="v5",
                    ),
                    NEIGHBOR_STATUS_RISK,
                )

                maze_map[row + side_d_row][col + side_d_col] = 1
                self.assertEqual(
                    _neighbor_status(
                        maze_map,
                        row,
                        col,
                        d_row,
                        d_col,
                        x=x,
                        y=y,
                        wall_sensing_version="v2",
                    ),
                    NEIGHBOR_STATUS_WALL,
                )
                self.assertEqual(
                    _neighbor_status(
                        maze_map,
                        row,
                        col,
                        d_row,
                        d_col,
                        x=x,
                        y=y,
                    ),
                    NEIGHBOR_STATUS_FREE,
                )
                self.assertEqual(
                    _neighbor_status(
                        maze_map,
                        row,
                        col,
                        d_row,
                        d_col,
                        x=x,
                        y=y,
                        wall_sensing_version="v5",
                    ),
                    NEIGHBOR_STATUS_FREE,
                )

                maze_map[row + side_d_row][col + side_d_col] = 0
                maze_map[row + diagonal_d_row][col + diagonal_d_col] = 0
                self.assertEqual(
                    _neighbor_status(
                        maze_map,
                        row,
                        col,
                        d_row,
                        d_col,
                        x=x,
                        y=y,
                        wall_sensing_version="v5",
                    ),
                    NEIGHBOR_STATUS_FREE,
                )

                maze_map[row + diagonal_d_row][col + diagonal_d_col] = 1
                self.assertEqual(
                    _neighbor_status(
                        maze_map,
                        row,
                        col,
                        d_row,
                        d_col,
                        x=0.0,
                        y=0.0,
                        wall_sensing_version="v5",
                    ),
                    NEIGHBOR_STATUS_FREE,
                )

    def test_direct_neighbor_wall_still_blocks_all_directions(self):
        row = 3
        col = 3
        for name, d_row, d_col in (
            ("up", -1, 0),
            ("down", 1, 0),
            ("left", 0, -1),
            ("right", 0, 1),
        ):
            with self.subTest(direction=name):
                maze_map = [[0 for _ in range(7)] for _ in range(7)]
                maze_map[row + d_row][col + d_col] = 1
                self.assertEqual(
                    _neighbor_status(
                        maze_map,
                        row,
                        col,
                        d_row,
                        d_col,
                        x=0.0,
                        y=0.0,
                    ),
                    NEIGHBOR_STATUS_WALL,
                )

    def test_opposite_boundary_does_not_delay_direct_wall_reporting(self):
        row = 3
        col = 3
        cases = [
            ("up-near-bottom", -1, 0, 0.0, -0.45),
            ("down-near-top", 1, 0, 0.0, 0.45),
            ("left-near-right", 0, -1, 0.45, 0.0),
            ("right-near-left", 0, 1, -0.45, 0.0),
        ]

        for name, d_row, d_col, x, y in cases:
            with self.subTest(direction=name):
                maze_map = [[0 for _ in range(7)] for _ in range(7)]
                maze_map[row + d_row][col + d_col] = 1

                self.assertEqual(
                    _neighbor_status(
                        maze_map,
                        row,
                        col,
                        d_row,
                        d_col,
                        x=x,
                        y=y,
                        wall_sensing_version="v5",
                    ),
                    NEIGHBOR_STATUS_WALL,
                )
                self.assertEqual(
                    _neighbor_status(
                        maze_map,
                        row,
                        col,
                        d_row,
                        d_col,
                        x=x,
                        y=y,
                        wall_sensing_version="v4",
                    ),
                    NEIGHBOR_STATUS_FREE,
                )

                self.assertEqual(
                    _neighbor_status(
                        maze_map,
                        row,
                        col,
                        d_row,
                        d_col,
                        x=0.0,
                        y=0.0,
                        wall_sensing_version="v4",
                    ),
                    NEIGHBOR_STATUS_WALL,
                )

    def test_registry_contains_official_d4rl_variants(self):
        official_variants = [
            "umaze",
            "umaze-diverse",
            "medium-play",
            "medium-diverse",
            "large-play",
            "large-diverse",
        ]
        available_variants = get_available_variants("antmaze")

        self.assertEqual(available_variants[: len(official_variants)], official_variants)
        self.assertTrue(any(variant.startswith("local-layout-") for variant in available_variants))
        self.assertTrue(any(variant.startswith("test-layout-") for variant in available_variants))
        self.assertIn("ultra", available_variants)
        self.assertEqual(get_action_dim("antmaze", ["umaze", "large-diverse"]), 8)

    def test_registry_contains_ultra_as_local_variant(self):
        meta = ANTMAZE_VARIANTS["ultra"]

        self.assertEqual(meta["varient_type"], "local")
        self.assertEqual(meta["dataset_path"], "local_datasets/antmaze-ultra-v0")
        self.assertEqual(meta["env_paras"]["max_episode_steps"], 2000)
        self.assertEqual(meta["env_paras"]["maze_map"], meta["prompt_vars"]["maze_map"])
        self.assertEqual(meta["eval_reset_cell"], [1, 1])
        self.assertEqual(meta["eval_goal_cell"], [10, 14])
        self.assertEqual(meta["prompt_vars"]["maze_shape"], "12x16")

    def test_registered_eval_env_matches_d4rl_observation_contract(self):
        _meta, env_id, env_kwargs = resolve_variant_env_spec("antmaze", "umaze")
        env = gym.make(env_id, **env_kwargs)
        try:
            obs, _ = env.reset(seed=0)
            self.assertEqual(obs["observation"].shape, (27,))
            self.assertEqual(obs["achieved_goal"].shape, (2,))
            self.assertEqual(obs["desired_goal"].shape, (2,))
            self.assertEqual(env.action_space.shape, (8,))
        finally:
            env.close()

    def test_training_map_cell_conversion_matches_registered_env_geometry(self):
        for variant, meta in ANTMAZE_VARIANTS.items():
            if "env_id" not in meta:
                continue
            with self.subTest(variant=variant):
                env = gym.make(meta["env_id"])
                try:
                    maze = env.unwrapped.maze
                    prompt_vars = meta["prompt_vars"]
                    self.assertEqual(
                        [
                            [cell == 1 for cell in row]
                            for row in prompt_vars["maze_map"]
                        ],
                        [
                            [cell == 1 for cell in row]
                            for row in maze.maze_map
                        ],
                    )
                    for row, row_values in enumerate(maze.maze_map):
                        for col, value in enumerate(row_values):
                            if value == 1:
                                continue
                            xy = maze.cell_rowcol_to_xy(np.asarray([row, col]))
                            self.assertEqual(
                                formatting.obs_xy_to_row_col(
                                    float(xy[0]),
                                    float(xy[1]),
                                    prompt_vars["maze_map"],
                                    maze_size_scaling=prompt_vars["maze_size_scaling"],
                                ),
                                (row, col),
                            )
                finally:
                    env.close()

    def test_eval_sensing_uses_instantiated_collection_map(self):
        for variant in ANTMAZE_VARIANTS:
            with self.subTest(variant=variant):
                meta, env_id, env_kwargs = resolve_variant_env_spec(
                    "antmaze",
                    variant,
                )
                env = gym.make(env_id, **env_kwargs)
                try:
                    prompt_vars = formatting.prepare_eval_prompt_vars(
                        meta["prompt_vars"],
                        env,
                    )
                    maze = env.unwrapped.maze
                    self.assertEqual(prompt_vars["maze_map"], maze.maze_map)
                    self.assertEqual(
                        prompt_vars["maze_size_scaling"],
                        maze.maze_size_scaling,
                    )
                    for row, row_values in enumerate(maze.maze_map):
                        for col, value in enumerate(row_values):
                            if value == 1:
                                continue
                            xy = maze.cell_rowcol_to_xy(np.asarray([row, col]))
                            self.assertEqual(
                                formatting.obs_xy_to_row_col(
                                    float(xy[0]),
                                    float(xy[1]),
                                    prompt_vars["maze_map"],
                                    maze_size_scaling=prompt_vars["maze_size_scaling"],
                                ),
                                (row, col),
                            )
                finally:
                    env.close()

        meta, env_id, env_kwargs = resolve_variant_env_spec("antmaze", "umaze")
        env = gym.make(env_id, **env_kwargs)
        try:
            prompt_vars = formatting.prepare_eval_prompt_vars(meta["prompt_vars"], env)
            maze = env.unwrapped.maze
            current_xy = maze.cell_rowcol_to_xy(np.asarray(meta["eval_reset_cell"]))
            goal_xy = maze.cell_rowcol_to_xy(np.asarray(meta["eval_goal_cell"]))
            obs = {
                "observation": np.zeros(27, dtype=np.float32),
                "achieved_goal": current_xy,
                "desired_goal": goal_xy,
            }

            payload = formatting.format_obs(obs, prompt_vars)

            self.assertEqual(prompt_vars["maze_map"], maze.maze_map)
            self.assertEqual(prompt_vars["maze_map"], meta["prompt_vars"]["maze_map"])
            self.assertIn(
                "Current cell: row 2, column 2. Goal cell: row 4, column 2.",
                payload["location_sensing_en"],
            )
            self.assertEqual(
                payload["wall_sensing_en"],
                "Neighboring cells: up=wall, down=wall, left=wall, right=free.",
            )
        finally:
            env.close()

    def test_action_format_parse_and_validation(self):
        action = np.asarray(
            [-0.1, 0.2, -0.3, 0.4, -0.5, 0.6, -0.7, 0.8],
            dtype=np.float32,
        )
        text = formatting.format_action(action)
        parsed, success = formatting.parse_action(text)

        self.assertEqual(text, "-10,20,-30,40,-50,60,-70,80")
        self.assertTrue(success)
        np.testing.assert_allclose(parsed, action)
        self.assertTrue(formatting.validate_action(parsed))
        self.assertFalse(formatting.validate_action(np.zeros(2, dtype=np.float32)))
        self.assertFalse(formatting.parse_action("1,2,3,4,5,6,7,8,9")[1])

    def test_random_obs_tag_uses_fixed_orders_and_preserves_values(self):
        prompt_vars = ANTMAZE_VARIANTS["umaze"]["prompt_vars"]
        obs = {
            "observation": np.arange(27, dtype=np.float32),
            "achieved_goal": np.asarray([30.0, 31.0], dtype=np.float32),
            "desired_goal": np.asarray([32.0, 33.0], dtype=np.float32),
        }

        normal_payload = formatting.format_obs(obs, prompt_vars)
        randomized_payload = formatting.format_obs(
            obs,
            {**prompt_vars, "random_obs_tag": True},
        )
        tag_pattern = r"\b(x|y|gx|gy|z|quat|linear|angular|q|dq)="
        expected_tags = [
            "x",
            "y",
            "gx",
            "gy",
            "z",
            "quat",
            "linear",
            "angular",
            "q",
            "dq",
        ]
        normal_tags = re.findall(tag_pattern, normal_payload["obs_text"])
        randomized_tags = re.findall(tag_pattern, randomized_payload["obs_text"])
        group_pattern = r"^  (Position|Goal|Torso|Velocity|Joints|JointVel):"
        normal_groups = re.findall(
            group_pattern,
            normal_payload["obs_text"],
            flags=re.MULTILINE,
        )
        randomized_groups = re.findall(
            group_pattern,
            randomized_payload["obs_text"],
            flags=re.MULTILINE,
        )

        self.assertEqual(normal_tags, expected_tags)
        self.assertCountEqual(randomized_tags, expected_tags)
        self.assertEqual(
            randomized_tags,
            ["z", "dq", "linear", "gx", "quat", "q", "y", "gy", "x", "angular"],
        )
        self.assertTrue(
            all(original != randomized for original, randomized in zip(normal_tags, randomized_tags))
        )
        self.assertEqual(
            normal_groups,
            ["Position", "Goal", "Torso", "Velocity", "Joints", "JointVel"],
        )
        self.assertCountEqual(randomized_groups, normal_groups)
        self.assertEqual(
            randomized_groups,
            ["Torso", "Velocity", "JointVel", "Joints", "Goal", "Position"],
        )
        self.assertTrue(
            all(
                original != randomized
                for original, randomized in zip(normal_groups, randomized_groups)
            )
        )
        self.assertEqual(
            re.sub(
                group_pattern,
                "  GROUP:",
                re.sub(tag_pattern, "TAG=", randomized_payload["obs_text"]),
                flags=re.MULTILINE,
            ),
            re.sub(
                group_pattern,
                "  GROUP:",
                re.sub(tag_pattern, "TAG=", normal_payload["obs_text"]),
                flags=re.MULTILINE,
            ),
        )
        other_randomized_text = formatting.format_obs(
            {
                "observation": np.arange(100, 127, dtype=np.float32),
                "achieved_goal": np.asarray([130.0, 131.0], dtype=np.float32),
                "desired_goal": np.asarray([132.0, 133.0], dtype=np.float32),
            },
            {**prompt_vars, "random_obs_tag": True},
        )["obs_text"]
        self.assertEqual(re.findall(tag_pattern, other_randomized_text), randomized_tags)
        self.assertEqual(
            re.findall(group_pattern, other_randomized_text, flags=re.MULTILINE),
            randomized_groups,
        )
        self.assertEqual(
            randomized_payload["obs_text"],
            formatting.format_obs(
                obs,
                {**prompt_vars, "random_obs_tag": True},
            )["obs_text"],
        )
        for key in normal_payload:
            if key != "obs_text":
                self.assertEqual(randomized_payload[key], normal_payload[key])

        template = load_template_map("antmaze")["v2-none-dmap-none"]
        history_payload = formatting.format_history([], prompt_vars)
        normal_prompt = render_template(
            template,
            prompt_vars,
            **normal_payload,
            **history_payload,
        )
        randomized_prompt = render_template(
            template,
            {**prompt_vars, "random_obs_tag": True},
            **randomized_payload,
            **history_payload,
        )
        self.assertEqual(
            normal_prompt.replace(normal_payload["obs_text"], "<OBS_TEXT>"),
            randomized_prompt.replace(randomized_payload["obs_text"], "<OBS_TEXT>"),
        )
        self.assertIn("Observation semantics:", randomized_prompt)

    def test_all_prompts_render(self):
        prompt_vars = ANTMAZE_VARIANTS["medium-diverse"]["prompt_vars"]
        obs = {
            "observation": np.zeros(27, dtype=np.float32),
            "achieved_goal": np.asarray([1.0, 2.0], dtype=np.float32),
            "desired_goal": np.asarray([3.0, 4.0], dtype=np.float32),
        }
        obs_payload = formatting.format_obs(obs, prompt_vars)
        history_payload = formatting.format_history([], prompt_vars)

        for key in (
            "location_sensing_en",
            "location_sensing_zh",
            "wall_sensing_en",
            "wall_sensing_zh",
            "dmap",
        ):
            self.assertIn(key, obs_payload)

        for name, template in load_template_map("antmaze").items():
            with self.subTest(template=name):
                rendered = render_template(
                    template,
                    prompt_vars,
                    **obs_payload,
                    **history_payload,
                )
                if name in {"dmap-minimal", "dmap-act-desc", "dmap-obs-desc"}:
                    self.assertIn("Move the ant torso to the target xy position", rendered)
                    self.assertIn(obs_payload["dmap"], rendered)
                else:
                    self.assertIn("Ant quadruped", rendered)
                self.assertIn("Position:", rendered)
                self.assertIn("Goal:", rendered)
                self.assertIn("Torso:", rendered)

                expects_location = (
                    name == "0"
                    or "full_sensing" in name
                    or "loca_sensing" in name
                    or "-map-" in name
                )
                expects_wall = (
                    name == "0"
                    or "full_sensing" in name
                    or "wall_sensing" in name
                    or name.endswith("-wall")
                )
                self.assertEqual("Location sensing:" in rendered, expects_location)
                self.assertEqual("Current cell:" in rendered, expects_location)
                self.assertEqual("Wall sensing:" in rendered, expects_wall)
                self.assertEqual("Neighboring cells:" in rendered, expects_wall)
                if name.startswith("v2-none-dmap-"):
                    self.assertIn("C = current", rendered)
                    self.assertIn("G = goal", rendered)
                    self.assertIn("S = current and goal", rendered)
                    self.assertIn(obs_payload["dmap"], rendered)
                    self.assertNotIn("Location sensing:", rendered)
                    self.assertNotIn("Current cell:", rendered)

        template_names = set(load_template_map("antmaze"))
        self.assertIn("v2-none-dmap-none", template_names)
        self.assertIn("v2-none-dmap-wall", template_names)

    def test_bin_and_parallel_prompt_families_have_four_sensing_variants(self):
        names = set(load_template_map("antmaze"))
        self.assertEqual(
            {name for name in names if name.startswith("bin_")},
            {
                "bin_full_sensing",
                "bin_loca_sensing",
                "bin_wall_sensing",
                "bin_no_sensing",
            },
        )
        self.assertEqual(
            {name for name in names if name.startswith("parallel_")},
            {
                "parallel_full_sensing",
                "parallel_loca_sensing",
                "parallel_wall_sensing",
                "parallel_no_sensing",
            },
        )
        self.assertNotIn("bin", names)
        self.assertNotIn("parallel", names)

    def test_history_includes_torso_cell(self):
        prompt_vars = ANTMAZE_VARIANTS["umaze"]["prompt_vars"]
        history = formatting.format_history(
            [
                {
                    "steps_ago": 2,
                    "observation": np.asarray([4.0, 4.0], dtype=np.float32),
                    "action_text": "0,0,0,0,0,0,0,0",
                }
            ],
            prompt_vars,
        )

        self.assertIn("torso_xy=(4.0000, 4.0000)", history["history_block_en"])
        self.assertIn("cell=row 2, column 4", history["history_block_en"])

    def test_synthetic_continuous_tokenization_pipeline(self):
        episodes = _fake_episodes()

        def fake_loader(_cls, variant):
            return ANTMAZE_VARIANTS[variant], episodes, [2, 2]

        with tempfile.TemporaryDirectory() as tokenizer_dir:
            tokenizer = _make_test_tokenizer(tokenizer_dir)
            requests = [
                DatasetBuildRequest(
                    variant="umaze",
                    split=split,
                    tokenizer=tokenizer,
                    tokenizer_name_or_path=tokenizer_dir,
                    max_length=1024,
                    num_workers=1,
                    prompt_templete_index=["parallel_full_sensing"],
                    train_data_ratio=0.5,
                    episode_keep_num=2,
                    sampling_seed=0,
                    action_token_mode="parallel_l1",
                    action_dim=8,
                )
                for split in ("train", "val")
            ]
            with mock.patch.object(
                AntMazeDataset,
                "_load_variant_episodes",
                new=classmethod(fake_loader),
            ):
                train_dataset, val_dataset = AntMazeDataset.build_batch(requests)

        self.assertEqual(len(train_dataset), 2)
        self.assertEqual(len(val_dataset), 2)
        for dataset in (train_dataset, val_dataset):
            sample = dataset[0]
            self.assertEqual(tuple(sample["action_values"].shape), (8,))
            self.assertTrue(bool((sample["labels"] == -100).all()))
            self.assertTrue(bool((sample["action_bin_labels"] == -1).all()))

    def test_synthetic_bin_tokenization_marks_eight_action_positions(self):
        episodes = _fake_episodes()

        def fake_loader(_cls, variant):
            return ANTMAZE_VARIANTS[variant], episodes, [2, 2]

        with tempfile.TemporaryDirectory() as tokenizer_dir:
            tokenizer = _make_test_tokenizer(tokenizer_dir)
            requests = [
                DatasetBuildRequest(
                    variant="umaze",
                    split=split,
                    tokenizer=tokenizer,
                    tokenizer_name_or_path=tokenizer_dir,
                    max_length=1024,
                    num_workers=1,
                    prompt_templete_index=["bin_full_sensing"],
                    train_data_ratio=0.5,
                    episode_keep_num=2,
                    sampling_seed=0,
                    action_token_mode="bin",
                    action_num_bins=5,
                    new_token=True,
                    action_dim=8,
                )
                for split in ("train", "val")
            ]
            with mock.patch.object(
                AntMazeDataset,
                "_load_variant_episodes",
                new=classmethod(fake_loader),
            ):
                train_dataset, val_dataset = AntMazeDataset.build_batch(requests)

        for dataset in (train_dataset, val_dataset):
            sample = dataset[0]
            self.assertEqual(int((sample["action_bin_labels"] >= 0).sum()), 8)

    def test_segment_shard_cache_uses_flat_samples_and_metadata(self):
        episodes = _fake_episodes()
        segment = {
            "segment_key": 7,
            "episode_idx": 0,
            "start_t": 1,
            "end_t": 2,
            "episode_len": 2,
            "step_count": 1,
            "sample_count": 1,
            "variant": "umaze",
        }
        payload = {
            "episode_idx": 0,
            "observations": episodes[0].observations,
            "actions": episodes[0].actions,
        }

        with tempfile.TemporaryDirectory() as tokenizer_dir, tempfile.TemporaryDirectory() as cache_dir:
            tokenizer = _make_test_tokenizer(tokenizer_dir)
            request = DatasetBuildRequest(
                variant="umaze",
                split="train",
                tokenizer=tokenizer,
                tokenizer_name_or_path=tokenizer_dir,
                max_length=1024,
                num_workers=1,
                cache_dir=cache_dir,
                dataset_partition_count=2,
                dataset_partition_index=0,
                episode_segments=[segment],
                episode_payloads=[payload],
                partition_plan_hash="plan-test",
                prompt_templete_index=["parallel_full_sensing"],
                action_token_mode="parallel_l1",
                action_dim=8,
            )
            dataset = AntMazeDataset.build_batch([request])[0]

            cache_paths = list(Path(cache_dir).glob("*.pkl"))
            self.assertEqual(len(cache_paths), 1)
            with open(cache_paths[0], "rb") as f:
                cache = pickle.load(f)

        self.assertEqual(len(dataset), 1)
        self.assertIn("samples", cache)
        self.assertNotIn("episodes", cache)
        self.assertEqual(len(cache["samples"]), 1)
        self.assertEqual(cache["metadata"]["episode_segments"], [segment])
        self.assertEqual(cache["metadata"]["partition_plan_hash"], "plan-test")

    def test_antmaze_step_data_callback_omits_duplicate_qpos_qvel_goal(self):
        import local_antmaze_gen

        obs = {
            "observation": np.arange(27, dtype=np.float64),
            "achieved_goal": np.array([1.0, 2.0], dtype=np.float64),
            "desired_goal": np.array([3.0, 4.0], dtype=np.float64),
        }
        callback = local_antmaze_gen.AntMazeStepDataCallback()
        step_data = callback(
            env=None,
            obs=obs,
            info={"success": True, "extra": 1},
            action=np.zeros(8, dtype=np.float32),
            rew=1.0,
            terminated=False,
            truncated=False,
        )
        info_key = "info" if "info" in step_data else "infos"
        self.assertEqual(step_data[info_key], {"success": True})


if __name__ == "__main__":
    unittest.main()
