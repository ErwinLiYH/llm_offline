from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

import crossmaze
from baselines.config import normalize_baseline_config
from baselines.evaluation import _evaluate_variant_batched, evaluate_rollouts


class _ZeroAntPolicy:
    def predict(self, observations):
        assert observations.shape[1] == 223
        return np.zeros((len(observations), 8), dtype=np.float32)


class ExplicitEvalResetOptionsTest(unittest.TestCase):
    def config(self, reset_options):
        return normalize_baseline_config({
            "algorithm": "td3_bc",
            "env_family": "antmaze",
            "train_variants": ["umaze"],
            "observation": {"include_dynamic_map": True},
            "evaluation": {
                "num_episodes": 2,
                "rollout_batch_size": 2,
                "seed": 0,
                "env_config": {
                    "eval_start_goal_mode": "fix-start-goal",
                    "reset_options": reset_options,
                },
            },
        })

    def test_normalizes_cells_without_mutating_input(self):
        raw = {"reset_cell": (3, 1), "goal_cell": [1, 1]}
        result = self.config(raw)["evaluation"]["env_config"]["reset_options"]
        self.assertEqual(result, {"reset_cell": [3, 1], "goal_cell": [1, 1]})
        self.assertEqual(raw["reset_cell"], (3, 1))

    def test_rejects_invalid_reset_options(self):
        cases = [
            {},
            {"reset_cell": [3, 1]},
            {"reset_cell": [3, 1], "goal_cell": [1, 1], "extra": 0},
            {"reset_cell": [3], "goal_cell": [1, 1]},
            {"reset_cell": [3.0, 1], "goal_cell": [1, 1]},
            {"reset_cell": [True, 1], "goal_cell": [1, 1]},
            {"reset_cell": [-1, 1], "goal_cell": [1, 1]},
            "invalid",
        ]
        for value in cases:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "reset_options"):
                self.config(value)

    def test_explicit_cells_reach_real_env_and_episode_metadata(self):
        config = self.config({"reset_cell": [3, 1], "goal_cell": [1, 1]})
        original_make = crossmaze.make

        def make_short_env(env_family, variant, *, mode, config):
            config = dict(config)
            config["env_kwargs"] = {
                **config.get("env_kwargs", {}), "max_episode_steps": 1,
            }
            return original_make(env_family, variant, mode=mode, config=config)

        with patch("baselines.evaluation.crossmaze.make", side_effect=make_short_env):
            result = evaluate_rollouts(
                _ZeroAntPolicy(),
                env_family="antmaze",
                variants=["umaze"],
                reward_types={"umaze": "sparse"},
                evaluation_config=config["evaluation"],
                observation_config=config["observation"],
            )
        episodes = result["variants"]["umaze"]["episodes"]
        self.assertEqual([episode["seed"] for episode in episodes], [0, 1])
        for episode in episodes:
            self.assertEqual(episode["length"], 1)
            self.assertEqual(episode["start_goal"]["start_cell"], [3, 1])
            self.assertEqual(episode["start_goal"]["goal_cell"], [1, 1])
            self.assertEqual(episode["start_goal"]["sampling_mode"], "fix-start-goal")
        self.assertEqual(
            crossmaze.eval_reset_options("antmaze", "umaze"),
            {"reset_cell": [1, 1], "goal_cell": [3, 1]},
        )

    def test_rejects_override_for_random_or_seed_maps(self):
        config = self.config({"reset_cell": [3, 1], "goal_cell": [1, 1]})
        for mode, seed_map_target in [("random-start-goal", None), ("fix-start-goal", {})]:
            evaluation = config["evaluation"]
            evaluation["env_config"]["eval_start_goal_mode"] = mode
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "registered fix-start-goal"):
                _evaluate_variant_batched(
                    _ZeroAntPolicy(), env_family="antmaze", variant="umaze",
                    reward_type="sparse", evaluation_config=evaluation,
                    observation_config=config["observation"], goal_conditioned=False,
                    seed_map_target=seed_map_target,
                )


if __name__ == "__main__":
    unittest.main()
