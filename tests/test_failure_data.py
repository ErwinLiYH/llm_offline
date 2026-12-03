import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import h5py
import numpy as np

from crossmaze import eval_env_spec, get_env_facts
from data.failure_corpus import (
    CLASSIFIER_VERSION, DIMENSIONS, SCHEMA_VERSION, DATA_FILE,
    episode_outcome, layout_hash, open_writer, read_corpus_index,
)
from utils.failure_collection import _CollectionWaypointSolver


def episode(family, length, *, fall=None, marker=0):
    obs_dim, act_dim = DIMENSIONS[family]
    position = np.column_stack([np.linspace(-1, 1, length + 1), np.zeros(length + 1)])
    state = np.zeros((length + 1, obs_dim))
    state[:, 0:2] = (0.6, 1.0)
    if fall is not None:
        state[fall + 1, :5] = (0.2, 0, 1, 0, 0)
    # Unique, bounded action targets so a window can be checked step by step.
    actions = np.tile(np.linspace(-.9, .9, length)[:, None], (1, act_dim)) + marker * .0001
    return SimpleNamespace(
        observations={"observation": state, "achieved_goal": position, "desired_goal": np.ones_like(position)},
        infos={"success": np.zeros(length + 1, dtype=bool)},
        actions=actions, rewards=np.linspace(.1, .2, length),
        terminations=np.zeros(length, dtype=bool), truncations=np.arange(length) == length - 1,
    )


def make_corpus(root, family, kind, map_hashes, count=2, length=7, fall=None, env_id=None):
    contract = {
        "source_kind": "failure", "env_family": family, "kind": kind,
        "schema_version": SCHEMA_VERSION, "classifier_version": CLASSIFIER_VERSION,
        "dimensions": list(DIMENSIONS[family]), "episodes_per_map": count,
        "collection": {"max_episode_steps": length},
        "maps": {
            key: {
                "map_hash": h,
                "reward_type": "sparse",
                "env_id": env_id or eval_env_spec(family, "umaze" if key.startswith("seed-map-") else key)[0],
            } for key, h in map_hashes.items()
        },
    }
    with open_writer(root, contract) as writer:
        for key in map_hashes:
            for i in range(count):
                ep = episode(family, length, fall=fall, marker=i)
                writer.commit({"map_key": key, "attempt": i, "seed": i, "outcome": kind, "first_fall": fall}, ep)
        writer.finish()
    return contract


class FailureDataTest(unittest.TestCase):
    def test_distant_waypoints_are_reachable_beyond_q_iteration_horizon(self):
        corridor = {(1, c) for c in range(1, 65)}
        original = Mock()
        solver = _CollectionWaypointSolver(original, corridor, use_q_iteration=True)
        route = solver.generate_path((1, 1), (1, 64))
        self.assertEqual(route, {(1, c): (1, c + 1) for c in range(1, 64)})
        self.assertEqual(solver.generate_path((1, 2), (1, 2)), {})
        original.generate_path.assert_not_called()
        solver.generate_path((1, 1), (1, 51))
        original.generate_path.assert_called_once_with((1, 1), (1, 51))

    def test_classification_uses_complete_rollout_and_post_action_states(self):
        ep = episode("antmaze", 9, fall=3)
        outcome = lambda: episode_outcome("antmaze", ep, horizon=9)
        ep.infos["success"][0] = True
        self.assertEqual(outcome(), ("fall_failure", 3))  # reset info
        for step in (2, 4, 7):
            ep.infos["success"][step] = True
            self.assertEqual(outcome(), ("success", 3))
            ep.infos["success"][step] = False
        ep.infos["success"] = ep.infos["success"][1:]
        self.assertEqual(outcome(), ("fall_failure", 3))
        ep.observations["observation"][4, :5] = (.2, 1, 0, 0, 0)
        self.assertEqual(outcome(), ("path_failure", None))  # low but upright
        ep.observations["observation"][4, 1:5] = 0
        self.assertEqual(outcome(), ("fall_failure", 3))  # invalid quaternion fallback
        point = episode("pointmaze", 9)
        self.assertEqual(episode_outcome("pointmaze", point, horizon=10), ("other", None))
        self.assertEqual(episode_outcome("pointmaze", point, horizon=9), ("path_failure", None))

    def test_resume_partial_attempt_and_writer_exclusion(self):
        h = layout_hash(get_env_facts("pointmaze", "open")["maze_map"])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            contract = make_corpus(root, "pointmaze", "path_failure", {"open": h}, count=2)
            expected = read_corpus_index(root)[0]["content_hash"]
            with open_writer(root, contract, overwrite=True) as writer:
                with self.assertRaisesRegex(ValueError, "active writer"):
                    with open_writer(root, contract):
                        pass
                writer.commit({"map_key": "open", "attempt": 0, "seed": 0, "outcome": "path_failure", "first_fall": None},
                              episode("pointmaze", 7))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                read_corpus_index(root)
            with (root / "attempts.jsonl").open("ab") as stream:
                stream.write(b'{"unfinished":')
            with h5py.File(root / DATA_FILE, "a") as f:
                f.create_group("episode_1")
            with open_writer(root, contract) as writer:
                self.assertEqual(writer.attempts["open"], 1)
                writer.commit({"map_key": "open", "attempt": 1, "seed": 1, "outcome": "path_failure", "first_fall": None},
                              episode("pointmaze", 7, marker=1))
                writer.finish()
            self.assertEqual(read_corpus_index(root)[0]["content_hash"], expected)
            self.assertEqual(len([json.loads(s) for s in (root / "attempts.jsonl").read_text().splitlines()]), 2)

    def test_resumed_maps_have_same_index_as_an_uninterrupted_run(self):
        maps = {key: layout_hash(get_env_facts("pointmaze", key)["maze_map"]) for key in ("open", "umaze")}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            contract = make_corpus(root, "pointmaze", "path_failure", maps)
            original = read_corpus_index(root)
            def commit(writer, key, index):
                writer.commit({"map_key": key, "attempt": index, "seed": index,
                               "outcome": "path_failure", "first_fall": None}, episode("pointmaze", 7, marker=index))
            with open_writer(root, contract, overwrite=True) as writer:
                with self.assertRaisesRegex(ValueError, "Unexpected attempt"):
                    commit(writer, "open", 1)
                commit(writer, "open", 0)
                commit(writer, "umaze", 0)
                commit(writer, "umaze", 1)
            with open_writer(root, contract) as writer:
                commit(writer, "open", 1)
                writer.finish()
            self.assertEqual(read_corpus_index(root), original)

    def test_same_name_checks_recipe_before_resuming_or_overwriting(self):
        map_hash = layout_hash(get_env_facts("pointmaze", "open")["maze_map"])
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "pointmaze-open-path_failure-v0"
            contract = make_corpus(root, "pointmaze", "path_failure", {"open": map_hash})
            original = read_corpus_index(root)
            changed = {**contract, "episodes_per_map": 1}
            with self.assertRaisesRegex(ValueError, "contract differs"):
                with open_writer(root, changed):
                    pass
            with self.assertRaisesRegex(ValueError, "identity differs"):
                with open_writer(root, {**changed, "kind": "fall_failure"}, overwrite=True):
                    pass
            self.assertEqual(read_corpus_index(root), original)
            with open_writer(root, changed, overwrite=True) as writer:
                writer.commit({"map_key": "open", "attempt": 0, "seed": 0,
                               "outcome": "path_failure", "first_fall": None}, episode("pointmaze", 7))
                writer.finish()
            self.assertEqual(read_corpus_index(root)[0]["total_episodes"], 1)
