from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from crossmaze import eval_env_spec, get_env_facts
from data import wrong_turn
from data.failure_corpus import DIMENSIONS, SCHEMA_VERSION, episode_outcome, layout_hash, open_writer
from data.failure_mix import FailureCatalog, normalize_failure_mix


def make_maze(cells):
    layout = np.ones((max(r for r, _ in cells) + 2, max(c for _, c in cells) + 2), int)
    for cell in cells:
        layout[cell] = 0
    return wrong_turn.WrongTurnMaze(layout, scale=1)


def junction_maze():
    corridor = {(3, c) for c in range(1, 12)}
    return make_maze(corridor | {(2, 1), (1, 1), (2, 4), (1, 4), (4, 4), (5, 4)})


def episode_on_route(maze, plan, family):
    def center(cell):
        r, c = cell
        return (c + .5 - maze.shape[1] / 2) * maze.scale, (maze.shape[0] / 2 - r - .5) * maze.scale

    xy = np.array([center(cell) for cell in plan.route])
    n = len(xy) - 1
    state_dim, action_dim = DIMENSIONS[family]
    state = np.zeros((n + 1, state_dim))
    state[:, :2] = (.6, 1.)
    infos = {"success": np.zeros(n + 1, dtype=bool)}
    if family == "antmaze":
        infos["substep_xy"] = np.repeat(xy[1:, None, :], 5, axis=1)
    return SimpleNamespace(
        observations={"observation": state, "achieved_goal": xy,
                      "desired_goal": np.tile(center(plan.reference[-1]), (n + 1, 1))},
        actions=np.zeros((n, action_dim)), rewards=np.zeros(n),
        terminations=np.zeros(n, dtype=bool), truncations=np.arange(n) == n - 1, infos=infos,
    )


class WrongTurnTest(unittest.TestCase):
    def test_uniform_fork_then_uniform_exit(self):
        maze = junction_maze()
        rng = np.random.default_rng(1234)
        counts = Counter()
        for _ in range(2000):
            plan = maze.sample((3, 1), (3, 11), 10, rng)
            counts[plan.fork_index, plan.branch[0]] += 1
            self.assertEqual(len(plan.branch), 2)
            self.assertEqual(plan.record(0, 10)["stop_reason"], "dead_end")
        self.assertEqual(set(counts), {(0, (2, 1)), (3, (2, 4)), (3, (4, 4))})
        self.assertTrue(900 < counts[0, (2, 1)] < 1100)
        for cell in ((2, 4), (4, 4)):
            self.assertTrue(425 < counts[3, cell] < 575)
        plan = maze.sample((1, 1), (3, 11), 1, rng)
        self.assertGreater(plan.fork_index, 0)
        self.assertEqual(len(plan.branch), 1)
        self.assertEqual(plan.record(0, 1)["stop_reason"], "length")
        self.assertEqual(wrong_turn.DEFAULT_BRANCH_CELLS, 10)

    def test_alternative_shortest_exits_guard_and_artificial_dead_ends(self):
        rng = np.random.default_rng(9)
        ring = {(r, c) for r in (1, 3) for c in range(1, 10)} | {(2, 1), (2, 9)}
        self.assertIsNone(make_maze(ring).sample((2, 1), (2, 9), 10, rng))
        corridor = {(3, c) for c in range(1, 11)}
        pocket = make_maze(corridor | {(2, c) for c in range(3, 6)})
        self.assertIsNone(pocket.sample((3, 1), (3, 10), 4, rng))
        self.assertEqual(len(pocket.sample((3, 1), (3, 10), 3, rng).branch), 3)
        guarded = make_maze(corridor | {(2, 9)})
        self.assertIsNone(guarded.sample((3, 1), (3, 10), 1, rng))
        self.assertIsNone(guarded.sample((2, 9), (3, 10), 1, rng))

    def test_trajectory_evidence_including_ant_physics_frames(self):
        maze = junction_maze()
        plan = maze.sample((1, 1), (3, 11), 10, np.random.default_rng(6))
        for family in DIMENSIONS:
            ep = episode_on_route(maze, plan, family)
            record = plan.record(plan.fork_index, 10)
            maze.verify(ep, record, 10, family)
            with self.assertRaisesRegex(ValueError, "final action"):
                maze.verify(ep, {**record, "first_wrong_step": plan.fork_index + 1}, 10, family)
            with self.assertRaisesRegex(ValueError, "true dead end"):
                maze.verify(ep, {**record, "branch": plan.branch[:1]}, 10, family)
            with self.assertRaisesRegex(ValueError, "forbidden"):
                maze.verify(ep, {**record, "branch": (*plan.branch, plan.branch[0])}, 10, family)
            self.assertEqual(episode_outcome(family, ep, horizon=100), ("other", None))
            self.assertEqual(episode_outcome(family, ep, horizon=100, completed_wrong_turn=True),
                             ("path_failure", None))
            if family == "antmaze":
                ep.infos["substep_xy"][-1, 2] = ep.observations["achieved_goal"][plan.fork_index]
                with self.assertRaisesRegex(ValueError, "Actual motion"):
                    maze.verify(ep, record, 10, family)

    def test_version_two_corpus_round_trip_through_training(self):
        family, key = "pointmaze", "local-layoutV2-01"
        facts = get_env_facts(family, key)
        layout = facts["maze_map"]
        maze = wrong_turn.WrongTurnMaze(layout, facts["maze_size_scaling"])
        rng = np.random.default_rng(5)
        plan = next(p for s in sorted(maze.free) for g in sorted(maze.free)
                    if (p := maze.sample(s, g, 2, rng)) is not None)
        ep = episode_on_route(maze, plan, family)
        spec = {"variant": key, "map_hash": layout_hash(layout),
                "env_id": eval_env_spec(family, key)[0], "reward_type": "sparse"}
        contract = {
            "schema_version": SCHEMA_VERSION, "classifier_version": wrong_turn.CLASSIFIER_VERSION,
            "source_kind": "failure", "env_family": family, "kind": "path_failure",
            "collection": {"strategy": wrong_turn.STRATEGY, "wrong_branch_cells": 2, "max_episode_steps": 1000},
            "maps": {key: spec}, "dimensions": list(DIMENSIONS[family]), "episodes_per_map": 1,
        }
        with TemporaryDirectory() as tmp:
            with open_writer(Path(tmp), contract) as writer:
                writer.commit({"map_key": key, "attempt": 0, "seed": 5, "first_fall": None,
                               "outcome": "path_failure", "wrong_turn": plan.record(plan.fork_index, 2)}, ep)
                writer.finish()
            mix = normalize_failure_mix({"enabled": True, "path_failure": {
                "dataset_paths": [tmp], "episodes_per_map": 1}}, family)
            selected, _ = FailureCatalog(family, mix).select(key, spec["map_hash"], "sparse", None, 8)
            np.testing.assert_array_equal(selected[0].observations["achieved_goal"], ep.observations["achieved_goal"])
            np.testing.assert_array_equal(selected[0].truncations, ep.truncations)
