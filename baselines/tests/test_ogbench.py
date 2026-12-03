from __future__ import annotations

import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gymnasium as gym
import numpy as np

from baselines.gcrl.data import GCRLDataset
from baselines.gcrl.ogbench import (
    DATASET_ID, TASKS, UPSTREAM_COMMIT, evaluate, load_episodes, make_env,
    package_versions, validate_config,
)


class ZeroPolicy:
    def predict_actions(self, observations, goals):
        return np.zeros((len(observations), 8), dtype=np.float32)


class FakeEnv:
    """Reset consumes the same three RNG families as the native env."""
    closed = 0

    def __init__(self):
        self.action_space = gym.spaces.Box(-1.0, 1.0, (8,))
        self.rng = None

    def reset(self, *, seed, options):
        self.rng = np.random.default_rng(seed)
        self.task = options['task_id']
        self.state = self.rng.normal(size=29).astype(np.float32)
        self.goal = np.zeros(29, dtype=np.float32)
        self.goal[:2] = np.random.uniform(size=2)
        self.goal[2:10] = self.action_space.sample()
        self.steps = 0
        return self.state.copy(), {'goal': self.goal.copy()}

    def step(self, action):
        self.steps += 1
        success = self.task % 2 == 1
        self.state[:2] = self.goal[:2] if success else self.goal[:2] + 5
        return self.state.copy(), float(success), success, self.steps == 3, {'success': success}

    def close(self):
        type(self).closed += 1


class OGBenchAdapterTest(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / 'data.npz'
        self.states = np.zeros((8, 29), dtype=np.float32)
        self.states[:, 0] = [0, 1, 2, 100, 101, 102, 103, 104]
        self.states[:, 1] = [0, 0, 0, 1, 1, 1, 1, 1]
        self.actions = np.zeros((8, 8), dtype=np.float32)
        self.actions[2] = .99  # No successor: must not reach the sampler.
        self.actions[7] = .99
        self.terminals = np.array([0, 0, 1, 0, 0, 0, 0, 1], dtype=bool)
        self.save()

    def save(self):
        np.savez(self.path, observations=self.states, actions=self.actions, terminals=self.terminals)

    def test_preserves_t_plus_one_and_matches_native_regular_loader(self):
        from ogbench.utils import load_dataset
        episodes, manifest = load_episodes(self.path)
        self.assertEqual([e.transition_count for e in episodes], [2, 4])
        self.assertEqual([len(e.states) for e in episodes], [3, 5])
        self.assertEqual(manifest['transition_count'], 6)
        self.assertEqual(manifest['discarded_unpaired_actions'], 2)
        official = load_dataset(str(self.path))
        np.testing.assert_array_equal(np.concatenate([e.states[:-1] for e in episodes]), official['observations'])
        np.testing.assert_array_equal(np.concatenate([e.states[1:] for e in episodes]), official['next_observations'])
        np.testing.assert_array_equal(np.concatenate([e.actions for e in episodes]), official['actions'])

    def test_sampler_never_crosses_boundary(self):
        episodes, _ = load_episodes(self.path)
        dataset = GCRLDataset(episodes, seed=0)
        config = dict(discount=.99, value_p_curgoal=0., value_p_trajgoal=1., value_p_randomgoal=0.,
                      value_geom_sample=True, actor_p_curgoal=0., actor_p_trajgoal=1.,
                      actor_p_randomgoal=0., actor_geom_sample=False, subgoal_steps=25)
        for algorithm in ('crl', 'hiql', 'qrl', 'gcbc'):
            batch = dataset.sample(1024, algorithm=algorithm, config=config)
            np.testing.assert_array_equal(batch['observations'][:, 0] + 1, batch['next_observations'][:, 0])
            np.testing.assert_array_equal(batch['observations'][:, 1], batch['value_goals'][:, 1])
            self.assertTrue(np.all(batch['value_goals'][:, 0] > batch['observations'][:, 0]))
            self.assertTrue(np.all(batch['actions'] == 0))
            self.assertTrue(np.all(batch['masks'] == 1))
            self.assertTrue(np.all(batch['rewards'] == (-1 if algorithm == 'hiql' else 0)))
            if algorithm == 'hiql':
                for key in ('low_actor_goals', 'high_actor_goals', 'high_actor_targets'):
                    np.testing.assert_array_equal(batch[key][:, 1], batch['observations'][:, 1])

    def test_masks_follow_relabelled_goal_not_episode_end(self):
        episodes, _ = load_episodes(self.path)
        config = dict(discount=.99, value_p_curgoal=1., value_p_trajgoal=0., value_p_randomgoal=0.,
                      value_geom_sample=True, actor_p_curgoal=0., actor_p_trajgoal=1.,
                      actor_p_randomgoal=0., actor_geom_sample=False, subgoal_steps=25)
        batch = GCRLDataset(episodes, seed=0).sample(128, algorithm='hiql', config=config)
        self.assertTrue(np.all(batch['masks'] == 0))
        self.assertTrue(np.all(batch['rewards'] == 0))
        np.testing.assert_array_equal(batch['value_goals'], batch['observations'])

    def test_rejects_missing_last_boundary(self):
        self.terminals[-1] = False
        self.save()
        with self.assertRaisesRegex(ValueError, 'boundaries'):
            load_episodes(self.path)

    def test_rejects_nan(self):
        self.states[0, 0] = np.nan
        self.save()
        with self.assertRaisesRegex(ValueError, 'Non-finite'):
            load_episodes(self.path)

    def test_rejects_empty_episode(self):
        self.terminals[0] = True
        self.save()
        with self.assertRaisesRegex(ValueError, 'at least one'):
            load_episodes(self.path)

    def test_evaluation_seeded_batch_independent_and_macro_mean(self):
        np.random.seed(765)
        before = np.random.get_state()
        a = evaluate(ZeroPolicy(), episodes_per_task=3, base_seed=7, batch_size=1, env_factory=FakeEnv)
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        b = evaluate(ZeroPolicy(), episodes_per_task=3, base_seed=7, batch_size=2, env_factory=FakeEnv)
        self.assertEqual(a, b)
        self.assertEqual(a['aggregate']['num_episodes'], 15)
        self.assertEqual(a['aggregate']['successful_episode_count'], 9)
        self.assertAlmostEqual(a['aggregate']['success_rate'], .6)
        self.assertEqual(a['tasks']['task5']['episodes'][2]['seed'], 40009)
        self.assertEqual(a['tasks']['task1']['episodes'][0]['first_success_step'], 1)
        self.assertEqual(a['tasks']['task2']['episodes'][0]['length'], 3)

    def test_native_task_goal_reset_and_success(self):
        package_versions()
        env = make_env()
        try:
            for task_id, (start, goal) in enumerate(TASKS, 1):
                def reset():
                    np.random.seed(task_id)
                    env.action_space.seed(task_id)
                    return env.reset(seed=task_id, options={'task_id': task_id})
                a, info = reset()
                b, info2 = reset()
                np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(info['goal'], info2['goal'])
                self.assertEqual(a.shape, (29,))
                self.assertEqual(info['goal'].shape, (29,))
                self.assertEqual(tuple(env.unwrapped.cur_task_info['init_ij']), start)
                self.assertEqual(tuple(env.unwrapped.cur_task_info['goal_ij']), goal)
                np.testing.assert_allclose(info['goal'][:2], env.unwrapped.cur_goal_xy)
                env.unwrapped.set_xy(env.unwrapped.cur_goal_xy)
                _, reward, terminated, _, result = env.step(np.zeros(8))
                self.assertTrue(result['success'])
                self.assertTrue(terminated)
                self.assertEqual(reward, 1.)
        finally:
            env.close()

    def test_checkpoint_round_trip_preserves_policy_and_optimizer(self):
        import flax.serialization
        import jax.numpy as jnp
        import yaml
        from baselines.gcrl.agents import create_agent
        from baselines.gcrl.ogbench import save_checkpoint, sha256
        import json
        raw = yaml.safe_load(Path('baselines/configs/gcbc.yaml').read_text())
        settings = {**raw['algorithm_config'], 'hidden_dims': (16, 16),
                    'activation': 'gelu', 'layer_norm': False, 'normalize_observations': False}
        states, actions = jnp.ones((2, 29)), jnp.zeros((2, 8))
        agent = create_agent('gcbc', seed=0, example_observations=states,
                             example_goals=states, example_actions=actions, config=settings)
        agent, _ = agent.update({'observations': states, 'actor_goals': states, 'actions': actions})
        path = Path(self.temporary.name) / 'step_1.msgpack'
        save_checkpoint(path, agent, {'step': 1})
        restored = flax.serialization.from_bytes(agent, path.read_bytes())
        np.testing.assert_array_equal(agent.predict_actions(states, states), restored.predict_actions(states, states))
        self.assertEqual(flax.serialization.to_bytes(agent), flax.serialization.to_bytes(restored))
        self.assertEqual(json.loads(path.with_suffix('.metadata.json').read_text())['sha256'], sha256(path))

    def test_evaluation_rejects_invalid_actions_and_closes_envs(self):
        class BadPolicy:
            def predict_actions(self, observations, goals):
                return np.full((len(observations), 8), np.nan)
        before = FakeEnv.closed
        with self.assertRaisesRegex(ValueError, 'Invalid policy'):
            evaluate(BadPolicy(), episodes_per_task=2, base_seed=0, batch_size=2, env_factory=FakeEnv)
        self.assertEqual(FakeEnv.closed - before, 2)

    def test_config_rejects_non_native_normalization(self):
        config = dict(algorithm='gcbc', agent_config={'normalize_observations': False},
                      dataset_dir='unused', output_dir='unused', seed=0, device='cpu', n_steps=10,
                      log_interval=1, eval_interval=10, upstream_commit=UPSTREAM_COMMIT,
                      evaluation={'episodes_per_task': 1, 'seed': 0, 'batch_size': 1})
        self.assertEqual(validate_config(config), config)
        bad = copy.deepcopy(config)
        bad['agent_config']['normalize_observations'] = True
        with self.assertRaises(ValueError):
            validate_config(bad)
        bad = copy.deepcopy(config)
        bad['evaluation']['episodes_per_task'] = 0
        with self.assertRaises(ValueError):
            validate_config(bad)


if __name__ == '__main__':
    unittest.main()
