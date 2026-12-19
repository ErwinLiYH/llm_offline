from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    import jax
    import jax.numpy as jnp
    import numpy as np

    from baselines.data.spatial import spatial_layout
    from baselines.gcrl.agents import create_agent
    from baselines.gcrl.runner import _agent_config, _save_agent, load_gcrl_checkpoint
    from baselines.gcrl.spatial import SpatialConcatEncoder, SpatialEncoder, map_channels
    from baselines.tests.spatial_fixture import spatial_config, spatial_values, spatial_run_config
    _JAX_AVAILABLE = True
except ModuleNotFoundError:
    _JAX_AVAILABLE = False


def _tree_changed(before, after) -> bool:
    return any(
        not np.array_equal(a, b)
        for a, b in zip(jax.tree_util.tree_leaves(before), jax.tree_util.tree_leaves(after))
    )


def _sample_gcrl_batch(algorithm: str, observations, goals, actions) -> dict:
    batch_size = observations.shape[0]
    next_obs = jnp.roll(observations, shift=-1, axis=0)
    if algorithm == "hiql":
        return dict(
            observations=observations,
            next_observations=next_obs,
            value_goals=goals,
            low_actor_goals=goals,
            high_actor_goals=goals,
            high_actor_targets=next_obs,
            actions=actions,
            rewards=jnp.zeros(batch_size),
            masks=jnp.ones(batch_size),
        )
    return dict(
        observations=observations,
        next_observations=next_obs,
        value_goals=goals,
        actor_goals=goals,
        actions=actions,
        rewards=jnp.zeros(batch_size),
        masks=jnp.ones(batch_size),
    )


@unittest.skipUnless(_JAX_AVAILABLE, "requires the llm_offline_gcrl environment")
class GCRLSpatialTest(unittest.TestCase):
    def test_all_gcrl_agents_update_gradient_paths_predict_and_checkpoint(self):
        for algorithm in ("crl", "gcbc", "qrl", "hiql"):
            for family in ("pointmaze", "antmaze"):
                for architecture in ("cnn_map", "transformer_map"):
                    with self.subTest(algorithm=algorithm, family=family, architecture=architecture):
                        config = spatial_config(algorithm, architecture, family)
                        agent_config = _agent_config(config)
                        if algorithm == "crl":
                            agent_config["latent_dim"] = 8
                        elif algorithm == "qrl":
                            agent_config["latent_dim"] = 8
                            agent_config["iqe_dim_per_component"] = 2
                        elif algorithm == "hiql":
                            agent_config["rep_dim"] = 4
                        layout = spatial_layout(family, config["observation"], goal_conditioned=True)
                        observations = jnp.asarray(spatial_values(layout, 4))
                        goals = observations[::-1]
                        actions = jnp.ones((4, 2 if family == "pointmaze" else 8)) * 0.1
                        if algorithm == "crl":
                            channels, valid = map_channels(observations, layout)
                            self.assertFalse(np.asarray(valid[:, -1]).any())
                            self.assertEqual(float(channels[0, 2, 2, 2]), 1)
                            self.assertEqual(float(channels[0, 2, 2, 3]), 1)

                        agent = create_agent(
                            algorithm,
                            seed=1,
                            example_observations=observations[:2],
                            example_goals=goals[:2],
                            example_actions=actions[:2],
                            config=agent_config,
                        )
                        batch = _sample_gcrl_batch(algorithm, observations, goals, actions)
                        updated, info = agent.update(batch)
                        self.assertTrue(all(np.isfinite(np.asarray(x)).all() for x in info.values()))

                        old_params = agent.network.params
                        new_params = updated.network.params

                        if algorithm == "crl":
                            self.assertIn("state_encoder", old_params["modules_critic"])
                            self.assertIn("goal_encoder", old_params["modules_critic"])
                            self.assertTrue(_tree_changed(old_params["modules_critic"]["state_encoder"], new_params["modules_critic"]["state_encoder"]))
                            self.assertTrue(_tree_changed(old_params["modules_critic"]["goal_encoder"], new_params["modules_critic"]["goal_encoder"]))
                            self.assertTrue(_tree_changed(old_params["modules_critic"]["phi"], new_params["modules_critic"]["phi"]))
                            self.assertTrue(_tree_changed(old_params["modules_critic"]["psi"], new_params["modules_critic"]["psi"]))
                            self.assertTrue(_tree_changed(old_params["modules_actor"]["goal_encoder"], new_params["modules_actor"]["goal_encoder"]))
                        elif algorithm == "gcbc":
                            self.assertTrue(_tree_changed(old_params["modules_actor"]["goal_encoder"], new_params["modules_actor"]["goal_encoder"]))
                        elif algorithm == "qrl":
                            self.assertIn("encoder", old_params["modules_value"])
                            self.assertTrue(_tree_changed(old_params["modules_value"]["encoder"], new_params["modules_value"]["encoder"]))
                            self.assertTrue(_tree_changed(old_params["modules_actor"]["goal_encoder"], new_params["modules_actor"]["goal_encoder"]))
                            # Shared Siamese encoder ensures zero self-distance.
                            self_dist = updated.network.select("value")(observations, observations)
                            np.testing.assert_allclose(np.asarray(self_dist), 0.0, atol=1e-5)
                        elif algorithm == "hiql":
                            # Shared goal_rep CNN + independent state CNNs for value, target_value, low_actor + concat CNN for high_actor.
                            self.assertIn("layers_0", old_params["modules_goal_rep"])
                            self.assertIn("state_encoder", old_params["modules_value"]["goal_encoder"])
                            self.assertIn("state_encoder", old_params["modules_target_value"]["goal_encoder"])
                            self.assertIn("state_encoder", old_params["modules_low_actor"]["goal_encoder"])
                            self.assertIn("goal_encoder", old_params["modules_high_actor"])
                            self.assertNotIn("concat_encoder", old_params["modules_value"]["goal_encoder"])
                            self.assertTrue(_tree_changed(old_params["modules_goal_rep"]["layers_0"], new_params["modules_goal_rep"]["layers_0"]))
                            self.assertTrue(_tree_changed(old_params["modules_value"]["goal_encoder"]["state_encoder"], new_params["modules_value"]["goal_encoder"]["state_encoder"]))
                            self.assertTrue(_tree_changed(old_params["modules_target_value"]["goal_encoder"]["state_encoder"], new_params["modules_target_value"]["goal_encoder"]["state_encoder"]))
                            self.assertTrue(_tree_changed(old_params["modules_low_actor"]["goal_encoder"]["state_encoder"], new_params["modules_low_actor"]["goal_encoder"]["state_encoder"]))
                            self.assertTrue(_tree_changed(old_params["modules_high_actor"]["goal_encoder"], new_params["modules_high_actor"]["goal_encoder"]))

                        expected = updated.predict_actions(observations, goals)
                        self.assertEqual(expected.shape, actions.shape)
                        self.assertTrue(np.isfinite(np.asarray(expected)).all())
                        with tempfile.TemporaryDirectory() as directory:
                            path = Path(directory) / "model.msgpack"
                            metadata = {"gcrl_goal_semantics": "full_observation_v1", "network_config": config["network"]}
                            _save_agent(path, updated, metadata)
                            restored = load_gcrl_checkpoint(path, agent, expected=metadata)
                            np.testing.assert_allclose(restored.predict_actions(observations, goals), expected, atol=1e-6)
                        jax.clear_caches()

    def test_qrl_mrn_and_awr_spatial_variants(self):
        config = spatial_config("qrl", "cnn_map", "pointmaze")
        agent_config = _agent_config(config)
        agent_config.update({"quasimetric_type": "mrn", "actor_loss": "awr", "latent_dim": 8})
        layout = spatial_layout("pointmaze", config["observation"], goal_conditioned=True)
        observations = jnp.asarray(spatial_values(layout, 4))
        goals = observations[::-1]
        actions = jnp.ones((4, 2)) * 0.1
        agent = create_agent(
            "qrl",
            seed=2,
            example_observations=observations[:2],
            example_goals=goals[:2],
            example_actions=actions[:2],
            config=agent_config,
        )
        updated, info = agent.update(_sample_gcrl_batch("qrl", observations, goals, actions))
        self.assertTrue(all(np.isfinite(np.asarray(x)).all() for x in info.values()))
        self.assertTrue(_tree_changed(agent.network.params["modules_value"]["encoder"], updated.network.params["modules_value"]["encoder"]))
        self.assertTrue(_tree_changed(agent.network.params["modules_actor"]["goal_encoder"], updated.network.params["modules_actor"]["goal_encoder"]))
        self_dist = updated.network.select("value")(observations, observations)
        np.testing.assert_allclose(np.asarray(self_dist), 0.0, atol=1e-5)
        jax.clear_caches()

    def test_runner_with_corpus_and_live_rollout_all_gcrl_algorithms(self):
        import json
        from baselines.gcrl.data import GCRLNormalizer
        from baselines.gcrl.runner import train_gcrl_baseline
        from baselines.data.spatial import map_indices

        for algorithm in ("crl", "hiql", "qrl", "gcbc"):
            for architecture in ("cnn_map", "transformer_map"):
                with self.subTest(algorithm=algorithm, architecture=architecture), tempfile.TemporaryDirectory() as directory:
                    config = spatial_run_config(directory, algorithm, architecture)
                    run_dir = train_gcrl_baseline(config)
                    summary = json.loads((run_dir / "summary.json").read_text())
                    self.assertTrue(summary["evaluation_history"])
                    normalizer = GCRLNormalizer.from_dict(json.loads((run_dir / "normalizer.json").read_text()))
                    layout = spatial_layout("pointmaze", config["observation"], goal_conditioned=True)
                    values = spatial_values(layout)
                    indices = map_indices(layout)
                    np.testing.assert_array_equal(normalizer.normalize_states(values)[:, indices], values[:, indices])
                    np.testing.assert_array_equal(normalizer.normalize_goals(values)[:, indices], values[:, indices])
                    self.assertTrue((run_dir / "model_metadata.json").exists())
                    jax.clear_caches()

    def test_encoders_use_map_and_numeric_features(self):
        for architecture in ("cnn_map", "transformer_map"):
            with self.subTest(architecture=architecture):
                config = spatial_config("crl", architecture)
                layout = spatial_layout("pointmaze", config["observation"], goal_conditioned=True)
                values = jnp.asarray(spatial_values(layout, 2))
                goals = values[::-1]
                map_cell = layout["maps"][1]["start"] + 3 * layout["shape"][1] + 3

                single = SpatialEncoder(layout, architecture, config["network"]["spatial"])
                s_params = single.init(jax.random.PRNGKey(1), values)
                s_expected = single.apply(s_params, values)
                self.assertFalse(np.allclose(single.apply(s_params, values.at[:, 0].add(5)), s_expected))
                self.assertFalse(np.allclose(single.apply(s_params, values.at[:, map_cell].set(1)), s_expected))

                pair = SpatialConcatEncoder(layout, architecture, config["network"]["spatial"])
                p_params = pair.init(jax.random.PRNGKey(2), values, goals)
                p_expected = pair.apply(p_params, values, goals)
                # Concatenated single-tensor call matches two-argument call identically.
                np.testing.assert_allclose(
                    pair.apply(p_params, jnp.concatenate([values, goals], axis=-1)),
                    p_expected,
                    atol=1e-6,
                )
                self.assertFalse(np.allclose(pair.apply(p_params, values.at[:, 0].add(5), goals), p_expected))
                self.assertFalse(np.allclose(pair.apply(p_params, values.at[:, map_cell].set(1), goals), p_expected))
                self.assertFalse(np.allclose(pair.apply(p_params, values, goals.at[:, 0].add(5)), p_expected))
                self.assertFalse(np.allclose(pair.apply(p_params, values, goals.at[:, map_cell].set(1)), p_expected))


if __name__ == "__main__":
    unittest.main()
