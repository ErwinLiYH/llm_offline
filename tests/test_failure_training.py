from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from baselines.config import normalize_baseline_config
from baselines.data.loader import select_episode_splits
from baselines.registry import resolve_baseline_selections
from baselines.tests.seed_map_fixture import make_seed_map_corpus
from crossmaze import SeedMapSpec, generate_seed_map, get_env_facts
from data.antmaze.dataset import AntMazeDataset, _apply_antmaze_data_config
from data.base_dataset import DatasetBuildRequest
from data.failure_corpus import layout_hash
from data.failure_mix import failure_report
from data.seed_map_corpus import resolve_seed_map_selection
from estimate_dataset import load_variant_data
from tests.test_antmaze_support import _make_test_tokenizer
from tests.test_failure_data import episode, make_corpus


class FailureTrainingTest(unittest.TestCase):
    def test_seed_split_only_extends_train_maps_with_identical_ids_across_backends(self):
        spec = SeedMapSpec(size_mode="fixed", fixed_rows=7, fixed_cols=7)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base = make_seed_map_corpus(root / "base", env_family="pointmaze", seed_map_spec=spec)
            section = {"enabled": True, "dataset_path": str(base), "seed_count": 2, "seed_ranges": [[1, 3]],
                       "trajectories_per_seed": 2, "split_unit": "seed", "selection_seed": 7}
            selection = resolve_seed_map_selection(section, env_family="pointmaze")
            config = {"env_family": "pointmaze", "seed_map_train": section, "train_data_ratio": .5,
                      "prompt_templete_index": ["0"]}
            original = load_variant_data(config, [selection.source_tag])[0]
            seed = original.episodes[original.train_indices[0]].seed_map_metadata["map_seed"]
            failure_key = f"seed-map-{seed}"
            make_corpus(root / "fails", "pointmaze", "path_failure",
                        {failure_key: layout_hash(generate_seed_map(seed, spec))})
            mix = {"enabled": True, "path_failure": {"dataset_paths": [str(root / "fails")], "episodes_per_map": 1}}
            for unit in ("seed", "trajectory"):
                # For trajectory splitting both seeds may contribute train data.
                if unit == "trajectory":
                    other = 3 - seed
                    make_corpus(root / "other", "pointmaze", "path_failure",
                                {f"seed-map-{other}": layout_hash(generate_seed_map(other, spec))})
                    mix["path_failure"]["dataset_paths"].append(str(root / "other"))
                section["split_unit"] = unit
                tag = resolve_seed_map_selection(section, env_family="pointmaze").source_tag
                base_split = load_variant_data(config, [tag])[0]
                result = load_variant_data({**config, "failure_data_mix": mix}, [tag])[0]
                baseline = normalize_baseline_config({**{k: v for k, v in config.items() if k != "prompt_templete_index"},
                    "algorithm": "gcbc", "train_mode": "single", "train_variants": ["umaze"],
                    "failure_data_mix": mix, "evaluation": {"enabled": False}})
                resolved = resolve_baseline_selections(baseline)
                splits = select_episode_splits(baseline, resolved.train.selected_variants, resolved.train_reward_types,
                                               seed_map_selection=resolved.seed_map_train)
                reports = result.selection["failure_maps"]
                self.assertEqual(failure_report(reports)["selection_hash"], splits.failure_data_mix["selection_hash"])
                self.assertEqual(base_split.val_indices, result.val_indices)
                self.assertEqual(base_split.val_steps, result.val_steps)
                self.assertEqual(result.train_steps, base_split.train_steps + 7 * len(reports))
                for idx in result.train_indices[len(base_split.train_indices):]:
                    ep = result.episodes[idx]
                    self.assertIn(f"seed-map-{ep.seed_map_metadata['map_seed']}", reports)
                    self.assertEqual(layout_hash(ep.seed_map_prompt_vars["maze_map"]), ep.seed_map_metadata["map_hash"])

    def test_ant_filter_and_windows_through_all_action_modes_and_cache(self):
        variant = "umaze"
        h = layout_hash(get_env_facts("antmaze", variant)["maze_map"])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            tok = _make_test_tokenizer(str(root / "tok"))
            make_corpus(root / "fall", "antmaze", "fall_failure", {variant: h}, length=8, fall=4, count=1)
            mix = {"enabled": True, "fall_failure": {"episodes_per_map": 1, "dataset_paths": [str(root/"fall")],
                                                     "pre_fall_steps": 2, "post_fall_steps": 1}}
            req = DatasetBuildRequest(variant=variant, split="train", tokenizer=tok, tokenizer_name_or_path=str(root/"tok"),
                                      family_data_config={"filter_success": True}, history_num=2, train_data_ratio=.5,
                                      max_length=2048, num_workers=1, cache_dir=str(root/"cache"),
                                      action_token_mode="parallel_l1", action_dim=8, prompt_templete_index=["parallel_full_sensing"])
            def load(variant, family_data_config=None, local_dataset_root=None):
                base = [episode("antmaze", 3, marker=i) for i in range(3)]
                for ep in base[:2]:
                    ep.infos["success"][-1] = True
                base = _apply_antmaze_data_config(base, {"truncate": False, **family_data_config}, variant=variant)
                return {}, base, [len(e.actions) for e in base]
            def build(request):
                return AntMazeDataset.build_batch([request, replace(request, split="val")])
            def plan(request):
                return AntMazeDataset.plan_train_shards([request], partition_count=2)
            with patch.object(AntMazeDataset, "_load_variant_episodes", side_effect=load):
                original, original_val = build(req)
                base_plan = plan(req)
                for disabled in ({"enabled": False}, {"enabled": True, "fall_failure": {"episodes_per_map": 0}}):
                    off = replace(req, failure_data_mix=disabled)
                    self.assertEqual(plan(off)["plan_hash"], base_plan["plan_hash"])
                    self.assertEqual(build(off)[0]._samples, original._samples)
                self.assertEqual(len(list((root/"cache").glob("*.pkl"))), 1)
                mixed_req = replace(req, failure_data_mix=mix)
                shard_plan = plan(mixed_req)
                self.assertNotEqual(shard_plan["plan_hash"], base_plan["plan_hash"])
                self.assertEqual(sum(s["step_count"] for s in shard_plan["shards"]), 6)
                mixed, val = build(mixed_req)
                self.assertEqual(len(mixed), 6)
                self.assertEqual(val._samples, original_val._samples)
                self.assertEqual(mixed._samples[:3], original._samples)
                expected = episode("antmaze", 8, fall=4).actions[3:6]
                np.testing.assert_allclose([r["action_values"] for r in mixed._samples[-3:]], expected)
                failure_prompts = {
                    row["timestep"]: row["prompt"]
                    for path in (root / "cache").glob("*.jsonl")
                    for line in path.read_text().splitlines()
                    if (row := json.loads(line))["episode_idx"] == 2
                }
                self.assertNotIn("## History", failure_prompts[0])
                self.assertIn("1 step(s) ago", failure_prompts[1])
                self.assertNotIn("2 step(s) ago", failure_prompts[1])
                cached, _ = build(mixed_req)
                self.assertEqual(cached._samples, mixed._samples)
                shorter = {**mix, "fall_failure": {**mix["fall_failure"], "pre_fall_steps": 1, "post_fall_steps": 0}}
                self.assertEqual(len(build(replace(req, failure_data_mix=shorter))[0]), 4)
                self.assertEqual(len(list((root/"cache").glob("*.pkl"))), 3)
                moved = root / "same-fall-corpus"
                (root / "fall").rename(moved)
                relocated = {**mix, "fall_failure": {**mix["fall_failure"], "dataset_paths": [str(moved)]}}
                self.assertEqual(plan(replace(req, failure_data_mix=relocated))["plan_hash"], shard_plan["plan_hash"])
                moved.rename(root / "fall")
                for mode in ("text", "bin", "gaussian_bin", "mtp_bin", "simple_mtp_bin", "parallel_gaussian", "parallel_t"):
                    with self.subTest(mode=mode):
                        prompt = ("0" if mode == "text" else "bin_full_sensing" if "bin" in mode else "parallel_full_sensing")
                        request = replace(mixed_req, cache_dir=None, action_token_mode=mode, action_num_bins=5,
                                          new_token=True, prompt_templete_index=[prompt])
                        train, val = build(request)
                        self.assertEqual((len(train), len(val)), (6, 3))
                        batch = AntMazeDataset.collate_fn([train[3], train[5]])
                        self.assertEqual(batch["input_ids"].shape[0], 2)
                        if mode.startswith("parallel"):
                            np.testing.assert_allclose(batch["action_values"][0], expected[0])
                        elif mode in ("mtp_bin", "simple_mtp_bin"):
                            self.assertTrue(batch["action_query_mask"].any())
