import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import h5py
import numpy as np

from data.failure_corpus import (
    CLASSIFIER_VERSION,
    DATA_FILE,
    SCHEMA_VERSION,
    layout_hash,
    open_writer,
    read_corpus_index,
    read_episode,
)
from data.seed_map_corpus import (
    append_minari_shard_to_seed_map_corpus,
    create_seed_map_corpus,
)
from utils.hdf5_compression import (
    HDF5_COMPRESSION,
    HDF5_COMPRESSION_OPTS,
    HDF5_SHUFFLE,
    create_compressed_dataset,
    repack_hdf5_lossless,
)


def _assert_all_array_datasets_compressed(h5_path: Path) -> int:
    checked = 0
    with h5py.File(h5_path, "r") as handle:
        def _visit(name, obj):
            nonlocal checked
            if isinstance(obj, h5py.Dataset) and obj.ndim > 0 and obj.size > 0 and obj.dtype.kind != "O":
                checked += 1
                assert obj.compression == HDF5_COMPRESSION, f"{name}: compression={obj.compression}"
                assert obj.compression_opts == HDF5_COMPRESSION_OPTS, f"{name}: opts={obj.compression_opts}"
                assert bool(obj.shuffle) is HDF5_SHUFFLE, f"{name}: shuffle={obj.shuffle}"
                assert obj.chunks == obj.shape, f"{name}: chunks={obj.chunks} != {obj.shape}"

        handle.visititems(_visit)
    return checked


class Hdf5CompressionTest(unittest.TestCase):
    def test_repack_hdf5_lossless_preserves_data_attrs_and_updates_metadata_size(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / "data"
            data_dir.mkdir()
            h5_path = data_dir / "main_data.hdf5"
            obs = np.linspace(-1.0, 1.0, 200 * 4, dtype=np.float64).reshape(200, 4)
            actions = np.zeros((199, 2), dtype=np.float32)
            flags = np.zeros((199,), dtype=bool)
            with h5py.File(h5_path, "w") as f:
                f.attrs["root_tag"] = "v1"
                ep = f.create_group("episode_0")
                ep.attrs["id"] = 0
                obs_group = ep.create_group("observations")
                ds_obs = obs_group.create_dataset("observation", data=obs, chunks=True)
                ds_obs.attrs["unit"] = "m"
                ep.create_dataset("actions", data=actions, chunks=True)
                ep.create_dataset("terminations", data=flags)
            meta_path = data_dir / "metadata.json"
            meta_path.write_text(json.dumps({"dataset_size": 999.9}), encoding="utf-8")

            old_bytes, new_bytes = repack_hdf5_lossless(h5_path, verify=True)

            self.assertGreater(old_bytes, 0)
            self.assertLess(new_bytes, old_bytes)
            self.assertEqual(_assert_all_array_datasets_compressed(h5_path), 3)
            with h5py.File(h5_path, "r") as f:
                self.assertEqual(f.attrs["root_tag"], "v1")
                self.assertEqual(int(f["episode_0"].attrs["id"]), 0)
                self.assertEqual(f["episode_0/observations/observation"].attrs["unit"], "m")
                np.testing.assert_array_equal(f["episode_0/observations/observation"][()], obs)
                np.testing.assert_array_equal(f["episode_0/actions"][()], actions)
                np.testing.assert_array_equal(f["episode_0/terminations"][()], flags)
            updated_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertNotEqual(updated_meta["dataset_size"], 999.9)

    def test_create_compressed_dataset_handles_scalars(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            h5_path = Path(tmpdir) / "scalar.hdf5"
            with h5py.File(h5_path, "w") as f:
                ds = create_compressed_dataset(f, "scalar_val", np.int64(7))
                self.assertEqual(int(ds[()]), 7)
                self.assertIsNone(ds.compression)

    def test_failure_writer_writes_compressed_hdf5_and_passes_integrity_check(self):
        maze = [[1, 1, 1], [1, 0, 1], [1, 1, 1]]
        contract = {
            "schema_version": SCHEMA_VERSION,
            "classifier_version": CLASSIFIER_VERSION,
            "source_kind": "failure",
            "env_family": "pointmaze",
            "kind": "path_failure",
            "dimensions": [4, 2],
            "episodes_per_map": 1,
            "maps": {
                "open": {
                    "variant": "open",
                    "map_hash": layout_hash(maze),
                    "reward_type": "sparse",
                    "env_id": "PointMaze_Open-v3",
                }
            },
            "collection": {"max_episode_steps": 4},
        }
        episode = SimpleNamespace(
            observations={
                "observation": np.zeros((5, 4), dtype=np.float64),
                "achieved_goal": np.zeros((5, 2), dtype=np.float64),
                "desired_goal": np.ones((5, 2), dtype=np.float64),
            },
            actions=np.zeros((4, 2), dtype=np.float32),
            rewards=np.zeros((4,), dtype=np.float64),
            terminations=np.zeros((4,), dtype=bool),
            truncations=np.array([False, False, False, True], dtype=bool),
            infos={"success": np.zeros((5,), dtype=bool)},
        )
        attempt = {
            "map_key": "open",
            "attempt": 0,
            "seed": 123,
            "outcome": "path_failure",
            "first_fall": None,
            "steps": 4,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "corpus"
            with open_writer(root, contract) as writer:
                writer.commit(attempt, episode)
                writer.finish()

            manifest, records = read_corpus_index(root)
            self.assertEqual(manifest["total_episodes"], 1)
            with h5py.File(root / DATA_FILE, "r") as handle:
                loaded = read_episode(handle, records[0], "pointmaze", horizon=4)
            np.testing.assert_array_equal(loaded.observations["observation"], episode.observations["observation"])
            self.assertEqual(_assert_all_array_datasets_compressed(root / DATA_FILE), 8)

    def test_seed_map_append_writes_compressed_hdf5(self):
        maze = [
            [1, 1, 1, 1, 1],
            [1, 0, 0, 0, 1],
            [1, 0, 1, 0, 1],
            [1, 0, 0, 0, 1],
            [1, 1, 1, 1, 1],
        ]
        spec = {"version": "v1", "size_mode": "fixed", "fixed_rows": 5, "fixed_cols": 5}
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            shard_root = tmp / "shard"
            (shard_root / "data").mkdir(parents=True)
            with h5py.File(shard_root / "data" / "main_data.hdf5", "w") as src:
                ep = src.create_group("episode_0")
                ep.attrs["id"] = 0
                obs = ep.create_group("observations")
                obs.create_dataset("observation", data=np.zeros((4, 4), dtype=np.float64), chunks=True)
                obs.create_dataset("achieved_goal", data=np.zeros((4, 2), dtype=np.float64), chunks=True)
                obs.create_dataset("desired_goal", data=np.ones((4, 2), dtype=np.float64), chunks=True)
                ep.create_dataset("actions", data=np.zeros((3, 2), dtype=np.float32), chunks=True)
                ep.create_dataset("rewards", data=np.zeros((3,), dtype=np.float64), chunks=True)
                ep.create_dataset("terminations", data=np.zeros((3,), dtype=bool), chunks=True)
                ep.create_dataset("truncations", data=np.array([False, False, True], dtype=bool), chunks=True)
                infos = ep.create_group("infos")
                infos.create_dataset("success", data=np.zeros((4,), dtype=bool), chunks=True)

            corpus_root = tmp / "1-2-1"
            create_seed_map_corpus(
                corpus_root,
                env_family="pointmaze",
                reward_type="sparse",
                seed_start=1,
                seed_end=2,
                trajectories_per_seed=1,
                seed_map_spec=spec,
            )
            append_minari_shard_to_seed_map_corpus(
                corpus_root,
                shard_dataset_path=shard_root,
                map_seed=1,
                maze_map=maze,
                trajectory_start_index=0,
                trajectory_count=1,
            )
            h5_path = corpus_root / "data" / "main_data.hdf5"
            self.assertEqual(_assert_all_array_datasets_compressed(h5_path), 8)
            with h5py.File(h5_path, "r") as handle:
                self.assertEqual(int(handle["episode_0"].attrs["seed_map.map_seed"]), 1)
                self.assertEqual(int(handle["episode_0"].attrs["id"]), 0)

    def test_publish_merged_dataset_compresses_fixed_generators(self):
        import local_antmaze_gen
        import local_pointmaze_gen

        for module in (local_pointmaze_gen, local_antmaze_gen):
            with self.subTest(module=module.__name__):
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp = Path(tmpdir)
                    merged = tmp / "merged"
                    final = tmp / "final"
                    (merged / "data").mkdir(parents=True)
                    with h5py.File(merged / "data" / "main_data.hdf5", "w") as f:
                        ep = f.create_group("episode_0")
                        ep.create_dataset("actions", data=np.zeros((10, 2), dtype=np.float32), chunks=True)
                    (merged / "data" / "metadata.json").write_text(
                        json.dumps({"dataset_size": 123.4}),
                        encoding="utf-8",
                    )

                    # New publish path
                    module._publish_merged_dataset(merged, final)
                    self.assertEqual(_assert_all_array_datasets_compressed(final / "data" / "main_data.hdf5"), 1)

                    # Append publish path: simulate Minari appending an uncompressed dataset
                    def _fake_merge(_src, dst):
                        with h5py.File(dst / "data" / "main_data.hdf5", "a") as f:
                            ep1 = f.create_group("episode_1")
                            ep1.create_dataset("actions", data=np.ones((10, 2), dtype=np.float32), chunks=True)

                    with mock.patch.object(module, "_merge_minari_dataset", side_effect=_fake_merge):
                        module._publish_merged_dataset(merged, final)
                    self.assertEqual(_assert_all_array_datasets_compressed(final / "data" / "main_data.hdf5"), 2)


if __name__ == "__main__":
    unittest.main()
