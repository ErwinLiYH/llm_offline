"""Versioned, immutable corpora of complete failure rollouts.

An attempt is committed to attempts.jsonl only after its episode is closed in
HDF5. A single writer can resume from that journal and publish an index once
every requested map has reached its quota.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import uuid

import h5py
import numpy as np

from crossmaze import get_env_facts
from crossmaze.seed_map import generate_seed_map
from data import wrong_turn
from data.episode_outcomes import _fall_transition_mask, _success_transition_mask
from utils.hdf5_compression import HDF5_LIBVER, create_compressed_dataset

KINDS = ("path_failure", "fall_failure")
DIMENSIONS = {"pointmaze": (4, 2), "antmaze": (27, 8)}
DATA_FILE = Path("data/main_data.hdf5")
SCHEMA_VERSION = 1
CLASSIFIER_VERSION = 1


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def layout_hash(maze_map):
    # Same wall matrix encoding as procedural map hashes, also accepts fixed layouts.
    return digest([[int(cell == 1) for cell in row] for row in maze_map])


def write_atomic(path, data):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def episode_outcome(family, episode, *, horizon, completed_wrong_turn=False):
    """Classify an entire rollout. Never infer success from rewards or reset info."""
    length = len(episode.actions)
    values = np.asarray(episode.infos["success"])
    if values.shape not in ((length,), (length + 1,)) or length < 1:
        raise ValueError("Expected T or T+1 success flags for a nonempty failure rollout")
    first_fall = None
    if family == "antmaze":
        falls = np.flatnonzero(_fall_transition_mask(episode, length))
        if falls.size:
            first_fall = int(falls[0])
    if _success_transition_mask(episode, length).any():
        outcome = "success"
    elif first_fall is not None:
        outcome = "fall_failure"
    elif (length == horizon or (completed_wrong_turn and length <= horizon)) and (
            episode.truncations[-1] and not episode.terminations[-1]):
        outcome = "path_failure"
    else:
        outcome = "other"
    return outcome, first_fall


def _arrays(episode):
    for name in ("observations", "infos"):
        for key, values in sorted(getattr(episode, name).items()):
            yield f"{name}/{key}", np.asarray(values)
    for name in ("actions", "rewards", "terminations", "truncations"):
        yield name, np.asarray(getattr(episode, name))


def trajectory_id(episode):
    """Content identity independent of corpus path, attempt number or worker."""
    h = hashlib.sha256()
    for name, array in _arrays(episode):
        h.update(json_bytes([name, array.dtype.str, array.shape]))
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


def validate_episode(family, episode):
    obs_dim, action_dim = DIMENSIONS[family]
    n = len(episode.actions)
    if n < 1 or episode.actions.shape != (n, action_dim):
        raise ValueError(f"Invalid {family} failure action shape {episode.actions.shape}")
    for key, size in (("observation", obs_dim), ("achieved_goal", 2), ("desired_goal", 2)):
        if episode.observations[key].shape != (n + 1, size):
            raise ValueError(f"Invalid {family} failure observation {key}; expected {(n+1, size)}")
    for key in ("rewards", "terminations", "truncations"):
        if getattr(episode, key).shape != (n,):
            raise ValueError(f"Invalid failure {key}; expected {n} entries")
    term, trunc = episode.terminations, episode.truncations
    if (term & trunc).any() or term[:-1].any() or trunc[:-1].any() or not (term[-1] or trunc[-1]):
        raise ValueError("Invalid end flags in complete failure rollout")
    if any(not np.isfinite(array).all() for _, array in _arrays(episode)):
        raise ValueError("Nonfinite data in failure rollout")
    if (np.abs(episode.actions) > 1.0001).any():
        raise ValueError("Failure action outside [-1, 1]")


class FailureValidator:
    def __init__(self, contract):
        self.contract = contract
        self.new_path = contract["collection"].get("strategy") == wrong_turn.STRATEGY
        self.mazes = {}
        if self.new_path:
            wrong_turn.validate_branch_limit(contract["collection"].get("wrong_branch_cells"))
            if contract["kind"] != "path_failure" or contract["classifier_version"] != wrong_turn.CLASSIFIER_VERSION:
                raise ValueError("Wrong-turn collection requires the version 2 path classifier")

    def outcome(self, episode, record):
        contract = self.contract
        family = contract["env_family"]
        if self.new_path:
            key = record["map_key"]
            if key not in self.mazes:
                spec = contract["maps"][key]
                if "map_seed" in spec:
                    layout = generate_seed_map(spec["map_seed"], spec["seed_map_spec"])
                    scale = get_env_facts(family, "umaze")["maze_size_scaling"]
                else:
                    facts = get_env_facts(family, spec["variant"])
                    layout, scale = facts["maze_map"], facts["maze_size_scaling"]
                if layout_hash(layout) != spec["map_hash"]:
                    raise ValueError(f"Wrong-turn layout mismatch for {key}")
                self.mazes[key] = wrong_turn.WrongTurnMaze(layout, scale)
            self.mazes[key].verify(episode, record["wrong_turn"], contract["collection"]["wrong_branch_cells"], family)
        return episode_outcome(family, episode, horizon=contract["collection"]["max_episode_steps"],
                               completed_wrong_turn=self.new_path)


def read_episode(handle, record, family, horizon=None, *, validator=None):
    group = handle[record["episode_group"]]
    episode = SimpleNamespace(
        **{name: group[name][()] for name in ("actions", "rewards", "terminations", "truncations")},
        **{name: {k: ds[()] for k, ds in group[name].items()} for name in ("observations", "infos")},
    )
    validate_episode(family, episode)
    if validator is None and (horizon is None or "wrong_turn" in record):
        validator = FailureValidator(_read_manifest(Path(handle.filename).parent.parent)["contract"])
    actual = validator.outcome(episode, record) if validator else episode_outcome(family, episode, horizon=horizon)
    if (len(episode.actions) != record["steps"] or trajectory_id(episode) != record["trajectory_id"]
            or actual != (record["kind"], record["first_fall"])):
        raise ValueError(f"Failure episode disagrees with its index: {record['trajectory_id']}")
    return episode


def _read_manifest(root):
    manifest = json.loads((root / "manifest.json").read_text())
    contract = manifest.get("contract", {})
    is_wrong_turn = contract.get("collection", {}).get("strategy") == wrong_turn.STRATEGY
    version = wrong_turn.CLASSIFIER_VERSION if is_wrong_turn else CLASSIFIER_VERSION
    if (contract.get("source_kind") != "failure" or contract.get("schema_version") != SCHEMA_VERSION
            or contract.get("classifier_version") != version):
        raise ValueError(f"Unsupported failure corpus at {root}")
    return manifest


def _episode_targets(contract):
    maps = contract["maps"]
    targets = contract["episodes_per_map"]
    if type(targets) is int:
        targets = dict.fromkeys(maps, targets)
    if not isinstance(targets, dict) or targets.keys() != maps.keys():
        raise ValueError("Failure episode quotas must cover exactly the maps in the contract")
    if any(type(count) is not int or count < 1 for count in targets.values()):
        raise ValueError("Failure episode quotas must be positive integers")
    return targets


def read_corpus_index(root):
    # Verify the index now and each selected trajectory digest when loading its arrays.
    manifest = _read_manifest(root)
    if not manifest["complete"]:
        raise ValueError(f"Incomplete failure corpus: {root}")
    if not (root / DATA_FILE).is_file():
        raise FileNotFoundError(f"Missing failure trajectory data at {root / DATA_FILE}")
    with (root / "index.jsonl").open() as stream:
        records = [json.loads(line) for line in stream]
    contract = manifest["contract"]
    if digest([contract, records]) != manifest["content_hash"]:
        raise ValueError(f"Failure corpus content hash mismatch at {root}")
    counts = Counter(r["map_key"] for r in records)
    if counts != _episode_targets(contract):
        raise ValueError(f"Failure corpus quotas do not match index at {root}")
    for r in records:
        if r["kind"] != contract["kind"] or r["map_hash"] != contract["maps"][r["map_key"]]["map_hash"]:
            raise ValueError(f"Failure corpus map or kind mismatch at {root}")
        if ("wrong_turn" in r) != (contract["collection"].get("strategy") == wrong_turn.STRATEGY):
            raise ValueError(f"Failure corpus wrong-turn metadata mismatch at {root}")
    return manifest, records


class FailureWriter:
    def __init__(self, root, contract, overwrite):
        self.root = root
        self.contract = contract
        self.validator = FailureValidator(contract)
        self.records = []
        self.attempts = Counter()
        self.saved = Counter()
        self.ids = set()
        self.targets = _episode_targets(contract)
        self.map_offsets = {}
        offset = 0
        for key in sorted(self.targets):
            self.map_offsets[key] = offset
            offset += self.targets[key]
        path = root / "manifest.json"
        self.complete = False
        if path.exists():
            manifest = _read_manifest(root)
            previous = manifest["contract"]
            if contract != previous:
                if any(previous[field] != contract[field] for field in ("env_family", "kind", "maps")):
                    raise ValueError(f"Failure dataset identity differs at {root}. Choose another --dataset-root.")
                if not overwrite:
                    raise ValueError(
                        f"Failure collection contract differs at {root}. Choose another --dataset-root "
                        "to keep both collections, or use --overwrite to regenerate this one."
                    )
            if overwrite or manifest.get("resetting"):
                write_atomic(path, json_bytes({"contract": contract, "complete": False, "resetting": True}))
                for name in (DATA_FILE, "index.jsonl", "attempts.jsonl"):
                    (root / name).unlink(missing_ok=True)
                write_atomic(path, json_bytes({"contract": contract, "complete": False}))
            elif manifest["complete"]:
                read_corpus_index(root)
                self.complete = True
                return
        elif any(p.name != ".writer.lock" for p in root.iterdir()):
            raise ValueError(f"Refusing to initialize a nonempty failure corpus directory: {root}")

        if not path.exists():
            write_atomic(path, json_bytes({"contract": contract, "complete": False}))
        (root / DATA_FILE).parent.mkdir(exist_ok=True)
        self.journal = root / "attempts.jsonl"
        self.journal.touch()
        # A torn final JSON line is uncommitted. Ignore any HDF5 group whose
        # journal append did not complete (the deterministic retry replaces it).
        with self.journal.open("rb+") as stream:
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    stream.truncate(stream.tell() - len(line))
                    break
                self._remember(json.loads(line))

    def _remember(self, attempt):
        key = attempt["map_key"]
        if key not in self.contract["maps"] or self.attempts[key] != attempt["attempt"]:
            raise ValueError(f"Invalid attempt journal for {key}")
        self.attempts[key] += 1
        if record := attempt.get("record"):
            identity = (key, record["trajectory_id"])
            if identity in self.ids:
                raise ValueError(f"Duplicate saved failure episode for {key}")
            self.ids.add(identity)
            self.saved[key] += 1
            self.records.append(record)

    def commit(self, attempt, episode):
        key = attempt["map_key"]
        if self.complete or key not in self.map_offsets or attempt["attempt"] != self.attempts[key]:
            raise ValueError(f"Unexpected attempt for {key}: {attempt['attempt']}")
        if self.saved[key] >= self.targets[key]:
            raise ValueError(f"Failure quota already reached for {key}")
        if episode is not None:
            family = self.contract["env_family"]
            validate_episode(family, episode)
            actual = self.validator.outcome(episode, attempt)
            if actual != (self.contract["kind"], attempt["first_fall"]) or attempt["outcome"] != actual[0]:
                raise ValueError(f"Attempt does not qualify for {self.contract['kind']}: {actual}")
            identity = trajectory_id(episode)
            if (key, identity) not in self.ids:
                # A map can reach its quota before a previous map resumes.
                group_name = f"episode_{self.map_offsets[key] + self.saved[key]}"
                with h5py.File(self.root / DATA_FILE, "a", libver=HDF5_LIBVER) as handle:
                    if group_name in handle:  # uncommitted write
                        del handle[group_name]
                    group = handle.create_group(group_name)
                    for name, array in _arrays(episode):
                        create_compressed_dataset(group, name, array)
                attempt["record"] = {
                    "map_key": key, "map_hash": self.contract["maps"][key]["map_hash"],
                    "episode_group": group_name, "trajectory_id": identity,
                    "kind": attempt["outcome"], "first_fall": attempt["first_fall"],
                    "steps": len(episode.actions), "attempt": attempt["attempt"],
                    "seed": attempt["seed"],
                }
                if self.validator.new_path:
                    attempt["record"]["wrong_turn"] = attempt["wrong_turn"]
        with self.journal.open("ab") as stream:
            stream.write(json_bytes(attempt) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        self._remember(attempt)

    def finish(self):
        for key, target in self.targets.items():
            if self.saved[key] != target:
                raise ValueError(f"Not enough {self.contract['kind']} episodes on {key}: {self.saved[key]}")
        self.records.sort(key=lambda r: (r["map_key"], r["attempt"]))
        write_atomic(self.root / "index.jsonl", b"".join(json_bytes(r) + b"\n" for r in self.records))
        write_atomic(self.root / "manifest.json", json_bytes({
            "contract": self.contract, "complete": True, "attempts_per_map": dict(self.attempts),
            "total_episodes": len(self.records), "content_hash": digest([self.contract, self.records]),
        }))
        self.complete = True


@contextmanager
def open_writer(root, contract, *, overwrite=False):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Failure corpus already has an active writer: {root}") from exc
        yield FailureWriter(root, contract, overwrite)
