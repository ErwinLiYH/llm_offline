"""Independent OGBench adapter using the repository's unchanged GCRL agents/sampler."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import time

import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np
import yaml

from baselines.gcrl.agents import create_agent
from baselines.gcrl.data import GCRLDataset, GCRLEpisode
from baselines.gcrl.runner import runtime_versions

UPSTREAM_COMMIT = "1d4140997f60c52c6fb0702ec100dc988b18c548"
DATASET_ID = "antmaze-medium-navigate-v0"
TASKS = [((1, 1), (6, 6)), ((6, 1), (1, 6)), ((5, 3), (4, 2)),
         ((6, 5), (6, 1)), ((2, 6), (1, 1))]
ALGORITHMS = ("crl", "hiql", "qrl", "gcbc")


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def append_json(path: Path, value) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")


def load_episodes(path: Path) -> tuple[list[GCRLEpisode], dict]:
    """Preserve raw NPZ episode boundaries; discard only the unpaired final action."""
    with np.load(path, allow_pickle=False) as raw:
        states = np.asarray(raw["observations"], dtype=np.float32)
        actions = np.asarray(raw["actions"], dtype=np.float32)
        terminals = np.asarray(raw["terminals"])
    count = len(states)
    if count == 0 or states.shape != (count, 29) or actions.shape != (count, 8):
        raise ValueError("Expected nonempty OGBench Ant states [N,29] and actions [N,8]")
    if terminals.shape != (count,) or not np.isin(terminals, [0, 1]).all() or not terminals[-1]:
        raise ValueError("Invalid/incomplete episode boundaries")
    if not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise ValueError("Non-finite dataset")
    if np.any(np.abs(actions) > 1.00001):
        raise ValueError("Dataset actions outside [-1,1]")
    ends = np.flatnonzero(terminals)
    starts = np.r_[0, ends[:-1] + 1]
    lengths = ends - starts
    if np.any(lengths < 1):
        raise ValueError("Each episode needs at least one valid transition")
    episodes = [GCRLEpisode(variant=DATASET_ID, states=states[start:end + 1],
                            actions=actions[start:end]) for start, end in zip(starts, ends)]
    manifest = {
        "path": str(path.resolve()), "sha256": sha256(path), "bytes": path.stat().st_size,
        "episode_count": len(episodes), "raw_state_count": count,
        "transition_count": int(lengths.sum()), "discarded_unpaired_actions": len(episodes),
        "transition_length_min": int(lengths.min()), "transition_length_max": int(lengths.max()),
        "transition_length_mean": float(lengths.mean()),
        "observation_dimension": 29, "goal_dimension": 29, "action_dimension": 8,
    }
    return episodes, manifest


def make_env():
    import ogbench

    env = ogbench.make_env_and_datasets(DATASET_ID, env_only=True, render_mode=None)
    actual = [(tuple(task["init_ij"]), tuple(task["goal_ij"])) for task in env.unwrapped.task_infos]
    if actual != TASKS or env.spec.max_episode_steps != 1000:
        env.close()
        raise ValueError("OGBench task definitions/horizon differ from the pinned protocol")
    return env


def evaluate(agent, *, episodes_per_task: int, base_seed: int, batch_size: int,
             env_factory=make_env) -> dict:
    """Native tasks, goals and success; deterministic batched temperature-zero actions."""
    if min(episodes_per_task, batch_size) < 1:
        raise ValueError("Evaluation episode and batch counts must be positive")
    numpy_state, python_state = np.random.get_state(), random.getstate()
    tasks = {}
    envs = []
    width = min(batch_size, episodes_per_task)
    try:
        envs = []
        for _ in range(width):
            envs.append(env_factory())
        for task_id, (start_cell, goal_cell) in enumerate(TASKS, 1):
            records = []
            for start in range(0, episodes_per_task, width):
                count = min(width, episodes_per_task - start)
                states = np.zeros((width, 29), dtype=np.float32)
                goals = np.zeros_like(states)
                active = np.zeros(width, dtype=bool)
                slots = []
                for slot in range(count):
                    index = start + slot
                    seed = base_seed + (task_id - 1) * 10000 + index
                    # Native reset uses global NumPy for xy noise and action_space
                    # for the five stabilization actions used to construct info['goal'].
                    np.random.seed(seed)
                    random.seed(seed)
                    env = envs[slot]
                    env.action_space.seed(seed)
                    observation, info = env.reset(seed=seed, options={"task_id": task_id})
                    goal = np.asarray(info["goal"], dtype=np.float32)
                    observation = np.asarray(observation, dtype=np.float32)
                    if goal.shape != (29,) or observation.shape != (29,):
                        raise ValueError("Expected full 29D native observation and goal")
                    if not np.isfinite(observation).all() or not np.isfinite(goal).all():
                        raise ValueError("Non-finite reset state/goal")
                    states[slot], goals[slot], active[slot] = observation, goal, True
                    slots.append({"episode_index": index, "seed": seed, "success": False,
                                  "length": 0, "return": 0.0, "first_success_step": None,
                                  "initial_state": observation.tolist(), "goal_state": goal.tolist(),
                                  "start_cell": list(start_cell), "goal_cell": list(goal_cell)})
                while active.any():
                    actions = np.asarray(jax.device_get(agent.predict_actions(
                        jnp.asarray(states), jnp.asarray(goals))), dtype=np.float32)
                    if actions.shape != (width, 8) or not np.isfinite(actions).all():
                        raise ValueError("Invalid policy actions")
                    actions = np.clip(actions, -1.0, 1.0)
                    for slot in np.flatnonzero(active):
                        observation, reward, terminated, truncated, info = envs[slot].step(actions[slot])
                        states[slot] = observation
                        if not np.isfinite(states[slot]).all():
                            raise ValueError("Non-finite rollout observation")
                        record = slots[slot]
                        record["length"] += 1
                        record["return"] += float(reward)
                        success = bool(info["success"])
                        if success and record["first_success_step"] is None:
                            record["first_success_step"] = record["length"]
                        record["success"] |= success
                        if terminated or truncated:
                            active[slot] = False
                            record.update(terminated=bool(terminated), truncated=bool(truncated),
                                          final_xy=states[slot, :2].tolist(),
                                          final_goal_distance=float(np.linalg.norm(
                                              states[slot, :2] - goals[slot, :2])))
                        elif record["length"] >= 1000:
                            raise RuntimeError("Native environment failed to enforce its horizon")
                records.extend(slots)
            successes = sum(record["success"] for record in records)
            success_steps = [r["first_success_step"] for r in records if r["success"]]
            tasks[f"task{task_id}"] = {
                "num_episodes": len(records), "successful_episode_count": successes,
                "success_rate": successes / len(records),
                "first_success_step_mean": float(np.mean(success_steps)) if success_steps else None,
                "length_mean": float(np.mean([r["length"] for r in records])), "episodes": records,
            }
    finally:
        for env in envs:
            env.close()
        np.random.set_state(numpy_state)
        random.setstate(python_state)
    return {"tasks": tasks, "aggregate": {
        "success_rate": float(np.mean([task["success_rate"] for task in tasks.values()])),
        "num_episodes": episodes_per_task * len(TASKS),
        "successful_episode_count": sum(t["successful_episode_count"] for t in tasks.values()),
    }}


def package_versions() -> dict:
    versions = runtime_versions()
    for name, expected in [("ogbench", "1.2.1"), ("dm_control", "1.0.34")]:
        versions[name] = importlib.metadata.version(name)
        if versions[name] != expected:
            raise ValueError(f"Expected {name}=={expected}, found {versions[name]}")
    direct = json.loads(importlib.metadata.distribution("ogbench").read_text("direct_url.json") or "{}")
    if UPSTREAM_COMMIT not in direct.get("url", ""):
        raise ValueError("Install OGBench from the pinned commit URL, not an unpinned release")
    versions["ogbench_direct_url"] = direct
    return versions


def validate_config(config: dict) -> dict:
    required = {"algorithm", "agent_config", "dataset_dir", "output_dir", "seed", "device",
                "n_steps", "log_interval", "eval_interval", "evaluation", "upstream_commit"}
    if set(config) != required:
        raise ValueError(f"Config keys mismatch: missing={required-set(config)}, extra={set(config)-required}")
    if config["algorithm"] not in ALGORITHMS or config["upstream_commit"] != UPSTREAM_COMMIT:
        raise ValueError("Unsupported algorithm/upstream commit")
    for name in ("n_steps", "log_interval", "eval_interval"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if config["n_steps"] % config["eval_interval"] or config["eval_interval"] % config["log_interval"]:
        raise ValueError("Use complete log/evaluation intervals")
    if config["agent_config"].get("normalize_observations") is not False:
        raise ValueError("This native-state protocol requires normalize_observations=false")
    evaluation = config["evaluation"]
    if set(evaluation) != {"episodes_per_task", "seed", "batch_size"}:
        raise ValueError("Unknown evaluation settings")
    for name in ("episodes_per_task", "batch_size"):
        if type(evaluation[name]) is not int or evaluation[name] < 1:
            raise ValueError(f"evaluation.{name} must be positive")
    for seed in (config["seed"], evaluation["seed"]):
        if type(seed) is not int or not 0 <= seed < 2**32 - 50000:
            raise ValueError("Invalid seed")
    if config["device"] not in {"cpu", "gpu"}:
        raise ValueError("device must be cpu or gpu")
    return config


def scalar_metrics(values) -> dict:
    result = {key: float(value) for key, value in jax.device_get(values).items()}
    if not all(np.isfinite(value) for value in result.values()):
        raise FloatingPointError(f"Non-finite metrics: {result}")
    return result


def save_checkpoint(path: Path, agent, metadata: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = flax.serialization.to_bytes(agent)
    temporary.write_bytes(payload)
    temporary.replace(path)
    write_json(path.with_suffix(".metadata.json"), {
        **metadata, "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload),
        "contains_optimizer_state": True, "resume_supported": False,
    })


def train(config: dict) -> None:
    config = validate_config(config)
    versions = package_versions()
    directory = Path(config["output_dir"]).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "checkpoints").mkdir()
    (directory / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    write_json(directory / "runtime_versions.json", versions)
    status_path = directory / "status.json"
    write_json(status_path, {"status": "loading_data", "step": 0})
    manifest = {"dataset_id": DATASET_ID, "goal_semantics": "native_full_observation_29d",
                "normalize_observations": False, "use_maps": False, "upstream_commit": UPSTREAM_COMMIT}
    datasets = {}
    for split, suffix, expected_count in [("train", "", 1000), ("validation", "-val", 100)]:
        path = Path(config["dataset_dir"]).expanduser() / f"{DATASET_ID}{suffix}.npz"
        episodes, record = load_episodes(path)
        if record["episode_count"] != expected_count or not (
                record["transition_length_min"] == record["transition_length_max"] == 1000):
            raise ValueError(f"Unexpected official {split} dataset statistics: {record}")
        datasets[split] = GCRLDataset(episodes, seed=config["seed"] + (split == "validation"))
        manifest[split] = record
        del episodes
    write_json(directory / "dataset_manifest.json", manifest)
    device = jax.devices(config["device"])[0]
    settings = {**config["agent_config"], "hidden_dims": tuple(config["agent_config"]["hidden_dims"])}
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    def batch(split):
        return {key: jnp.asarray(value) for key, value in datasets[split].sample(
            settings["batch_size"], algorithm=config["algorithm"], config=settings).items()}
    with jax.default_device(device):
        agent = create_agent(config["algorithm"], seed=config["seed"],
                             example_observations=jnp.zeros((1, 29)), example_goals=jnp.zeros((1, 29)),
                             example_actions=jnp.zeros((1, 8)), config=settings)
        write_json(directory / "model_metadata.json", {
            "parameter_count": sum(int(x.size) for x in jax.tree_util.tree_leaves(agent.network.params)),
            "device": str(device), "agent_implementation": "baselines.gcrl.agents",
            "sampler_implementation": "baselines.gcrl.data.GCRLDataset",
            "goal_semantics": "native_full_observation_29d", "state_dim": 29, "goal_dim": 29,
            "action_dim": 8, "agent_config": settings,
        })
        began = last_log = time.monotonic()
        best_rate, best_steps = -1.0, []
        for step in range(1, config["n_steps"] + 1):
            agent, info = agent.update(batch("train"))
            if step % config["log_interval"] == 0:
                metrics = scalar_metrics(info)
                vb = batch("validation")
                if config["algorithm"] == "crl":
                    loss, vinfo = agent.total_loss(vb, agent.network.params, agent.rng)
                else:
                    loss, vinfo = agent.total_loss(vb, agent.network.params)
                validation = scalar_metrics({"total_loss": loss, **vinfo})
                now = time.monotonic()
                record = {"step": step, "metrics": metrics, "validation": validation,
                          "metric_sampling": "last_minibatch_at_log_interval_not_window_mean",
                          "updates_per_second": config["log_interval"] / (now - last_log),
                          "elapsed_seconds": now - began}
                append_json(directory / "training.jsonl", record)
                write_json(status_path, {"status": "training", **record})
                print(f"[{config['algorithm']}] step={step} speed={record['updates_per_second']:.1f}/s", flush=True)
                last_log = now
            if step % config["eval_interval"] == 0:
                checkpoint = directory / "checkpoints" / f"step_{step}.msgpack"
                save_checkpoint(checkpoint, agent, {
                    "step": step, "algorithm": config["algorithm"], "dataset_id": DATASET_ID,
                    "upstream_commit": UPSTREAM_COMMIT, "agent_config": settings,
                })
                write_json(status_path, {"status": "evaluating", "step": step})
                evaluation = config["evaluation"]
                rollout = evaluate(agent, episodes_per_task=evaluation["episodes_per_task"],
                                   base_seed=evaluation["seed"], batch_size=evaluation["batch_size"])
                record = {"step": step, "rollout": rollout, "validation": validation,
                          "checkpoint": str(checkpoint)}
                append_json(directory / "evaluation.jsonl", record)
                rate = rollout["aggregate"]["success_rate"]
                if rate > best_rate:
                    best_rate, best_steps = rate, [step]
                elif rate == best_rate:
                    best_steps.append(step)
                write_json(directory / "best.json", {"success_rate": best_rate, "steps": best_steps})
                write_json(status_path, {"status": "training", "step": step,
                                        "latest_success_rate": rate, "best_success_rate": best_rate})
                print(f"[{config['algorithm']}] EVAL step={step} success={rate:.2%} best={best_rate:.2%}", flush=True)
                last_log = time.monotonic()
        write_json(directory / "summary.json", {
            "status": "completed", "n_steps": config["n_steps"], "best_success_rate": best_rate,
            "best_steps": best_steps, "elapsed_seconds": time.monotonic() - began,
        })
        write_json(status_path, {"status": "completed", "step": config["n_steps"],
                                "best_success_rate": best_rate})
