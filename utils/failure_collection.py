"""Dedicated failure collection using the existing maze environments and controllers."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import hashlib
from itertools import repeat
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from crossmaze import get_env_facts
from crossmaze.eval_position import _shortest_path_tree, build_hard_start_goal_pair_space
from crossmaze.reward import reward_typed_dataset_path, tagged_dataset_path
from crossmaze.seed_map import build_seed_map_env_paras, generate_seed_map, stable_seed_map_int
from data import wrong_turn
from data.failure_corpus import (
    CLASSIFIER_VERSION, DIMENSIONS, SCHEMA_VERSION, digest, episode_outcome, layout_hash, open_writer,
)
from utils.datagen_paths import resolve_final_dataset_path
from utils.seed_map_config import resolve_seed_map_generation_path, validate_seed_map_generation_args


def _generation_datasets(args, family):
    """Use one directory per fixed variant, or one aggregate for a procedural seed range."""
    repo_root = Path(__file__).resolve().parents[1]
    if args.use_seed_map:
        spec = validate_seed_map_generation_args(args)
        reward_type = args.reward_type or "sparse"
        path = resolve_seed_map_generation_path(
            args, env_family=family, reward_type=reward_type, repo_root=repo_root,
            spec=spec, failure_kind=args.failure_kind,
        )
        maps = []
        for seed in range(args.seed_map_start, args.seed_map_end):
            layout = generate_seed_map(seed, spec)
            env = build_seed_map_env_paras(
                family, maze_map=layout, reward_type=reward_type,
                max_episode_steps=args.max_episode_steps,
            )
            maps.append((f"seed-map-{seed}", env, {"map_seed": seed, "seed_map_spec": spec.to_dict()}))
        return {path: maps}

    if not args.variants or args.target_episodes is None or args.target_episodes < 1:
        raise ValueError("Fixed-map failure collection requires --variants and positive --target-episodes")
    destinations = {}
    leaf_names = set()
    for key in dict.fromkeys(args.variants):
        facts = get_env_facts(family, key)
        env = dict(facts.get("collection_env_paras") or facts.get("env_paras") or facts.get("env_kwargs") or {})
        env.setdefault("id", facts.get("env_id"))
        env.setdefault("maze_map", facts["maze_map"])
        env["reward_type"] = args.reward_type or facts["reward_type"]
        registered = facts.get("dataset_path") or f"local_datasets/{family}-{key}-v0"
        ordinary = reward_typed_dataset_path(
            repo_root / registered, reward_type=env["reward_type"], default_reward_type=facts["reward_type"]
        )
        tagged = tagged_dataset_path(ordinary, args.failure_kind)
        if tagged in destinations:
            raise ValueError(f"Multiple variants resolve to {tagged.name}. Use separate --dataset-root values.")
        destinations[tagged] = [(key, env, {"variant": key})]
        leaf_names.update((ordinary.name, tagged.name))

    configured = Path(args.dataset_root).expanduser() if args.dataset_root is not None else None
    if configured is not None and configured.name in leaf_names:
        # A command can select several variants and point at one of their exact paths.
        configured = configured.parent
    return {resolve_final_dataset_path(path, configured): maps for path, maps in destinations.items()}


class _CollectionWaypointSolver:
    def __init__(self, solver, free, use_q_iteration):
        self.solver = solver
        self.free = free
        self.use_q_iteration = use_q_iteration

    def generate_path(self, start, goal):
        if start == goal:
            return {}
        if self.use_q_iteration and len(self.free) > 50:
            parents, distances = _shortest_path_tree(goal, self.free)
            if start not in distances:
                raise ValueError(f"No route from {start} to {goal}")
            # Upstream traces QIteration's greedy policy without a step limit.
            # Beyond its 50 Bellman sweeps the start has no goal signal.
            if distances[start] > 50:
                waypoints = {}
                cell = start
                while cell != goal:
                    waypoints[cell] = parents[cell]
                    cell = parents[cell]
                return waypoints
        return self.solver.generate_path(start, goal)


def _capture_ant_frames(ant_env):
    """Run the same MuJoCo integrations as Gym's batched mj_step and retain torso xy at each frame."""
    import mujoco

    positions = np.empty((ant_env.frame_skip, 2))

    def step(ctrl, n_frames):
        if n_frames != len(positions):
            raise ValueError("AntMaze physics frame count changed")
        ant_env.data.ctrl[:] = ctrl
        for xy in positions:
            mujoco.mj_step(ant_env.model, ant_env.data)
            xy[:] = ant_env.data.qpos[:2]
        mujoco.mj_rnePostConstraint(ant_env.model, ant_env.data)

    ant_env._step_mujoco_simulation = step
    return positions


class _WrongTurnFollower:
    def __init__(self, plan, maze, threshold):
        self.plan = plan
        self.route = plan.route
        self.centers = [maze.cell_rowcol_to_xy(np.array(c)) for c in self.route]
        self.threshold = threshold
        self.current = 0
        self.target = 1
        self.first_wrong_step = None

    def waypoint(self, xy):
        if self.current >= self.target and (
                self.current > self.target or np.linalg.norm(xy - self.centers[self.target]) <= self.threshold):
            self.target = self.current + 1
        return self.centers[self.target]

    def observe(self, cells, step):
        for cell in cells:
            cell = tuple(cell)
            if cell == self.route[self.current]:
                continue
            if self.current + 1 == len(self.route) or cell != self.route[self.current + 1]:
                return "off_route"
            self.current += 1
            if self.current == self.plan.fork_index + 1:
                self.first_wrong_step = step
        if self.current == len(self.route) - 1:
            return "complete"
        return None


class _RolloutPolicy:
    def __init__(self, family, env_params, settings):
        params = {**env_params, "reset_target": False, "continuing_task": True}
        self.settings = settings
        self.family = family
        path_failure = settings["kind"] == "path_failure"
        if path_failure:
            if settings.get("strategy") != wrong_turn.STRATEGY:
                raise ValueError("Path failure collection requires the uniform wrong-turn strategy")
            wrong_turn.validate_branch_limit(settings.get("wrong_branch_cells"))
        self.ant_frames = None
        if family == "antmaze":
            import local_antmaze_gen as gen

            params, combined = gen._collection_env_for_mode(params, settings["mode"], settings["diverse_cell_mode"])
            self.env = gen._make_env(params, settings["max_episode_steps"])
            model = gen._load_sac_policy(settings["policy_file"])
            self.local_action = lambda obs, waypoint: model.predict(gen._wrap_maze_obs(obs, waypoint))[0]
            if path_failure:
                self.ant_frames = _capture_ant_frames(self.env.unwrapped.ant_env)
                self.threshold = 0.45
            else:
                self.controller = gen.WaypointController(
                    self.env.unwrapped.maze, model_callback=self.local_action, maze_solver=settings["maze_solver"],
                )
        else:
            import local_pointmaze_gen as gen

            combined = []
            self.env = gen._make_env(params, settings["max_episode_steps"])
            self.local_action = gen._pd_action
            self.threshold = 0.1
        self.maze = self.env.unwrapped.maze
        layout = params["maze_map"]
        self.free = {(r, c) for r, row in enumerate(layout) for c, cell in enumerate(row) if cell != 1}
        self.path_maze = None
        if path_failure:
            self.path_maze = wrong_turn.WrongTurnMaze(layout, self.maze.maze_size_scaling)
        else:
            self.controller.maze_solver = _CollectionWaypointSolver(
                self.controller.maze_solver, self.free, settings["maze_solver"] == "QIteration"
            )
        self.pairs = []
        if settings["hard_sample"]:
            self.pairs, _ = build_hard_start_goal_pair_space(
                layout, combined or sorted(self.free), settings["hard_sample_alpha"], settings["hard_sample_top_n"],
                settings["hard_sample_max_path_len"] or None,
            )
            weights = np.array([p["sample_weight"] for p in self.pairs])
            self.weights = weights / weights.sum()

    def cell(self, position):
        return tuple(int(v) for v in self.maze.cell_xy_to_rowcol(position))

    def run(self, key, index, seed):
        rng = np.random.default_rng(seed)
        np.random.seed(seed)  # Official controllers use the global NumPy generator.
        if self.family == "antmaze":
            import torch

            torch.manual_seed(seed)  # The original SAC policy samples actions.
        options = None
        if self.pairs:
            pair = self.pairs[rng.choice(len(self.pairs), p=self.weights)]
            options = {"reset_cell": np.array(pair["start_cell"]), "goal_cell": np.array(pair["goal_cell"])}
        obs, info = self.env.reset(seed=seed, options=options)
        start = self.cell(obs["achieved_goal"])
        goal = self.cell(obs["desired_goal"])
        _, distances = _shortest_path_tree(start, self.free)
        attempt = {
            "map_key": key, "attempt": index, "seed": seed, "start_cell": start, "goal_cell": goal,
            "shortest_path_cells": distances[goal],
        }
        follower = None
        stage = None
        if self.path_maze is not None:
            limit = self.settings["wrong_branch_cells"]
            plan = self.path_maze.sample(start, goal, limit, rng)
            if plan is None:
                return {**attempt, "outcome": "no_eligible_fork", "steps": 0, "first_fall": None,
                        "travel_cells": 0.0, "travel_cells_to_fall": None}, None
            follower = _WrongTurnFollower(plan, self.maze, self.threshold)
        else:
            self.controller.waypoint_targets = None
            self.controller.global_target_xy = np.full(2, np.inf)
            self.controller.current_control_target_id = start
        states = {k: [np.array(v)] for k, v in obs.items()}
        actions, rewards, terminations, truncations = [], [], [], []
        frames = []
        success = [bool(info["success"])]
        while True:
            if follower is None:
                action = self.controller.compute_action(obs)
            else:
                action = self.local_action(obs, follower.waypoint(obs["achieved_goal"]))
            noise = self.settings["action_noise"]
            if noise:
                action = action + np.random.randn(*action.shape) * noise
            action = np.clip(action, -1, 1).astype(np.float32)
            obs, reward, terminated, truncated, info = self.env.step(action)
            if follower is not None:
                positions = obs["achieved_goal"][None, :]
                if self.ant_frames is not None:
                    positions = self.ant_frames.copy()
                    frames.append(positions)
                stage = follower.observe(self.path_maze.cells(positions), len(actions))
                if stage == "complete" and not terminated:
                    truncated = True
            for k, v in obs.items():
                states[k].append(np.array(v))
            actions.append(action)
            rewards.append(reward)
            terminations.append(terminated)
            truncations.append(truncated)
            success.append(bool(info["success"]))
            if terminated or truncated or stage == "off_route":
                break
        episode = SimpleNamespace(
            observations={key: np.stack(rows) for key, rows in states.items()},
            infos={"success": np.array(success)},
            actions=np.stack(actions),
            rewards=np.array(rewards),
            terminations=np.array(terminations),
            truncations=np.array(truncations),
        )
        if frames:
            episode.infos["substep_xy"] = np.stack(frames)
        outcome, fall = episode_outcome(self.family, episode, horizon=self.settings["max_episode_steps"],
                                        completed_wrong_turn=stage == "complete")
        if follower is not None and outcome not in ("success", "fall_failure"):
            if stage == "complete" and outcome == "path_failure":
                attempt["wrong_turn"] = plan.record(follower.first_wrong_step, limit)
            else:
                outcome = stage if stage == "off_route" else "incomplete_turn"
        xy = episode.observations["achieved_goal"]
        travel = np.linalg.norm(np.diff(xy, axis=0), axis=1) / self.maze.maze_size_scaling
        attempt.update({
            "outcome": outcome, "first_fall": fall, "steps": len(actions),
            "travel_cells": float(travel.sum()),
            "travel_cells_to_fall": float(travel[:fall + 1].sum()) if fall is not None else None,
        })
        return attempt, episode if outcome == self.settings["kind"] else None


# Each process keeps at most one simulator and SAC policy, reused across attempts.
_worker_key = None
_policy = None


def _attempt(task, index):
    global _worker_key, _policy
    key, env, settings, config_hash = task
    if _worker_key != (key, config_hash):
        _close_worker()
        _policy = _RolloutPolicy(settings["env_family"], env, settings)
        _worker_key = key, config_hash
    seed = stable_seed_map_int(
        "failure", settings["env_family"], settings["kind"], settings["collection_seed"], key, index, bits=32
    )
    return _policy.run(key, index, seed)


def _close_worker():
    global _worker_key, _policy
    if _policy is not None:
        _policy.env.close()
        _worker_key = _policy = None


def _collect_maps(writer, specs, runtime, map_attempts, workers, budget):
    config_hash = digest(writer.contract)
    shortages = []
    for key, env, _ in specs:
        target = writer.targets[key]
        task = (key, env, runtime, config_hash)
        while writer.saved[key] < target and writer.attempts[key] < budget:
            first = writer.attempts[key]
            batch = min(workers, target - writer.saved[key], budget - first)
            attempts = range(first, first + batch)
            for attempt, episode in map_attempts(_attempt, repeat(task, batch), attempts):
                writer.commit(attempt, episode)
        print(f"[failure collection] {key}: saved={writer.saved[key]}/{target}, attempts={writer.attempts[key]}", flush=True)
        if writer.saved[key] < target:
            shortages.append(f"{key}: missing {target - writer.saved[key]} {runtime['kind']} episodes in {writer.root}")
    return shortages


def generate_failures(args, family):
    horizon = args.max_episode_steps
    use_env_horizon = family == "antmaze" and getattr(args, "use_env_horizon", False)
    if horizon is None and not use_env_horizon:
        raise ValueError("Failure collection requires explicit positive --max-episode-steps")
    if horizon is not None and horizon < 1:
        raise ValueError("--max-episode-steps must be positive")
    if args.max_episode_attempts is not None and args.max_episode_attempts < 1:
        raise ValueError("--max-episode-attempts must be positive")
    if args.failure_kind == "fall_failure" and family != "antmaze":
        raise ValueError("fall_failure requires AntMaze")
    datasets = _generation_datasets(args, family)
    target = args.seed_map_trajectories_per_seed if args.use_seed_map else args.target_episodes
    budget = args.max_episode_attempts or target * 100
    settings = {
        "env_family": family, "kind": args.failure_kind, "collection_seed": args.seed,
        "hard_sample": args.hard_sample,
        "hard_sample_alpha": args.hard_sample_alpha, "hard_sample_top_n": args.hard_sample_top_n,
        "hard_sample_max_path_len": args.hard_sample_max_path_len, "action_noise": 0.5,
        "strategy": wrong_turn.STRATEGY if args.failure_kind == "path_failure" else "natural_controller_v1",
    }
    runtime_options = {}
    if family == "antmaze":
        runtime_options["policy_file"] = str(args.policy_file.expanduser().resolve())
        settings.update(
            mode=args.mode,
            diverse_cell_mode=args.diverse_cell_mode,
            action_noise=args.action_noise,
            policy_sha256=hashlib.sha256(args.policy_file.read_bytes()).hexdigest(),
        )
        if args.failure_kind == "fall_failure":
            settings["maze_solver"] = args.maze_solver
    classifier = CLASSIFIER_VERSION
    if args.failure_kind == "path_failure":
        settings["wrong_branch_cells"] = wrong_turn.validate_branch_limit(args.wrong_branch_cells)
        classifier = wrong_turn.CLASSIFIER_VERSION
    common_contract = {
        "schema_version": SCHEMA_VERSION, "classifier_version": classifier, "source_kind": "failure",
        "env_family": family, "kind": args.failure_kind, "dimensions": list(DIMENSIONS[family]),
        "episodes_per_map": target,
    }
    workers = min(args.num_workers, target, budget)
    shortages = []
    with ExitStack() as stack:
        if workers > 1:
            pool = stack.enter_context(ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")))
            map_attempts = pool.map
        else:
            map_attempts = map
            stack.callback(_close_worker)
        for root, specs in datasets.items():
            # Each fixed corpus has one variant. Procedural AntMaze maps share a horizon.
            collection = {**settings, "max_episode_steps": horizon or specs[0][1].get("max_episode_steps", 1000)}
            maps = {
                key: {**meta, "map_hash": layout_hash(env["maze_map"]), "reward_type": env["reward_type"], "env_id": env["id"]}
                for key, env, meta in specs
            }
            contract = {**common_contract, "maps": maps, "collection": collection}
            print(f"[failure collection] corpus={root} kind={args.failure_kind} target/map={target} budget/map={budget}", flush=True)
            with open_writer(root, contract, overwrite=args.overwrite) as writer:
                if writer.complete:
                    print(f"[failure collection] already complete: {root}")
                    continue
                missing = _collect_maps(writer, specs, {**collection, **runtime_options}, map_attempts, workers, budget)
                if missing:
                    shortages.extend(missing)
                else:
                    writer.finish()
    if shortages:
        raise ValueError(
            f"{', '.join(shortages)} after {budget} attempts/map. "
            "Resume with a larger --max-episode-attempts."
        )
    return next(iter(datasets)) if len(datasets) == 1 else list(datasets)
