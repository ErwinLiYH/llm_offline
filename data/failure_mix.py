"""Select additional training episodes after the original train/validation split."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import h5py

from crossmaze import eval_env_spec, get_env_facts
from crossmaze.seed_map import build_seed_map_env_paras
from data.failure_corpus import (
    DATA_FILE, DIMENSIONS, KINDS, FailureValidator, digest, layout_hash, read_corpus_index, read_episode,
)


def _integer(value, field, minimum=None):
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError(f"Invalid failure_data_mix.{field}: {value!r}")
    return value


def normalize_failure_mix(raw, family, sampling_seed=0):
    if raw is None:
        return None
    if not isinstance(raw, Mapping) or type(raw.get("enabled", False)) is not bool:
        raise ValueError("failure_data_mix requires a mapping and a boolean enabled flag")
    if not raw.get("enabled", False):
        return None
    if unknown := set(raw) - {"enabled", "selection_seed", *KINDS}:
        raise ValueError(f"Unknown failure_data_mix options: {sorted(unknown)}")
    result = {"enabled": True}
    for kind in KINDS:
        options = raw.get(kind, {})
        if not isinstance(options, Mapping):
            raise ValueError(f"failure_data_mix.{kind} must be a mapping")
        valid = {"dataset_paths", "episodes_per_map"}
        if kind == "fall_failure":
            valid.update(("pre_fall_steps", "post_fall_steps"))
        if unknown := set(options) - valid:
            raise ValueError(f"Unknown {kind} options: {sorted(unknown)}")
        count = _integer(options.get("episodes_per_map", 0), f"{kind}.episodes_per_map", 0)
        if not count:
            continue
        if kind == "fall_failure" and family != "antmaze":
            raise ValueError("fall_failure requires AntMaze")
        paths = options.get("dataset_paths")
        if not isinstance(paths, list) or not paths or any(not isinstance(p, str) or not p.strip() for p in paths):
            raise ValueError(f"{kind}.dataset_paths requires at least one corpus path")
        entry = {"episodes_per_map": count, "dataset_paths": sorted({str(Path(p).expanduser().resolve()) for p in paths})}
        if kind == "fall_failure":
            pre = options.get("pre_fall_steps")
            entry["pre_fall_steps"] = None if pre is None else _integer(pre, "pre_fall_steps", 1)
            entry["post_fall_steps"] = _integer(options.get("post_fall_steps", 20), "post_fall_steps", 0)
        result[kind] = entry
    if not any(kind in result for kind in KINDS):
        return None
    result["selection_seed"] = _integer(raw.get("selection_seed", sampling_seed), "selection_seed")
    return result


def failure_window(record, options):
    n = record["steps"]
    if record["kind"] != "fall_failure":
        return 0, n
    after_fall = record["first_fall"] + 1
    pre = options["pre_fall_steps"]
    start = 0 if pre is None else max(0, after_fall - pre)
    return start, min(n, after_fall + options["post_fall_steps"])


def _slice_episode(episode, start, end):
    n = len(episode.actions)
    if start == 0 and end == n:
        return episode
    truncations = episode.truncations[start:end].copy()
    if end < n:
        truncations[-1] = True
    return SimpleNamespace(
        observations={k: v[start:end + 1].copy() for k, v in episode.observations.items()},
        actions=episode.actions[start:end].copy(),
        rewards=episode.rewards[start:end].copy(),
        terminations=episode.terminations[start:end].copy(),
        truncations=truncations,
        infos={k: v[start:end + (len(v) == n + 1)].copy() for k, v in episode.infos.items()},
    )


class FailureCatalog:
    """One read of each corpus index per dataset build; load only selected payloads."""

    def __init__(self, family, mix):
        self.family = family
        self.mix = mix
        self.sources = defaultdict(list)
        self.validators = {}
        for kind in KINDS:
            for path in mix.get(kind, {}).get("dataset_paths", []):
                manifest, records = read_corpus_index(Path(path))
                contract = manifest["contract"]
                if (contract["env_family"] != family or contract["kind"] != kind or
                        contract["dimensions"] != list(DIMENSIONS[family])):
                    raise ValueError(f"Failure corpus {path} does not match {family}/{kind}")
                self.validators[path] = FailureValidator(contract)
                by_map = defaultdict(list)
                for record in records:
                    by_map[record["map_key"]].append(record)
                for key, group in by_map.items():
                    self.sources[key, kind].append((path, contract["maps"][key], manifest["content_hash"], group))

    def select(self, key, map_hash, reward_type, template, base_steps):
        episodes = []
        choices = {}
        if template is None:
            expected_env_id, _ = eval_env_spec(self.family, key)
        else:
            expected_env_id = build_seed_map_env_paras(
                self.family, maze_map=template.seed_map_prompt_vars["maze_map"], reward_type=reward_type
            )["id"]
        for kind in KINDS:
            if kind not in self.mix:
                continue
            options = self.mix[kind]
            records = {}
            sources = {}
            for path, spec, source_hash, group in self.sources[key, kind]:
                contract = (spec["map_hash"], spec["reward_type"], spec.get("env_id"))
                if contract != (map_hash, reward_type, expected_env_id):
                    raise ValueError(f"Failure corpus layout/reward/environment mismatch for {key} at {path}")
                sources[path] = source_hash
                for record in group:
                    identity = record["trajectory_id"]
                    # A duplicate may come from different corpora. Resolve it by content,
                    # so relocating the input directories preserves strict resume.
                    if identity not in records or source_hash < records[identity][0]:
                        records[identity] = (source_hash, path, record)
            count = options["episodes_per_map"]
            if len(records) < count:
                raise ValueError(f"{key}: requested {count} {kind} episodes, only {len(records)} unique available")

            def draw_order(identity):
                return digest([self.mix["selection_seed"], key, kind, identity]), identity

            selected = sorted(records, key=draw_order)[:count]
            rows = []
            with ExitStack() as stack:
                handles = {}
                for identity in selected:
                    source_hash, path, record = records[identity]
                    if path not in handles:
                        handles[path] = stack.enter_context(h5py.File(Path(path) / DATA_FILE, "r"))
                    episode = read_episode(handles[path], record, self.family, validator=self.validators[path])
                    start, end = failure_window(record, options)
                    episode = _slice_episode(episode, start, end)
                    row = {
                        "trajectory_id": identity, "source_hash": source_hash,
                        "first_fall": record["first_fall"], "raw_steps": record["steps"],
                        "start": start, "end": end,
                    }
                    if template is not None:
                        episode.seed_map_prompt_vars = template.seed_map_prompt_vars
                        episode.seed_map_metadata = {
                            "map_seed": template.seed_map_metadata["map_seed"],
                            "map_hash": map_hash,
                            "failure_trajectory_id": identity,
                        }
                    episodes.append(episode)
                    rows.append(row)
            choices[kind] = {
                "sources": sources, "episodes": rows,
                "window": {k: options[k] for k in ("pre_fall_steps", "post_fall_steps") if k in options},
                "raw_transitions": sum(r["raw_steps"] for r in rows),
                "train_transitions": sum(r["end"] - r["start"] for r in rows),
            }
        # Hash content and selected IDs rather than machine-local source paths.
        signature = digest([key, map_hash, reward_type, self.mix["selection_seed"], {
            kind: [sorted(set(info["sources"].values())), info["window"], info["episodes"]]
            for kind, info in choices.items()
        }])
        return episodes, {
            "selection_hash": signature, "selection_seed": self.mix["selection_seed"],
            "kinds": choices, "base_train_transitions": base_steps,
        }

    def append(self, variant, episodes, train_indices, reward_type=None):
        """Append to one original split (a fixed variant or one/more procedural seeds)."""
        templates = {}
        base_steps = defaultdict(int)
        for index in train_indices:
            episode = episodes[index]
            meta = getattr(episode, "seed_map_metadata", None)
            key = variant if meta is None else f"seed-map-{meta['map_seed']}"
            templates.setdefault(key, None if meta is None else episode)
            base_steps[key] += len(episode.actions)
        reports = {}
        for key, template in sorted(templates.items()):
            if template is not None:
                map_hash = template.seed_map_metadata["map_hash"]
                reward = template.seed_map_prompt_vars["reward_type"]
            else:
                facts = get_env_facts(self.family, key)
                map_hash = layout_hash(facts["maze_map"])
                reward = reward_type or facts["reward_type"]
            added, reports[key] = self.select(key, map_hash, reward, template, base_steps[key])
            train_indices.extend(range(len(episodes), len(episodes) + len(added)))
            episodes.extend(added)
        return reports


def augment_selection(catalog, selection, reward_type=None):
    """Adapt the shared selection to the LLM/estimator's episode selection dictionary."""
    selection["episodes"] = list(selection["episodes"])
    before = len(selection["episodes"])
    reports = catalog.append(selection["variant"], selection["episodes"], selection["train_indices"], reward_type)
    added = selection["episodes"][before:]
    steps = sum(len(ep.actions) for ep in added)
    for key in ("total_episodes", "train_episode_count", "sampled_episode_count"):
        selection[key] += len(added)
    selection["total_steps"] += steps
    selection["train_steps"] += steps
    selection["base_episode_count"] = before
    selection["failure_maps"] = reports
    if "records" in selection:
        selection["records"].extend(ep.seed_map_metadata for ep in added)


def failure_report(maps):
    total = sum(r["base_train_transitions"] for r in maps.values())
    counts = {}
    for kind in KINDS:
        groups = [r["kinds"][kind] for r in maps.values() if kind in r["kinds"]]
        if groups:
            steps = sum(g["train_transitions"] for g in groups)
            total += steps
            counts[kind] = {
                "episodes": sum(len(g["episodes"]) for g in groups),
                "raw_transitions": sum(g["raw_transitions"] for g in groups),
                "train_transitions": steps,
            }
    for group in counts.values():
        group["fraction_of_selected_train_transitions"] = group["train_transitions"] / total
    return {
        "selection_hash": digest({k: v["selection_hash"] for k, v in maps.items()}),
        "counts": counts, "train_transitions": total, "maps": maps,
    }
