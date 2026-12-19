# AGENTS.md

Operational guidance for AI coding agents working in this repository. (`CLAUDE.md` is a symlink to this file.)

## Project Overview

LLM Offline RL + CrossMaze: behavior cloning on Gymnasium Robotics **PointMaze** and **AntMaze** using a LoRA-finetuned LLM, alongside standalone **CrossMaze** environment packaging and dependency-isolated conventional offline RL / GCRL baselines.

- **Stack**: PyTorch, HuggingFace Transformers, Unsloth, PEFT (LoRA), Minari, Gymnasium / Gymnasium-Robotics; d3rlpy 2.8.1 and JAX/Flax (OGBench-derived) for baselines.
- **Action modes** (`action_token_mode`): `text`, `bin`, `gaussian_bin`, `mtp_bin`, `simple_mtp_bin`, `parallel_l1`, `parallel_gaussian`, `parallel_t`.
- **Full system specification**: [DESIGN.md](DESIGN.md) (Chinese).

## Documentation Map

Read the detailed topic doc before modifying a subsystem:

| Document | Scope |
|---|---|
| [README.md](README.md) | Repository overview, installation, quick-start commands |
| [DESIGN.md](DESIGN.md) | Full Chinese design reference (configs, data flow, action modes, W&B metrics, paths) |
| [CHANGELOG.md](CHANGELOG.md) | Historical change log |
| [baselines/README.md](baselines/README.md) | Conventional RL (`mlp_bc`, `td3_bc`, `iql`, `rebrac`) & GCRL (`crl`, `hiql`, `qrl`, `gcbc`) + native OGBench comparison |
| [baselines/encoder_structure.md](baselines/encoder_structure.md) | Baseline CNN / Transformer map encoders and feature fusion |
| [baselines/experiments/README.md](baselines/experiments/README.md) | Baseline experiment conventions and shared observation configs |
| [baselines/gcrl/UPSTREAM.md](baselines/gcrl/UPSTREAM.md) | OGBench 1.2.1 upstream provenance and license notes |
| [docs/seed_map.md](docs/seed_map.md) | Procedural seed-map generation, aggregate corpus format, `seed_map_train` / `seed_map_eval` |
| [docs/failure_data.md](docs/failure_data.md) | Collecting and mixing path-failure and AntMaze fall-failure trajectories |
| [docs/path_map_difficulty.md](docs/path_map_difficulty.md) | Eval path/map difficulty v2, `eval_start_goal_mode: hard-sample`, result schema |
| [docs/topology_difficulty.md](docs/topology_difficulty.md) | Formal whole-map topology difficulty v3.3 (`crossmaze.compute_topology_difficulty`) |
| [docs/maze_generation_topology.md](docs/maze_generation_topology.md) | Local/test layout generation and legacy `static_difficulty` |
| [docs/rollout_process_isolation.md](docs/rollout_process_isolation.md) | Process-isolated eval/score rollout workers, retries, and logging |
| [docs/openvla_action_tokenization.md](docs/openvla_action_tokenization.md) | OpenVLA action tokenization notes and differences from this repo |
| [docs/official_maze_dataset_semantics.md](docs/official_maze_dataset_semantics.md) | Official D4RL PointMaze/AntMaze dataset semantics and local AntMaze generation |
| [docs/official_pointmaze_generation.md](docs/official_pointmaze_generation.md) | Official PointMaze dataset generation reference |
| [docs/gcrl_goal_semantics_handoff.md](docs/gcrl_goal_semantics_handoff.md) | GCRL `full_observation_v1` goal semantics migration record |
| [docs/colab_workflow.md](docs/colab_workflow.md) | Running experiments on Google Colab via `colab` CLI and Google Drive API v3 (no `rclone` on Colab) |

## Environments & Key Commands

Prefer `micromamba run -n <env>` for Python commands:

| Environment | Purpose |
|---|---|
| `llm_offline` | Default LLM training, evaluation, official scoring, dataset estimation, tests |
| `d4rl_datagen` | Local PointMaze/AntMaze and seed-map dataset generation (`minari[create]`) |
| `llm_offline_baselines` | d3rlpy baselines (`bash baselines/setup_env.sh`) |
| `llm_offline_gcrl` | JAX/Flax GCRL baselines & native OGBench control (`bash baselines/setup_gcrl_env.sh`) |

Common commands:

```bash
# Layered YAML configs are supported by train.py, evaluate.py, score.py, estimate_dataset.py, baseline_train.py
# Later files recursively merge dicts and replace lists/scalars/null; `config_delete_keys: [...]` removes inherited keys.

# LLM training (single GPU / tokenize-only / DDP)
micromamba run -n llm_offline python train.py --config config.yaml [override.yaml ...] [--experiment_id <id>]
micromamba run -n llm_offline python train.py --config config.yaml --tokenize-only
micromamba run -n llm_offline torchrun --standalone --nproc_per_node=<N> train.py --config config.yaml --parallel_backend ddp

# CPU-only dataset step/batch/cache/memory estimation (does not load model or write official cache)
micromamba run -n llm_offline python estimate_dataset.py --config config.yaml --world_size <N> --sample-episodes-per-variant 4

# Standalone evaluation (single / DDP; quote trailing '*' wildcard so evaluate.py enforces single-match)
micromamba run -n llm_offline python evaluate.py --config eval.yaml [--model_path '.../ep7*'] [--seed <int>] [--experiment_id <id>]
micromamba run -n llm_offline torchrun --standalone --nproc_per_node=<N> evaluate.py --config eval.yaml --parallel_backend ddp

# Official-style PointMaze normalized scoring (YAML-only settings; only --config on CLI)
micromamba run -n llm_offline python score.py --config score.yaml

# Conventional baselines & native OGBench GCRL control
micromamba run -n llm_offline_baselines python baseline_train.py --config baselines/configs/base.pointmaze.yaml baselines/configs/rebrac.yaml
micromamba run -n llm_offline_gcrl python baseline_train.py --config baselines/configs/base.pointmaze.yaml baselines/configs/crl.yaml
micromamba run -n llm_offline_gcrl python baseline_ogbench_train.py --config <yaml>
```

## Architecture

- `crossmaze/`: standalone installable package (`pyproject.toml`; deps: `numpy`, `gymnasium`, `gymnasium-robotics`). Single source of truth for maze maps (`maps.py`), variant env facts (`variants.py`), procedural seed maps (`seed_map.py`), ordinary eval start/goal selection (`eval_position.py`), location/wall sensing (`sensing.py`, `sensing_config.py`), layout rendering (`layout.py`), official PointMaze score env specs (`score.py`), and `CrossMazeEnv` (`crossmaze.make`, `crossmaze.make_seed_map`).
- `data/`: `registry.py` (family router), `base_dataset.py`, `seed_map_corpus.py`, `failure_corpus.py`, and per-family `data/<env_family>/{variants,dataset,formatting}.py`.
- `prompts/<env_family>/<prompt_name>.txt`: shared prompt templates (filename stem is the prompt name).
- `model/`: `policy.py` (Unsloth/PEFT loading), `continuous_action.py` (learned action queries & L1/Gaussian/Student-t heads).
- `utils/`: `action_bins.py`, `distributed.py`, `distributed_sampler.py`, `eval_parallel.py`, `eval_rollout.py`, `rollout/` (isolated workers), `experiment_config.py`, `hdf5_compression.py`, `pointmaze_score.py`, `prompt_loader.py`, `seed_map_config.py`, `seed_map_eval.py`, `variant_selection.py`, plus thin shims `maze_sensing.py` / `sensing_config.py`.
- `baselines/`: dependency-isolated d3rlpy & JAX/Flax GCRL training/evaluation stacks (`baseline_train.py`, `baseline_ogbench_train.py`).
- Entry points: `train.py`, `evaluate.py`, `score.py`, `estimate_dataset.py`, `local_pointmaze_gen.py`, `local_antmaze_gen.py`.

To add a new environment family: add `prompts/<family>/`, `data/<family>/{variants,dataset,formatting}.py`, and register it in `data/registry.py`.

## Core Invariants & Gotchas

- **CrossMaze owns environment construction**: Repo code must build maze envs through `crossmaze.make` / `crossmaze.make_seed_map`, never hand-rolled Gymnasium env specs. Explicit exception: `baseline_ogbench_train.py` / `baselines/gcrl/ogbench.py` for native OGBench `antmaze-medium-navigate-v0` (fixed commit `1d4140997f60c52c6fb0702ec100dc988b18c548`). Pass `reward_type: sparse | dense` at top level only (`env_kwargs.reward_type` is rejected).
- **AntMaze v4 contract**: Keep Gymnasium Robotics v4 env specs (27D proprioceptive `observation`, 2D `achieved_goal`, 2D `desired_goal`, 8D torque action). Never silently switch rollout to v5 defaults.
- **Qwen3.5 processor unwrapping**: Models loaded through Unsloth may return `Qwen3VLProcessor` instead of a plain tokenizer. Always unwrap via `utils.action_bins.get_tokenizer_backend(...)` before mutating tokens, resizing embeddings, or looking up action token IDs.
- **Prompt & action encoding**: Shared prompt templates render task text only; always wrap with the tokenizer's native `chat_template`. Default bin mode uses `new_token: false` (reused low-frequency vocab IDs; do not resize embeddings or auto-add `embed_tokens`/`lm_head` to LoRA). `mtp_bin`, `simple_mtp_bin`, and continuous modes skip `generate()` and run direct forward paths.
- **Wall sensing inheritance**: Defaults resolve to `wall_sensing_version: v3` and `map_sensing_boundary_risk_threshold: 0.10`. Standalone `evaluate.py` and `score.py` inherit recorded values from checkpoint `config.yaml` and reject conflicting YAML overrides.
- **Eval vs. official score separation**: `evaluate.py` and training-time eval remain fast rollout/success-rate evaluators; do not retrofit official normalized scores into their schema. `score.py` is PointMaze-only, reads all run settings from YAML (`--config` is the only CLI flag), uses static remote references (must not download datasets for references), and rejects local scoring if `env_fingerprint` is missing or mismatched.
- **Start/goal modes & difficulty metrics**: Ordinary eval uses `crossmaze.eval_position` (`eval_start_goal_mode`: AntMaze defaults to `fix-start-goal`, PointMaze to `random-start-goal`, seed-map eval to `random-start-goal` rejecting `fix-start-goal`). Keep eval path/map difficulty v2 ([docs/path_map_difficulty.md](docs/path_map_difficulty.md)), formal topology difficulty v3.3 ([docs/topology_difficulty.md](docs/topology_difficulty.md)), and legacy map-gen `static_difficulty` ([docs/maze_generation_topology.md](docs/maze_generation_topology.md)) strictly separate.
- **Seed-map priority & fail-fast**: Enabled `seed_map_train` / `seed_map_eval` take priority over legacy variant lists and are independent of each other; invalid enabled sections must fail fast rather than falling back.
- **Dataset caches, local roots & resume**: Tokenized cache hashes intentionally omit source-file hashes—delete old caches manually after tokenization-semantics changes. Local dataset lookup supports `local_dataset_root` (plus `MINARI_DATASETS_PATH` when using self-contained offline packages containing `D4RL/`). `model_path` starts a fresh run from checkpoint weights; `resume_from_checkpoint` strictly restores `trainer_state.pt` / optimizer / scheduler / loop state and rejects data/partition changes.
- **Baselines & GCRL semantics**: `n_steps` is minibatch updates (`n_steps_per_epoch` is logging/eval grouping only). Mixed reward types require explicit `allow_mixed_reward_types: true`. GCRL enforces `gcrl_goal_semantics: full_observation_v1` and variant-homogeneous minibatches (in-batch contrastive negatives never cross maps).
- **Data generation & HDF5 compression**: Success and failure generators write lossless compressed HDF5 via `utils/hdf5_compression.py` (`libver="latest"`, single-chunk `gzip-4 + shuffle`) without duplicate `infos/{qpos,qvel,goal}`.
- **Startup snapshots & progress**: `train.py` saves resolved runtime config, Git metadata, and `dirty.patch` to `exp_configs/<experiment_id>/` before model/dataset setup, tracks run progress in `progress/<experiment_id>.txt` (deleted on success), and optionally writes latest-only machine telemetry to `sys_info/<experiment_id>.txt`.
- **No unrequested backward compatibility**: Unless the user explicitly asks for it, do not add or preserve backward-compatibility paths for old code formats, old checkpoint schemas, or old dataset caches.

## Out Of Scope

Do not implement:
- Return-conditioning
- Online RL components
- Multi-node distributed training beyond the current single-node `torchrun`/DDP path
