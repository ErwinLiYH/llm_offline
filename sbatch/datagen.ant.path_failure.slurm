#!/bin/bash

#SBATCH --job-name=antmaze_path_failure
#SBATCH --output=/home/u6mx/yl1118.u6mx/llm_offline/sbatch/datagen.ant.path_failure-%j.out
#SBATCH --error=/home/u6mx/yl1118.u6mx/llm_offline/sbatch/datagen.ant.path_failure-%j.err
#SBATCH --chdir=/home/u6mx/yl1118.u6mx/llm_offline
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=3:00:00

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/home/u6mx/yl1118.u6mx/llm_offline}
CONDA_BIN=${CONDA_BIN:-/home/u6mx/yl1118.u6mx/miniforge3/bin/conda}
ENV_NAME=d4rl_datagen

TARGET_EPISODES=${TARGET_EPISODES:-500}
WRONG_BRANCH_CELLS=${WRONG_BRANCH_CELLS:-10}
NUM_WORKERS=${NUM_WORKERS:-${SLURM_CPUS_PER_TASK:-16}}
SEED=${SEED:-42}
REWARD_TYPE=${REWARD_TYPE:-sparse}
DATASET_ROOT=${DATASET_ROOT:-${PROJECTDIR}/local_datasets}
TEMPORARY_DATASET_ROOT=${TEMPORARY_DATASET_ROOT:-}
MAX_EPISODE_STEPS=${MAX_EPISODE_STEPS:-}
MAX_EPISODE_ATTEMPTS=${MAX_EPISODE_ATTEMPTS:-}
ACTION_NOISE=${ACTION_NOISE:-0.2}
POLICY_FILE=${POLICY_FILE:-}
HARD_SAMPLE_ALPHA=${HARD_SAMPLE_ALPHA:-1.0}
HARD_SAMPLE_TOP_N=${HARD_SAMPLE_TOP_N:-400}
HARD_SAMPLE_MAX_PATH_LEN=${HARD_SAMPLE_MAX_PATH_LEN:-0}
SEED_MAP_MIN_SIZE=${SEED_MAP_MIN_SIZE:-9}
SEED_MAP_MAX_SIZE=${SEED_MAP_MAX_SIZE:-13}
OVERWRITE=${OVERWRITE:-0}

VARIANT_ARGS=(local-layout-{01..12} ultra)
if [[ -n "${VARIANTS:-}" ]]; then
    read -r -a VARIANT_ARGS <<< "${VARIANTS}"
fi

EXTRA_ARGS=()
if [[ -n "${TEMPORARY_DATASET_ROOT}" ]]; then
    EXTRA_ARGS+=(--temporary-dataset-root "${TEMPORARY_DATASET_ROOT}")
fi
if [[ -n "${MAX_EPISODE_ATTEMPTS}" ]]; then
    EXTRA_ARGS+=(--max-episode-attempts "${MAX_EPISODE_ATTEMPTS}")
fi
if [[ -n "${MAX_EPISODE_STEPS}" ]]; then
    EXTRA_ARGS+=(--max-episode-steps "${MAX_EPISODE_STEPS}")
fi
if [[ -n "${POLICY_FILE}" ]]; then
    EXTRA_ARGS+=(--policy-file "${POLICY_FILE}")
fi
if [[ "${OVERWRITE}" == "1" || "${OVERWRITE}" == "true" || "${OVERWRITE}" == "yes" ]]; then
    EXTRA_ARGS+=(--overwrite)
fi

# Login-session TMPDIR may disappear while the job is running.
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "${PROJECT_ROOT}"

echo "Job ${SLURM_JOB_ID} started at $(date --iso-8601=seconds)"
echo "Node: $(hostname)"
echo "Mode: AntMaze path failure generation"

"${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" \
    python -u local_antmaze_gen.py \
    --variants "${VARIANT_ARGS[@]}" \
    --target-episodes "${TARGET_EPISODES}" \
    --wrong-branch-cells "${WRONG_BRANCH_CELLS}" \
    --num-workers "${NUM_WORKERS}" \
    --seed "${SEED}" \
    --reward-type "${REWARD_TYPE}" \
    --dataset-root "${DATASET_ROOT}" \
    --use-env-horizon \
    --action-noise "${ACTION_NOISE}" \
    --hard-sample \
    --hard-sample-alpha "${HARD_SAMPLE_ALPHA}" \
    --hard-sample-top-n "${HARD_SAMPLE_TOP_N}" \
    --hard-sample-max-path-len "${HARD_SAMPLE_MAX_PATH_LEN}" \
    --seed-map-min-size "${SEED_MAP_MIN_SIZE}" \
    --seed-map-max-size "${SEED_MAP_MAX_SIZE}" \
    "${EXTRA_ARGS[@]}" "$@" \
    --failure-kind path_failure

echo "Job ${SLURM_JOB_ID} finished at $(date --iso-8601=seconds)"
