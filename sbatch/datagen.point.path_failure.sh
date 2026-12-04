#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

variants=(local-layoutV2-{01..12})
if [[ -n ${VARIANTS:-} ]]; then
    read -r -a variants <<< "$VARIANTS"
fi

args=(--variants "${variants[@]}"
    --target-episodes "${TARGET_EPISODES:-750}"
    --wrong-branch-cells "${WRONG_BRANCH_CELLS:-10}"
    --max-episode-steps "${MAX_EPISODE_STEPS:-1350}"
    --seed-map-min-size "${SEED_MAP_MIN_SIZE:-9}" --seed-map-max-size "${SEED_MAP_MAX_SIZE:-15}"
    --num-workers "${NUM_WORKERS:-${SLURM_CPUS_PER_TASK:-10}}"
    --seed "${SEED:-42}" --reward-type "${REWARD_TYPE:-sparse}"
    --hard-sample --hard-sample-alpha "${HARD_SAMPLE_ALPHA:-1.0}"
    --hard-sample-top-n "${HARD_SAMPLE_TOP_N:-400}"
    --hard-sample-max-path-len "${HARD_SAMPLE_MAX_PATH_LEN:-0}")
if [[ -n ${DATASET_ROOT:-} ]]; then
    args+=(--dataset-root "$DATASET_ROOT")
fi
if [[ -n ${TEMPORARY_DATASET_ROOT:-} ]]; then
    args+=(--temporary-dataset-root "$TEMPORARY_DATASET_ROOT")
fi
if [[ -n ${MAX_EPISODE_ATTEMPTS:-} ]]; then
    args+=(--max-episode-attempts "$MAX_EPISODE_ATTEMPTS")
fi
case ${OVERWRITE:-0} in
    1|true|yes) args+=(--overwrite) ;;
esac

exec python -u local_pointmaze_gen.py "${args[@]}" "$@" --failure-kind path_failure
