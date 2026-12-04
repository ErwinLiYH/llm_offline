#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

variants=(local-layout-{01..12} ultra)
if [[ -n ${VARIANTS:-} ]]; then
    read -r -a variants <<< "$VARIANTS"
fi

args=(--variants "${variants[@]}"
    --target-episodes "${TARGET_EPISODES:-500}"
    --wrong-branch-cells "${WRONG_BRANCH_CELLS:-10}"
    --num-workers "${NUM_WORKERS:-${SLURM_CPUS_PER_TASK:-16}}"
    --seed "${SEED:-42}" --reward-type "${REWARD_TYPE:-sparse}"
    --action-noise "${ACTION_NOISE:-0.2}"
    --hard-sample --hard-sample-alpha "${HARD_SAMPLE_ALPHA:-1.0}"
    --hard-sample-top-n "${HARD_SAMPLE_TOP_N:-400}"
    --hard-sample-max-path-len "${HARD_SAMPLE_MAX_PATH_LEN:-0}"
    --seed-map-min-size "${SEED_MAP_MIN_SIZE:-9}" --seed-map-max-size "${SEED_MAP_MAX_SIZE:-13}")
if [[ -n ${MAX_EPISODE_STEPS:-} ]]; then
    args+=(--max-episode-steps "$MAX_EPISODE_STEPS")
fi
if [[ -n ${DATASET_ROOT:-} ]]; then
    args+=(--dataset-root "$DATASET_ROOT")
fi
if [[ -n ${TEMPORARY_DATASET_ROOT:-} ]]; then
    args+=(--temporary-dataset-root "$TEMPORARY_DATASET_ROOT")
fi
if [[ -n ${MAX_EPISODE_ATTEMPTS:-} ]]; then
    args+=(--max-episode-attempts "$MAX_EPISODE_ATTEMPTS")
fi
if [[ -n ${POLICY_FILE:-} ]]; then
    args+=(--policy-file "$POLICY_FILE")
fi
case ${OVERWRITE:-0} in
    1|true|yes) args+=(--overwrite) ;;
esac

exec python -u local_antmaze_gen.py --use-env-horizon "${args[@]}" "$@" --failure-kind path_failure
