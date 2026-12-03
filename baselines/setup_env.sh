#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="llm_offline_baselines"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

if ! command -v conda >/dev/null 2>&1; then
  echo "未找到 conda；请先安装 Miniconda/Miniforge，或将已有 Conda 的 bin 目录加入 PATH。" >&2
  exit 1
fi

# Conda manages Python; the YAML's pip section installs the pinned packages.
if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  conda env update -n "${ENV_NAME}" -f "${REPO_ROOT}/baselines/environment.yaml"
else
  conda env create -f "${REPO_ROOT}/baselines/environment.yaml"
fi

# d3rlpy 2.8.1 pins gymnasium 1.0.0. CrossMaze uses the repository's tested
# Gymnasium Robotics stack, so install d3rlpy itself without dependency changes.
conda run --no-capture-output -n "${ENV_NAME}" python -m pip install --no-deps "d3rlpy==2.8.1"
conda run --no-capture-output -n "${ENV_NAME}" python -m pip install --no-deps -e "${REPO_ROOT}"

conda run --no-capture-output -n "${ENV_NAME}" python -c \
  "from baselines.runner import runtime_versions; print(runtime_versions())"
