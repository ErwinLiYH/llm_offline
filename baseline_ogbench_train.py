"""用仓库 GCRL 实现在固定版本的 OGBench 原生任务上训练。"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import traceback

# Must be set before importing JAX; allows concurrent algorithms on one GPU.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MUJOCO_GL", "egl")
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import yaml

from baselines.gcrl.ogbench import train, validate_config, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = validate_config(yaml.safe_load(Path(args.config).read_text()))
    output = Path(config["output_dir"]).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing run: {output}")
    try:
        train(config)
    except BaseException:
        if output.is_dir():
            write_json(output / "failure.json", {"traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
