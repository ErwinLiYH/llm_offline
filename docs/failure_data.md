# 按类型追加失败训练轨迹

PointMaze 和 AntMaze 可以为每张训练地图额外抽取指定条数的失败轨迹。LLM、d3rlpy、GCRL 使用同一套选择和裁剪规则。原配置先完成原数据的预处理、数量限制、均衡和 train/val 划分，再把失败片段加到训练集。原数据里本来就有的失败仍遵循原配置。配置缺省、关闭或各类配额都是零时，使用原来的数据和缓存。

## 采集

集群上用下面的入口生成路径失败数据。默认每张固定地图采 AntMaze 500 条、PointMaze 750 条，`WRONG_BRANCH_CELLS` 默认为 10。两个作业都写入 `${PROJECTDIR}/local_datasets`，可用 `DATASET_ROOT` 覆盖。在已激活的 `d4rl_datagen` 环境中，同名 `.sh` 可直接在本机运行。

```bash
sbatch sbatch/datagen.ant.path_failure.slurm
sbatch sbatch/datagen.point.path_failure.slurm
```

用 `--variants local-layout-01 ultra` 可选 AntMaze 固定地图。用 `--use-seed-map --seed-map-start 1 --seed-map-end 34 --seed-map-trajectories-per-seed 20` 可改采每张程序地图 20 条。默认续采同一配置，已满配额的目录会跳过。

在 `d4rl_datagen` 环境里，用原有生成器加 `--failure-kind` 单独采集。下面的命令把两种 AntMaze 数据写到项目的 `local_datasets/`。每个输出目录都会打印为 `[failure collection] corpus=...`。可用 `--dataset-root` 指定其他存放位置。

```bash
micromamba run -n d4rl_datagen python local_antmaze_gen.py \
  --variants local-layout-01 --hard-sample --failure-kind fall_failure \
  --target-episodes 10 --max-episode-steps 1000 --num-workers 2

micromamba run -n d4rl_datagen python local_antmaze_gen.py \
  --variants local-layout-01 --hard-sample --failure-kind path_failure \
  --target-episodes 20 --wrong-branch-cells 10 --max-episode-steps 1000 --num-workers 2
```

PointMaze 用 `local_pointmaze_gen.py --failure-kind path_failure`。两个入口都支持原有的 `--use-seed-map`、半开种子区间、尺寸和 `--seed-map-trajectories-per-seed`。下面的命令为 33 张程序生成的地图各采 20 条路径失败轨迹。

```bash
micromamba run -n d4rl_datagen python local_pointmaze_gen.py \
  --use-seed-map --seed-map-start 1 --seed-map-end 34 \
  --seed-map-size-mode random --seed-map-min-size 9 --seed-map-max-size 15 \
  --failure-kind path_failure --seed-map-trajectories-per-seed 20 \
  --max-episode-steps 1350 --num-workers 4
```

- **路径失败。** `uniform_wrong_turn_v2` 从起点到真实目标取一条四邻最短参考路线，最短路并列时按上、下、左、右取第一步。在进入目标九宫格之前，从所有合格的决策格中均匀抽一个，再从该格的合格错出口中均匀抽一条。起点只有存在错出口时才参与。错出口必须增加到真实目标的最短距离，并能走出满足停止条件的支路。其他等长最短出口属于正确方向。
- **错后停止。** PointMaze 用 PD，AntMaze 用 SAC，依次追踪相邻格中心。走错后，整条参考路线、目标格及其八邻格、已经走过的错支格均禁止进入。`--wrong-branch-cells K` 默认为 10。实际进入第一个错误格计 1 格；进入第 K 个格或原地图上只有来路一个出口的真实死胡同时，在该动作结束处截断。两者同时满足时记为 `length`。环境奖励、真实目标与下一观测照常记录，末步标记为 truncated。达到采集时限但未完成支路、偏离路线、成功或翻倒的尝试均跳过。
- **轨迹核验。** 索引的 `wrong_turn` 包含完整参考路线 `reference`、零基分叉位置 `fork_index`（0 为起步走错）、错支格序列 `branch`、首次进入错支的零基动作 `first_wrong_step` 和停止原因 `length | dead_end`。写入和训练读取时都会按真实地图和实际 xy 重建跨格顺序。AntMaze 另存每个动作的 5 个物理子步坐标 `infos/substep_xy`。新旧策略有独立的版本和内容哈希，已有旧路径语料可用 `--overwrite` 重采。
- **倒地失败。** 用 AntMaze 原有路点控制器、SAC 和动作噪声跑完整回合。整个回合从未成功且至少一次翻倒才能入库。成功标记按动作对齐，跳过 Minari 的 reset info。
- **倒地判定。** 检查动作后的躯干高度及朝向。单位四元数按 `[w,x,y,z]` 排列，躯干高度低于 0.35 且 `1 - 2*(qx² + qy²) < 0` 时判为倒地。姿态四元数无效时沿用高度低于 0.30 的回退条件。这是明显翻倒的单步判定。
- **路线采样。** 打开 `--hard-sample` 时沿用原起终点对、难度权重、top-N 和最长路径限制，每次尝试重新抽一对。不开启时使用环境 reset。倒地采集沿用自然控制器，超出 QIteration 50 格规划范围时使用广度优先搜索。20 格只用于事后分析。
- **预算与续采。** 用正数 `--max-episode-steps` 指定回合时限。AntMaze 也可用 `--use-env-horizon` 按地图选时限，当前作业中的常规地图为 1000 步、`ultra` 为 2000 步。显式传入的 `--max-episode-steps` 优先。每张地图的总尝试预算默认是该图目标条数的 100 倍，`--max-episode-attempts` 可覆盖。配额不足会报告地图及缺口。用同一条命令提高预算可继续，已提交的尝试不重跑。

固定地图沿用注册的数据集名，在版本号前插入 `path_failure` 或 `fall_failure`。例如上面两条 AntMaze 命令分别生成 `antmaze-local-layout-01-fall_failure-v0` 和 `antmaze-local-layout-01-path_failure-v0`。传多个 `--variants` 时每张地图各自占一个同级目录。切换到非默认奖励时保留奖励标签，例如 `pointmaze-local-layoutV2-01-dense-path_failure-v0`。

seed-map 在环境、尺寸和奖励所在的上层目录末尾加失败标签，下一层仍用 `<起始种子>-<结束种子>-<每图条数>`。上面的 PointMaze 示例输出为 `local_datasets/pointmaze-seed-map-v1-random-size9-15-sparse-path_failure/1-34-20/`。

按已有 seed-map 语料的总轨迹数配比采集时，可以保留源目录名，并在清单的 `contract.matched_source` 记录来源、比例与目标总数。`contract.episodes_per_map` 可以是统一条数，也可以是逐图条数字典。例如，1,000 张图各有 25 条原始轨迹，配 15% 路径失败共 3,750 条，其中 750 张图各配 4 条，其余 250 张各配 3 条。

同名目录通过 `manifest.json` 核对采集参数。要同时保留两个不同种子或时限产生的版本，分别指定两个 `--dataset-root`。要重建同一地图和失败类型的数据，可以显式使用 `--overwrite`。

HDF5 中存完整回合。`manifest.json` 描述地图哈希、奖励、采集策略与版本，`index.jsonl` 按轨迹 ID 定位数据。`attempts.jsonl` 同时记录被接受和被丢弃的尝试。`shortest_path_cells` 是起终点最短路径的格边数，`travel_cells` 是实际 xy 路程除以格宽，`travel_cells_to_fall` 是走到首次倒地的实际路程。

要比较长、短路线的倒地失败率，可在自然控制器的全部尝试中按 `shortest_path_cells` 分组，计算各组 `outcome == "fall_failure"` 的比例。要研究“实际走到第 20 格以后是否更容易倒地”，每次尝试的观察区间从出发到 `travel_cells_to_fall` 为止。全程未倒地的尝试观察到 `travel_cells`，分析时计作右删失。

## 训练

把下面的 YAML 作为最后一层 `--config` 传给 `train.py`、`estimate_dataset.py` 或 `baseline_train.py`。将路径替换成采集时打印的完整目录。仓库也提供只取倒地前 200 步的[配置示例](../configs/tools/train.failure-mix.example.yaml)。

```yaml
failure_data_mix:
  enabled: true
  selection_seed: 64
  path_failure:
    dataset_paths: [local_datasets/antmaze-local-layout-01-path_failure-v0]
    episodes_per_map: 20
  fall_failure:
    dataset_paths: [local_datasets/antmaze-local-layout-01-fall_failure-v0]
    episodes_per_map: 10
    pre_fall_steps: 200
    post_fall_steps: 20
```

每类配额默认为 0，只需写需要的类型。相同地图、来源、配额和种子选出相同的失败 ID。`selection_seed` 缺省时继承各训练配置的 `sampling_seed`，跨方法对照可显式填同一个值。同类型的多个 corpus 可以合并抽样，内容完全相同的轨迹只计一次。每张训练地图必须具有足够的匹配轨迹，数量不够会报错。seed-map 的验证专用地图无需生成或提供失败数据。

倒地窗口只作用在显式追加的倒地失败上。前窗口默认 `null`（从回合开始），也可填正整数。导致首次倒地的动作计入前窗口。后窗口默认 20 步，可设为 0。例如第 500 个动作后首次倒地，前 200 后 20 取第 301–520 个动作及相应的 221 个状态。两端不足时只取现有数据。额外裁短的末步标为 truncated 并保留 next state，原始 rewards 和终止语义继续有效。LLM 历史和 GCRL 的未来目标使用裁剪后的轨迹。

LLM 和 MLP-BC 仍以片段里实际执行的动作为监督。基于奖励的 baseline 读取环境给出的原始奖励，GCRL 按各算法原有规则做目标重标。

LLM 选择清单保存在 `exp_configs/<experiment_id>/failure_selection.json`，baseline 保存在本次运行的 `dataset_manifest.json` 的 `failure_data_mix` 字段。清单包含原始轨迹 ID、零基动作区间 `[start,end)`、裁剪前后的 transition 数，以及在选定训练数据中的占比。该占比按 transition 统计，实际 minibatch 继续使用算法既有的采样方式。`max_data_num` 仍是对最终 tokenized 数据的调试上限。LLM 一个 epoch 的批次数会随数据量变化，baseline 的更新次数由 `n_steps` 指定。严格续训会核对失败数据的选择哈希。
