# Google Colab 实验执行指南（Colab CLI + Google Drive API v3）

本文档记录本仓库通过官方 `google-colab-cli` 在 Google Colab 上运行远程训练/评估的标准合规流程，面向 AI Agent 与人工操作。

---

## 1. 硬性约束与安全铁律（执行前必读）

1. **禁止在 Colab VM 内运行 `rclone`（且禁止任何改名/伪装规避手段）**
   - 自 2026-12-12 起，Google Colab 后端会对运行 `rclone` 传输数据的实例自动撤销会话（参见 `googlecolab/google-colab-cli#364`，实测 CPU/GPU、付费套餐均在 ~10–80s 内被强杀，`unassign` 返回 404）。
   - **正确分工**：本机管理网盘文件可继续使用 `rclone`（远端名 `gdrive:`）；**Colab VM 内一律使用纯官方 Google Drive REST API v3（Python `requests`）**拉取数据与回传产物。
2. **严格控费，随用随关**
   - 所有命令必须显式指定会话名 `-s <name>`。
   - 任何自动化脚本都必须带 `trap 'colab stop -s <name> ...' EXIT` 清理保护。
   - 任务结束后**必须**运行 `colab stop -s <name>`，再运行 `colab sessions && colab usage` 确认 `Active assignments: 0` 且 `Usage rate: 0.00/hr`。
   - 冒烟测试、环境验证、数据拉取验证优先使用**不带 `--gpu` 的免费/极低费率 CPU 实例**，确认无误后再开 GPU 实例。
3. **凭据零泄漏**
   - 严禁将 `~/.config/rclone/rclone.conf`、`~/.local/share/python_keyring/`、OAuth `client_id` / `client_secret` / `refresh_token` / `access_token` 写入仓库、打印到 stdout/stderr 或留在日志中。
   - 传给 Colab 的临时 OAuth JSON 必须 `chmod 600`，上传后立即删除本机临时文件；Colab VM 内读入内存后立即 `unlink`。
4. **禁止 AI 自动调用交互式命令**
   - `colab auth` 与 `colab drivemount` 需要人工在终端/浏览器完成交互授权，AI 不得自动调用。如遇凭据过期，请暂停并提示用户本机手动执行 `colab usage` 或 `colab login`。

---

## 2. 本机前置环境与账号架构

### 2.1 本机已配置工具

| 工具 | 路径 / 配置 | 用途 |
|---|---|---|
| `colab` CLI | `~/.local/bin/colab`（`google-colab-cli 0.8.1`，`uv tool install --python 3.12 --with keyrings.alt google-colab-cli`） | 管控 Colab 实例、上传下载文件、执行代码、查询余额 |
| Headless Keyring | `~/.config/python_keyring/keyringrc.cfg`（`keyrings.alt.file.PlaintextKeyring`，凭据目录权限 `700`） | 无桌面 Linux 持久化保存 `colab` OAuth token |
| `rclone`（仅本机） | `~/.local/bin/rclone`（`v1.76.1`），配置 `~/.config/rclone/rclone.conf`，远端名 `gdrive:` | 本机侧上传数据集、检查/拉回 Colab 回传的实验产物 |

### 2.2 账号关系与 GPU 卡型

- **算力与存储账号解耦**：`colab` CLI 使用 Colab 订阅账号的 OAuth 凭据，Drive API v3 使用 `~/.config/rclone/rclone.conf` 中个人 Google Cloud OAuth 凭据（自有 Desktop Client ID，不受共享限速影响）。两个 Google 账号相同或不同均可正常工作。
- **可用 `--gpu` 参数**：当前账号支持 `T4`、`L4`、`G4`、`A100`（`H100` 不可用；省略 `--gpu` 为标准 CPU 实例）。
  - **注意**：`--gpu` 传入未识别卡名在部分 CLI 版本可能静默回退到高价卡，务必精确填写 `T4` / `L4` / `G4` / `A100`。

---

## 3. 网盘数据集布局与离线加载约定

当前 Google Drive 目录 `gdrive:llm_offline_datasets/` 已备妥自包含 M16 精简数据集：

| 文件名 | 大小 | 说明 |
|---|---:|---|
| `local_datasets_m16_small.tar` | 4.315 GiB（4,632,924,160 B） | 80 个无损压缩 HDF5：32 张 M16 正常图（含 `D4RL/` 7 张官方图）各 300 条 + 48 个 M16 失败语料各 500 条 |
| `local_datasets_m16_small.tar.sha256` | 95 B | SHA-256 校验文件 |
| `m16_small_README.md` | 5.2 KiB | 数据集清单与采样对齐说明（与本机 `local_datasets_m16_small/README.md` 同步） |

解压到 Colab VM 的 `/content/local_datasets_m16_small` 后，训练/评估必须**同时**设置以下两项才能做到 100% 离线零下载：

```bash
export MINARI_DATASETS_PATH=/content/local_datasets_m16_small
```

并在 YAML 覆盖文件中设置：

```yaml
local_dataset_root: /content/local_datasets_m16_small
# 如混入失败数据，同时将 failure_data_mix.*.dataset_paths 指向 /content/local_datasets_m16_small/...
```

> **如果不设置 `MINARI_DATASETS_PATH`**，7 张官方 D4RL 地图会触发 Minari 重新联网下载（约 3.18 GiB）。

### 实测传输基准（2026-12-19，Colab CPU Standard）

| 方式 | 4.315 GiB 拉取耗时 | 平均速度（峰值） | 服务端存活 | 结论 |
|---|---:|---:|---|---|
| Colab 内跑 `rclone` | 65.77s | 67.2 MiB/s | ❌ ~80s 被强杀 | **禁用** |
| Drive API v3 单流 | 455.76s | 9.7 MiB/s | ✅ 全程稳定 | 过慢，不推荐 |
| **Drive API v3 8 线程分片** | **36.02s** | **122.7 MiB/s（峰值 204.3）** | **✅ 全程稳定** | **标准方案** |

配合 SHA-256 校验（~19s）与 `tar -xf` 解压（~33s），**~90 秒内即可完成 4.315 GiB 数据就绪**；解压后可立即 `rm -f /content/local_datasets_m16_small.tar` 释放磁盘空间。

---

## 4. 标准端到端操作流程

### Step 0：开机前核验余额与活跃实例

```bash
colab sessions && colab usage
```

确认无异常滞留实例、余额充足后再开机。

### Step 1：开机、注册自动关机保护并注入临时 OAuth 凭据

在自动化脚本中使用 `trap cleanup EXIT` 兜底，确保无论成功、失败或中断都会释放 VM 并删除本机临时凭据：

```bash
set -euo pipefail
SESSION_NAME="exp-m16-t4"
TMP_CRED="$(mktemp)"
chmod 600 "$TMP_CRED"

cleanup() {
  rm -f "$TMP_CRED"
  colab stop -s "$SESSION_NAME" || true
  colab sessions || true
  colab usage || true
}
trap cleanup EXIT

# 仅提取 OAuth 必要字段，绝不输出到终端或日志
python3 - "$TMP_CRED" <<'PY'
import configparser, json, pathlib, sys
cp = configparser.ConfigParser()
cp.read(pathlib.Path.home() / ".config/rclone/rclone.conf")
sec = cp["gdrive"]
tok = json.loads(sec["token"])
out = {
    "client_id": sec["client_id"],
    "client_secret": sec["client_secret"],
    "refresh_token": tok["refresh_token"],
    "token_uri": "https://oauth2.googleapis.com/token",
}
pathlib.Path(sys.argv[1]).write_text(json.dumps(out), encoding="utf-8")
PY

# 冒烟测试不加 --gpu（CPU）；正式训练按需传 --gpu T4 / L4 / G4 / A100
colab new -s "$SESSION_NAME" --gpu T4
colab upload -s "$SESSION_NAME" "$TMP_CRED" /content/.gdrive_oauth.json
rm -f "$TMP_CRED"
```

### Step 2：VM 内通过官方 Google Drive REST API v3 拉取数据与回写产物

Colab VM 内使用自带的 `requests`（无需额外装包），按以下核心模式实现：

1. **认证与自动刷新**：从 `/content/.gdrive_oauth.json` 读取 `client_id` / `client_secret` / `refresh_token` 后立刻 `CRED_PATH.unlink(missing_ok=True)`；通过 `POST https://oauth2.googleapis.com/token` 获取短期 `access_token`。长时训练若后续需要定期回传 checkpoint，保留内存中的刷新函数并在 401 或超过 ~45 分钟时自动刷新 `access_token`。
2. **8 线程 HTTP Range 分片下载**：
   - 先用 `GET https://www.googleapis.com/drive/v3/files` 按目录名 `llm_offline_datasets` 与文件名查到 `id` 和精确 `size`。
   - 对大于 16 MiB 的文件，按 **64 MiB 分片** 切分 `[start, end]`，用 `ThreadPoolExecutor(max_workers=8)` 并发请求 `GET https://www.googleapis.com/drive/v3/files/{file_id}?alt=media` 并带请求头 `Range: bytes={start}-{end}`。
   - 目标文件用 `os.ftruncate(fd, total_size)` 预分配，各线程用 `os.pwrite(fd, chunk, offset)` 原地写入（零竞态、零额外磁盘占用）。
   - 严格校验返回状态码为 `206 Partial Content` 与总字节数一致；对 `429/5xx`/连接异常做指数退避重试；每 10s `print(..., flush=True)` 输出进度。
3. **分块 Resumable Upload 回传网盘**：
   - 将训练产物（checkpoint、eval_results、config、日志）打包为 `.tar` 或 `.tar.gz` 后，调用 `POST https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable` 初始化上传会话并获取 `Location` URL。
   - 按 32 MiB（256 KiB 的整数倍）逐块 `PUT` 并带 `Content-Range: bytes {start}-{end}/{total}`，遇到 5xx/超时重试；上传完成后用 `GET https://www.googleapis.com/drive/v3/files/{id}?fields=id,name,size,md5Checksum` 核验完整性。

完整可复用 Python 参考模板（下载 + 校验 + 解压 + 分块回传）：

```python
import concurrent.futures
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter

CRED_PATH = Path("/content/.gdrive_oauth.json")


class DriveClient:
    def __init__(self, creds: dict):
        self._creds = dict(creds)
        self._lock = threading.Lock()
        self._token = ""
        self._expires_at = 0.0
        self.refresh_token()

    def refresh_token(self) -> str:
        with self._lock:
            resp = requests.post(
                self._creds.get("token_uri", "https://oauth2.googleapis.com/token"),
                data={
                    "client_id": self._creds["client_id"],
                    "client_secret": self._creds["client_secret"],
                    "refresh_token": self._creds["refresh_token"],
                    "grant_type": "refresh_token",
                },
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            self._token = data["access_token"]
            self._expires_at = time.monotonic() + max(int(data.get("expires_in", 3600)) - 300, 60)
            return self._token

    @property
    def token(self) -> str:
        if time.monotonic() >= self._expires_at:
            return self.refresh_token()
        return self._token

    def session(self, pool_size: int = 4) -> requests.Session:
        sess = requests.Session()
        sess.mount("https://", HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size))
        sess.headers.update({"Authorization": f"Bearer {self.token}"})
        return sess

    def ensure_folder(self, name: str, parent_id: str | None = None) -> str:
        sess = self.session()
        q = f"name = '{name}' and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
        if parent_id:
            q += f" and '{parent_id}' in parents"
        r = sess.get("https://www.googleapis.com/drive/v3/files", params={"q": q, "fields": "files(id,name)"}, timeout=30)
        r.raise_for_status()
        files = r.json().get("files", [])
        if files:
            return files[0]["id"]
        meta = {"name": name, "mimeType": "application/vnd.google-apps.folder"}
        if parent_id:
            meta["parents"] = [parent_id]
        cr = sess.post("https://www.googleapis.com/drive/v3/files", json=meta, params={"fields": "id"}, timeout=30)
        cr.raise_for_status()
        return cr.json()["id"]

    def list_folder(self, folder_id: str) -> dict[str, dict]:
        sess = self.session()
        r = sess.get(
            "https://www.googleapis.com/drive/v3/files",
            params={"q": f"'{folder_id}' in parents and trashed = false", "pageSize": 1000, "fields": "files(id,name,size,md5Checksum)"},
            timeout=30,
        )
        r.raise_for_status()
        return {f["name"]: f for f in r.json().get("files", [])}

    def download_parallel(
        self,
        file_id: str,
        dest: Path,
        total_size: int,
        *,
        num_workers: int = 8,
        part_size: int = 64 * 1024 * 1024,
        read_chunk: int = 4 * 1024 * 1024,
        max_retries: int = 4,
    ) -> int:
        url = f"https://www.googleapis.com/drive/v3/files/{file_id}"
        if total_size <= 16 * 1024 * 1024 or num_workers <= 1:
            sess = self.session(2)
            with sess.get(url, params={"alt": "media"}, stream=True, timeout=(30, 120)) as resp:
                resp.raise_for_status()
                written = 0
                with open(dest, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=read_chunk):
                        if chunk:
                            f.write(chunk)
                            written += len(chunk)
            if written != total_size:
                raise RuntimeError(f"Size mismatch: {written} != {total_size}")
            return written

        ranges = [(p, min(p + part_size - 1, total_size - 1)) for p in range(0, total_size, part_size)]
        fd = os.open(str(dest), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o644)
        os.ftruncate(fd, total_size)
        lock = threading.Lock()
        progress = {"bytes": 0, "last_log": time.perf_counter()}
        t_start = progress["last_log"]
        tls = threading.local()

        def fetch_range(start: int, end: int) -> int:
            expected = end - start + 1
            for attempt in range(1, max_retries + 1):
                sess = getattr(tls, "sess", None)
                if sess is None:
                    sess = self.session(4)
                    tls.sess = sess
                sess.headers["Authorization"] = f"Bearer {self.token}"
                offset, got = start, 0
                try:
                    with sess.get(
                        url,
                        params={"alt": "media"},
                        headers={"Range": f"bytes={start}-{end}"},
                        stream=True,
                        timeout=(30, 120),
                    ) as resp:
                        if resp.status_code == 401:
                            self.refresh_token()
                            raise requests.HTTPError("401 refreshed", response=resp)
                        if resp.status_code in (429, 500, 502, 503, 504):
                            raise requests.HTTPError(f"Transient HTTP {resp.status_code}", response=resp)
                        if resp.status_code != 206:
                            raise RuntimeError(f"Expected 206, got {resp.status_code}")
                        for chunk in resp.iter_content(chunk_size=read_chunk):
                            if not chunk:
                                continue
                            view = memoryview(chunk)
                            while view:
                                n = os.pwrite(fd, view, offset)
                                offset += n
                                got += n
                                view = view[n:]
                            with lock:
                                progress["bytes"] += len(chunk)
                                now = time.perf_counter()
                                if now - progress["last_log"] >= 10.0:
                                    done = progress["bytes"]
                                    speed = done / (1024**2) / max(now - t_start, 1e-6)
                                    print(f"  {done / (1024**3):.3f} GiB ({100.0 * done / total_size:.1f}%) @ {speed:.1f} MiB/s", flush=True)
                                    progress["last_log"] = now
                    if got != expected:
                        raise RuntimeError(f"Short read {start}-{end}: {got} != {expected}")
                    return got
                except Exception:
                    if got:
                        with lock:
                            progress["bytes"] -= got
                    if attempt == max_retries:
                        raise
                    time.sleep(min(2**attempt, 10))
            raise RuntimeError("Unreachable")

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as ex:
                total_got = sum(f.result() for f in [ex.submit(fetch_range, s, e) for s, e in ranges])
        finally:
            os.close(fd)
        if total_got != total_size:
            raise RuntimeError(f"Total size mismatch: {total_got} != {total_size}")
        return total_got

    def upload_resumable(
        self,
        local_path: Path,
        folder_id: str,
        remote_name: str | None = None,
        *,
        chunk_size: int = 32 * 1024 * 1024,  # 必须为 256 KiB 的整数倍
    ) -> dict:
        total = local_path.stat().st_size
        name = remote_name or local_path.name
        sess = self.session()
        init = sess.post(
            "https://www.googleapis.com/upload/drive/v3/files",
            params={"uploadType": "resumable", "fields": "id,name,size,md5Checksum"},
            headers={
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Type": "application/octet-stream",
                "X-Upload-Content-Length": str(total),
            },
            json={"name": name, "parents": [folder_id]},
            timeout=30,
        )
        init.raise_for_status()
        upload_url = init.headers["Location"]

        offset = 0
        with open(local_path, "rb") as f:
            while offset < total:
                sess.headers["Authorization"] = f"Bearer {self.token}"
                data = f.read(chunk_size)
                end = offset + len(data) - 1
                resp = sess.put(
                    upload_url,
                    headers={
                        "Content-Type": "application/octet-stream",
                        "Content-Length": str(len(data)),
                        "Content-Range": f"bytes {offset}-{end}/{total}",
                    },
                    data=data,
                    timeout=(30, 300),
                )
                if resp.status_code in (200, 201):
                    return resp.json()
                if resp.status_code != 308:
                    resp.raise_for_status()
                offset = end + 1
        raise RuntimeError("Upload finished without final metadata response")


# 启动示例：加载并立刻删除盘上凭据 -> 拉取 -> 校验 -> 解压 -> 删除 tar
creds = json.loads(CRED_PATH.read_text(encoding="utf-8"))
CRED_PATH.unlink(missing_ok=True)
drive = DriveClient(creds)
del creds

ds_folder = drive.ensure_folder("llm_offline_datasets")
files = drive.list_folder(ds_folder)
for fname, workers in [("local_datasets_m16_small.tar.sha256", 1), ("local_datasets_m16_small.tar", 8)]:
    meta = files[fname]
    drive.download_parallel(meta["id"], Path("/content") / fname, int(meta["size"]), num_workers=workers)

subprocess.run(["sha256sum", "-c", "local_datasets_m16_small.tar.sha256"], cwd="/content", check=True)
subprocess.run(["tar", "-xf", "/content/local_datasets_m16_small.tar", "-C", "/content"], check=True)
Path("/content/local_datasets_m16_small.tar").unlink(missing_ok=True)
```

### Step 3：同步代码与安装依赖

- **打包上传本机代码快照**（避免把 `local_datasets*`、`checkpoints`、`results*`、`.git` 传上去）：
  ```bash
  git archive --format=tar.gz -o /tmp/repo_code.tar.gz HEAD
  colab upload -s "$SESSION_NAME" /tmp/repo_code.tar.gz /content/repo_code.tar.gz
  rm -f /tmp/repo_code.tar.gz
  ```
  如有未提交修改，改用 `tar --exclude=.git --exclude='local_datasets*' --exclude='checkpoints*' --exclude='results*' --exclude='baseline_runs*' ...` 打包工作区。
- **在 VM 内解压并安装本仓库 `crossmaze`**：
  ```bash
  mkdir -p /content/llm_offline && tar -xzf /content/repo_code.tar.gz -C /content/llm_offline
  pip install -q --no-deps -e /content/llm_offline
  ```
- **按实验类型补齐依赖**：
  - **LLM 训练/评估**：在 Colab 自带 PyTorch+CUDA 基础上安装 `gymnasium==1.2.3 gymnasium-robotics==1.4.2 minari==0.5.3 unsloth transformers peft accelerate pyyaml`（先查 Colab 已有版本，避免覆盖 CUDA PyTorch）。
  - **d3rlpy Baselines**：按 [baselines/README.md](../baselines/README.md) 锁定顺序安装 `gymnasium==1.2.3 gymnasium-robotics==1.4.2 minari==0.5.3`，再 `pip install --no-deps d3rlpy==2.8.1` 及所需纯 Python 依赖。
  - **JAX/Flax GCRL**：Colab 通常已预装 CUDA 版 JAX/Flax，仅补装 `gymnasium==1.2.3 gymnasium-robotics==1.4.2 minari==0.5.3` 等缺失项即可。
  - 每次新装完依赖后先跑一次 `nvidia-smi` + `torch.cuda.is_available()`（或 `jax.devices()`）核验 GPU 可用性。

### Step 4：执行训练与防断连实践

1. **`--timeout` 必设**：`colab exec` 默认 `--timeout 30.0` 是**无输出静默超时**。数据拉取、安装依赖、模型加载、训练一律传 `--timeout 0`（或 `--timeout 600`），且输出加 `flush=True` / `PYTHONUNBUFFERED=1`。
2. **超过 30 分钟的训练必须防 1 小时断连**：
   - `google-colab-cli` 缓存的 runtime proxy token 有效期约 1 小时，且瞬时网络波动可能导致 `colab exec` 报 `Connection was lost`（即使服务端任务仍在跑）。
   - 长任务应满足三点：
     1. 后台落盘日志：`PYTHONUNBUFFERED=1 nohup python ... > /content/train.log 2>&1 &`。
     2. **定期将 checkpoint / eval 结果 / 日志打包通过 `DriveClient.upload_resumable(...)` 回传到 `gdrive:llm_offline_runs/<experiment_id>/`**，绝不只存在 `/content/` 临时盘。
     3. 如遇 `Connection was lost` 或 `401/404`，先执行 `colab sessions && colab usage` 确认服务端实例是否仍在运行/计费，避免产生孤儿实例。

### Step 5：产物核验与强制关机

```bash
# 1. 本机确认产物已完整回传网盘
rclone lsl gdrive:llm_offline_runs/<experiment_id>/

# 2. 立即关闭实例
colab stop -s "$SESSION_NAME"

# 3. 必须核验归零
colab sessions && colab usage
```

看到 `No active sessions found on server`、`Active assignments: 0`、`Usage rate: 0.00/hr` 才算完成收尾。

---

## 5. 常见故障速查

| 现象 | 原因 | 正确处理 |
|---|---|---|
| 运行 `rclone` 后 10–80s `Connection was lost` 且 `unassign` 返回 404 | Colab 后端自 2026-12-12 起自动撤销含 `rclone` 传输的会话（Issue #364） | 彻底不在 VM 内运行 `rclone`，改用第 4 节的官方 Drive API v3 |
| Drive API 下载仅 ~9.7 MiB/s | Google Drive 单 TCP 流限速 | 改用 8 线程 HTTP `Range` 分片下载（64 MiB/片），实测 ~122 MiB/s |
| `colab exec` 报 `Timeout waiting for output: no message from the kernel for 30s` | 未覆盖默认 `--timeout 30.0` 或子进程未刷新 stdout | 传 `--timeout 0`（或 `--timeout 600`），并启用 `flush=True` / `PYTHONUNBUFFERED=1` |
| 本机 `colab` 报 `NoKeyringError` / `fail.Keyring` | 无桌面 Linux 缺少文件型 keyring 后端 | 确认 `google-colab-cli` 安装了 `keyrings.alt` 且 `~/.config/python_keyring/keyringrc.cfg` 配置正常 |
| 超过 1 小时后 `colab exec` 报 401/404，本地会话消失 | CLI proxy token 过期导致本地 prune，服务端 VM 可能仍在计费 | 立即查 `colab sessions && colab usage`，确认 `Active assignments: 0`；如服务端仍存活，到 Colab 网页端或重新发现后终止 |
| 同账号且人工在场时希望原生挂载网盘 | 官方支持交互式 FUSE 挂载 | 由用户在终端手动运行 `colab drivemount -s <name>` 并浏览器点选授权（AI 不要自动触发） |
