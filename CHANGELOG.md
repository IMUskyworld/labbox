# Changelog

All notable changes to LabBox are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

详见 `DEVELOPMENT.md` §25.4（2026-12-25 真机复测与硬化，RTX 3090 / 驱动 610.88 / Windows 11；测试数 423 → 439）。

### Fixed

- `labbox doctor --check-llm` 之前只调用 `describe()` 打印 `reachable`，从未真正请求端点；改为真实发送只读 `GET {base_url}/models`（鉴权、错误脱敏、回环绕过代理），不可达/鉴权失败以 problem + 退出码 1 报告。
- `SmiBackend.static_info()` 使用被当前 nvidia-smi 拒绝的 `--format=csv,noheader,MiB` 导致返回空列表；改为 `csv,noheader,nounits`，并在 PATH 缺失时回退 Windows `System32\nvidia-smi.exe`。
- `SmiBackend.sample()` 把 `memory.used`（MiB）直接当字节返回；统一换算为 bytes，与 NVML 口径一致。
- 指标方向推断把 `mapping_loss` / `accuracy_loss` 误判为 maximize；改为 minimize token 优先、`map` 仅匹配独立词或 `map50` 形式。
- 0–100 百分比口径指标（如 `accuracy 70 → 71`）的 delta 曾显示为 `+100pp`；现在按两侧数值判断分数/百分数口径，正确显示 `+1pp`。
- 复现性评分 `deps_reproducible` 的锁文件检查此前恒为假（恒 `partial`）；环境采集器现在检测常见锁文件或全量 `==` 固定的 `requirements.txt` 并写入 `package_source`。
- 数据集 `fast_manifest` 对 <128 字节文件未按 §8.4“只算一次完整 hash”处理；改为整文件一次 sha256（`tail_digest=None`）。
- 复现性评分 `hardware_identified` 在只有 NVML 报告的 CUDA 版本（无 torch runtime）时记为 partial 且文案称“CUDA runtime unknown”；现在接受 `cuda.runtime` 或 `cuda.nvml` 并在 reason 中写明来源。
- 真 GPU 主机上 `scripts/verify_mvp.py` 第 7 条（无 GPU 时核心功能仍可用）恒 FAIL；改为显式执行 `labbox run --no-gpu` 验证降级路径，3090 主机恢复 10/10。
- 管道 / 非 TTY 下 Rich 在 80 列折断长路径（`report` 输出的 `report.html` 被拆行并导致测试失败）；CLI 控制台启用 `soft_wrap=True`。
- `OpenAICompatibleProvider` 请求回环端点（本地 vLLM / LM Studio / Ollama）在系统代理开启时会被代理劫持；回环地址现在绕过环境代理。
- 英文界面/报告里残留的中文用户可见文案（`git_dirty` 诊断、混淆因素提示、`run_in_progress` 记录说明、`doctor` 的 stale run 提示）统一改为英文，与全英文报告和 CLI 保持一致。

### Added

- 真卡测试套件 `tests/integration/test_gpu_real.py`（`pytest -m gpu`，无 GPU 自动跳过）：真实 NVML 后端、真实 nvidia-smi 后端与单位、`HardwareSampler` 真实采样、`labbox run` 真实 GPU 环境与采样记录。
- `pyproject.toml` 的 pytest 配置补充 `pythonpath = ["src", "tests"]`，中文路径下可不依赖 editable install 直接从源码跑测试。

### Changed

- CI、`scripts/check.ps1` 与 `DEVELOPMENT.md` 的格式门禁统一为 `ruff format --check src tests scripts examples`，并格式化存量文件。
- README 改为默认英文主版本（`README.md`）+ 中文完整版（`README.zh-CN.md`）顶部互链。

## [0.1.0] - 2026-10-20

First public release. **Supported platform: Windows 11.**

### Added

- `labbox init` — project bootstrap, `.labbox/config.toml`, `.gitignore` entry, capability report.
- `labbox run --name NAME -- <command>` — zero-instrumentation recording of a training process:
  raw exit code preservation, stdout/stderr byte-for-byte forwarding, environment snapshot,
  Git state, CPU/RAM/GPU sampling, metrics, artifacts, dataset manifest, config values,
  diagnostics, offline HTML report, and `reproduce.ps1` / `reproduce.sh`.
- `labbox list` / `labbox show` — browse recorded runs and inspect their files.
- `labbox compare A B` — structured diff facts (`F-xxx`), diagnostics, and metric deltas;
  explicitly distinguishes facts, inference, missing evidence, and incomparable cases.
- `labbox report` — single-file, offline HTML report with no remote assets.
- `labbox explain` — optional OpenAI-compatible LLM layer that can only cite fact IDs;
  disabled by default, with `--dry-run` showing what would be sent.
- `labbox doctor` — checks Git, GPU, psutil, config, LLM endpoint, and stale runs.
- `labbox clean` — list and delete run directories with confirmation, `--dry-run`,
  `--keep-last`, and `--older-than`.
- `labbox --version`.
- Windows Ctrl+C handling: runs finalize as `interrupted`, raw exit code `0xC000013A`
  is normalized to `130`, and partial records remain explainable.

### Known limitations

- Only Windows 11 is verified. POSIX code paths exist but are not part of the release contract.
- `NvmlBackend` has not been exercised on a real NVIDIA GPU in this release (core features work
  without a GPU; GPU fields are recorded as `unknown`).
- No metric inference from free-form logs: a run without structured metrics reports
  `METRICS_MISSING`.
- Large checkpoints are not copied by default, and files above the hash threshold are deferred.
- `compare` extracts config values only from YAML, JSON, and TOML.
