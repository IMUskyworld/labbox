# LabBox

[English](./README.md) | [简体中文](./README.zh-CN.md)

[![ci](https://github.com/IMUskyworld/labbox/actions/workflows/ci.yml/badge.svg)](https://github.com/IMUskyworld/labbox/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)

> Local-first, zero-instrumentation recorder and differ for AI training experiments.

```bash
labbox run --name baseline -- python train.py --epochs 20
labbox run --name no-amp  -- python train.py --epochs 20 --amp false
labbox compare baseline no-amp
```

> **Status:** `v0.1.0` · Windows 11 · MVP acceptance 10/10 (`python scripts/verify_mvp.py`) · GPU path verified on a real RTX 3090 (driver 610.88) via `pytest -m gpu`

LabBox does not try to replace MLflow / W&B / DVC. It answers one question:

> Why did yesterday's experiment work and today's not? What actually changed between two runs? Does the evidence support a claim about the metric delta?

Design constraints (full spec in [DEVELOPMENT.md](DEVELOPMENT.md)):

- **Evidence before explanation**: the rule engine establishes facts first; an LLM may only cite fact IDs when explaining, never infer causation.
- **Never break training**: a failed recording step must not affect training; the training process's exit code is returned unchanged.
- **Local-first**: all data is written to `.labbox/runs/` inside the project; no network request is made by default.

---

## Installation

**LabBox must not be installed into the environment you train in.** It reads that environment from the outside (see §14.3 and [ADR 0001](docs/adr/0001-separate-install-and-cross-interpreter-probe.md)):

```bash
uv tool install labbox        # or pipx install labbox
```

There is one measured Windows pitfall: **LabBox itself must be installed under a pure ASCII path**. An editable install writes a `.pth` file that `site.py` decodes with the system locale encoding (cp936 on Chinese Windows); with a non-ASCII install path, `labbox.exe` fails with `ModuleNotFoundError: No module named 'labbox'`. The recorded user project may live at any path (including CJK) and is unaffected. See §16.3 for details.

Development environment:

```bash
uv venv && uv pip install -e ".[dev]"
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/check.ps1     # ruff + pyright + pytest + MVP audit
# CJK/space paths where editable install breaks: run from source instead
python scripts/labbox_dev.py <command>      # or rely on pytest pythonpath = ["src", "tests"]
```

## Commands

| Command | Purpose |
|---|---|
| `labbox init` | Create `.labbox/config.toml`, add `.gitignore` entry, print a machine capability report |
| `labbox --version` | Print version; does not need an initialized project |
| `labbox run --name NAME -- <command>` | Run and record an experiment; exit code matches the original command |
| `labbox list` / `labbox show RUN` | Browse recorded runs |
| `labbox compare A B [--json] [--save]` | Structured diff facts (`F-xxx`) and diagnostics |
| `labbox report RUN` | Generate a single-file offline HTML report |
| `labbox explain RUN [--against B] [--dry-run]` | Optional LLM explanation; `--dry-run` shows exactly what would be sent |
| `labbox doctor [--check-llm]` | Check Git / GPU / psutil / config / LLM endpoint; `--check-llm` sends a real read-only `GET {base_url}/models` probe |
| `labbox clean` | List and delete run directories (`--list`, `--dry-run`, `--keep-last`, `--older-than`, `--all`, `--yes`) |

## What is inside a run directory

```text
.labbox/runs/20260922-153012-baseline/
├── run.json                  status, timing, exit code (raw + normalized), index links
├── environment.json          OS / Python / torch etc. versions / CUDA / driver / GPU / CPU / RAM / Git / redacted env vars
├── command.txt               original command
├── metrics.json              final and best values (explicitly reports metrics_missing when absent; never guesses)
├── dataset-manifest.json     data digest and strategy
├── config-values.json        hyperparameter values + the source of each value
├── artifacts.json            checkpoint path/size/hash (not copied by default; oversized files are not hashed)
├── diagnostics.json          diagnostics + reproducibility checklist
├── report.html               offline report
├── reproduce.ps1 / .sh       verification and printing only; never modifies the environment
├── logs/                    stdout.log (raw bytes), stdout.plain.log (ANSI stripped), stderr.log, events.jsonl
└── samples/system.jsonl     GPU utilization/VRAM/temperature/power + CPU/RAM time series (also samples/system.csv)
```

Machine-readable schemas for all JSON documents are generated from code and live in [docs/schemas](docs/schemas/).

## What LabBox will NOT do

These "will nots" are part of the product:

- It will not claim that the `fast_manifest` digest proves data content is unchanged (it covers relative path + size + first/last 64 bytes; mtime is deliberately excluded — see [ADR 0002](docs/adr/0002-dataset-digest-excludes-mtime.md); files smaller than 128 bytes are hashed once in full).
- It will not "guess" metrics from arbitrary log text. Without structured metrics it reports `METRICS_MISSING`.
- It will not say "the accuracy drop was caused by X". When several variables changed together it only reports that the comparison cannot attribute the delta to any single one ([ADR 0003](docs/adr/0003-evidence-before-explanation.md)).
- It sends nothing by default. The LLM layer is off by default; once enabled it sends structured facts only; `--dry-run` previews the payload.
- It does not copy large checkpoints, install drivers, or modify your venv.

## Environment requirements

- Python ≥ 3.11 (`tomllib` in the standard library reads the config)
- **Current release and verification scope: Windows 11.** POSIX code paths remain in the source, but are unverified and out of release scope
- All core features work without an NVIDIA GPU (GPU fields become `unknown` / `disabled`)
- Optional: `nvidia-smi` / `nvidia-ml-py` for GPU collection (loopback/local LLM endpoints bypass system HTTP proxies); `git` for code state

## Known limitations

1. **Real-GPU path (`NvmlBackend` / `SmiBackend` / hardware sampler) is now covered by `pytest -m gpu`** and was run on an RTX 3090 with driver 610.88 on 2026-12-25 (4 tests passed); a full real CIFAR/YOLO training run with LabBox is still a follow-up exercise, not a protocol gap.
2. **Console interrupt (Ctrl+C) is verified in a real terminal** (`scripts/spike_process.py` 16/16): the run is finalized as `interrupted`, all 9 file categories land on disk, and the exit code is normalized to 130 (raw `0xC000013A`). Headless environments (CI containers) skip those two cases and report them as `SKIP`. The two platform traps found along the way (Ctrl+Break killing the process outright; `CREATE_NEW_PROCESS_GROUP` disabling Ctrl+C for the group) are recorded in §16.3-7 and handled in code.
3. **Random seeds set inside the script are invisible from outside.** Without instrumentation `torch.manual_seed(7)` cannot be observed; LabBox marks it `unknown` instead of guessing. Passing `--seed 7` on the command line is recorded.
4. `compare` extracts config values only from YAML / JSON / TOML; Hydra composition, INI, and in-code defaults are out of scope.
5. **Only verified on Windows.** POSIX branches (`SIGINT` process groups, `reproduce.sh`) stay in the code base, but this release does not promise Linux/macOS support and CI runs `windows-latest` only.

## Testing

```bash
pytest -q -m "not gpu"          # core and integration tests (435 tests)
pytest -q -m gpu                # real GPU tests (4 tests; auto-skipped when no GPU is present)
python scripts/verify_mvp.py    # checks every DEVELOPMENT.md §21 MVP definition (10 PASS)
python scripts/bench_overhead.py
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/check.ps1
```

## Documentation

- [DEVELOPMENT.md](DEVELOPMENT.md) — product spec, data protocols, architecture, executable §21 MVP definition, §25 verification status (including the 2026-12-25 hardening pass in §25.4)
- [docs/adr/](docs/adr/) — architecture decision records
- [docs/schemas/](docs/schemas/) — JSON schemas exported from the Pydantic models
- [CHANGELOG.md](CHANGELOG.md)

## License

MIT, see [LICENSE](LICENSE).
