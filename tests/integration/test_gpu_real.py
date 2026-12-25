"""Real-GPU integration tests (`pytest -m gpu`) — skipped automatically when no GPU exists.

These are the tests the project promised in its CI comment and CHANGELOG ("NvmlBackend
has not been exercised on a real NVIDIA GPU in this release"). They validate the NVML and
nvidia-smi backends, the hardware sampler, and a real `labbox run` recording GPU evidence.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from labbox.config.model import LabboxConfig
from labbox.infrastructure.nvidia import NvmlBackend, SmiBackend, get_backend
from labbox.infrastructure.store import FilesystemStore
from labbox.paths import ProjectLayout
from labbox.recorder.sampler import HardwareSampler

pytestmark = pytest.mark.gpu


def _auto_backend_available() -> bool:
    backend = get_backend("auto")
    available = getattr(backend, "name", "none") != "none"
    backend.close()
    return available


def test_nvml_backend_reads_real_gpu() -> None:
    backend = NvmlBackend()
    ok, reason = backend.open()
    if not ok:
        pytest.skip(f"NVML unavailable: {reason}")
    try:
        info = backend.static_info()
        assert info and info[0].name
        assert (info[0].vram_bytes or 0) > 0
        assert info[0].driver
        samples = backend.sample()
        assert samples
        assert samples[0].memory_total_bytes == info[0].vram_bytes
        assert samples[0].utilization_percent is not None
        assert backend.driver_version()
        runtime = backend.cuda_runtime()
        assert runtime is None or runtime > 0
    finally:
        backend.close()


def test_smi_backend_matches_nvml_units_and_static_info() -> None:
    backend = SmiBackend()
    ok, reason = backend.open()
    if not ok:
        pytest.skip(f"nvidia-smi unavailable: {reason}")
    info = backend.static_info()
    assert info, "nvidia-smi static_info must not be empty on a GPU machine"
    assert (info[0].vram_bytes or 0) > 0
    assert info[0].driver
    samples = backend.sample()
    assert samples
    sample = samples[0]
    assert sample.memory_total_bytes == info[0].vram_bytes
    assert sample.memory_used_bytes is not None
    assert 0 <= sample.memory_used_bytes <= sample.memory_total_bytes
    assert sample.memory_used_bytes % (1024 * 1024) == 0, "memory.used must be converted from MiB to bytes"
    assert sample.utilization_percent is not None and 0 <= sample.utilization_percent <= 100


def test_sampler_records_real_gpu_samples(tmp_path: Path) -> None:
    backend = get_backend("auto")
    if getattr(backend, "name", "none") == "none":
        pytest.skip("no NVIDIA GPU backend available")
    layout = ProjectLayout(tmp_path / "proj")
    layout.labbox_dir.mkdir(parents=True)
    layout.runs_dir.mkdir(parents=True)
    store = FilesystemStore(layout)
    run = layout.run_dir("20261225-000000-gpu")
    store.ensure_run_dirs(run)
    sampler = HardwareSampler(store=store, paths=run, backend=backend, interval_seconds=0.15)
    try:
        sampler.start()
        time.sleep(0.5)
        summary = sampler.stop()
    finally:
        backend.close()
    assert summary.sample_count >= 1
    assert summary.gpu_sample_count >= 1
    lines = [json.loads(line) for line in run.system_samples.read_text(encoding="utf-8").splitlines() if line.strip()]
    gpu_points = [gpu for line in lines for gpu in line.get("gpus", [])]
    assert gpu_points, "system.jsonl must contain real GPU samples"
    assert gpu_points[0]["memory_total_bytes"] > 0
    assert run.system_samples_csv.is_file()
    assert "gpu_mem_used_bytes" in run.system_samples_csv.read_text(encoding="utf-8")


def test_cli_run_records_real_gpu_environment_and_samples(tmp_path: Path) -> None:
    if not _auto_backend_available():
        pytest.skip("no NVIDIA GPU backend available")
    repo = Path(__file__).resolve().parents[2]
    shim = repo / "scripts" / "labbox_dev.py"
    train = repo / "examples" / "train_fake.py"
    project = tmp_path / "proj"
    (project / ".labbox").mkdir(parents=True)
    (project / ".labbox" / "config.toml").write_text(LabboxConfig.default().to_toml(), encoding="utf-8", newline="\n")
    result = subprocess.run(
        [
            sys.executable,
            str(shim),
            "run",
            "--name",
            "gpu-smoke",
            "--sample-interval",
            "0.2",
            "--quiet",
            "--",
            sys.executable,
            str(train),
            "--epochs",
            "2",
            "--sleep",
            "0.3",
            "--out",
            "outputs",
        ],
        cwd=str(project),
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    run_dir = next(p for p in (project / ".labbox" / "runs").iterdir() if "gpu-smoke" in p.name)
    env_doc = json.loads((run_dir / "environment.json").read_text(encoding="utf-8"))
    assert env_doc["gpus"] and env_doc["gpus"][0]["name"]
    assert env_doc["cuda"]["driver"]
    assert env_doc["cuda"]["nvml"] or env_doc["cuda"]["runtime"]
    samples = [
        json.loads(line)
        for line in (run_dir / "samples" / "system.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(line.get("gpus") for line in samples), "run must record at least one GPU sample"
    assert (run_dir / "report.html").is_file()
