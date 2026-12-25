"""SmiBackend parsing/units regression tests (no real GPU needed)."""

from __future__ import annotations

import pytest

from labbox.infrastructure.nvidia import SmiBackend


class FakeSmi(SmiBackend):
    def __init__(self, responses: dict[str, str]) -> None:
        super().__init__(executable="nvidia-smi")
        self.responses = responses
        self.calls: list[list[str]] = []

    def _call(self, args, timeout: float = 5.0):  # type: ignore[override]
        self.calls.append(list(args))
        query = str(args[0])
        for key, value in self.responses.items():
            if key in query:
                return True, value
        return False, ""


def test_smi_static_info_parses_nounits_output_and_never_uses_mib_format() -> None:
    backend = FakeSmi(
        {"--query-gpu=name,memory.total,uuid,driver_version": "NVIDIA GeForce RTX 3090, 24576, GPU-abc, 610.88\n"}
    )
    info = backend.static_info()
    assert len(info) == 1
    assert info[0].name == "NVIDIA GeForce RTX 3090"
    assert info[0].vram_bytes == 24576 * 1024 * 1024
    assert info[0].uuid == "GPU-abc"
    assert info[0].driver == "610.88"
    assert backend.calls and backend.calls[0][1] == "--format=csv,noheader,nounits"
    assert "MiB" not in " ".join(backend.calls[0])


def test_smi_sample_converts_memory_used_to_bytes() -> None:
    backend = FakeSmi({"--query-gpu=index": "0, 11, 1332, 24576, 48, 23.26\n"})
    samples = backend.sample()
    assert len(samples) == 1
    sample = samples[0]
    assert sample.index == 0
    assert sample.utilization_percent == 11.0
    assert sample.memory_used_bytes == 1332 * 1024 * 1024
    assert sample.memory_total_bytes == 24576 * 1024 * 1024
    assert sample.temperature_c == 48.0
    assert sample.power_w == pytest.approx(23.26)
