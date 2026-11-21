"""Pinned cache admission preserves original bytes, budgets and fallback."""
from pathlib import Path
import os
import runpy

import numpy as np
import pytest
import torch

from qin.gguf_native import GGUFWeightError
from qin.weight_memory import WeightMemory

_checkpoint = runpy.run_path(str(Path(__file__).with_name("test_weight_memory.py")))["_checkpoint"]
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


def test_pinned_budget_is_nonnegative_and_within_host_budget(tmp_path):
    reader = _checkpoint(tmp_path / "model.gguf")
    for budget in (-1, 1025, True):
        with pytest.raises(GGUFWeightError):
            WeightMemory(reader, device="cpu", host_budget_bytes=1024,
                         pinned_host_budget_bytes=budget)


@CUDA
def test_streamed_pinned_cache_preserves_bytes_and_obeys_its_budget(tmp_path):
    reader = _checkpoint(tmp_path / "model.gguf")
    capacity = reader.tensor_info("q4")["tensor_bytes"]
    with WeightMemory(reader, device="cuda", host_budget_bytes=1 << 20,
                      gpu_budget_bytes=0, workspace_bytes=32 << 10,
                      pinned_host_budget_bytes=capacity,
                      reserve_free_bytes=0) as memory:
        vector = torch.linspace(-0.5, 0.5, 256, device="cuda")
        first = memory.projection("q4", vector)
        _, key, absolute, size = memory._info("q4")
        assert memory._host[key].is_pinned()
        np.testing.assert_array_equal(
            memory._host[key].numpy(),
            np.frombuffer(reader.gguf._read(absolute, size), dtype=np.uint8))
        source_bytes = memory.stats()["source_fetch_bytes"]
        torch.testing.assert_close(memory.projection("q4", vector), first, rtol=0, atol=0)
        assert memory.stats()["source_fetch_bytes"] == source_bytes
        memory.projection("q6", vector)
        _, other, _, _ = memory._info("q6")
        assert not memory._host[other].is_pinned()
        stats = memory.stats()
        assert stats["pinned_host_resident_bytes"] == capacity
        assert stats["pinned_host_resident_tensors"] == 1
        assert stats["pinned_host_resident_bytes"] <= stats["pinned_host_budget_bytes"]
        assert stats["host_resident_bytes"] <= stats["host_budget_bytes"]
        assert stats["gpu_resident_bytes"] == 0
        assert stats["peak_decode_workspace_estimate"] <= stats["workspace_budget_bytes"]


@CUDA
def test_gpu_admissible_tensor_does_not_consume_pinned_host_budget(tmp_path):
    reader = _checkpoint(tmp_path / "model.gguf")
    with WeightMemory(reader, device="cuda", host_budget_bytes=1 << 20,
                      gpu_budget_bytes=1 << 20, workspace_bytes=32 << 10,
                      pinned_host_budget_bytes=1 << 20,
                      reserve_free_bytes=0) as memory:
        memory.projection("q4", torch.ones(256, device="cuda"))
        _, key, _, _ = memory._info("q4")
        assert key in memory._gpu
        assert not memory._host[key].is_pinned()
        assert memory.stats()["pinned_host_resident_bytes"] == 0


@CUDA
def test_pinning_failure_falls_back_to_valid_pageable_source(tmp_path, monkeypatch):
    reader = _checkpoint(tmp_path / "model.gguf")
    original_empty = torch.empty

    def limited_empty(*args, **kwargs):
        if kwargs.get("pin_memory"):
            raise RuntimeError("controlled pinned allocation denial")
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", limited_empty)
    with WeightMemory(reader, device="cuda", host_budget_bytes=1 << 20,
                      gpu_budget_bytes=0, workspace_bytes=32 << 10,
                      pinned_host_budget_bytes=1 << 20,
                      reserve_free_bytes=0) as memory:
        x = torch.ones(256, device="cuda")
        first = memory.projection("q4", x)
        torch.testing.assert_close(memory.projection("q4", x), first, rtol=0, atol=0)
        _, key, absolute, size = memory._info("q4")
        assert not memory._host[key].is_pinned()
        np.testing.assert_array_equal(
            memory._host[key].numpy(),
            np.frombuffer(reader.gguf._read(absolute, size), dtype=np.uint8))
        assert memory.stats()["pinned_host_resident_bytes"] == 0
        assert memory.stats()["pinned_host_allocation_failures"] == 1
        assert "controlled pinned allocation denial" in memory.stats()["pinned_host_note"]


@CUDA
def test_pinned_small_tensor_stays_immutable_and_source_bound(tmp_path):
    path = tmp_path / "model.gguf"
    reader = _checkpoint(path)
    with WeightMemory(reader, device="cuda", host_budget_bytes=1 << 20,
                      gpu_budget_bytes=0, workspace_bytes=32 << 10,
                      pinned_host_budget_bytes=1 << 20,
                      reserve_free_bytes=0) as memory:
        value = memory.tensor("conv")
        value.zero_()
        assert memory.tensor("conv")[0, 1].item() == 1
        assert memory.stats()["pinned_host_resident_bytes"] == 64 * 4
        stamp = path.stat()
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 2_000_000_000))
        with pytest.raises(GGUFWeightError, match="identity changed"):
            memory.tensor("conv")

