"""Physical CUDA gates for the optional two-slot packed transfer pipeline.

All source weights are synthetic. These checks establish queue/lifetime
correctness on CUDA, not installed-model throughput or language quality.
"""
import hashlib

import pytest
import torch

from qin.gguf_native import GGUFWeightError, Q4_K, Q6_K
from qin.validation import deferred_cuda_validation
from test_bounded_host_staging_cuda import _checkpoint, _memory


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


@pytest.mark.parametrize("kind", [Q4_K, Q6_K])
def test_pipeline_matches_single_slot_for_queued_scalar_and_batched_windows(tmp_path, kind):
    path = tmp_path / "synthetic.gguf"
    reader = _checkpoint(path, kind)
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    vector = torch.linspace(-.7, .9, 256, device="cuda")
    outputs, counters, matched_window_counts = [], [], []
    for mode in ("staged_async", "pipelined_async"):
        with _memory(reader, mode) as memory:
            if memory._fused_backend is None:
                pytest.fail("physical CUDA gate requires the original native fused backend")
            assert memory._fused_backend.kernel_variant == "legacy"
            results = []
            # Keep finite checks on-device until the complete group finishes,
            # as the native decoder does. This exercises cross-call reuse as
            # well as several differently sized windows within each call.
            with deferred_cuda_validation():
                for index in range(6):
                    results.append(memory.projection("weights", vector*(index+1)/7))
                for batch in (1, 4, 8):
                    if batch == 8:
                        # B1/B4 fit the same64KiB row windows in both modes.
                        # B8 needs smaller windows with the second slot in
                        # this deliberately tiny256KiB workspace; bytes and
                        # output math must still agree across that partition.
                        matched_window_counts.append(memory.stats()["staged_transfer_windows"])
                    vectors = torch.stack([vector*(index+1)/batch for index in range(batch)])
                    results.append(memory.projection_batch("weights", vectors))
            torch.cuda.synchronize()
            outputs.append([value.cpu() for value in results])
            stats = memory.stats()
            counters.append(stats)
            multiplier = 2 if mode == "pipelined_async" else 1
            assert stats["packed_staging_slot_capacity_bytes"] == 64 << 10
            assert stats["packed_staging_slot_count"] == multiplier
            assert stats["packed_staging_resident_bytes"] == multiplier*(64 << 10)
            assert stats["packed_staging_capacity_bytes"] == multiplier*(64 << 10)
            assert stats["peak_decode_workspace_estimate"] <= 256 << 10
            assert stats["asynchronous_transfer_bytes"] == stats["host_to_device_bytes"]
            assert stats["host_to_device_bytes"] == 9*reader.tensor_info("weights")["tensor_bytes"]
            assert stats["gpu_resident_bytes"] == 0
    assert all(torch.equal(control, candidate) for control, candidate in zip(*outputs))
    assert matched_window_counts[0] == matched_window_counts[1]
    for key in ("host_to_device_bytes", "source_fetch_bytes", "fused_rows", "fused_projections",
                "projection_batches"):
        assert counters[0][key] == counters[1][key]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == source_hash


def test_pipeline_batch_budget_is_checked_before_source_or_staging_allocation(tmp_path):
    reader = _checkpoint(tmp_path / "synthetic.gguf", Q4_K)
    with _memory(reader, "pipelined_async") as memory:
        # B16 requires163,840B fixed arrays plus131,072B for the two slots,
        # already more than this synthetic fixture's256KiB workspace.
        vectors = torch.ones((16, 256), device="cuda")
        before = memory.stats()
        with pytest.raises(GGUFWeightError, match="one row exceed decode workspace"):
            memory.projection_batch("weights", vectors)
        after = memory.stats()
        assert after["source_fetch_bytes"] == before["source_fetch_bytes"]
        assert after["host_to_device_bytes"] == before["host_to_device_bytes"]
        assert after["packed_staging_resident_bytes"] == 0


def test_pipeline_close_drains_both_real_streams_before_releasing_owners(tmp_path):
    reader = _checkpoint(tmp_path / "synthetic.gguf", Q6_K)
    memory = _memory(reader, "pipelined_async")
    try:
        _, absolute, host, gpu = memory._prepare("weights")
        assert host.is_pinned() and gpu is None
        expected = host[:4096].clone()
        packed = memory._window(absolute, 0, 4096, host=host)
        owning_compute, owning_copy = memory._staging_stream, memory._copy_stream
        output = packed.clone()  # Consumer on the retained default stream.
        compute_complete, copy_complete = torch.cuda.Event(), torch.cuda.Event()
        compute_complete.record(owning_compute)
        copy_complete.record(owning_copy)
        drains = []

        class Witness:
            def __init__(self, name, stream):
                self.name, self.stream, self.cuda_stream = name, stream, stream.cuda_stream

            def synchronize(self):
                assert any(value is host for value in memory._host.values())
                assert memory._staging is not None
                drains.append(self.name)
                self.stream.synchronize()

        memory._staging_stream = Witness("compute", owning_compute)
        memory._copy_stream = Witness("copy", owning_copy)
        memory.close()
        assert drains == ["compute", "copy"]
        assert compute_complete.query() and copy_complete.query()
        assert torch.equal(output.cpu(), expected)
        assert memory.stats()["packed_staging_resident_bytes"] == 0
        assert memory.stats()["host_resident_bytes"] == 0
    finally:
        memory.close()


def test_pipeline_mode_switch_drains_without_discarding_packed_cache(tmp_path):
    reader = _checkpoint(tmp_path / "synthetic.gguf", Q4_K)
    with _memory(reader, "staged_async") as memory:
        vector = torch.linspace(-.2, .3, 256, device="cuda")
        control = memory.projection("weights", vector)
        owners = {key: id(value) for key, value in memory._host.items()}
        original_source_bytes = memory.stats()["source_fetch_bytes"]
        for mode in ("pipelined_async", "staged_async"):
            memory._release_staging()
            assert {key: id(value) for key, value in memory._host.items()} == owners
            memory.host_transfer_mode = mode
            memory.begin_token()
            actual = memory.projection("weights", vector)
            assert torch.equal(actual, control)
            assert memory.stats()["source_fetch_bytes"] == original_source_bytes
            assert memory.stats()["peak_decode_workspace_estimate"] <= 256 << 10


def test_pipeline_rejects_another_compute_stream_before_transfer(tmp_path):
    reader = _checkpoint(tmp_path / "synthetic.gguf", Q4_K)
    with _memory(reader, "pipelined_async") as memory:
        vector = torch.ones(256, device="cuda")
        before = memory.stats()
        with torch.cuda.stream(torch.cuda.Stream()):
            with pytest.raises(GGUFWeightError, match="default CUDA stream"):
                memory.projection("weights", vector)
        after = memory.stats()
        assert after["host_to_device_bytes"] == before["host_to_device_bytes"]
        assert after["source_fetch_bytes"] == before["source_fetch_bytes"]
        assert after["packed_staging_resident_bytes"] == 0
