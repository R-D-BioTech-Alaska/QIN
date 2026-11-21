"""Physical-CUDA gates for one-buffer packed staging; fixtures are synthetic."""
import hashlib
import struct

import numpy as np
import pytest
import torch

from qin.gguf_matrix import GGUFMatrixRows
from qin.gguf_native import GGUFWeightError, Q4_K, Q6_K
from qin.weight_memory import WeightMemory


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


def _string(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def _checkpoint(path, kind):
    # 1024 independent quantized rows force several 64 KiB staged windows.
    rng = np.random.default_rng(915)
    rows = 1024
    stride = 144 if kind == Q4_K else 210
    packed = rng.integers(0, 256, (rows, stride), dtype=np.uint8)
    scales = rng.uniform(-0.03, 0.03, rows).astype("<f2").view(np.uint8).reshape(rows, 2)
    if kind == Q4_K:
        packed[:, :2] = scales
        packed[:, 2:4] = rng.uniform(0, 0.02, rows).astype("<f2").view(np.uint8).reshape(rows, 2)
    else:
        packed[:, 208:210] = scales
    header = struct.pack("<4sIQQ", b"GGUF", 3, 1, 1)
    header += _string("general.architecture") + struct.pack("<I", 8) + _string("test")
    header += _string("weights") + struct.pack("<IQQIQ", 2, 256, rows, kind, 0)
    header += bytes((-len(header)) % 32)
    path.write_bytes(header + packed.tobytes())
    return GGUFMatrixRows(path, architecture="test")


def _memory(reader, mode):
    return WeightMemory(reader, device="cuda", host_budget_bytes=2 << 20,
        pinned_host_budget_bytes=2 << 20, gpu_budget_bytes=0,
        workspace_bytes=256 << 10, reserve_free_bytes=0,
        host_transfer_mode=mode)


@pytest.mark.parametrize("kind", [Q4_K, Q6_K])
def test_staged_single_and_batch_outputs_are_bit_exact_across_windows(tmp_path, kind):
    path = tmp_path / "synthetic.gguf"
    reader = _checkpoint(path, kind)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    vector = torch.linspace(-0.7, 0.9, 256, device="cuda")
    vectors = torch.stack([vector * (index + 1) / 8 for index in range(8)])
    outputs = []
    for mode in ("blocking", "staged_blocking", "staged_async"):
        with _memory(reader, mode) as memory:
            if memory._fused_backend is None:
                pytest.fail("CUDA is available but the required native fused backend is unavailable")
            scalar = memory.projection("weights", vector)
            batch = memory.projection_batch("weights", vectors)
            torch.cuda.synchronize()
            outputs.append((scalar.cpu(), batch.cpu()))
            stats = memory.stats()
            assert stats["peak_decode_workspace_estimate"] <= 256 << 10
            assert stats["gpu_resident_bytes"] == 0
            if mode != "blocking":
                assert stats["packed_staging_resident_bytes"] == 64 << 10
                assert stats["staged_transfer_windows"] > 2
                assert stats["staged_transfer_bytes"] == 2 * reader.tensor_info("weights")["tensor_bytes"]
            if mode == "staged_async":
                assert stats["asynchronous_transfer_bytes"] == stats["staged_transfer_bytes"]
            else:
                assert stats["asynchronous_transfer_bytes"] == 0
    assert all(torch.equal(scalar, outputs[0][0]) and torch.equal(batch, outputs[0][1])
               for scalar, batch in outputs[1:])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_nondefault_stream_is_rejected_before_checkpoint_or_transfer_work(tmp_path):
    reader = _checkpoint(tmp_path / "synthetic.gguf", Q4_K)
    with _memory(reader, "staged_async") as memory:
        x = torch.ones(256, device="cuda")
        before = memory.stats()
        with torch.cuda.stream(torch.cuda.Stream()):
            with pytest.raises(GGUFWeightError, match="default CUDA stream"):
                memory.projection("weights", x)
        after = memory.stats()
        assert after["source_fetch_bytes"] == before["source_fetch_bytes"]
        assert after["host_to_device_bytes"] == before["host_to_device_bytes"]
        assert after["packed_staging_resident_bytes"] == 0


def test_close_waits_for_pending_pinned_source_copy(tmp_path):
    reader = _checkpoint(tmp_path / "synthetic.gguf", Q6_K)
    memory = _memory(reader, "staged_async")
    try:
        _, absolute, host, gpu = memory._prepare("weights")
        assert host.is_pinned() and gpu is None
        expected = host[:4096].clone()
        packed = memory._window(absolute, 0, 4096, host=host)
        owning_stream = memory._staging_stream
        complete = torch.cuda.Event()
        complete.record(owning_stream)
        drains = []

        class OwningStreamWitness:
            cuda_stream = owning_stream.cuda_stream

            def synchronize(self):
                # Observe the actual close boundary. A later packed.cpu()
                # alone would synchronize even if close had omitted its fence.
                assert any(value is host for value in memory._host.values())
                assert memory._staging is not None
                drains.append("sources retained before real stream drain")
                owning_stream.synchronize()

        memory._staging_stream = OwningStreamWitness()
        memory.close()
        assert drains == ["sources retained before real stream drain"]
        assert complete.query()  # Must be complete before any .cpu() can wait.
        assert torch.equal(packed.cpu(), expected)
        assert memory.stats()["host_resident_bytes"] == 0
        assert memory.stats()["packed_staging_resident_bytes"] == 0
    finally:
        memory.close()
