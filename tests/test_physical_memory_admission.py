"""Global GPU admission remains conservative without requiring test hardware."""
from pathlib import Path
import os
import runpy
from types import SimpleNamespace

import pytest
import torch

from qin.device_memory import DeviceMemoryUnavailable
from qin.gguf_native import GGUFWeightError
from qin.weight_memory import WeightMemory

_checkpoint = runpy.run_path(str(Path(__file__).with_name("test_weight_memory.py")))["_checkpoint"]


class Monitor:
    def __init__(self, *free_values):
        self.values = list(free_values)
        self.reads = self.closes = 0

    def read(self):
        self.reads += 1
        value = self.values.pop(0) if len(self.values) > 1 else self.values[0]
        if isinstance(value, Exception):
            raise value
        return dict(source="nvml_device_global", free_bytes=value,
                    total_bytes=16 << 30, used_bytes=(16 << 30) - value,
                    gpu_uuid="GPU-1b70f6a8-a9c7-bfab-84aa-316640513d45",
                    driver_model="WDDM", is_reservation=False)

    def close(self):
        self.closes += 1


def simulated_cuda(tmp_path, monkeypatch, monitor):
    # All storage starts on CPU; only admission accounting is simulated.
    reader = _checkpoint(tmp_path / "model.gguf")
    memory = WeightMemory(reader, device="cpu", host_budget_bytes=1 << 20,
                          workspace_bytes=32 << 10, reserve_free_bytes=0)
    memory.device = torch.device("cuda:0")
    memory.gpu_budget_bytes = 12 << 30
    memory._physical_monitor = monitor
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (15 << 30, 16 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 2 << 30)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    return memory


def test_cpu_never_opens_global_gpu_monitor(tmp_path, monkeypatch):
    def prohibited(*args):
        pytest.fail("CPU inference must not query a GPU monitor")
    monkeypatch.setattr("qin.weight_memory._physical_device_monitor", prohibited)
    reader = _checkpoint(tmp_path / "model.gguf")
    with WeightMemory(reader, device="cpu", workspace_bytes=32 << 10) as memory:
        memory.begin_token()
        assert memory._cuda_available_bytes() == 0
        assert memory.stats()["physical_gpu_queries"] == 0
        assert memory.stats()["physical_gpu_memory"]["available_bound_bytes"] is None


def test_global_free_is_not_inflated_by_allocator_reserves(tmp_path, monkeypatch):
    monitor = Monitor(8 << 20)
    with simulated_cuda(tmp_path, monkeypatch, monitor) as memory:
        memory._refresh_physical_memory()
        assert memory._cuda_available_bytes() == 8 << 20
        for _ in range(100):
            memory._check_workspace()
        assert monitor.reads == 1  # No NVML query at each projection check.
        memory.begin_token()
        assert monitor.reads == 2
        assert memory.stats()["physical_gpu_queries"] == 2
    assert monitor.closes == 1


def test_low_cached_headroom_declines_without_repeated_queries(tmp_path, monkeypatch):
    monitor = Monitor(16 << 10, 8 << 20)
    with simulated_cuda(tmp_path, monkeypatch, monitor) as memory:
        memory._refresh_physical_memory()
        monkeypatch.setattr(torch, "empty", lambda *a, **k: pytest.fail("unsafe allocation"))
        for index in range(8):
            assert memory._gpu_tensor(("candidate", index), 0, 1024, None) is None
        assert monitor.reads == 1
        assert memory.stats()["gpu_resident_bytes"] == 0
        assert memory.stats()["source_fetch_bytes"] == 0
        memory.begin_token()
        assert monitor.reads == 2
        assert memory._cuda_available_bytes() == 8 << 20


def test_fresh_observation_can_reject_previously_plausible_admission(tmp_path, monkeypatch):
    monitor = Monitor(8 << 20, 16 << 10)
    with simulated_cuda(tmp_path, monkeypatch, monitor) as memory:
        memory._refresh_physical_memory()
        monkeypatch.setattr(torch, "empty", lambda *a, **k: pytest.fail("unsafe allocation"))
        assert memory._gpu_tensor(("candidate",), 0, 1024, None) is None
        assert monitor.reads == 2
        assert memory.stats()["gpu_admission_rejections"] == 1
        assert memory.stats()["gpu_resident_bytes"] == 0


def test_admission_debits_bound_and_cache_hit_does_not_query(tmp_path, monkeypatch):
    size = 1728
    monitor = Monitor(1 << 20, 1 << 20, (1 << 20) - size)
    with simulated_cuda(tmp_path, monkeypatch, monitor) as memory:
        memory._refresh_physical_memory()
        host = torch.arange(size, dtype=torch.int64).to(torch.uint8)
        original_empty = torch.empty

        def cpu_storage_for_simulated_allocation(*args, **kwargs):
            kwargs["device"] = "cpu"
            return original_empty(*args, **kwargs)

        monkeypatch.setattr(torch, "empty", cpu_storage_for_simulated_allocation)
        key = ("candidate",)
        value = memory._gpu_tensor(key, 0, size, host)
        torch.testing.assert_close(value, host, rtol=0, atol=0)
        assert memory._physical_free_bound == (1 << 20) - size
        assert memory._gpu_tensor(key, 0, size, host) is value
        assert monitor.reads == 2
        memory.begin_token()
        assert monitor.reads == 3
        assert memory.stats()["gpu_resident_bytes"] == size


def test_unknown_accounting_invalidates_previous_positive_bound(tmp_path, monkeypatch):
    monitor = Monitor(8 << 20, DeviceMemoryUnavailable("controlled query failure"))
    with simulated_cuda(tmp_path, monkeypatch, monitor) as memory:
        memory._refresh_physical_memory()
        with pytest.raises(GGUFWeightError, match="global GPU memory accounting"):
            memory.begin_token()
        assert memory._physical_free_bound is None
        with pytest.raises(GGUFWeightError, match="global GPU memory accounting"):
            memory._cuda_available_bytes()
        assert "controlled query failure" in memory.stats()["physical_gpu_memory"]["note"]


@pytest.mark.parametrize("observation", [0, DeviceMemoryUnavailable("startup query failure")])
def test_constructor_failure_closes_monitor_and_checkpoint(tmp_path, monkeypatch, observation):
    path = tmp_path / "model.gguf"
    reader = _checkpoint(path)
    monitor = Monitor(observation)
    monkeypatch.setattr("qin.weight_memory._physical_device_monitor", lambda device: monitor)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (15 << 30, 16 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    with pytest.raises(GGUFWeightError):
        WeightMemory(reader, device="cuda:0", kernel_backend="torch",
                     workspace_bytes=32 << 10, reserve_free_bytes=0)
    assert monitor.closes == 1
    # Windows refuses this rename while the mmap remains open.
    renamed = path.with_suffix(".closed.gguf")
    path.rename(renamed)
    assert renamed.is_file()


@pytest.mark.parametrize("provider_kind", ["legacy", "native", "structured_wrapper"])
def test_decoder_token_hook_keeps_legacy_and_structured_provider_compatibility(provider_kind):
    from qin.qwen35_text_decoder import Qwen35NativeTextDecoder, Qwen35NativeTextState
    from qin.learned_projection import GuardedStructuredMemory

    class Legacy:
        def __init__(self):
            self.source_checks = self.tokens = 0
        def assert_source(self):
            self.source_checks += 1

    class Native(Legacy):
        def begin_token(self):
            self.tokens += 1
            self.assert_source()

    provider = Legacy() if provider_kind == "legacy" else Native()
    exposed = provider
    if provider_kind == "structured_wrapper":
        exposed = object.__new__(GuardedStructuredMemory)
        exposed.base = provider
    engine = object.__new__(Qwen35NativeTextDecoder)
    engine.device = "cpu"
    engine.checkpoint_key = ("test",)
    engine.topology = SimpleNamespace(block_kind=lambda layer: "gated_deltanet")
    engine.weight_memory = exposed
    engine.embed_token = lambda token_id: torch.ones(5120)
    engine.delta = SimpleNamespace(forward_step=lambda x, state, layer, device: (x, state))
    state = Qwen35NativeTextState([None] * 64, checkpoint_key=engine.checkpoint_key)
    _, partial, logits = engine.forward_token(1, state, max_layers=1, include_logits=False)
    assert partial.completed_layers == 1 and logits is None
    assert provider.source_checks == 1
    assert provider.tokens == (0 if provider_kind == "legacy" else 1)

