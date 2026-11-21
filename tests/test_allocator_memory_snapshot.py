"""Allocator admission guards with public API doubles; no CUDA is required."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qin.weight_memory import WeightMemory
from qin.gguf_native import GGUFWeightError


MISSING = object()


def snapshot(reserved, allocated):
    return {"reserved_bytes": {"all": {"current": reserved}},
            "allocated_bytes": {"all": {"current": allocated}}}


def provider(physical=1000, device_type="cuda"):
    memory = WeightMemory.__new__(WeightMemory)
    memory.device = SimpleNamespace(type=device_type, index=0)
    memory._physical_free_bound = physical
    return memory


def api(data=MISSING, *, free=100, reserved=400, allocated=390):
    cuda = SimpleNamespace(mem_get_info=Mock(return_value=(free, 2000)),
        memory_reserved=Mock(return_value=reserved), memory_allocated=Mock(return_value=allocated))
    if data is not MISSING:
        cuda.memory_stats_as_nested_dict = Mock(return_value=data)
    return SimpleNamespace(cuda=cuda)


class AllocatorSnapshotTests(unittest.TestCase):
    def test_equivalent_bounds_with_one_snapshot_and_no_flattened_helpers(self):
        for free, reserved, allocated, physical in (
                (100, 300, 200, 1000), (100, 300, 200, 150),
                (100, 0, 0, 1000), (100, 100, 300, 1000),
                (100, 3 << 60, 0, 50), (0, 300, 100, 1000),
                (0, 0, 0, 500), (100, 300, 200, 0)):
            with self.subTest(values=(free, reserved, allocated, physical)):
                memory = provider(physical)
                torch = api(snapshot(reserved, allocated), free=free)
                with patch.dict(sys.modules, torch=torch):
                    actual = memory._cuda_available_bytes()
                self.assertEqual(actual, min(free + max(0, reserved - allocated), physical))
                torch.cuda.mem_get_info.assert_called_once_with(memory.device)
                torch.cuda.memory_stats_as_nested_dict.assert_called_once_with(memory.device)
                torch.cuda.memory_reserved.assert_not_called()
                torch.cuda.memory_allocated.assert_not_called()

    def test_each_check_observes_fresh_device_and_allocator_values(self):
        memory = provider(1000)
        torch = api(snapshot(0, 0))
        torch.cuda.mem_get_info.side_effect = [(100, 2000), (10, 2000)]
        torch.cuda.memory_stats_as_nested_dict.side_effect = [snapshot(300, 100), snapshot(100, 90)]
        with patch.dict(sys.modules, torch=torch):
            self.assertEqual(memory._cuda_available_bytes(), 300)
            self.assertEqual(memory._cuda_available_bytes(), 20)
        self.assertEqual(torch.cuda.mem_get_info.call_count, 2)
        self.assertEqual(torch.cuda.memory_stats_as_nested_dict.call_count, 2)

    def test_missing_or_changed_schema_falls_back_both_counters(self):
        # A known reserved counter must not be mixed with another snapshot's
        # allocated counter when the second field is missing or malformed.
        for data in (None, {}, [], {"reserved_bytes": {"all": {"current": 10000}}},
                     {"reserved_bytes": None}, {"reserved_bytes": {"all": {"current": 10000}},
                                               "allocated_bytes": {"all": {}}}):
            with self.subTest(data=data):
                memory = provider()
                torch = api(data)
                with patch.dict(sys.modules, torch=torch):
                    self.assertEqual(memory._cuda_available_bytes(), 110)
                torch.cuda.memory_stats_as_nested_dict.assert_called_once_with(memory.device)
                torch.cuda.memory_reserved.assert_called_once_with(memory.device)
                torch.cuda.memory_allocated.assert_called_once_with(memory.device)

    def test_nested_counters_require_nonnegative_builtin_integers(self):
        for invalid in (True, False, -1, 1.0, float("nan"), "100", None):
            for field in ("reserved_bytes", "allocated_bytes"):
                with self.subTest(value=invalid, field=field):
                    data = snapshot(10000, 0)
                    data[field]["all"]["current"] = invalid
                    memory = provider()
                    torch = api(data)
                    with patch.dict(sys.modules, torch=torch):
                        self.assertEqual(memory._cuda_available_bytes(), 110)
                    self.assertEqual(torch.cuda.memory_reserved.call_count, 1)
                    self.assertEqual(torch.cuda.memory_allocated.call_count, 1)

    def test_unavailable_api_keeps_existing_public_fallback(self):
        for availability in ("absent", "noncallable", "not_implemented"):
            with self.subTest(availability=availability):
                memory = provider()
                torch = api()
                if availability == "noncallable":
                    torch.cuda.memory_stats_as_nested_dict = None
                elif availability == "not_implemented":
                    torch.cuda.memory_stats_as_nested_dict = Mock(side_effect=NotImplementedError)
                with patch.dict(sys.modules, torch=torch):
                    self.assertEqual(memory._cuda_available_bytes(), 110)
                torch.cuda.memory_reserved.assert_called_once_with(memory.device)
                torch.cuda.memory_allocated.assert_called_once_with(memory.device)

    def test_invalid_fallback_counters_fail_closed(self):
        for invalid in (True, -1, 1.0, float("nan"), "100", None):
            for field in ("reserved", "allocated"):
                with self.subTest(value=invalid, field=field):
                    torch = api(**{field: invalid})
                    with patch.dict(sys.modules, torch=torch), self.assertRaisesRegex(
                            GGUFWeightError, "invalid CUDA allocator byte counters"):
                        provider()._cuda_available_bytes()

    def test_native_query_errors_are_not_hidden_by_fallback(self):
        torch = api(snapshot(0, 0))
        torch.cuda.memory_stats_as_nested_dict.side_effect = RuntimeError("native allocator failure")
        with patch.dict(sys.modules, torch=torch), self.assertRaisesRegex(RuntimeError, "native allocator failure"):
            provider()._cuda_available_bytes()
        torch.cuda.memory_reserved.assert_not_called()
        torch.cuda.memory_allocated.assert_not_called()

    def test_missing_physical_observation_still_fails_before_any_capacity_query(self):
        torch = api(snapshot(1 << 40, 0))
        with patch.dict(sys.modules, torch=torch), self.assertRaisesRegex(GGUFWeightError, "global GPU memory"):
            provider(None)._cuda_available_bytes()
        torch.cuda.mem_get_info.assert_not_called()
        torch.cuda.memory_stats_as_nested_dict.assert_not_called()

    def test_cpu_guard_does_not_query_cuda(self):
        torch = api(snapshot(1 << 40, 0))
        with patch.dict(sys.modules, torch=torch):
            self.assertEqual(provider(None, "cpu")._cuda_available_bytes(), 0)
        torch.cuda.mem_get_info.assert_not_called()
        torch.cuda.memory_stats_as_nested_dict.assert_not_called()


if __name__ == "__main__":
    unittest.main()
