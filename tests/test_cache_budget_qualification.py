"""No-GPU protocol checks for admission, byte conservation and session cleanup."""
from __future__ import annotations

from contextlib import nullcontext
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cache_budget_qualification",
    ROOT / "benchmarks/qualify_cache_budget_20261121.py")
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def observation(free=16 << 30):
    return dict(global_gpu=dict(source="nvml_device_global", free_bytes=free, total_bytes=16 << 30),
                host_available_bytes=64 << 30, process_rss_bytes=1024)


def cache_stats(gib):
    gpu = driver.BASELINE_GPU_BYTES if gib == 6 else 12 * driver.GIB - 32768
    return dict(host_budget_bytes=24 * driver.GIB, gpu_budget_bytes=gib * driver.GIB,
        pinned_host_budget_bytes=12 * driver.GIB, workspace_budget_bytes=driver.WORKSPACE,
        host_resident_bytes=driver.PACKED_HOST_BYTES, gpu_resident_bytes=gpu,
        pinned_host_resident_bytes=driver.PACKED_HOST_BYTES-gpu,
        pinned_host_allocation_failures=0, host_admission_rejections=0,
        host_transfer_mode="staged_async", packed_staging_slot_count=1,
        packed_staging_slot_capacity_bytes=64 << 20, packed_staging_capacity_bytes=64 << 20,
        packed_staging_resident_bytes=64 << 20, kernel_variant_active="legacy")


class AdmissionTests(unittest.TestCase):
    def test_declared_floor_keeps_all_reserves_and_the_larger_observed_allowance(self):
        plan = driver.admission_plan(12, 1292157056, 1400000000)
        self.assertEqual(plan["noncache_allowance_bytes"], 1400000000)
        self.assertEqual(plan["gpu_reserve_bytes"], 768 << 20)
        self.assertEqual(plan["workspace_bytes"], 256 << 20)
        self.assertEqual(plan["required_global_free_bytes"],
            (12 << 30) + 1400000000 + (1 << 30) + (64 << 20))
        with self.assertRaises(ValueError):
            driver.admission_plan(12, -1)

    def test_fresh_guard_rejects_one_byte_short_or_unknown_physical_accounting(self):
        plan = driver.admission_plan(12, 1292157056)
        driver.require_headroom(observation(plan["required_global_free_bytes"]), plan)
        for bad in (observation(plan["required_global_free_bytes"] - 1), observation()):
            if bad["global_gpu"]["free_bytes"] == 16 << 30:
                bad["global_gpu"]["source"] = "context_only"
            with self.assertRaises(RuntimeError):
                driver.require_headroom(bad, plan)

    def test_full_residency_and_the_single_staging_slot_are_required(self):
        for gib in (6, 12):
            self.assertTrue(driver.cache_configuration_matches(cache_stats(gib), gib))
        for key, value in (("gpu_resident_bytes", 11 << 30),
                           ("gpu_resident_bytes", (12 << 30) + 1),
                           ("gpu_budget_bytes", 13 << 30),
                           ("packed_staging_slot_count", 2),
                           ("pinned_host_allocation_failures", 1)):
            bad = cache_stats(12)
            bad[key] = value
            self.assertFalse(driver.cache_configuration_matches(bad, 12))

    def test_noncache_allowance_uses_lowest_global_free_not_allocator_claims(self):
        session = dict(resource_observations=[observation(15 << 30), observation(8 << 30), observation(9 << 30)],
                       warmed_memory=dict(gpu_resident_bytes=6 << 30))
        self.assertEqual(driver.noncache_growth(session), 1 << 30)


class TrafficTests(unittest.TestCase):
    @staticmethod
    def case(gib, processed):
        case = dict(memory_after=cache_stats(gib), processed_ids=list(range(processed)))
        expected = driver.expected_traffic(case, 2880)
        case["work_delta"] = dict(host_to_device_bytes=expected["total_host_to_device_bytes"],
                                  source_fetch_bytes=expected["embedding_transfer_bytes"])
        case["transfer_delta"] = dict(staged_transfer_bytes=expected["packed_weight_transfer_bytes"],
                                      asynchronous_transfer_bytes=expected["packed_weight_transfer_bytes"])
        return case

    def test_weight_passes_and_embedding_bytes_are_separate_for_both_languages(self):
        for processed in (8, 12):
            before, candidate = self.case(6, processed), self.case(12, processed)
            self.assertTrue(driver.traffic_matches(before, 2880))
            self.assertTrue(driver.traffic_matches(candidate, 2880))
            expected = driver.expected_traffic(candidate, 2880)
            self.assertEqual(expected["embedding_transfer_bytes"], processed * 2880)
            self.assertEqual(expected["weight_passes"], 8)
            self.assertLess(candidate["transfer_delta"]["staged_transfer_bytes"],
                            before["transfer_delta"]["staged_transfer_bytes"])

    def test_hidden_copy_or_missing_embedding_accounting_fails(self):
        for section, key in (("work_delta", "host_to_device_bytes"),
                             ("work_delta", "source_fetch_bytes"),
                             ("transfer_delta", "staged_transfer_bytes"),
                             ("transfer_delta", "asynchronous_transfer_bytes")):
            case = self.case(12, 12)
            case[section][key] += 1
            self.assertFalse(driver.traffic_matches(case, 2880))


class FakeMemory:
    def __init__(self):
        self._fused_backend = SimpleNamespace(kernel_variant="legacy")
        self.host_transfer_mode = "staged_async"
        self.reserve_free_bytes, self.reserve_host_free_bytes = driver.GPU_RESERVE, driver.HOST_RESERVE
        self.closed = False
        self._staging = self._staging_stream = self._copy_stream = None
        self._pipeline_ready = self._pipeline_consumed = self._pipeline_pending_slot = None
        self._pipeline_consumed_valid = [False, False]
        self._pipeline_next_slot = 0

    def _cuda_available_bytes(self):
        return 16 << 30

    def _source_bytes(self):
        pass

    def stats(self):
        return dict(closed=self.closed, host_resident_bytes=0, gpu_resident_bytes=0,
                    pinned_host_resident_bytes=0, packed_staging_resident_bytes=0)


class SessionCleanupTests(unittest.TestCase):
    def exercise_failed_request(self, *, close_fails=False):
        events = []
        class Runtime:
            def __init__(self, *args, **kwargs):
                events.append(("create", kwargs["gpu_budget_gib"]))
                self.decoder = SimpleNamespace(weight_memory=FakeMemory())
                self.tokenizer = SimpleNamespace(encode=lambda prompt: [760])
                self.initialization_seconds = .01
            def close(self):
                events.append("close")
                if close_fails:
                    raise RuntimeError("synthetic close failure")
                self.decoder.weight_memory.closed = True
        torch = SimpleNamespace(cuda=SimpleNamespace(
            synchronize=lambda: events.append("sync"), empty_cache=lambda: events.append("empty_cache"),
            memory_allocated=lambda: 0, memory_reserved=lambda: 0))
        session = dict(variant="control_before", gpu_gib=6)
        references = {language: dict(input_token_ids=[760]) for language in ("english", "arabic")}
        with patch.dict(sys.modules, {"torch": torch, "qin.runtime": SimpleNamespace(QINRuntime=Runtime)}), \
                patch.object(driver, "observe_resources", side_effect=lambda monitor: observation()), \
                patch.object(driver.staging, "no_listener"), patch.object(driver.staging, "phase"), \
                patch.object(driver.staging, "cold_source_progress", side_effect=lambda memory: nullcontext()), \
                patch.object(driver.staging, "case", side_effect=LookupError("synthetic warmup failure")), \
                patch.object(driver.gc, "collect", side_effect=lambda: events.append("gc")):
            with self.assertRaises(RuntimeError if close_fails else LookupError):
                driver.run_session(session, Path("unused"), references, object(), object(),
                    driver.time.perf_counter()+60, driver.admission_plan(6, 1 << 30), dict(cases=[]))
        return events, session

    def test_request_failure_closes_and_releases_before_another_session_can_start(self):
        events, session = self.exercise_failed_request()
        self.assertEqual(events, [("create", 6), "close", "gc", "sync", "empty_cache"])
        self.assertTrue(session["runtime_closed"])
        self.assertTrue(session["cleanup_complete"])

    def test_failed_close_cannot_report_cleanup_or_force_allocator_release(self):
        events, session = self.exercise_failed_request(close_fails=True)
        self.assertEqual(events, [("create", 6), "close"])
        self.assertFalse(session["runtime_closed"])
        self.assertFalse(session["cleanup_complete"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
