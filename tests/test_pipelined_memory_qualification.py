"""Tiny protocol checks for the driver; no Torch/CUDA/model execution."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pipelined_qualification",
    ROOT / "benchmarks/qualify_pipelined_memory_20261121.py")
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


class PinnedFixture:
    def is_pinned(self):
        return True

    def numel(self):
        return 8192


class MemoryFixture:
    def __init__(self):
        self.host_transfer_mode = "staged_async"
        self.workspace_bytes = 256 << 20
        self._staging_capacity = 64 << 20
        self.device = "synthetic-device"
        self._host, self._gpu = {"owned-pinned": PinnedFixture()}, {"owned-gpu": object()}
        self._counts = {key: 0 for key in driver.staging.WORK}
        self._counts["physical_gpu_queries"] = 0
        self.events = []
        self._release_staging()
        self.events.clear()

    def _release_staging(self):
        self.events.append("release")
        self._staging = self._staging_stream = self._copy_stream = None
        self._pipeline_ready = self._pipeline_consumed = self._pipeline_pending_slot = None
        self._pipeline_consumed_valid = [False, False]
        self._pipeline_next_slot = 0

    def _refresh_physical_memory(self):
        self.events.append("refresh")
        self._counts["physical_gpu_queries"] += 1

    def _check_transfer_stream(self):
        self.events.append("stream_check")

    def _check_workspace(self):
        self.events.append("workspace_check")

    def _window(self, absolute, start, count, *, host):
        if absolute != 0 or start != 0 or count != 4096 or host is not self._host["owned-pinned"]:
            raise AssertionError("unexpected synthetic setup transfer")
        self.events.append("copy4096")
        self._staging = self._staging_stream = object()
        if self.host_transfer_mode == "pipelined_async":
            self._copy_stream = object()
            self._pipeline_ready = [object(), object()]
            self._pipeline_consumed = [object(), object()]
            self._pipeline_pending_slot = 0
            self._pipeline_next_slot = 1
        self._counts["host_to_device_bytes"] += count
        return object()

    def stats(self):
        slots = 2 if self.host_transfer_mode == "pipelined_async" else 1
        return dict(self._counts, **driver.EXPECTED_CACHE,
            host_transfer_mode=self.host_transfer_mode,
            packed_staging_slot_count=slots,
            packed_staging_slot_capacity_bytes=self._staging_capacity,
            packed_staging_capacity_bytes=slots*self._staging_capacity,
            packed_staging_resident_bytes=slots*self._staging_capacity if self._staging is not None else 0)


def torch_fixture(memory):
    return SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda device: memory.events.append("sync")))


class ModeBoundaryTests(unittest.TestCase):
    def test_drain_precedes_mode_setup_and_excluded_copy(self):
        memory = MemoryFixture()
        owners = driver.cache_owners(memory)
        with patch.dict(sys.modules, torch=torch_fixture(memory)):
            record = driver.configure_mode(memory, "pipelined_async")
        self.assertEqual(memory.events, ["release", "refresh", "stream_check", "workspace_check", "copy4096", "sync"])
        self.assertEqual(driver.cache_owners(memory), owners)
        self.assertTrue(record["drained_before_mutation"])
        self.assertEqual(record["setup_copy_work_delta"]["host_to_device_bytes"], 4096)
        self.assertEqual(record["after"]["packed_staging_resident_bytes"], 128 << 20)
        self.assertEqual(record["after"]["packed_staging_slot_capacity_bytes"], 64 << 20)

    def test_mode_context_restores_on_success_and_exception(self):
        for fails in (False, True):
            with self.subTest(fails=fails):
                memory, switches = MemoryFixture(), []
                with patch.dict(sys.modules, torch=torch_fixture(memory)):
                    try:
                        with driver.selected_mode(memory, "pipelined_async", switches, "synthetic"):
                            self.assertEqual(memory.host_transfer_mode, "pipelined_async")
                            memory._counts["projections"] += 3
                            if fails:
                                raise LookupError("synthetic request failure")
                    except LookupError:
                        self.assertTrue(fails)
                self.assertEqual(memory.host_transfer_mode, "staged_async")
                self.assertIsNone(memory._copy_stream)
                self.assertEqual(memory._counts["projections"], 3)
                self.assertTrue(switches[0]["restored"])
                self.assertEqual(memory._counts["host_to_device_bytes"], 8192)

    def test_release_that_modifies_counters_is_rejected_before_copy(self):
        memory = MemoryFixture()
        release = memory._release_staging
        def corrupt_release():
            release()
            memory._counts["source_fetch_bytes"] += 1
        memory._release_staging = corrupt_release
        with patch.dict(sys.modules, torch=torch_fixture(memory)), self.assertRaises(RuntimeError):
            driver.configure_mode(memory, "pipelined_async")
        self.assertNotIn("copy4096", memory.events)

    def test_release_with_pending_event_is_rejected_before_copy(self):
        memory = MemoryFixture()
        release = memory._release_staging
        def incomplete_release():
            release()
            memory._pipeline_pending_slot = 1
        memory._release_staging = incomplete_release
        with patch.dict(sys.modules, torch=torch_fixture(memory)), self.assertRaises(RuntimeError):
            driver.configure_mode(memory, "pipelined_async")
        self.assertNotIn("copy4096", memory.events)

    def test_slot_accounting_distinguishes_total_and_window_bytes(self):
        memory = MemoryFixture()
        with patch.dict(sys.modules, torch=torch_fixture(memory)):
            driver.configure_mode(memory, "pipelined_async")
        stats = memory.stats()
        self.assertTrue(driver.mode_storage_matches(stats, "pipelined_async"))
        for key, bad in (("packed_staging_slot_count", 1), ("packed_staging_slot_capacity_bytes", 128 << 20),
                         ("packed_staging_capacity_bytes", 64 << 20), ("packed_staging_resident_bytes", 0)):
            changed = dict(stats, **{key: bad})
            self.assertFalse(driver.mode_storage_matches(changed, "pipelined_async"))


class QualificationEvidenceTests(unittest.TestCase):
    @staticmethod
    def timed(seconds):
        return dict(synchronized_seconds=seconds, result=dict(metrics=dict(
            prefill_seconds=seconds/4, decode_step_seconds=[seconds*3/28]*7)))

    def test_speed_gate_requires_five_percent_against_both_brackets(self):
        before, after = self.timed(10), self.timed(9.4)
        passed = driver.performance(before, self.timed(8.9), after)
        failed = driver.performance(before, self.timed(9.), after)
        self.assertTrue(passed["at_least_five_percent_faster_than_both_controls"])
        self.assertFalse(failed["at_least_five_percent_faster_than_both_controls"])
        self.assertEqual(len(passed["candidate"]["decode_step_seconds"]), 7)
        self.assertFalse(passed["repeatable_speedup_established"])

    def test_incomplete_or_nonfinite_decode_timing_is_rejected(self):
        for bad in ([], [1.]*6, [float("nan")]*7, [0.]*7):
            candidate = self.timed(8.)
            candidate["result"]["metrics"]["decode_step_seconds"] = bad
            with self.assertRaises(ValueError):
                driver.performance(self.timed(10.), candidate, self.timed(10.))

    def test_exact_pair_includes_all_states_logits_ids_text_and_usage(self):
        case = dict(state=dict(completed_layers=64, position=8,
                layers=[dict(keys="a"*64, values="b"*64) for _ in range(64)]),
            final_logits_sha256="c"*64, processed_ids=list(range(8)),
            result=dict(token_ids=list(range(8)), text="المطر", finish_reason="length",
                        usage=dict(prompt_tokens=1, completion_tokens=8, total_tokens=9)))
        self.assertTrue(driver.full_state(case))
        self.assertTrue(driver.exact_pair(case, copy.deepcopy(case)))
        mutations = (
            lambda value: value["state"]["layers"][63].update(keys="d"*64),
            lambda value: value.update(final_logits_sha256="e"*64),
            lambda value: value["processed_ids"].append(99),
            lambda value: value["result"].update(token_ids=[7]*8),
            lambda value: value["result"].update(text="different"),
            lambda value: value["result"]["usage"].update(prompt_tokens=2))
        for mutate in mutations:
            changed = copy.deepcopy(case)
            mutate(changed)
            self.assertFalse(driver.exact_pair(case, changed))


if __name__ == "__main__":
    unittest.main(verbosity=2)
