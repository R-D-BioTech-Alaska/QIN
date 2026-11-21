"""Scheduling/lifetime tests with a deterministic fake CUDA command queue.

These tests execute provider methods but make no CUDA performance or device
correctness claim. The queued-read checks distinguish safe ordered reuse
from a host overwrite. Real CUDA qualification is a separate required gate.
"""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qin import weight_memory as MODULE
WeightMemory = MODULE.WeightMemory


class FakeStream:
    def __init__(self, runtime, stream_id):
        self.runtime = runtime
        self.cuda_stream = stream_id
        self.queue = []
        self.syncs = 0
        self.fail_sync = False

    def synchronize(self):
        self.syncs += 1
        self.runtime.events.append("synchronize")
        if self.fail_sync:
            raise RuntimeError("synthetic CUDA failure")
        while self.queue:
            self.queue.pop(0)()


class FakeTensor:
    def __init__(self, runtime, data, *, pinned=False, offset=0, count=None):
        self.runtime = runtime
        self.data = data
        self.pinned = pinned
        self.offset = offset
        self.count = len(data) - offset if count is None else count

    def __getitem__(self, index):
        assert isinstance(index, slice) and index.step in (None, 1)
        first, last, _ = index.indices(self.count)
        return FakeTensor(self.runtime, self.data, pinned=self.pinned,
                          offset=self.offset + first, count=last - first)

    def bytes(self):
        return bytes(self.data[self.offset:self.offset + self.count])

    def is_pinned(self):
        return self.pinned

    def copy_(self, source, *, non_blocking):
        assert source.count == self.count
        self.runtime.copy_flags.append(non_blocking)
        stream = self.runtime.current

        def copy():
            self.data[self.offset:self.offset + self.count] = source.bytes()

        stream.queue.append(copy)
        if not non_blocking:
            stream.synchronize()
        return self

    def to(self, device, *, non_blocking):
        self.runtime.to_flags.append(non_blocking)
        target = FakeTensor(self.runtime, bytearray(self.count))
        return target.copy_(self, non_blocking=non_blocking)


class FakeTorch:
    uint8 = "uint8"

    def __init__(self):
        self.events = []
        self.copy_flags = []
        self.to_flags = []
        self.allocations = []
        self.default = FakeStream(self, 0)
        self.other = FakeStream(self, 7)
        self.current = self.default
        self.cuda = SimpleNamespace(current_stream=lambda device: self.current,
                                    default_stream=lambda device: self.default)

    def empty(self, count, *, dtype, device):
        assert dtype == self.uint8 and device.type == "cuda"
        self.allocations.append(count)
        return FakeTensor(self, bytearray(count))


class CloseSentinel:
    def __init__(self, fake, name):
        self.fake, self.name = fake, name

    def close(self):
        self.fake.events.append(self.name)


def memory(fake, mode, host=None):
    result = WeightMemory.__new__(WeightMemory)
    result.device = SimpleNamespace(type="cuda", index=0)
    result.host_transfer_mode = mode
    result.workspace_bytes = 4096
    result._staging_capacity = 1024 if mode != "blocking" else 0
    result._staging = result._staging_stream = None
    result._physical_free_bound = 1 << 30
    result._check_workspace = lambda: fake.events.append("workspace_guard")
    result._counts = dict(host_to_device_bytes=0, peak_staging_bytes=0,
        staged_transfer_windows=0, staged_transfer_bytes=0,
        asynchronous_transfer_windows=0, asynchronous_transfer_bytes=0)
    result._closed = False
    result._host = {} if host is None else {"owned_packed_weights": host}
    result._gpu = {}
    result._host_bytes = result._pinned_host_bytes = 0 if host is None else host.count
    result._gpu_bytes = result._pinned_host_tensors = 0
    result._physical_monitor = None
    result._mapping = CloseSentinel(fake, "mapping_close")
    result._file = CloseSentinel(fake, "file_close")
    result._source_bytes = lambda absolute, count: FakeTensor(fake, bytearray(range(count)))
    return result


class TestBoundedHostStaging(unittest.TestCase):
    def test_original_mode_keeps_blocking_transfer_without_staging(self):
        fake = FakeTorch()
        host = FakeTensor(fake, bytearray(range(32)), pinned=True)
        provider = memory(fake, "blocking", host)
        with patch.dict(sys.modules, torch=fake):
            actual = provider._window(0, 7, 11, host)
        self.assertEqual(actual.bytes(), bytes(range(7, 18)))
        self.assertEqual(fake.to_flags, [False])
        self.assertEqual(fake.allocations, [])
        self.assertEqual(provider._counts["host_to_device_bytes"], 11)
        self.assertEqual(provider._counts["staged_transfer_windows"], 0)

    def test_both_staged_modes_use_one_bounded_buffer_and_ordered_reads(self):
        for mode in ("staged_blocking", "staged_async"):
            with self.subTest(mode=mode):
                fake = FakeTorch()
                host = FakeTensor(fake, bytearray(range(64)), pinned=True)
                original = host.bytes()
                provider = memory(fake, mode, host)
                reads = []
                with patch.dict(sys.modules, torch=fake):
                    first = provider._window(0, 0, 16, host)
                    fake.current.queue.append(lambda: reads.append(first.bytes()))
                    second = provider._window(0, 32, 16, host)
                    fake.current.queue.append(lambda: reads.append(second.bytes()))
                    if mode == "staged_async":
                        self.assertEqual(reads, [])
                        self.assertEqual(fake.default.syncs, 0)
                    fake.default.synchronize()
                self.assertEqual(reads, [bytes(range(16)), bytes(range(32, 48))])
                self.assertIs(first.data, second.data)
                self.assertEqual(host.bytes(), original)
                self.assertEqual(fake.allocations, [1024])
                self.assertEqual(fake.copy_flags, [mode == "staged_async"] * 2)
                self.assertEqual(provider._counts["host_to_device_bytes"], 32)
                self.assertEqual(provider._counts["staged_transfer_bytes"], 32)
                self.assertEqual(provider._counts["peak_staging_bytes"], 1024)
                self.assertLessEqual(sum(fake.allocations), provider.workspace_bytes)

    def test_pageable_and_uncached_source_bytes_keep_blocking_semantics(self):
        for host_kind in ("pageable", "uncached_pinned"):
            with self.subTest(host_kind=host_kind):
                fake = FakeTorch()
                host = FakeTensor(fake, bytearray(range(32)), pinned=False)
                provider = memory(fake, "staged_async", host)
                if host_kind == "uncached_pinned":
                    provider._source_bytes = lambda absolute, count: FakeTensor(
                        fake, bytearray(range(count)), pinned=True)
                    host = None
                with patch.dict(sys.modules, torch=fake):
                    actual = provider._window(0, 0, 16, host)
                self.assertEqual(actual.bytes(), bytes(range(16)))
                self.assertEqual(fake.to_flags, [False])
                self.assertEqual(fake.allocations, [])
                self.assertEqual(provider._counts["asynchronous_transfer_bytes"], 0)

    def test_gpu_resident_view_performs_no_host_transfer(self):
        fake = FakeTorch()
        gpu = FakeTensor(fake, bytearray(range(32)))
        provider = memory(fake, "staged_async")
        with patch.dict(sys.modules, torch=fake):
            actual = provider._window(0, 3, 7, gpu=gpu)
        self.assertEqual(actual.bytes(), bytes(range(3, 10)))
        self.assertEqual(fake.copy_flags, [])
        self.assertEqual(provider._counts["host_to_device_bytes"], 0)

    def test_stream_switch_rejected_before_copy_or_allocation(self):
        fake = FakeTorch()
        host = FakeTensor(fake, bytearray(range(32)), pinned=True)
        provider = memory(fake, "staged_async", host)
        fake.current = fake.other
        with patch.dict(sys.modules, torch=fake):
            with self.assertRaisesRegex(MODULE.GGUFWeightError, "default CUDA stream"):
                provider._window(0, 0, 16, host)
            with self.assertRaisesRegex(MODULE.GGUFWeightError, "default CUDA stream"):
                provider._target(None)
        self.assertEqual(fake.allocations, [])
        self.assertEqual(fake.copy_flags, [])

    def test_close_drains_owning_stream_before_releasing_cache(self):
        fake = FakeTorch()
        host = FakeTensor(fake, bytearray(range(32)), pinned=True)
        provider = memory(fake, "staged_async", host)
        observations = []
        with patch.dict(sys.modules, torch=fake):
            packed = provider._window(0, 0, 16, host)
            fake.default.queue.append(lambda: observations.append(
                (packed.bytes(), bool(provider._host), provider._staging is not None)))
            fake.current = fake.other
            provider.close()
        self.assertEqual(observations, [(bytes(range(16)), True, True)])
        self.assertTrue(provider._closed)
        self.assertIsNone(provider._staging)
        self.assertEqual(fake.events[-3:], ["synchronize", "mapping_close", "file_close"])

    def test_failed_drain_keeps_source_owners_and_staging_alive(self):
        fake = FakeTorch()
        host = FakeTensor(fake, bytearray(range(32)), pinned=True)
        provider = memory(fake, "staged_async", host)
        with patch.dict(sys.modules, torch=fake):
            provider._window(0, 0, 16, host)
            fake.default.fail_sync = True
            with self.assertRaisesRegex(RuntimeError, "synthetic CUDA failure"):
                provider.close()
        self.assertTrue(provider._host)
        self.assertIsNotNone(provider._staging)
        self.assertFalse(provider._closed)
        self.assertNotIn("mapping_close", fake.events)

    def test_invalid_modes_rejected_before_checkpoint_access(self):
        for value in (None, True, 1, [], "auto", "async"):
            with self.subTest(value=value), patch.dict(sys.modules, torch=FakeTorch()):
                with self.assertRaisesRegex(MODULE.GGUFWeightError, "host transfer mode"):
                    WeightMemory(None, host_transfer_mode=value)


if __name__ == "__main__":
    unittest.main()
