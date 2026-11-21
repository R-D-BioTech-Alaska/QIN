"""Exercise two independent command queues, event generations and slot reuse.

The scheduler deliberately runs transfer work ahead of consumers. These are
deterministic lifetime/dependency tests, not CUDA correctness or speed claims.
Physical CUDA and complete native-model qualification remain separate gates.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from qin import weight_memory as MODULE
from test_bounded_host_staging import memory as original_fixture


class Stream:
    def __init__(self, runtime, identity):
        self.runtime, self.cuda_stream = runtime, identity
        self.queue = []
        self.syncs = 0
        self.fail_sync = False
        self.running = False

    def run_until(self, token=None):
        if token is not None and token["complete"]:
            return
        if self.running:
            raise AssertionError("cyclic cross-stream dependency")
        self.running = True
        try:
            while self.queue and (token is None or not token["complete"]):
                self.queue.pop(0)()
            if token is not None and not token["complete"]:
                raise AssertionError("waited for an unqueued event")
        finally:
            self.running = False

    def wait_event(self, event):
        # CUDA waits capture the event's most recent record, not a future
        # re-record. Preserve that generation explicitly in this scheduler.
        token = event.token
        if token is None:
            raise AssertionError("wait on an unrecorded event")
        self.queue.append(lambda: token["stream"].run_until(token))

    def synchronize(self):
        self.syncs += 1
        self.runtime.events.append("synchronize")
        if self.fail_sync:
            raise RuntimeError("synthetic CUDA drain failure")
        self.run_until()


class Event:
    def __init__(self, *, enable_timing=False):
        assert enable_timing is False
        self.token = None

    def record(self, stream):
        token = dict(stream=stream, complete=False)
        self.token = token
        stream.queue.append(lambda: token.update(complete=True))


class Tensor:
    def __init__(self, runtime, data, *, pinned=False, offset=0, count=None):
        self.runtime, self.data, self.pinned = runtime, data, pinned
        self.offset = offset
        self.count = len(data)-offset if count is None else count

    def __getitem__(self, index):
        first, last, step = index.indices(self.count)
        assert step == 1
        return Tensor(self.runtime, self.data, pinned=self.pinned,
                      offset=self.offset+first, count=last-first)

    def bytes(self):
        return bytes(self.data[self.offset:self.offset+self.count])

    def is_pinned(self):
        return self.pinned

    def copy_(self, source, *, non_blocking):
        assert self.count == source.count
        self.runtime.copy_flags.append(non_blocking)
        stream = self.runtime.current
        def copy():
            self.data[self.offset:self.offset+self.count] = source.bytes()
            self.runtime.executed.append(("copy", stream.cuda_stream, source.bytes()))
        stream.queue.append(copy)
        if not non_blocking:
            stream.synchronize()
        return self

    def to(self, device, *, non_blocking):
        self.runtime.to_flags.append(non_blocking)
        return Tensor(self.runtime, bytearray(self.count)).copy_(source=self, non_blocking=non_blocking)


class Torch:
    uint8 = "uint8"

    def __init__(self):
        self.events, self.executed, self.allocations = [], [], []
        self.copy_flags, self.to_flags, self.created_streams = [], [], []
        self.default, self.other = Stream(self, 0), Stream(self, 99)
        self.current = self.default
        self.cuda = SimpleNamespace(current_stream=lambda device: self.current,
            default_stream=lambda device: self.default, Stream=self.new_stream,
            Event=Event, stream=self.stream)

    def new_stream(self, *, device):
        stream = Stream(self, len(self.created_streams)+1)
        self.created_streams.append(stream)
        return stream

    @contextmanager
    def stream(self, stream):
        old, self.current = self.current, stream
        try:
            yield stream
        finally:
            self.current = old

    def empty(self, count, *, dtype, device):
        assert dtype == self.uint8 and device.type == "cuda"
        self.allocations.append((count, self.current.cuda_stream))
        return Tensor(self, bytearray(count))


def fixture(fake, host=None):
    provider = original_fixture(fake, "pipelined_async", host)
    provider._copy_stream = None
    provider._pipeline_ready = provider._pipeline_consumed = None
    provider._pipeline_consumed_valid = [False, False]
    provider._pipeline_pending_slot = None
    provider._pipeline_next_slot = 0
    provider._source_bytes = lambda absolute, count: Tensor(fake, bytearray(range(count)))
    return provider


def consume(fake, packed, reads, provider=None):
    def read():
        if provider is not None:
            assert provider._host and provider._staging is not None
        value = packed.bytes()
        reads.append(value)
        fake.executed.append(("read", fake.default.cuda_stream, value))
    fake.default.queue.append(read)


class TestPipelinedHostStaging(unittest.TestCase):
    def test_six_windows_reuse_two_slots_without_overwriting_pending_readers(self):
        fake = Torch()
        host = Tensor(fake, bytearray(range(128)), pinned=True)
        provider, reads, views = fixture(fake, host), [], []
        before = provider._physical_free_bound
        with patch.dict(sys.modules, torch=fake):
            for index in range(6):
                packed = provider._window(0, 16*index, 16, host)
                views.append(packed)
                consume(fake, packed, reads, provider)
            self.assertEqual(reads, [])
            self.assertEqual(fake.default.syncs, 0)
            self.assertEqual(provider._copy_stream.syncs, 0)
            # Force the copy queue ahead. Consumed fences must pull the
            # necessary old reader through before either slot is overwritten.
            provider._copy_stream.synchronize()
            fake.default.synchronize()
        self.assertEqual(reads, [bytes(range(i*16, (i+1)*16)) for i in range(6)])
        self.assertEqual([view.offset for view in views], [0, 1024]*3)
        self.assertTrue(all(view.data is views[0].data for view in views))
        self.assertEqual(fake.allocations, [(2048, 1)])
        self.assertEqual(provider._physical_free_bound, before-2048)
        self.assertEqual(provider._counts["peak_staging_bytes"], 2048)
        self.assertEqual(provider._counts["host_to_device_bytes"], 96)
        self.assertEqual(provider._counts["asynchronous_transfer_bytes"], 96)
        self.assertEqual(fake.copy_flags, [True]*6)
        self.assertEqual(host.bytes(), bytes(range(128)))
        # Copying the second, independent slot may precede the first read.
        self.assertEqual([event[0] for event in fake.executed[:3]], ["copy", "copy", "read"])

    def test_read_detector_catches_an_omitted_consumed_fence(self):
        fake = Torch()
        host = Tensor(fake, bytearray(range(64)), pinned=True)
        provider, reads = fixture(fake, host), []
        provider._finish_pending_pipeline_use = lambda stream: None
        with patch.dict(sys.modules, torch=fake):
            for index in range(4):
                consume(fake, provider._window(0, index*16, 16, host), reads)
            provider._copy_stream.synchronize()
            fake.default.synchronize()
        self.assertNotEqual(reads, [bytes(range(i*16, (i+1)*16)) for i in range(4)])

    def test_cached_gpu_window_finishes_previous_slot_without_a_new_copy(self):
        fake = Torch()
        host = Tensor(fake, bytearray(range(32)), pinned=True)
        gpu = Tensor(fake, bytearray(range(8)))
        provider, reads = fixture(fake, host), []
        with patch.dict(sys.modules, torch=fake):
            consume(fake, provider._window(0, 0, 16, host), reads)
            selected = provider._window(0, 2, 4, gpu=gpu)
            self.assertIsNone(provider._pipeline_pending_slot)
            self.assertTrue(provider._pipeline_consumed_valid[0])
            provider.close()
        self.assertEqual(selected.bytes(), bytes(range(2, 6)))
        self.assertEqual(reads, [bytes(range(16))])
        self.assertEqual(fake.copy_flags, [True])

    def test_pageable_and_uncached_rows_keep_blocking_copy_and_no_slots(self):
        for cached in (False, True):
            with self.subTest(cached=cached):
                fake = Torch()
                host = Tensor(fake, bytearray(range(32))) if cached else None
                provider = fixture(fake, host)
                with patch.dict(sys.modules, torch=fake):
                    value = provider._window(0, 0, 16, host)
                self.assertEqual(value.bytes(), bytes(range(16)))
                self.assertEqual(fake.to_flags, [False])
                self.assertEqual(fake.allocations, [])
                self.assertEqual(fake.created_streams, [])

    def test_nondefault_consumer_rejected_before_any_allocation_or_copy(self):
        fake = Torch()
        host = Tensor(fake, bytearray(range(32)), pinned=True)
        provider = fixture(fake, host)
        fake.current = fake.other
        with patch.dict(sys.modules, torch=fake):
            with self.assertRaisesRegex(MODULE.GGUFWeightError, "default CUDA stream"):
                provider._window(0, 0, 16, host)
        self.assertEqual(fake.allocations, [])
        self.assertEqual(fake.created_streams, [])

    def test_release_drains_both_streams_and_keeps_caches_and_counters(self):
        fake = Torch()
        host = Tensor(fake, bytearray(range(64)), pinned=True)
        provider, reads = fixture(fake, host), []
        provider._gpu["hot"] = object()
        with patch.dict(sys.modules, torch=fake):
            for index in range(4):
                consume(fake, provider._window(0, index*16, 16, host), reads, provider)
            copy_stream = provider._copy_stream
            counts, bound = dict(provider._counts), provider._physical_free_bound
            host_cache, gpu_cache = provider._host, provider._gpu
            provider._release_staging()
        self.assertEqual(reads, [bytes(range(i*16, (i+1)*16)) for i in range(4)])
        self.assertEqual((fake.default.syncs, copy_stream.syncs), (1, 1))
        self.assertIs(provider._host, host_cache)
        self.assertIs(provider._gpu, gpu_cache)
        self.assertTrue(provider._host and provider._gpu)
        self.assertEqual(provider._counts, counts)
        self.assertEqual(provider._physical_free_bound, bound)
        self.assertFalse(provider._closed)
        self.assertIsNone(provider._staging)
        self.assertIsNone(provider._copy_stream)
        self.assertIsNone(provider._pipeline_pending_slot)
        self.assertEqual(provider._pipeline_consumed_valid, [False, False])

    def test_close_handles_copy_without_a_subsequent_packed_consumer(self):
        fake = Torch()
        host = Tensor(fake, bytearray(range(32)), pinned=True)
        provider = fixture(fake, host)
        with patch.dict(sys.modules, torch=fake):
            packed = provider._window(0, 0, 16, host)
            copy_stream = provider._copy_stream
            provider.close()
        self.assertEqual(packed.bytes(), bytes(range(16)))
        self.assertEqual((fake.default.syncs, copy_stream.syncs), (1, 1))
        self.assertTrue(provider._closed)
        self.assertEqual(fake.events[-2:], ["mapping_close", "file_close"])

    def test_failed_ready_submission_keeps_queued_copy_owned_until_release(self):
        fake = Torch()
        host = Tensor(fake, bytearray(range(32)), pinned=True)
        provider = fixture(fake, host)
        with patch.dict(sys.modules, torch=fake):
            with patch.object(Event, "record", side_effect=RuntimeError("ready submission failed")):
                with self.assertRaisesRegex(RuntimeError, "ready submission failed"):
                    provider._window(0, 0, 16, host)
            copy_stream = provider._copy_stream
            self.assertIsNotNone(provider._staging)
            self.assertTrue(provider._host)
            self.assertEqual(fake.executed, [])
            self.assertIsNone(provider._pipeline_pending_slot)
            def check_owners():
                self.assertTrue(provider._host)
                self.assertIsNotNone(provider._staging)
            copy_stream.queue.insert(0, check_owners)
            provider.close()
        self.assertEqual(fake.executed, [("copy", 1, bytes(range(16)))])
        self.assertEqual((fake.default.syncs, copy_stream.syncs), (1, 1))
        self.assertTrue(provider._closed)

    def test_failed_compute_or_copy_drain_preserves_all_owners(self):
        for failed in ("compute", "copy"):
            with self.subTest(failed=failed):
                fake = Torch()
                host = Tensor(fake, bytearray(range(32)), pinned=True)
                provider = fixture(fake, host)
                with patch.dict(sys.modules, torch=fake):
                    provider._window(0, 0, 16, host)
                    stream = fake.default if failed == "compute" else provider._copy_stream
                    stream.fail_sync = True
                    with self.assertRaisesRegex(RuntimeError, "drain failure"):
                        provider.close()
                self.assertTrue(provider._host)
                self.assertIsNotNone(provider._staging)
                self.assertIsNotNone(provider._copy_stream)
                self.assertFalse(provider._closed)
                self.assertNotIn("mapping_close", fake.events)

    def test_mode_switch_requires_release_and_retains_existing_mode_behavior(self):
        fake = Torch()
        host = Tensor(fake, bytearray(range(64)), pinned=True)
        provider, reads = fixture(fake, host), []
        with patch.dict(sys.modules, torch=fake):
            consume(fake, provider._window(0, 0, 16, host), reads)
            provider.host_transfer_mode = "staged_async"
            with self.assertRaisesRegex(MODULE.GGUFWeightError, "cannot change pipeline mode"):
                provider._window(0, 16, 16, host)
            provider._release_staging()
            consume(fake, provider._window(0, 16, 16, host), reads)
            provider.host_transfer_mode = "pipelined_async"
            with self.assertRaisesRegex(MODULE.GGUFWeightError, "cannot change pipeline mode"):
                provider._window(0, 32, 16, host)
            provider._release_staging()
            consume(fake, provider._window(0, 32, 16, host), reads)
            provider.close()
        self.assertEqual(reads, [bytes(range(i*16, (i+1)*16)) for i in range(3)])
        self.assertEqual([count for count, _ in fake.allocations], [2048, 1024, 2048])


if __name__ == "__main__":
    unittest.main()
