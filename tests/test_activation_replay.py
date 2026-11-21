"""Independent CPU fake-provider checks; no Torch, model, service, or GPU use."""
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qin import activation_replay as replay

CORPUS = ROOT / "benchmarks/ffn_up_replay_corpus_20261121.json"
CORPUS_SHA = "52cbea282fefa4cace12cef48d9163c2e37326311ad6d09bafb919b02330806d"


def plans(count=3):
    return [dict(id=name, split=name.rsplit("_", 1)[0], selected_token_ids=list(range(count)),
                 positions=list(range(count)), text_sha256=hashlib.sha256(name.encode()).hexdigest())
            for name in replay.DOCUMENT_IDS]


def identity(count=3):
    return dict(corpus_sha256=CORPUS_SHA, documents=plans(count),
        source={"synthetic_test_source": True, "sha256": "1"*64},
        runtime_configuration={"device": "synthetic_cpu", "chunk": 2},
        source_code_sha256={"synthetic_test_code": "2"*64})


class FakeProvider:
    def __init__(self):
        self.returned = []
        self.original_calls = []
        self.error = None

    @staticmethod
    def expected(vector):
        return (np.arange(replay.OUTPUT_WIDTH, dtype=np.float32)*np.float32(.001)
                + vector[0] - vector[-1]*np.float32(.5))

    def projection(self, name, values, **kwargs):
        self.original_calls.append((name, values, kwargs))
        if self.error:
            raise self.error
        result = self.expected(values)
        self.returned.append(result)
        return result

    def projection_batch(self, name, values, **kwargs):
        # Deliberately reentrant: a naive pair of hooks would double-capture.
        result = np.stack([self.projection(name, row, **kwargs) for row in values])
        self.returned.append(result)
        return result


class FakeRuntime:
    def __init__(self):
        self.provider = FakeProvider()
        self.decoder = self
        self.resets = 0
        self.seen = []

    def reset_sequence(self):
        self.resets += 1

    def forward_tokens(self, tokens, state=None, *, include_logits, cancel):
        if cancel():
            raise replay.ReplayError("fake decoder cancellation")
        position = 0 if state is None else state.position
        rows = np.stack([np.full(replay.INPUT_WIDTH, token+position+i, np.float32)
                         for i, token in enumerate(tokens)])
        self.seen.extend(tokens)
        exact = self.provider.projection_batch(replay.TARGET, rows, device="synthetic")
        return exact[-1], SimpleNamespace(position=position+len(tokens)), None

    def forward_token(self, token, state=None, *, include_logits):
        position = 0 if state is None else state.position
        self.seen.append(token)
        exact = self.provider.projection(replay.TARGET,
            np.full(replay.INPUT_WIDTH, token+position, np.float32), device="synthetic")
        return exact, SimpleNamespace(position=position+1), None


class CaptureTests(unittest.TestCase):
    def test_scalar_and_reentrant_batch_preserve_objects_and_exact_full_outputs(self):
        provider = FakeProvider()
        scalar = np.arange(replay.INPUT_WIDTH, dtype=np.float32)
        batch = np.stack([scalar+1, scalar+2])
        old_scalar, old_batch = scalar.copy(), batch.copy()
        with replay.ExactProjectionCapture(provider) as capture:
            capture.begin(plans()[0])
            scalar_result = provider.projection(replay.TARGET, scalar, device="cpu")
            self.assertIs(scalar_result, provider.returned[-1])
            batch_result = provider.projection_batch(replay.TARGET, batch, device="cpu")
            self.assertIs(batch_result, provider.returned[-1])
            inputs, targets, counts = capture.finish()
        np.testing.assert_array_equal(inputs, np.concatenate([scalar[None], batch]))
        np.testing.assert_array_equal(targets, np.stack([provider.expected(row) for row in inputs]))
        np.testing.assert_array_equal(scalar, old_scalar)
        np.testing.assert_array_equal(batch, old_batch)
        self.assertEqual(counts, dict(scalar_calls=1, batch_calls=1, nested_target_calls=2))
        self.assertEqual(targets.shape, (3, replay.OUTPUT_WIDTH))
        self.assertNotIn("projection", vars(provider))
        self.assertNotIn("projection_batch", vars(provider))
        self.assertTrue(capture.restored)

    def test_capture_snapshot_is_independent_of_later_result_mutation(self):
        provider = FakeProvider()
        with replay.ExactProjectionCapture(provider) as capture:
            capture.begin(plans(1)[0])
            exact = provider.projection(replay.TARGET, np.ones(replay.INPUT_WIDTH, np.float32))
            expected = exact.copy()
            exact[:] = 42
            _, targets, _ = capture.finish()
        np.testing.assert_array_equal(targets[0], expected)

    def test_non_target_is_unobserved_and_instance_overrides_restore_exactly(self):
        provider = FakeProvider()
        override = lambda name, values, **kwargs: values
        provider.projection = override
        value = np.zeros(7, np.float32)
        with replay.ExactProjectionCapture(provider):
            self.assertIs(provider.projection("other.tensor", value), value)
        self.assertIs(provider.projection, override)
        self.assertNotIn("projection_batch", vars(provider))

    def test_underlying_exception_is_preserved_and_document_is_uncommittable(self):
        provider = FakeProvider()
        sentinel = RuntimeError("original provider error")
        provider.error = sentinel
        with replay.ExactProjectionCapture(provider) as capture:
            capture.begin(plans(1)[0])
            with self.assertRaises(RuntimeError) as observed:
                provider.projection(replay.TARGET, np.ones(replay.INPUT_WIDTH, np.float32))
            self.assertIs(observed.exception, sentinel)
            with self.assertRaises(replay.ReplayError):
                capture.finish()
        self.assertTrue(capture.restored)
        self.assertNotIn("projection", vars(provider))

    def test_position_limit_is_rejected_before_original_execution(self):
        provider = FakeProvider()
        with replay.ExactProjectionCapture(provider) as capture:
            with self.assertRaises(replay.ReplayError):
                capture.begin(plans(33)[0])
            capture.begin(plans(1)[0])
            with self.assertRaises(replay.ReplayError):
                provider.projection_batch(replay.TARGET, np.ones((2, replay.INPUT_WIDTH), np.float32))
        self.assertEqual(provider.original_calls, [])

    def test_partial_outputs_wrong_dtype_and_nonfinite_inputs_fail_closed(self):
        for bad in (np.ones(replay.INPUT_WIDTH-1, np.float32),
                    np.ones(replay.INPUT_WIDTH, np.float64),
                    np.full(replay.INPUT_WIDTH, np.nan, np.float32)):
            with self.subTest(shape=bad.shape, dtype=bad.dtype):
                provider = FakeProvider()
                with replay.ExactProjectionCapture(provider) as capture:
                    capture.begin(plans(1)[0])
                    with self.assertRaises(replay.ReplayError):
                        provider.projection(replay.TARGET, bad)
                self.assertEqual(provider.original_calls, [])
        provider = FakeProvider()
        provider.projection = lambda *_args, **_kwargs: np.ones(replay.OUTPUT_WIDTH-1, np.float32)
        with replay.ExactProjectionCapture(provider) as capture:
            capture.begin(plans(1)[0])
            with self.assertRaises(replay.ReplayError):
                provider.projection(replay.TARGET, np.ones(replay.INPUT_WIDTH, np.float32))

    def test_chunked_teacher_forcing_resets_state_and_matches_scalar_capture(self):
        results = []
        for chunk in (1, 2, 4):
            runtime, phases = FakeRuntime(), []
            with replay.ExactProjectionCapture(runtime.provider) as capture:
                result = replay.collect_document(runtime, capture, plans(5)[0],
                    chunk_size=chunk, check=phases.append)
            self.assertEqual(runtime.resets, 2)
            self.assertEqual(result[2]["processed_token_ids"], list(range(5)))
            self.assertEqual(result[2]["final_position"], 5)
            self.assertEqual(len(phases), 2*((5+chunk-1)//chunk))
            results.append(result[:2])
        for actual in results[1:]:
            for a, b in zip(results[0], actual):
                np.testing.assert_array_equal(a, b)

    def test_cancel_and_mid_document_error_reset_state_and_restore_callbacks(self):
        runtime = FakeRuntime()
        with replay.ExactProjectionCapture(runtime.provider) as capture:
            with self.assertRaises(replay.ReplayError):
                replay.collect_document(runtime, capture, plans()[0], chunk_size=2, cancelled=lambda: True)
        self.assertEqual(runtime.resets, 2)
        self.assertEqual(runtime.seen, [])
        self.assertTrue(capture.restored)
        runtime = FakeRuntime()
        def stop_after_first(stage):
            if stage.startswith("after"):
                raise TimeoutError("bounded fake deadline")
        with replay.ExactProjectionCapture(runtime.provider) as capture:
            with self.assertRaises(TimeoutError):
                replay.collect_document(runtime, capture, plans(5)[0], chunk_size=2, check=stop_after_first)
        self.assertEqual(runtime.resets, 2)
        self.assertEqual(runtime.seen, [0, 1])
        self.assertTrue(capture.restored)


class CorpusAndStoreTests(unittest.TestCase):
    def test_fixed_corpus_split_hash_and_token_limit(self):
        corpus = replay.load_corpus(CORPUS, CORPUS_SHA)
        documents = corpus["documents"]
        self.assertEqual([sum(doc["split"] == split for doc in documents)
                          for split in ("train", "validation", "heldout")], [16, 4, 4])
        self.assertEqual(len({doc["text"] for doc in documents}), 24)
        plan = replay.token_plan(corpus, lambda _: range(100))
        self.assertTrue(all(doc["selected_token_ids"] == list(range(32)) for doc in plan))
        self.assertTrue(all(doc["positions"] == list(range(32)) for doc in plan))
        with self.assertRaises(replay.ReplayError):
            replay.load_corpus(CORPUS, "0"*64)
        for values in ([], [True], [-1], range(2049)):
            with self.subTest(values=str(values)[:40]), self.assertRaises(replay.ReplayError):
                replay.token_plan(corpus, lambda _text: values)

    def test_subset_commit_resume_and_identity_collision(self):
        with tempfile.TemporaryDirectory() as directory, replay.store_lock(directory):
            store = replay.ReplayStore(directory, identity())
            inputs = np.ones((3, replay.INPUT_WIDTH), np.float32)
            targets = np.ones((3, replay.OUTPUT_WIDTH), np.float32)
            entry = store.commit("train_00", inputs, targets, {"synthetic": True})
            original = replay.file_digest(Path(directory)/"train_00/arrays.npz")
            resumed = replay.ReplayStore(directory, deepcopy(identity()))
            self.assertEqual(resumed.completed("train_00"), entry)
            self.assertIsNone(resumed.completed("train_01"))
            self.assertFalse(entry["quality_qualified"])
            self.assertFalse(entry["speed_qualified"])
            self.assertEqual(entry["rows"], 3)
            with self.assertRaises(replay.ReplayError):
                resumed.commit("train_00", inputs, targets, {})
            changed = identity(); changed["runtime_configuration"]["chunk"] = 1
            with self.assertRaises(replay.ReplayError):
                replay.ReplayStore(directory, changed)
            self.assertEqual(replay.file_digest(Path(directory)/"train_00/arrays.npz"), original)

    def test_corrupted_complete_document_is_rejected_and_not_erased(self):
        with tempfile.TemporaryDirectory() as directory, replay.store_lock(directory):
            store = replay.ReplayStore(directory, identity(1))
            store.commit("train_00", np.ones((1, replay.INPUT_WIDTH), np.float32),
                         np.ones((1, replay.OUTPUT_WIDTH), np.float32), {})
            path = Path(directory)/"train_00/arrays.npz"
            with path.open("r+b") as handle:
                handle.write(b"broken")
            with self.assertRaises(replay.ReplayError):
                store.completed("train_00")
            self.assertTrue(path.exists())

    def test_interrupted_owned_partial_is_recovered_but_foreign_partial_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory, replay.store_lock(directory):
            store = replay.ReplayStore(directory, identity())
            partial = Path(directory)/("partial-"+store.identity_sha256+"-crash001")
            partial.mkdir(); (partial/"arrays.npz").write_bytes(b"interrupted")
            resumed = replay.ReplayStore(directory, identity())
            self.assertEqual(resumed.recovered_partials, 1)
            self.assertFalse(partial.exists())
            foreign = Path(directory)/("partial-"+"0"*64+"-other001")
            foreign.mkdir(); (foreign/"arrays.npz").write_bytes(b"preserve")
            with self.assertRaises(replay.ReplayError):
                replay.ReplayStore(directory, identity())
            self.assertTrue((foreign/"arrays.npz").exists())

    def test_failed_write_cleans_partial_and_can_retry(self):
        with tempfile.TemporaryDirectory() as directory, replay.store_lock(directory):
            store = replay.ReplayStore(directory, identity(1))
            inputs, targets = np.ones((1, replay.INPUT_WIDTH), np.float32), np.ones((1, replay.OUTPUT_WIDTH), np.float32)
            with mock.patch.object(np, "savez", side_effect=OSError("synthetic disk error")):
                with self.assertRaises(OSError):
                    store.commit("train_00", inputs, targets, {})
            self.assertFalse(list(Path(directory).glob("partial-*")))
            self.assertIsNone(store.completed("train_00"))
            store.commit("train_00", inputs, targets, {})
            self.assertIsNotNone(store.completed("train_00"))

    def test_complete_24_document_artifact_fits_actual_storage_limit(self):
        with tempfile.TemporaryDirectory() as directory, replay.store_lock(directory):
            store = replay.ReplayStore(directory, identity(32))
            inputs, targets = np.zeros((32, replay.INPUT_WIDTH), np.float32), np.zeros((32, replay.OUTPUT_WIDTH), np.float32)
            for name in replay.DOCUMENT_IDS:
                store.commit(name, inputs, targets, {"synthetic": True})
            size = store.storage_bytes()
            self.assertGreater(size, 69_206_016)
            self.assertLess(size, 70_000_000)
            self.assertTrue(all(store.completed(name) is not None for name in replay.DOCUMENT_IDS))

    def test_storage_cap_and_directory_collisions_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory, replay.store_lock(directory):
            store = replay.ReplayStore(directory, identity(1))
            inputs, targets = np.ones((1, replay.INPUT_WIDTH), np.float32), np.ones((1, replay.OUTPUT_WIDTH), np.float32)
            with mock.patch.object(replay, "MAX_DATASET_BYTES", store.storage_bytes()+100):
                with self.assertRaises(replay.ReplayError):
                    store.commit("train_00", inputs, targets, {})
            (Path(directory)/"train_00").mkdir()
            with self.assertRaises(replay.ReplayError):
                store.commit("train_00", inputs, targets, {})
            self.assertTrue((Path(directory)/"train_00").is_dir())

    def test_os_writer_lock_rejects_a_second_open_writer(self):
        with tempfile.TemporaryDirectory() as directory, replay.store_lock(directory):
            with self.assertRaises(replay.ReplayError):
                with replay.store_lock(directory):
                    self.fail("second writer acquired lock")


class SourceBindingTests(unittest.TestCase):
    def test_complete_50mb_source_is_streamed_and_stat_changes_rejected(self):
        prefix = 384
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"synthetic.gguf"
            with path.open("wb") as handle:
                handle.truncate(prefix+replay.PACKED_BYTES)
            info = dict(input_width=5120, output_width=17408, ggml_type=12,
                        row_bytes=2880, tensor_bytes=replay.PACKED_BYTES, offset=256)
            reader = SimpleNamespace(gguf=SimpleNamespace(path=path, data_start=128), tensor_info=lambda _: info)
            expected = hashlib.sha256()
            remaining = replay.PACKED_BYTES
            while remaining:
                count = min(1 << 20, remaining)
                expected.update(bytes(count)); remaining -= count
            stages = []
            with mock.patch.object(replay, "PACKED_SHA256", expected.hexdigest()):
                bound = replay.bind_full_target(reader, stages.append)
                self.assertEqual(bound["tensor_packed_bytes"], 50_135_040)
                self.assertEqual(bound["tensor_file_offset"], prefix)
                self.assertEqual(bound["tensor_packed_sha256"], expected.hexdigest())
                self.assertEqual(len(stages), 48)
                changed = [False]
                def change_stat(_):
                    if not changed[0]:
                        stat = path.stat()
                        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns+1_000_000))
                        changed[0] = True
                with self.assertRaises(replay.ReplayError):
                    replay.bind_full_target(reader, change_stat)
            info["output_width"] -= 1
            with self.assertRaises(replay.ReplayError):
                replay.bind_full_target(reader)


if __name__ == "__main__":
    unittest.main()
