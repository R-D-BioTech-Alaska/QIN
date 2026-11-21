"""CPU synthetic replay/checkpoint checks; no Torch, model, or GPU execution."""
from copy import deepcopy
from contextlib import nullcontext
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks import ffn_replay_training_store as storage
from qin import activation_replay as replay


def write_json(path, value):
    Path(path).write_bytes(replay.canonical(value)+b"\n")


def checkpoint_arrays(value=1):
    return {"model__banks.0.0.0": np.full((1, 1, 2, 2), value, np.float32),
            "adam_m__banks.0.0.0": np.zeros((1, 1, 2, 2), np.float32),
            "adam_v__banks.0.0.0": np.ones((1, 1, 2, 2), np.float32),
            "best__banks.0.0.0": np.full((1, 1, 2, 2), value, np.float32),
            "rng_state": np.arange(32, dtype=np.uint8)}


def progress(step=0, seconds=0, status="running"):
    return dict(status=status, step=step, spent_seconds=seconds,
                best_at_step=None, best_validation_score=None, validation_history=[],
                training_completed=False)


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Synthetic zero bytes, never pretrained weights. Keep the real 50 MB
        # interval so the test exercises complete rather than cropped binding.
        digest, remaining = hashlib.sha256(), replay.PACKED_BYTES
        zeros = bytes(1 << 20)
        while remaining:
            value = zeros[:min(len(zeros), remaining)]
            digest.update(value)
            remaining -= len(value)
        cls.synthetic_teacher_sha = digest.hexdigest()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        base = Path(self.temporary.name)
        self.project, self.dataset = base/"project", base/"replay"
        (self.project/"benchmarks").mkdir(parents=True)
        (self.project/"qin").mkdir()
        (self.project/storage.CORPUS_RELATIVE).write_bytes((ROOT/storage.CORPUS_RELATIVE).read_bytes())
        (self.project/"qin/synthetic_teacher.py").write_text("VALUE = 1\n", encoding="utf-8")
        self.source = base/"synthetic.gguf"
        self.offset = 512
        with self.source.open("wb") as handle:
            handle.truncate(self.offset+replay.PACKED_BYTES+64)
        corpus = replay.load_corpus(self.project/storage.CORPUS_RELATIVE, storage.CORPUS_SHA256)
        self.documents = replay.token_plan(corpus, lambda _: [4, 7])
        self.source_record = dict(checkpoint_path=str(self.source),
            checkpoint_identity=replay.file_identity(self.source), tensor_name=replay.TARGET,
            tensor_dims=[replay.INPUT_WIDTH, replay.OUTPUT_WIDTH], tensor_ggml_type=12,
            tensor_offset=0, tensor_file_offset=self.offset, tensor_packed_bytes=replay.PACKED_BYTES,
            tensor_packed_sha256=self.synthetic_teacher_sha, full_checkpoint_sha256_recomputed=False)
        code = {name: replay.file_digest(self.project/name)
                for name in (storage.CORPUS_RELATIVE, "qin/synthetic_teacher.py")}
        self.teacher_identity = dict(corpus_sha256=storage.CORPUS_SHA256,
            tokenization=corpus["tokenization"], source=self.source_record, documents=self.documents,
            source_code_sha256=code, runtime_configuration={"synthetic_cpu": True, "chunk": 2})
        with replay.store_lock(self.dataset):
            store = replay.ReplayStore(self.dataset, self.teacher_identity)
            for index, doc in enumerate(self.documents):
                store.commit(doc["id"], np.full((2, replay.INPUT_WIDTH), index, np.float32),
                    np.full((2, replay.OUTPUT_WIDTH), index+.25, np.float32),
                    dict(scalar_calls=0, batch_calls=1, nested_target_calls=0,
                         processed_token_ids=doc["selected_token_ids"], final_position=2,
                         prefix_reuse=False, model_generation=False))
        self.patch = mock.patch.object(storage, "PACKED_SHA256", self.synthetic_teacher_sha)
        self.patch.start(); self.addCleanup(self.patch.stop)

    def open_dataset(self):
        return storage.ReplayDataset(self.project, self.dataset)

    def alter_manifest(self, change):
        path = self.dataset/"manifest.json"
        value = replay.read_json(path)
        change(value["identity"])
        value["identity_sha256"] = replay.value_digest(value["identity"])
        write_json(path, value)

    def alter_arrays(self, document, **arrays):
        folder = self.dataset/document
        with (folder/"arrays.npz").open("wb") as handle:
            np.savez(handle, **arrays)
        receipt = replay.read_json(folder/"receipt.json")
        receipt.update(arrays_sha256=replay.file_digest(folder/"arrays.npz"),
                       arrays_bytes=(folder/"arrays.npz").stat().st_size)
        write_json(folder/"receipt.json", receipt)

    def test_constructor_and_reverification_never_decode_any_split(self):
        with mock.patch.object(np, "load", side_effect=AssertionError("must not decode")):
            dataset = self.open_dataset()
            self.assertTrue(dataset.verify_unchanged())
        self.assertEqual(dataset.decoded_splits, set())
        self.assertEqual(dataset.identity["split_rows"], dict(train=32, validation=8, heldout=8))
        self.assertEqual(len(dataset.identity["file_sha256"]), 49)

    def test_only_explicit_split_values_are_loaded_in_declared_order(self):
        dataset, observed = self.open_dataset(), []
        original = np.load
        def track(path, *args, **kwargs):
            observed.append(Path(path).parent.name)
            return original(path, *args, **kwargs)
        with mock.patch.object(np, "load", side_effect=track):
            x, y, ids = dataset.load_split("train")
            vx, vy, vids = dataset.load_split("validation")
        self.assertEqual(observed, list(replay.DOCUMENT_IDS[:20]))
        self.assertEqual(x.shape, (32, replay.INPUT_WIDTH))
        self.assertEqual(y.shape, (32, replay.OUTPUT_WIDTH))
        self.assertEqual(vx.shape, (8, replay.INPUT_WIDTH))
        self.assertEqual(vy.shape, (8, replay.OUTPUT_WIDTH))
        self.assertEqual(ids[0], dict(document_id="train_00", position=0, token_id=4))
        self.assertEqual(ids[-1], dict(document_id="train_15", position=1, token_id=7))
        self.assertEqual(vids[0]["document_id"], "validation_00")
        self.assertEqual(dataset.decoded_splits, {"train", "validation"})
        np.testing.assert_array_equal(y[0], np.full(replay.OUTPUT_WIDTH, .25, np.float32))
        hx, hy, hids = dataset.load_split("heldout")
        self.assertEqual((len(hx), len(hy), len(hids)), (8, 8, 8))
        self.assertEqual(dataset.decoded_splits, {"train", "validation", "heldout"})

    def test_new_trainer_files_do_not_invalidate_original_teacher_manifest(self):
        (self.project/"benchmarks/new_trainer.py").write_text("# later trainer\n")
        dataset = self.open_dataset()
        self.assertTrue(dataset.verify_unchanged())
        identity = dataset.identity
        identity["teacher_source"]["tensor_name"] = "changed"
        self.assertEqual(dataset.identity["teacher_source"]["tensor_name"], replay.TARGET)

    def test_recorded_code_change_is_rejected_at_open_and_reverification(self):
        dataset = self.open_dataset()
        (self.project/"qin/synthetic_teacher.py").write_text("VALUE = 2\n")
        with self.assertRaises(replay.ReplayError): dataset.verify_unchanged()
        with self.assertRaises(replay.ReplayError): self.open_dataset()

    def test_missing_document_and_partial_directory_are_rejected(self):
        folder = self.dataset/"train_00"
        moved = self.dataset.parent/"parked"
        folder.rename(moved)
        with self.assertRaises(replay.ReplayError): self.open_dataset()
        moved.rename(folder)
        partial = self.dataset/"partial-interrupted"
        partial.mkdir()
        with self.assertRaises(replay.ReplayError): self.open_dataset()
        self.assertTrue(partial.exists())

    def test_changed_split_position_and_corpus_are_rejected(self):
        original = (self.dataset/"manifest.json").read_bytes()
        changes = [lambda value: value["documents"][0].update(split="heldout"),
                   lambda value: value["documents"][0].update(positions=[1, 2]),
                   lambda value: value["documents"][0].update(selected_token_ids=list(range(33))),
                   lambda value: value.update(corpus_sha256="0"*64)]
        for change in changes:
            with self.subTest(change=change):
                self.alter_manifest(change)
                with self.assertRaises(replay.ReplayError): self.open_dataset()
                (self.dataset/"manifest.json").write_bytes(original)

    def test_raw_array_corruption_and_wrong_full_output_header_fail_closed(self):
        path = self.dataset/"train_00/arrays.npz"
        with path.open("r+b") as handle:
            handle.seek(-1, os.SEEK_END); handle.write(b"X")
        with self.assertRaises(replay.ReplayError): self.open_dataset()
        self.alter_arrays("train_00", inputs=np.ones((2, replay.INPUT_WIDTH), np.float32),
                          targets=np.ones((2, replay.OUTPUT_WIDTH-1), np.float32))
        with self.assertRaises(replay.ReplayError): self.open_dataset()

    def test_nonfinite_heldout_is_not_decoded_before_explicit_final_load(self):
        self.alter_arrays("heldout_00", inputs=np.ones((2, replay.INPUT_WIDTH), np.float32),
                          targets=np.full((2, replay.OUTPUT_WIDTH), np.nan, np.float32))
        dataset = self.open_dataset()
        dataset.load_split("train")
        self.assertTrue(dataset.verify_unchanged())
        with self.assertRaises(replay.ReplayError): dataset.load_split("heldout")
        self.assertNotIn("heldout", dataset.decoded_splits)

    def test_array_and_manifest_changes_after_open_are_rejected(self):
        dataset = self.open_dataset()
        path = self.dataset/"train_00/arrays.npz"
        with path.open("r+b") as handle:
            handle.seek(-1, os.SEEK_END); handle.write(b"X")
        with self.assertRaises(replay.ReplayError): dataset.load_split("train")
        with self.assertRaises(replay.ReplayError): dataset.verify_unchanged()

    def test_full_packed_hash_detects_tail_change_even_with_original_stat(self):
        dataset = self.open_dataset()
        stat = self.source.stat()
        with self.source.open("r+b") as handle:
            handle.seek(self.offset+replay.PACKED_BYTES-1); handle.write(b"X")
        os.utime(self.source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assertEqual(replay.file_identity(self.source), self.source_record["checkpoint_identity"])
        with self.assertRaises(replay.ReplayError): dataset.verify_unchanged()
        with self.assertRaises(replay.ReplayError): self.open_dataset()

    def test_source_stat_and_crop_binding_are_rejected(self):
        dataset = self.open_dataset()
        stat = self.source.stat()
        os.utime(self.source, ns=(stat.st_atime_ns, stat.st_mtime_ns+1_000_000))
        with self.assertRaises(replay.ReplayError): dataset.verify_unchanged()
        self.alter_manifest(lambda value: value["source"].update(tensor_packed_bytes=16 << 20))
        with self.assertRaises(replay.ReplayError): self.open_dataset()

    def test_full_source_reads_are_at_most_one_mebibyte(self):
        original, reads = Path.open, []
        source = self.source
        class Reader:
            def __init__(self, handle): self.handle = handle
            def __enter__(self): return self
            def __exit__(self, *args): return self.handle.__exit__(*args)
            def seek(self, *args): return self.handle.seek(*args)
            def read(self, count):
                reads.append(count)
                return self.handle.read(count)
        def opened(path, *args, **kwargs):
            handle = original(path, *args, **kwargs)
            return Reader(handle) if path == source else handle
        with mock.patch.object(Path, "open", opened):
            storage._stream_teacher(self.source_record)
        self.assertEqual(sum(reads), replay.PACKED_BYTES)
        self.assertLessEqual(max(reads), 1 << 20)
        self.assertGreater(len(reads), 16)


class ControlStoreTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)/"training"
        self.lock = replay.store_lock(self.root)
        self.lock.__enter__()
        self.addCleanup(self.lock.__exit__, None, None, None)
        self.identity = dict(data_sha256="1"*64, code_sha256="2"*64,
                             recipe={"batch": 4, "steps": 200, "seconds": 300})
        self.store = storage.ControlStore(self.root, self.identity)

    def test_checkpoint_resume_and_successful_two_slot_commits(self):
        self.assertIsNone(self.store.read("full_phase"))
        first = self.store.write("full_phase", progress(1, 1.25), checkpoint_arrays(1))
        second = self.store.write("full_phase", progress(2, 2.5, "paused"), checkpoint_arrays(2))
        third = self.store.write("full_phase", progress(3, 3.75), checkpoint_arrays(3))
        self.assertEqual([item["slot"] for item in (first, second, third)], [0, 1, 0])
        self.assertEqual(third["generation"], 3)
        metadata, arrays = storage.ControlStore(self.root, deepcopy(self.identity)).read("full_phase")
        self.assertEqual(metadata, progress(3, 3.75))
        for key, expected in checkpoint_arrays(3).items():
            np.testing.assert_array_equal(arrays[key], expected)
        pointer = replay.read_json(self.root/"full_phase/state.json")
        self.assertEqual(pointer["previous"]["slot"], 1)
        self.assertEqual(pointer["previous"]["generation"], 2)
        self.assertFalse(replay.read_json(self.root/"full_phase/slot0.json")["model_quality_qualified"])

    def test_run_identity_collision_preserves_current_checkpoint(self):
        self.store.write("full_phase", progress(), checkpoint_arrays())
        before = replay.file_digest(self.root/"full_phase/state.json")
        different = deepcopy(self.identity); different["recipe"]["steps"] = 199
        with self.assertRaises(replay.ReplayError): storage.ControlStore(self.root, different)
        self.assertEqual(replay.file_digest(self.root/"full_phase/state.json"), before)

    def test_terminal_statuses_are_immutable_and_elapsed_is_not_clamped(self):
        for index, status in enumerate(sorted(storage.TERMINAL)):
            control = storage.CONTROLS[index]
            self.store.write(control, progress(2, 300.125, status), checkpoint_arrays())
            metadata, _ = self.store.read(control)
            self.assertEqual(metadata["spent_seconds"], 300.125)
            with self.subTest(status=status), self.assertRaises(replay.ReplayError):
                self.store.write(control, progress(3, 301, status), checkpoint_arrays())

    def test_progress_and_elapsed_cannot_move_backwards(self):
        self.store.write("full_phase", progress(10, 25), checkpoint_arrays())
        for metadata in (progress(9, 25), progress(10, 24), progress(201, 25), progress(10, -1)):
            with self.subTest(metadata=metadata), self.assertRaises(replay.ReplayError):
                self.store.write("full_phase", metadata, checkpoint_arrays())
        for seconds in (float("nan"), float("inf")):
            with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                self.store.write("full_phase", progress(11, seconds), checkpoint_arrays())

    def test_failed_pointer_swap_preserves_last_committed_checkpoint(self):
        self.store.write("full_phase", progress(1, 1), checkpoint_arrays(1))
        real_replace = os.replace
        def fail_pointer(source, destination):
            if Path(destination).name == "state.json":
                raise OSError("synthetic pointer failure")
            return real_replace(source, destination)
        with mock.patch.object(os, "replace", side_effect=fail_pointer):
            with self.assertRaises(OSError):
                self.store.write("full_phase", progress(2, 2), checkpoint_arrays(2))
        resumed = storage.ControlStore(self.root, self.identity)
        metadata, arrays = resumed.read("full_phase")
        self.assertEqual(metadata["step"], 1)
        np.testing.assert_array_equal(arrays["model__banks.0.0.0"], checkpoint_arrays(1)["model__banks.0.0.0"])
        resumed.write("full_phase", progress(2, 2), checkpoint_arrays(3))
        self.assertEqual(resumed.read("full_phase")[0]["step"], 2)

    def test_first_uncommitted_slot_is_preserved_and_rejected(self):
        real_replace = os.replace
        def fail_pointer(source, destination):
            if Path(destination).name == "state.json": raise OSError("synthetic pointer failure")
            return real_replace(source, destination)
        with mock.patch.object(os, "replace", side_effect=fail_pointer):
            with self.assertRaises(OSError):
                self.store.write("full_phase", progress(), checkpoint_arrays())
        path = self.root/"full_phase/slot0.npz"
        self.assertTrue(path.exists())
        with self.assertRaises(replay.ReplayError): self.store.read("full_phase")
        self.assertTrue(path.exists())

    def test_corrupted_current_array_does_not_fall_back_to_previous(self):
        self.store.write("full_phase", progress(1, 1), checkpoint_arrays(1))
        self.store.write("full_phase", progress(2, 2), checkpoint_arrays(2))
        path = self.root/"full_phase/slot1.npz"
        with path.open("r+b") as handle:
            handle.seek(-1, os.SEEK_END); handle.write(b"X")
        with self.assertRaises(replay.ReplayError): self.store.read("full_phase")
        self.assertTrue((self.root/"full_phase/slot0.npz").exists())

    def test_metadata_pointer_and_run_corruption_are_rejected(self):
        self.store.write("full_phase", progress(), checkpoint_arrays())
        for name in ("full_phase/slot0.json", "full_phase/state.json", "run.json"):
            path = self.root/name; original = path.read_bytes()
            value = replay.read_json(path)
            if name.endswith("state.json"): value["run_sha256"] = "0"*64
            else: value["corrupted"] = True
            write_json(path, value)
            with self.subTest(name=name), self.assertRaises(replay.ReplayError):
                self.store.read("full_phase")
            path.write_bytes(original)

    def test_only_owned_pending_files_are_cleaned(self):
        folder = self.root/"full_phase"; folder.mkdir()
        own = folder/("pending-"+self.store.run_sha256+"-crash001.npz")
        own.write_bytes(b"unpublished")
        resumed = storage.ControlStore(self.root, self.identity)
        self.assertFalse(own.exists())
        self.assertIsNone(resumed.read("full_phase"))
        foreign = folder/("pending-"+"0"*64+"-crash001.npz")
        foreign.write_bytes(b"preserve")
        with self.assertRaises(replay.ReplayError): storage.ControlStore(self.root, self.identity)
        self.assertTrue(foreign.exists())

    def test_5993_arrays_fit_real_student_checkpoint_cardinality(self):
        arrays = {f"{role}__p{index}": np.zeros(1, np.float32)
                  for role in ("model", "adam_m", "adam_v", "best") for index in range(1498)}
        arrays["rng_state"] = np.arange(32, dtype=np.uint8)
        self.assertEqual(len(arrays), 5993)
        receipt = self.store.write("full_phase", progress(), arrays)
        metadata, loaded = self.store.read("full_phase")
        self.assertEqual(len(loaded), 5993)
        self.assertLess(receipt["arrays_bytes"], storage.MAX_CHECKPOINT_FILE)
        self.assertEqual(metadata["step"], 0)

    def test_array_count_payload_dtype_layout_and_key_bounds(self):
        bad = [dict(unknown=np.ones(1, np.float32)),
               dict(model__p=np.ones(1, np.float64)),
               dict(model__p=np.array([object()], dtype=object)),
               dict(model__p=np.full(1, np.nan, np.float32)),
               dict(model__p=np.ones((2, 3), np.float32).T),
               dict(rng_state=np.ones(1, np.float32)),
               {f"model__p{i}": np.zeros(1, np.float32) for i in range(6101)},
               dict(model__p=np.zeros(storage.MAX_CHECKPOINT_PAYLOAD//4+1, np.float32))]
        for arrays in bad:
            with self.subTest(count=len(arrays)), self.assertRaises(replay.ReplayError):
                self.store.write("full_phase", progress(), arrays)
        self.assertIsNone(self.store.read("full_phase"))

    def test_file_and_total_store_bounds_fail_before_publication(self):
        with mock.patch.object(storage, "MAX_CHECKPOINT_FILE", 100):
            with self.assertRaises(replay.ReplayError):
                self.store.write("full_phase", progress(), checkpoint_arrays())
        self.assertIsNone(self.store.read("full_phase"))
        with mock.patch.object(storage, "MAX_CONTROL_STORE_BYTES", self.store.storage_bytes()+100):
            with self.assertRaises(replay.ReplayError):
                self.store.write("full_phase", progress(), checkpoint_arrays())
        self.assertIsNone(self.store.read("full_phase"))

    def test_archive_headers_reject_compression_pickle_duplicates_and_shape_lies(self):
        path = self.root/"bad.npz"
        buffer = io.BytesIO(); np.save(buffer, np.ones(1, np.float32), allow_pickle=False)
        raw = buffer.getvalue()
        cases = [dict(entries=[("model__p.npy", raw)], compression=zipfile.ZIP_DEFLATED),
                 dict(entries=[("model__p.npy", raw[:-1])], compression=zipfile.ZIP_STORED),
                 dict(entries=[("model__p.npy", raw),("model__p.npy", raw)], compression=zipfile.ZIP_STORED),
                 dict(entries=[("../model__p.npy", raw)], compression=zipfile.ZIP_STORED)]
        for case in cases:
            with self.subTest(case=case["compression"]):
                with zipfile.ZipFile(path, "w", compression=case["compression"]) as archive:
                    for name, content in case["entries"]:
                        with self.assertWarns(UserWarning) if name in archive.namelist() else nullcontext():
                            archive.writestr(name, content)
                with self.assertRaises(replay.ReplayError): storage._npz_headers(path, checkpoint=True)
        with path.open("wb") as handle: np.savez(handle, model__p=np.array([object()], dtype=object))
        with self.assertRaises(replay.ReplayError): storage._npz_headers(path, checkpoint=True)
        path.unlink()


if __name__ == "__main__":
    unittest.main()
