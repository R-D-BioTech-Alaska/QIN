"""Bounded CPU replay validation and transactional training checkpoints.

No Torch import, fitting, model execution, or deployment admission occurs here.
Call ControlStore while holding qin.activation_replay.store_lock(root).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qin.activation_replay import (DOCUMENT_IDS, INPUT_WIDTH, OUTPUT_WIDTH, PACKED_BYTES,
    PACKED_SHA256, TARGET, MAX_POSITIONS, MAX_DOCUMENT_BYTES, MAX_DATASET_BYTES,
    MAX_JSON_BYTES, ReplayError, canonical, file_digest, file_identity, load_corpus,
    read_json, value_digest, write_json_new)

CORPUS_RELATIVE = "benchmarks/ffn_up_replay_corpus_20261121.json"
CORPUS_SHA256 = "52cbea282fefa4cace12cef48d9163c2e37326311ad6d09bafb919b02330806d"
CONTROLS = ("full_phase", "phase_ablation", "classical_separable", "classical_features")
TERMINAL = frozenset(("completed", "budget_exhausted", "failed"))
STATUSES = TERMINAL | {"running", "paused"}
MAX_CHECKPOINT_ARRAYS = 6100
MAX_CHECKPOINT_PAYLOAD = 24 << 20
MAX_CHECKPOINT_FILE = 26 << 20
MAX_CONTROL_STORE_BYTES = 256 << 20


def _copy(value):
    return json.loads(canonical(value))


def _digest_string(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _relative_file(root, relative):
    if not isinstance(relative, str) or "\\" in relative or ":" in relative:
        raise ReplayError("invalid recorded project path")
    parts = PurePosixPath(relative)
    if parts.is_absolute() or not parts.parts or any(part in ("..", ".") for part in parts.parts):
        raise ReplayError("recorded source path escapes project")
    path = Path(root)
    for part in parts.parts:
        path = path / part
        if path.is_symlink():
            raise ReplayError("recorded source path contains a symlink")
    if not path.is_file():
        raise ReplayError("recorded source file is missing: " + relative)
    return path


def _directory_size(root, limit):
    total = 0
    for path in Path(root).rglob("*"):
        if path.is_symlink():
            raise ReplayError("artifact tree contains a symlink")
        if path.is_file():
            total += path.stat().st_size
    if total > limit:
        raise ReplayError("artifact tree exceeds its storage bound")
    return total


def _npz_headers(path, *, expected=None, checkpoint=False):
    """Validate ZIP and NPY headers before any value allocation or decoding."""
    path = Path(path)
    file_limit = MAX_CHECKPOINT_FILE if checkpoint else MAX_DOCUMENT_BYTES
    payload_limit = MAX_CHECKPOINT_PAYLOAD if checkpoint else MAX_DOCUMENT_BYTES
    count_limit = MAX_CHECKPOINT_ARRAYS if checkpoint else 2
    if path.is_symlink() or not path.is_file() or path.stat().st_size > file_limit:
        raise ReplayError("array archive exceeds file bound or is not a regular file")
    headers, payload = {}, 0
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if not 1 <= len(entries) <= count_limit:
            raise ReplayError("array archive has an invalid entry count")
        for entry in entries:
            if (entry.compress_type != zipfile.ZIP_STORED or not entry.filename.endswith(".npy")
                    or "/" in entry.filename or "\\" in entry.filename
                    or entry.file_size > file_limit or entry.flag_bits & 1):
                raise ReplayError("unexpected compressed/encrypted array entry")
            key = entry.filename[:-4]
            if key in headers:
                raise ReplayError("duplicate array entry")
            if checkpoint and not _array_key(key):
                raise ReplayError("unknown bounded checkpoint array key")
            with archive.open(entry) as handle:
                version = np.lib.format.read_magic(handle)
                if version not in ((1, 0), (2, 0)):
                    raise ReplayError("unsupported array header version")
                reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                          else np.lib.format.read_array_header_2_0)
                shape, fortran, dtype = reader(handle, max_header_size=4096)
                if (fortran or len(shape) > 4
                        or any(type(size) is not int or not 1 <= size <= 10_000_000 for size in shape)
                        or dtype not in (np.dtype("float32"), np.dtype("uint8"))):
                    raise ReplayError("array header dtype/layout/shape exceeds bound")
                if dtype != (np.dtype("uint8") if checkpoint and key == "rng_state" else np.dtype("float32")):
                    raise ReplayError("checkpoint/replay array dtype differs")
                size = math.prod(shape) * dtype.itemsize
                payload += size
                if payload > payload_limit or entry.file_size != handle.tell()+size:
                    raise ReplayError("array payload exceeds exact header or total bound")
                if expected is not None and expected.get(key) != (shape, dtype):
                    raise ReplayError("replay array header differs from the complete projection")
                headers[key] = dict(shape=list(shape), dtype=dtype.str, bytes=size)
    if expected is not None and set(headers) != set(expected):
        raise ReplayError("replay archive must contain complete inputs and targets")
    return headers, payload


def _stream_teacher(source):
    """Recheck only the full fixed target and source stat, never decode weights."""
    if (source.get("tensor_name") != TARGET or source.get("tensor_dims") != [INPUT_WIDTH, OUTPUT_WIDTH]
            or source.get("tensor_ggml_type") != 12 or source.get("tensor_packed_bytes") != PACKED_BYTES
            or source.get("tensor_packed_sha256") != PACKED_SHA256):
        raise ReplayError("teacher is not the declared complete FFN source")
    path = Path(source["checkpoint_path"])
    if path.is_symlink():
        raise ReplayError("teacher source must not be a symlink")
    before = file_identity(path)
    offset = source.get("tensor_file_offset")
    if (before != source.get("checkpoint_identity") or type(offset) is not int
            or offset < 0 or offset+PACKED_BYTES > before["size_bytes"]):
        raise ReplayError("recorded teacher stat/interval identity changed")
    digest, remaining = hashlib.sha256(), PACKED_BYTES
    with path.open("rb") as handle:
        handle.seek(offset)
        while remaining:
            value = handle.read(min(1 << 20, remaining))
            if not value:
                raise ReplayError("truncated teacher source")
            digest.update(value)
            remaining -= len(value)
    if before != file_identity(path) or digest.hexdigest() != PACKED_SHA256:
        raise ReplayError("teacher stat or packed hash changed during verification")


class ReplayDataset:
    """Read-only exact-source replay; held-out values decode only on load_split."""
    def __init__(self, project_root, dataset_root):
        self.project_root, self.root = Path(project_root), Path(dataset_root)
        if self.root.is_symlink() or not self.root.is_dir():
            raise ReplayError("dataset root must be an existing regular directory")
        if {p.name for p in self.root.iterdir()} != {*DOCUMENT_IDS, "manifest.json", "writer.lock"}:
            raise ReplayError("all 24 completed documents and no partials are required")
        _directory_size(self.root, MAX_DATASET_BYTES)
        self._manifest_path = self.root / "manifest.json"
        manifest = read_json(self._manifest_path)
        if manifest.get("schema") != "qin.ffn_up_replay.v1":
            raise ReplayError("unsupported teacher replay schema")
        self.teacher_identity = _copy(manifest["identity"])
        teacher_digest = value_digest(self.teacher_identity)
        if manifest.get("identity_sha256") != teacher_digest:
            raise ReplayError("teacher manifest digest differs")
        corpus = load_corpus(self.project_root / CORPUS_RELATIVE, CORPUS_SHA256)
        if (self.teacher_identity.get("corpus_sha256") != CORPUS_SHA256
                or self.teacher_identity.get("tokenization") != corpus["tokenization"]):
            raise ReplayError("teacher corpus/tokenization identity differs")
        documents = self.teacher_identity.get("documents")
        if not isinstance(documents, list) or [doc.get("id") for doc in documents] != list(DOCUMENT_IDS):
            raise ReplayError("fixed 16/4/4 document split differs")
        for doc, original in zip(documents, corpus["documents"]):
            ids, full_count = doc.get("selected_token_ids"), doc.get("full_token_count")
            if (doc.get("split") != original["split"] or not isinstance(ids, list)
                    or not 1 <= len(ids) <= MAX_POSITIONS or any(type(token) is not int or token < 0 for token in ids)
                    or type(full_count) is not int or not 1 <= full_count <= 2048
                    or len(ids) != min(MAX_POSITIONS, full_count) or doc.get("positions") != list(range(len(ids)))
                    or not _digest_string(doc.get("full_token_ids_sha256"))
                    or doc.get("text_sha256") != hashlib.sha256(original["text"].encode("utf-8")).hexdigest()):
                raise ReplayError("document identity, token positions, or split differs")
        self._documents = tuple(_copy(documents))
        self._source = _copy(self.teacher_identity["source"])
        self._code_hashes = _copy(self.teacher_identity.get("source_code_sha256"))
        if not isinstance(self._code_hashes, dict) or not self._code_hashes or len(self._code_hashes) > 256:
            raise ReplayError("missing or unbounded teacher code identity")
        for name, expected in self._code_hashes.items():
            if not _digest_string(expected) or file_digest(_relative_file(self.project_root, name)) != expected:
                raise ReplayError("recorded teacher source code differs: " + name)
        _stream_teacher(self._source)
        self._files = {"manifest.json": file_digest(self._manifest_path)}
        rows = {split: 0 for split in ("train", "validation", "heldout")}
        for document in self._documents:
            name, count = document["id"], len(document["selected_token_ids"])
            path = self.root / name
            if (path.is_symlink() or not path.is_dir()
                    or {p.name for p in path.iterdir()} != {"receipt.json", "arrays.npz"}):
                raise ReplayError("incomplete or colliding replay document")
            receipt = read_json(path / "receipt.json")
            arrays = path / "arrays.npz"
            observations = receipt.get("observations", {})
            if (receipt.get("schema") != "qin.ffn_up_replay_document.v1"
                    or receipt.get("identity_sha256") != teacher_digest or receipt.get("document") != document
                    or receipt.get("rows") != count or receipt.get("input_width") != INPUT_WIDTH
                    or receipt.get("output_width") != OUTPUT_WIDTH or receipt.get("dtype") != "float32"
                    or receipt.get("arrays_bytes") != arrays.stat().st_size
                    or receipt.get("arrays_sha256") != file_digest(arrays)
                    or receipt.get("exact_provider_outputs_returned") is not True
                    or receipt.get("learned_replacement_enabled") is not False
                    or observations.get("processed_token_ids") != document["selected_token_ids"]
                    or observations.get("final_position") != count
                    or observations.get("prefix_reuse") is not False or observations.get("model_generation") is not False):
                raise ReplayError("complete exact teacher document evidence differs")
            expected = {"inputs": ((count, INPUT_WIDTH), np.dtype("float32")),
                        "targets": ((count, OUTPUT_WIDTH), np.dtype("float32"))}
            _npz_headers(arrays, expected=expected)
            self._files[name+"/receipt.json"] = file_digest(path / "receipt.json")
            self._files[name+"/arrays.npz"] = receipt["arrays_sha256"]
            rows[document["split"]] += count
        self._identity = dict(schema="qin.ffn_replay_training_data.v1", teacher_identity_sha256=teacher_digest,
            teacher_source=self._source, teacher_code_sha256=self._code_hashes,
            corpus_sha256=CORPUS_SHA256, file_sha256=self._files, split_rows=rows)
        self.decoded_splits = set()

    @property
    def identity(self):
        return _copy(self._identity)

    def load_split(self, split):
        if split not in ("train", "validation", "heldout"):
            raise ReplayError("unknown fixed replay split")
        inputs, targets, sample_ids = [], [], []
        for document in self._documents:
            if document["split"] != split:
                continue
            name = document["id"]
            path = self.root / name / "arrays.npz"
            expected = self._files[name+"/arrays.npz"]
            if file_digest(path) != expected:
                raise ReplayError("replay arrays changed before loading")
            with np.load(path, allow_pickle=False) as archive:
                x, y = archive["inputs"], archive["targets"]
                if not np.isfinite(x).all() or not np.isfinite(y).all():
                    raise ReplayError("nonfinite exact replay values")
                inputs.append(x.copy()); targets.append(y.copy())
            if file_digest(path) != expected:
                raise ReplayError("replay arrays changed during loading")
            sample_ids.extend(dict(document_id=name, position=position, token_id=token)
                              for position, token in enumerate(document["selected_token_ids"]))
        self.decoded_splits.add(split)
        return np.concatenate(inputs), np.concatenate(targets), sample_ids

    def verify_unchanged(self):
        if {p.name for p in self.root.iterdir()} != {*DOCUMENT_IDS, "manifest.json", "writer.lock"}:
            raise ReplayError("replay directory changed")
        _directory_size(self.root, MAX_DATASET_BYTES)
        for name, expected in self._files.items():
            if file_digest(_relative_file(self.root, name)) != expected:
                raise ReplayError("recorded replay bytes changed: " + name)
        for name, expected in self._code_hashes.items():
            if file_digest(_relative_file(self.project_root, name)) != expected:
                raise ReplayError("recorded teacher code changed: " + name)
        _stream_teacher(self._source)
        return True


def _array_key(key):
    return (key == "rng_state" or isinstance(key, str) and len(key) <= 160
            and re.fullmatch(r"(?:model|adam_m|adam_v|best)__[A-Za-z0-9_.]+", key) is not None)


def _arrays_checked(arrays):
    if not isinstance(arrays, dict) or not 1 <= len(arrays) <= MAX_CHECKPOINT_ARRAYS:
        raise ReplayError("checkpoint array count exceeds bound")
    total = 0
    for key, array in arrays.items():
        if (not _array_key(key) or not isinstance(array, np.ndarray) or array.ndim > 4
                or any(not 1 <= size <= 10_000_000 for size in array.shape)
                or array.dtype != (np.dtype("uint8") if key == "rng_state" else np.dtype("float32"))
                or not array.flags.c_contiguous or not np.isfinite(array).all()):
            raise ReplayError("invalid bounded checkpoint array")
        total += array.nbytes
    if total > MAX_CHECKPOINT_PAYLOAD:
        raise ReplayError("checkpoint tensor payload exceeds 24 MiB")
    return total


def _metadata_checked(metadata):
    value = _copy(metadata)
    if (not isinstance(value, dict) or value.get("status") not in STATUSES
            or type(value.get("step")) is not int or not 0 <= value["step"] <= 200
            or type(value.get("spent_seconds")) not in (int, float)
            or not math.isfinite(value["spent_seconds"]) or value["spent_seconds"] < 0
            or len(canonical(value)) > MAX_JSON_BYTES//2):
        raise ReplayError("checkpoint metadata/status/progress exceeds bounds")
    return value


class ControlStore:
    """Two-slot checkpoints; current and previous survive successful commits.

    The caller holds store_lock(root). The active slot is never overwritten.
    A crash before the pointer swap leaves the prior active slot readable.
    The previous slot may be an incomplete overwrite after such a crash;
    reads validate the current slot and never silently roll back to previous.
    """
    def __init__(self, root, run_identity):
        self.root = Path(root)
        if self.root.is_symlink():
            raise ReplayError("control store must not be a symlink")
        self.root.mkdir(parents=True, exist_ok=True)
        self.run_identity = _copy(run_identity)
        self.run_sha256 = value_digest(self.run_identity)
        record = dict(schema="qin.ffn_replay_training_run.v1", identity=self.run_identity,
                      identity_sha256=self.run_sha256)
        path = self.root / "run.json"
        if path.exists():
            if read_json(path) != record:
                raise ReplayError("training data/code/recipe identity collision")
        else:
            if any(p.name != "writer.lock" for p in self.root.iterdir()):
                raise ReplayError("unidentified existing training-store content")
            write_json_new(path, record)
        self._run_file_sha256 = file_digest(path)
        for path in self.root.iterdir():
            if path.name not in ("run.json", "writer.lock", *CONTROLS):
                raise ReplayError("unexpected training-store entry")
            if path.name in CONTROLS:
                self._control_path(path.name, create=False)
        self.storage_bytes()

    def storage_bytes(self):
        return _directory_size(self.root, MAX_CONTROL_STORE_BYTES)

    def _control_path(self, control, *, create):
        if control not in CONTROLS:
            raise ReplayError("unknown fixed routing control")
        path = self.root / control
        if path.is_symlink() or path.exists() and not path.is_dir():
            raise ReplayError("control path collision")
        if create:
            path.mkdir(exist_ok=True)
        if path.exists():
            for entry in path.iterdir():
                if entry.is_symlink() or not entry.is_file():
                    raise ReplayError("invalid control-store entry")
                if re.fullmatch(r"pending-"+self.run_sha256+r"-[A-Za-z0-9_]+\.(?:json|npz)", entry.name):
                    entry.unlink()  # Unpublished temporary for this exact immutable run.
                elif entry.name not in ("state.json", "slot0.npz", "slot1.npz", "slot0.json", "slot1.json"):
                    raise ReplayError("unexpected control-store file")
        return path

    def _pointer(self, control):
        if file_digest(self.root / "run.json") != self._run_file_sha256:
            raise ReplayError("immutable training identity changed")
        path = self._control_path(control, create=False)
        pointer = path / "state.json"
        if not pointer.exists():
            if path.exists() and any(path.iterdir()):
                raise ReplayError("orphaned checkpoint files lack a committed pointer; preserve for review")
            return None
        record = read_json(pointer)
        current = record.get("current", {})
        if (record.get("schema") != "qin.ffn_replay_checkpoint_pointer.v1"
                or record.get("control") != control or record.get("run_sha256") != self.run_sha256
                or type(current.get("slot")) is not int or current["slot"] not in (0, 1)
                or type(current.get("generation")) is not int or not 1 <= current["generation"] <= 1024
                or not _digest_string(current.get("metadata_sha256"))):
            raise ReplayError("checkpoint pointer identity differs")
        return record

    def _read_current(self, control, pointer, *, decode):
        current = pointer["current"]
        path = self.root / control
        metadata_path = path / f"slot{current['slot']}.json"
        if file_digest(metadata_path) != current["metadata_sha256"]:
            raise ReplayError("checkpoint metadata digest changed")
        record = read_json(metadata_path)
        if (record.get("schema") != "qin.ffn_replay_checkpoint.v1"
                or record.get("control") != control or record.get("run_sha256") != self.run_sha256
                or record.get("generation") != current["generation"]):
            raise ReplayError("checkpoint slot identity differs")
        metadata = _metadata_checked(record["metadata"])
        arrays_path = path / f"slot{current['slot']}.npz"
        if (record.get("arrays_sha256") != file_digest(arrays_path)
                or record.get("arrays_bytes") != arrays_path.stat().st_size):
            raise ReplayError("checkpoint array digest changed")
        headers, payload = _npz_headers(arrays_path, checkpoint=True)
        if len(headers) != record.get("array_count") or payload != record.get("tensor_payload_bytes"):
            raise ReplayError("checkpoint array accounting differs")
        arrays = None
        if decode:
            with np.load(arrays_path, allow_pickle=False) as archive:
                arrays = {name: archive[name].copy() for name in headers}
            _arrays_checked(arrays)
        return metadata, arrays

    def read(self, control):
        pointer = self._pointer(control)
        return None if pointer is None else self._read_current(control, pointer, decode=True)

    def _temporary(self, directory, suffix):
        descriptor, name = tempfile.mkstemp(prefix="pending-"+self.run_sha256+"-", suffix=suffix, dir=directory)
        os.close(descriptor)
        return Path(name)

    def _replace_json(self, directory, destination, value):
        raw = canonical(value)+b"\n"
        if len(raw) > MAX_JSON_BYTES:
            raise ReplayError("checkpoint metadata file exceeds bound")
        temporary = self._temporary(directory, ".json")
        try:
            with temporary.open("wb") as handle:
                handle.write(raw); handle.flush(); os.fsync(handle.fileno())
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

    def write(self, control, metadata, arrays):
        metadata = _metadata_checked(metadata)
        payload = _arrays_checked(arrays)
        pointer = self._pointer(control)
        if pointer is not None:
            old, _ = self._read_current(control, pointer, decode=False)
            if old["status"] in TERMINAL:
                raise ReplayError("completed, failed, or budget-exhausted control is immutable")
            if metadata["step"] < old["step"] or metadata["spent_seconds"] < old["spent_seconds"]:
                raise ReplayError("checkpoint progress must not move backward")
        path = self._control_path(control, create=True)
        slot = 0 if pointer is None else 1-pointer["current"]["slot"]
        generation = 1 if pointer is None else pointer["current"]["generation"]+1
        if generation > 1024 or self.storage_bytes()+MAX_CHECKPOINT_FILE+MAX_JSON_BYTES > MAX_CONTROL_STORE_BYTES:
            raise ReplayError("checkpoint generation or temporary storage exceeds bound")
        temporary = self._temporary(path, ".npz")
        try:
            with temporary.open("wb") as handle:
                np.savez(handle, **arrays)
                handle.flush(); os.fsync(handle.fileno())
            if temporary.stat().st_size > MAX_CHECKPOINT_FILE:
                raise ReplayError("checkpoint archive exceeds 26 MiB")
            headers, actual_payload = _npz_headers(temporary, checkpoint=True)
            if actual_payload != payload:
                raise ReplayError("checkpoint serialization changed its tensor payload")
            record = dict(schema="qin.ffn_replay_checkpoint.v1", control=control,
                run_sha256=self.run_sha256, generation=generation, metadata=metadata,
                arrays_sha256=file_digest(temporary), arrays_bytes=temporary.stat().st_size,
                array_count=len(headers), tensor_payload_bytes=payload,
                production_loader_supported=False, model_quality_qualified=False)
            os.replace(temporary, path / f"slot{slot}.npz")
            self._replace_json(path, path / f"slot{slot}.json", record)
            current = dict(slot=slot, generation=generation,
                           metadata_sha256=file_digest(path / f"slot{slot}.json"))
            next_pointer = dict(schema="qin.ffn_replay_checkpoint_pointer.v1", control=control,
                run_sha256=self.run_sha256, current=current,
                previous=None if pointer is None else pointer["current"])
            self._replace_json(path, path / "state.json", next_pointer)
            return dict(control=control, generation=generation, slot=slot,
                arrays_sha256=record["arrays_sha256"], arrays_bytes=record["arrays_bytes"],
                tensor_payload_bytes=payload, store_bytes=self.storage_bytes(), status=metadata["status"])
        finally:
            temporary.unlink(missing_ok=True)
