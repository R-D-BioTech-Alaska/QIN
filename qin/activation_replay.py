"""Bounded exact activation collection; no training or learned replacement.

The full target binding here is a collection-only streaming hash. It does
not alter or bypass learned_projection's smaller artifact/source bounds.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import zipfile

TARGET = "blk.63.ffn_up.weight"
INPUT_WIDTH, OUTPUT_WIDTH = 5120, 17408
PACKED_BYTES = 50_135_040
PACKED_SHA256 = "8e0a9772e414eaeae1c22b2f280ccd797e4682c8505f932e41556abb47131339"
MAX_POSITIONS, MAX_DOCUMENTS = 32, 24
MAX_DATASET_BYTES = 70_000_000
MAX_DOCUMENT_BYTES = MAX_POSITIONS*(INPUT_WIDTH+OUTPUT_WIDTH)*4 + 65_536
MAX_JSON_BYTES = 262_144
DOCUMENT_IDS = tuple([f"train_{i:02d}" for i in range(16)]
                     + [f"validation_{i:02d}" for i in range(4)]
                     + [f"heldout_{i:02d}" for i in range(4)])


class ReplayError(ValueError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


def value_digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(path):
    stat = Path(path).stat()
    return dict(size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                device=stat.st_dev, inode=stat.st_ino)


def read_json(path):
    path = Path(path)
    if path.is_symlink() or path.stat().st_size > MAX_JSON_BYTES:
        raise ReplayError("JSON identity exceeds its bound or is a symlink")
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_new(path, value):
    raw = canonical(value) + b"\n"
    if len(raw) > MAX_JSON_BYTES:
        raise ReplayError("JSON identity exceeds its bound")
    with Path(path).open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())


def load_corpus(path, expected_sha256):
    if file_digest(path) != expected_sha256:
        raise ReplayError("predeclared corpus hash differs")
    corpus = read_json(path)
    docs = corpus.get("documents", [])
    if (corpus.get("schema") != "qin.ffn_up_replay_corpus.v1"
            or corpus.get("maximum_positions_per_document") != MAX_POSITIONS
            or [doc.get("id") for doc in docs] != list(DOCUMENT_IDS)):
        raise ReplayError("predeclared corpus cardinality/order differs")
    seen = set()
    for doc in docs:
        expected_split = doc["id"].rsplit("_", 1)[0]
        text = doc.get("text")
        if (doc.get("split") != expected_split or not isinstance(text, str)
                or not 64 <= len(text) <= 8192 or text in seen):
            raise ReplayError("invalid or overlapping corpus document")
        seen.add(text)
    return corpus


def token_plan(corpus, encode):
    result = []
    for doc in corpus["documents"]:
        full = list(encode(doc["text"]))
        if (not 1 <= len(full) <= 2048
                or any(type(token) is not int or token < 0 for token in full)):
            raise ReplayError("invalid bounded document tokenization")
        selected = full[:MAX_POSITIONS]
        result.append(dict(id=doc["id"], split=doc["split"],
            text_sha256=hashlib.sha256(doc["text"].encode("utf-8")).hexdigest(),
            full_token_ids_sha256=value_digest(full), full_token_count=len(full),
            selected_token_ids=selected, positions=list(range(len(selected)))))
    return result


def bind_full_target(reader, check=lambda _: None):
    """Read the complete fixed 50 MB tensor in at-most-1 MiB pieces."""
    info = reader.tensor_info(TARGET)
    if (info["input_width"], info["output_width"], info["ggml_type"],
            info["row_bytes"], info["tensor_bytes"]) != (
            INPUT_WIDTH, OUTPUT_WIDTH, 12, 2880, PACKED_BYTES):
        raise ReplayError("full FFN target layout differs")
    path = Path(reader.gguf.path)
    before = file_identity(path)
    start = reader.gguf.data_start + info["offset"]
    if type(start) is not int or start < 0 or start + PACKED_BYTES > before["size_bytes"]:
        raise ReplayError("full target interval exceeds source")
    digest, remaining = hashlib.sha256(), PACKED_BYTES
    with path.open("rb") as handle:
        handle.seek(start)
        while remaining:
            check("stream full target hash")
            chunk = handle.read(min(1 << 20, remaining))
            if not chunk:
                raise ReplayError("truncated full target")
            digest.update(chunk)
            remaining -= len(chunk)
    if before != file_identity(path) or digest.hexdigest() != PACKED_SHA256:
        raise ReplayError("source changed or full packed teacher hash differs")
    return dict(checkpoint_path=str(path.resolve()), checkpoint_identity=before,
        tensor_name=TARGET, tensor_dims=[INPUT_WIDTH, OUTPUT_WIDTH], tensor_ggml_type=12,
        tensor_offset=info["offset"], tensor_file_offset=start,
        tensor_packed_bytes=PACKED_BYTES, tensor_packed_sha256=digest.hexdigest(),
        full_checkpoint_sha256_recomputed=False)


def _snapshot(value, shape):
    import numpy as np
    if hasattr(value, "detach"):
        # Import torch only for actual tensor capture; CPU fake tests need none.
        import torch
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
            raise ReplayError("capture requires original FP32 tensors")
        array = value.detach().to(device="cpu").contiguous().numpy().copy()
    elif isinstance(value, np.ndarray) and value.dtype == np.float32:
        array = value.copy(order="C")
    else:
        raise ReplayError("capture requires original FP32 arrays")
    if tuple(array.shape) != tuple(shape) or not bool(np.isfinite(array).all()):
        raise ReplayError("capture shape/finite check failed")
    return array


class ExactProjectionCapture:
    """Observe exact return objects, including reentrant batch providers."""
    def __init__(self, provider):
        self.provider = provider
        self._saved = {}
        self._depth = 0
        self._document = None
        self.restored = False

    def __enter__(self):
        if self._saved:
            raise ReplayError("capture context is already active")
        self.restored = False
        try:
            for name in ("projection", "projection_batch"):
                original = getattr(self.provider, name, None)
                if not callable(original):
                    raise ReplayError("provider must support scalar and batch projection")
                self._saved[name] = (name in vars(self.provider), vars(self.provider).get(name), original)
                setattr(self.provider, name, self._wrapper(original, name == "projection_batch"))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        for name, (present, value, _) in self._saved.items():
            if present:
                setattr(self.provider, name, value)
            else:
                delattr(self.provider, name)
        self._saved.clear()
        self.restored = True

    def begin(self, document):
        if self._document is not None or not self._saved:
            raise ReplayError("capture document/context lifecycle differs")
        count = len(document["selected_token_ids"])
        if document["id"] not in DOCUMENT_IDS or not 1 <= count <= MAX_POSITIONS:
            raise ReplayError("document capture limit differs")
        self._document, self._owner = document, threading.get_ident()
        self._inputs, self._targets, self._count = [], [], 0
        self._failed = False
        self._calls = dict(scalar_calls=0, batch_calls=0, nested_target_calls=0)

    def _wrapper(self, original, batch):
        def observed(name, values, *args, **kwargs):
            if name != TARGET:
                return original(name, values, *args, **kwargs)
            if self._document is None or threading.get_ident() != self._owner:
                raise ReplayError("target projection outside the single capture document")
            if self._depth:
                self._calls["nested_target_calls"] += 1
                return original(name, values, *args, **kwargs)
            try:
                shape = tuple(values.shape)
                count = shape[0] if batch and len(shape) == 2 else 1
                if (batch and (len(shape) != 2 or not 1 <= count <= 16)
                        or self._count + count > len(self._document["selected_token_ids"])):
                    raise ReplayError("capture would exceed planned positions")
                expected_input = (count, INPUT_WIDTH) if batch else (INPUT_WIDTH,)
                before = _snapshot(values, expected_input)
                self._depth += 1
                try:
                    exact = original(name, values, *args, **kwargs)
                finally:
                    self._depth -= 1
                after = _snapshot(exact, (count, OUTPUT_WIDTH) if batch else (OUTPUT_WIDTH,))
                self._inputs.append(before.reshape(count, INPUT_WIDTH))
                self._targets.append(after.reshape(count, OUTPUT_WIDTH))
                self._count += count
                self._calls["batch_calls" if batch else "scalar_calls"] += 1
                return exact
            except BaseException:
                self._failed = True
                raise
        return observed

    def finish(self):
        import numpy as np
        if (self._document is None or self._failed
                or self._count != len(self._document["selected_token_ids"])):
            raise ReplayError("incomplete or failed document is not committable")
        result = (np.concatenate(self._inputs), np.concatenate(self._targets), dict(self._calls))
        self._document = None
        self._inputs, self._targets = [], []
        return result


def collect_document(runtime, capture, document, *, chunk_size, check=lambda _: None,
                     cancelled=lambda: False):
    """Teacher-force a fresh sequence through the existing decoder, without logits."""
    if type(chunk_size) is not int or not 1 <= chunk_size <= 16:
        raise ReplayError("capture chunks must contain 1..16 positions")
    runtime.reset_sequence()
    state = None
    try:
        capture.begin(document)
        tokens = document["selected_token_ids"]
        for start in range(0, len(tokens), chunk_size):
            chunk = tokens[start:start+chunk_size]
            label = f"document chunk {start}:{start+len(chunk)}"
            check("before " + label)
            if cancelled():
                raise ReplayError("document capture cancelled")
            if len(chunk) == 1:
                _, state, logits = runtime.decoder.forward_token(chunk[0], state, include_logits=False)
            else:
                _, state, logits = runtime.decoder.forward_tokens(chunk, state,
                    include_logits=False, cancel=cancelled)
            if state.position != start+len(chunk) or logits is not None:
                raise ReplayError("decoder position/logit contract differs")
            check("after " + label)
        inputs, targets, observations = capture.finish()
        observations.update(processed_token_ids=list(tokens), final_position=state.position,
                            prefix_reuse=False, model_generation=False)
        return inputs, targets, observations
    finally:
        runtime.reset_sequence()


@contextmanager
def store_lock(root):
    """Single-writer OS lock, released by the OS if a collection job dies."""
    root = Path(root)
    if root.is_symlink():
        raise ReplayError("dataset root must not be a symlink")
    root.mkdir(parents=True, exist_ok=True)
    path = root / "writer.lock"
    if path.is_symlink():
        raise ReplayError("dataset lock must not be a symlink")
    with path.open("a+b") as handle:
        if path.stat().st_size == 0:
            handle.write(b"0"); handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ReplayError("another writer owns this dataset") from exc
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class ReplayStore:
    """Call only while holding store_lock; complete documents are immutable."""
    def __init__(self, root, identity):
        self.root, self.identity = Path(root), identity
        self.identity_sha256 = value_digest(identity)
        self.documents = {doc["id"]: doc for doc in identity["documents"]}
        if tuple(self.documents) != DOCUMENT_IDS:
            raise ReplayError("dataset document identities differ")
        manifest = self.root / "manifest.json"
        expected = dict(schema="qin.ffn_up_replay.v1", identity=identity,
                        identity_sha256=self.identity_sha256)
        if manifest.exists():
            if read_json(manifest) != expected:
                raise ReplayError("dataset corpus/model/source/config identity collision")
        else:
            if any(path.name != "writer.lock" for path in self.root.iterdir()):
                raise ReplayError("unidentified existing dataset content")
            write_json_new(manifest, expected)
        self.recovered_partials = 0
        for path in self.root.iterdir():
            if path.name.startswith("partial-"):
                self._recover_partial(path)
            elif path.name not in (*DOCUMENT_IDS, "manifest.json", "writer.lock"):
                raise ReplayError("unexpected dataset content: " + path.name)
        self.storage_bytes()

    def _recover_partial(self, path):
        if (path.is_symlink() or not path.is_dir()
                or not re.fullmatch(r"partial-"+self.identity_sha256+r"-[a-z0-9_]+", path.name)):
            raise ReplayError("unexpected partial dataset entry")
        entries = list(path.iterdir())
        # The full immutable dataset digest is part of the temporary name,
        # including before its first write. Interrupted files are never read
        # as completed records, and no differently identified partial is erased.
        if any(p.is_symlink() or not p.is_file() or p.name not in
               ("arrays.npz", "receipt.json") for p in entries):
            raise ReplayError("unexpected partial document content")
        shutil.rmtree(path)
        self.recovered_partials += 1

    def storage_bytes(self):
        total = 0
        for path in self.root.rglob("*"):
            if path.is_symlink():
                raise ReplayError("dataset entries must not be symlinks")
            if path.is_file():
                total += path.stat().st_size
        if total > MAX_DATASET_BYTES:
            raise ReplayError("dataset exceeds 70,000,000-byte storage bound")
        return total

    def completed(self, document_id):
        import numpy as np
        if document_id not in self.documents:
            raise ReplayError("unknown fixed document")
        path = self.root / document_id
        if not path.exists():
            return None
        if (path.is_symlink() or not path.is_dir()
                or {p.name for p in path.iterdir()} != {"arrays.npz", "receipt.json"}):
            raise ReplayError("completed document collision")
        receipt = read_json(path / "receipt.json")
        array_path = path / "arrays.npz"
        if (receipt.get("schema") != "qin.ffn_up_replay_document.v1"
                or receipt.get("identity_sha256") != self.identity_sha256
                or receipt.get("document") != self.documents[document_id]
                or array_path.is_symlink() or array_path.stat().st_size > MAX_DOCUMENT_BYTES
                or receipt.get("arrays_sha256") != file_digest(array_path)):
            raise ReplayError("completed document identity/hash collision")
        with zipfile.ZipFile(array_path) as archive:
            entries = archive.infolist()
            if (len(entries) != 2 or {entry.filename for entry in entries} != {"inputs.npy", "targets.npy"}
                    or any(entry.compress_type != zipfile.ZIP_STORED for entry in entries)
                    or sum(entry.file_size for entry in entries) > MAX_DOCUMENT_BYTES):
                raise ReplayError("unexpected or unbounded array archive")
            count = len(self.documents[document_id]["selected_token_ids"])
            for entry, width in (("inputs.npy", INPUT_WIDTH), ("targets.npy", OUTPUT_WIDTH)):
                with archive.open(entry) as array:
                    version = np.lib.format.read_magic(array)
                    if version not in ((1, 0), (2, 0)):
                        raise ReplayError("unsupported bounded array header")
                    reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                              else np.lib.format.read_array_header_2_0)
                    shape, fortran, dtype = reader(array, max_header_size=4096)
                    if (shape != (count, width) or fortran or dtype != np.dtype("float32")
                            or archive.getinfo(entry).file_size != array.tell()+count*width*4):
                        raise ReplayError("array header exceeds exact document shape")
        count = len(self.documents[document_id]["selected_token_ids"])
        with np.load(array_path, allow_pickle=False) as arrays:
            _snapshot(arrays["inputs"], (count, INPUT_WIDTH))
            _snapshot(arrays["targets"], (count, OUTPUT_WIDTH))
        return receipt

    def commit(self, document_id, inputs, targets, observations):
        import numpy as np
        if document_id not in self.documents:
            raise ReplayError("unknown fixed document")
        destination = self.root / document_id
        if destination.exists():
            raise ReplayError("refuse to overwrite a completed or colliding document")
        count = len(self.documents[document_id]["selected_token_ids"])
        inputs = _snapshot(inputs, (count, INPUT_WIDTH))
        targets = _snapshot(targets, (count, OUTPUT_WIDTH))
        if self.storage_bytes() + inputs.nbytes + targets.nbytes + 16_384 > MAX_DATASET_BYTES:
            raise ReplayError("document would exceed dataset storage bound")
        temporary = Path(tempfile.mkdtemp(prefix="partial-"+self.identity_sha256+"-", dir=self.root))
        try:
            arrays_path = temporary / "arrays.npz"
            with arrays_path.open("xb") as handle:
                np.savez(handle, inputs=inputs, targets=targets)
                handle.flush(); os.fsync(handle.fileno())
            if arrays_path.stat().st_size > MAX_DOCUMENT_BYTES:
                raise ReplayError("document array file exceeds fixed bound")
            receipt = dict(schema="qin.ffn_up_replay_document.v1", identity_sha256=self.identity_sha256,
                document=self.documents[document_id], rows=count, input_width=INPUT_WIDTH,
                output_width=OUTPUT_WIDTH, dtype="float32", arrays_sha256=file_digest(arrays_path),
                arrays_bytes=arrays_path.stat().st_size, observations=observations,
                exact_provider_outputs_returned=True, learned_replacement_enabled=False,
                quality_qualified=False, speed_qualified=False)
            write_json_new(temporary / "receipt.json", receipt)
            self.storage_bytes()
            if destination.exists():
                raise ReplayError("document collision before atomic publication")
            os.rename(temporary, destination)  # Exclusive writer; final directory was absent.
            return receipt
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
