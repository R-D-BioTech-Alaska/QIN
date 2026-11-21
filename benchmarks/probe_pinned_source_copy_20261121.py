"""One 50MB installed-tensor copy probe; no model execution or weight writes."""
import faulthandler
import hashlib
import json
import mmap
import os
from pathlib import Path
import sys
import threading
import time

START = time.perf_counter()
LIMIT = 20.0
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CHECKPOINT = Path(r"B:\QELM-Training\Brain\QIN_MODEL_STAGING\Qwen38Abliterated") / "sha256-6c2c13cef89238c3604d756b07b3ef5fafebbd61095feb8553ff449c95e4c1c6"
NAME = "blk.63.ffn_up.weight"
COUNT = 50135040
EXPECTED = "8e0a9772e414eaeae1c22b2f280ccd797e4682c8505f932e41556abb47131339"


def phase(name, **values):
    print("PHASE " + json.dumps(dict(phase=name, elapsed_seconds=time.perf_counter() - START,
                                    **values), allow_nan=False), flush=True)


def expired():
    phase("hard_deadline_20_seconds")
    faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
    os._exit(124)  # This probe only. The owner also bounds its profile at30s.


def identity(value):
    return dict(size_bytes=value.st_size, mtime_ns=value.st_mtime_ns,
                device=value.st_dev, inode=value.st_ino)


phase("python_entered")
faulthandler.enable(file=sys.stderr, all_threads=True)
faulthandler.dump_traceback_later(5, repeat=True, file=sys.stderr)
timer = threading.Timer(LIMIT, expired)
timer.daemon = True
timer.start()
receipt = dict(schema="qin.pinned_source_copy_probe.v1", tensor=NAME, bytes=COUNT,
    expected_tensor_sha256=EXPECTED, page_cache_state_controlled=False,
    first_touch_scope="first measured tensor access in this probe; OS cache is not flushed",
    maximum_tensor_sized_regions=3, same_pinned_destination=True,
    full_model_loaded=False, inference_executed=False, weights_modified=False,
    cases=[], passed=False)
mapping = handle = source = pageable = destination = target_view = None
failure = None
try:
    phase("imports_before")
    import numpy as np
    import torch
    from qin.gguf_native import NativeGGUF
    phase("imports_after", torch=str(torch.__version__))
    receipt["source_identity_before"] = identity(CHECKPOINT.stat())
    phase("tensor_metadata_before")
    metadata = NativeGGUF(CHECKPOINT)
    spec = metadata.tensors[NAME]
    if tuple(spec.dims) != (5120, 17408) or spec.ggml_type != 12:
        raise RuntimeError("unexpected selected tensor dimensions or GGUF type")
    absolute = metadata.data_start + spec.offset
    if (metadata.file_bytes != 16810714400 or COUNT != 5120 * 17408 // 256 * 144
            or absolute < metadata.data_start or absolute + COUNT > metadata.file_bytes):
        raise RuntimeError("selected tensor byte range does not match the installed model")
    del metadata
    handle = CHECKPOINT.open("rb", buffering=0)
    if identity(os.fstat(handle.fileno())) != receipt["source_identity_before"]:
        raise RuntimeError("checkpoint changed during metadata lookup")
    receipt["tensor_metadata"] = dict(absolute_offset=absolute, bytes=COUNT,
                                      dimensions=[5120, 17408], ggml_type=12)
    phase("tensor_metadata_after", **receipt["tensor_metadata"])
    phase("pinned_allocate_before")
    allocation_started = time.perf_counter()
    destination = torch.empty(COUNT, dtype=torch.uint8, pin_memory=True)
    if not destination.is_pinned() or destination.device.type != "cpu":
        raise RuntimeError("required owned pinned CPU destination unavailable")
    target_view = destination.numpy()
    receipt["pinned_allocation_seconds"] = time.perf_counter() - allocation_started
    phase("pinned_allocate_after", seconds=receipt["pinned_allocation_seconds"])
    mapping = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
    source = np.frombuffer(mapping, dtype=np.uint8, count=COUNT, offset=absolute)

    def measure(label, copy):
        if time.perf_counter() - START >= LIMIT - 0.5:
            raise TimeoutError("insufficient remaining probe budget")
        phase(label + "_before")
        began = time.perf_counter()
        copied = copy()
        seconds = time.perf_counter() - began
        # Hash the destination after timing. In particular, do not hash/read
        # the mmap source before the first-touch measurement.
        observed = hashlib.sha256(memoryview(target_view)).hexdigest()
        record = dict(label=label, seconds=seconds, bytes=COUNT,
                      destination_sha256=observed, exact=observed == EXPECTED)
        if copied is not None:
            record["readinto_bytes"] = copied
        receipt["cases"].append(record)
        phase(label + "_after", **record)
        if observed != EXPECTED:
            raise RuntimeError("tensor byte hash mismatch in " + label)

    measure("mmap_to_pinned_first_touch", lambda: np.copyto(target_view, source))
    measure("mmap_to_pinned_hot_1", lambda: np.copyto(target_view, source))
    measure("mmap_to_pinned_hot_2", lambda: np.copyto(target_view, source))
    phase("pageable_materialize_before")
    began = time.perf_counter()
    pageable = source.copy()
    receipt["pageable_materialization_seconds"] = time.perf_counter() - began
    phase("pageable_materialize_after", seconds=receipt["pageable_materialization_seconds"])
    measure("pageable_ram_to_pinned", lambda: np.copyto(target_view, pageable))

    def readinto():
        handle.seek(absolute)
        view = memoryview(target_view).cast("B")
        total = 0
        try:
            while total < COUNT:
                if time.perf_counter() - START >= LIMIT - 0.25:
                    raise TimeoutError("readinto exhausted the remaining probe budget")
                chunk = view[total:min(COUNT, total + (8 << 20))]
                try:
                    count = handle.readinto(chunk)
                finally:
                    chunk.release()
                if count is None or count <= 0:
                    raise EOFError("short read before the selected tensor was complete")
                total += count
            return total
        finally:
            view.release()

    measure("file_readinto_same_pinned", readinto)
    receipt["source_identity_after"] = identity(CHECKPOINT.stat())
    receipt["opened_source_identity_after"] = identity(os.fstat(handle.fileno()))
    receipt["source_identity_unchanged"] = (receipt["source_identity_before"]
        == receipt["source_identity_after"] == receipt["opened_source_identity_after"])
    receipt["passed"] = (receipt["source_identity_unchanged"] and len(receipt["cases"]) == 5
        and all(case["exact"] for case in receipt["cases"]))
except Exception as exc:
    failure = exc
    receipt["failure"] = dict(type=type(exc).__name__, message=str(exc))
    phase("probe_failed", **receipt["failure"])
finally:
    source = None  # Release the NumPy mmap view before closing its mapping.
    if mapping is not None:
        mapping.close()
    if handle is not None:
        handle.close()
    receipt["elapsed_seconds"] = time.perf_counter() - START
    receipt["deadline_met"] = receipt["elapsed_seconds"] <= LIMIT
    receipt["passed"] &= receipt["deadline_met"]
    print("RESULT " + json.dumps(receipt, allow_nan=False), flush=True)
    timer.cancel()
    faulthandler.cancel_dump_traceback_later()
raise SystemExit(0 if receipt["passed"] and failure is None else 1)
