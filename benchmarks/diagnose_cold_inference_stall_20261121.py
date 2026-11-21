"""Bound one original-path cold token and preserve phase/stack evidence.

This diagnostic makes no throughput claim. Its only model worker is killed
at 110 seconds; supervision, post-kill preservation checks and a non-Torch
GPU observation share a 120-second overall budget. Existing files/services
are never stopped or replaced. A layer callback deliberately flushes the
existing validation boundary to make completed-layer progress observable.
"""
from __future__ import annotations

import sys

# Emit before other imports, argument parsing, preflight or model work. Empty
# worker logs therefore distinguish Python startup from a later native stall.
if "--worker-result" in sys.argv or "--startup-probe" in sys.argv:
    print("PHASE worker_python_entered", flush=True)
    import faulthandler
    faulthandler.enable(file=sys.stderr, all_threads=True)
    faulthandler.dump_traceback_later(25, repeat=True, file=sys.stderr)
    print("PHASE worker_stack_watchdog_armed interval_seconds=25", flush=True)

import argparse
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
WORKER_LIMIT = 110
TOTAL_LIMIT = 120
COOPERATIVE_LIMIT = 95
SOURCE_COPY_THRESHOLD = 16 << 20
EDGE_BYTES = 64 << 10
LANGUAGE_SHA256 = "6c2c13cef89238c3604d756b07b3ef5fafebbd61095feb8553ff449c95e4c1c6"
CHECKPOINT = Path(r"B:\QELM-Training\Brain\QIN_MODEL_STAGING\Qwen38Abliterated") / ("sha256-" + LANGUAGE_SHA256)
REFERENCE_NAME = "qin_prompt_batch_qualification_20261121_r1.json"
REFERENCE_SHA256 = "237ffa131247b1dea29d8a84c819fff663b8823a3dfeca54883debffa1ddc102"
SOURCE_PINS = {
    "qin/weight_memory.py": "129074cc390de6708345299f993adad21a441805f232e3714ddf573c3e2e62c5",
    "qin/gguf_cuda.py": "70590ab8b3a9c2c80b6371cb5dbe8ae4012c46d95e27da7b8649c27004107174",
    "qin/runtime.py": "1a7b8a6a12c01153f611751a5dcb8a171fd756abc28bfd079f61b183b1c5d482",
    "qin/qwen35_text_decoder.py": "c076af19c3a37f22b4b537161707384bdf8d66bc142d27292c8806814dc8b1e7",
    "qin/qwen35_checkpoint.py": "8dba5d8db0ee9e13763776d3b09ba6dfc2fdf18a2d9bbc4b2065b43aafabf4b8",
    "qin/learned_projection.py": "c7e99965ddbd582a7a59e6748ed821ceabad0aecad919b489d065bac0dd9620a",
    "docs/PROJECT_GOAL.md": "9b47fd7f823dad9f796ba98bf6cc178955b393800bfad0ec9d39523330bcc35c",
}
_CURRENT_TENSOR = ContextVar("qin_stall_diagnostic_tensor", default="unknown")


def emit(phase, **values):
    print("PHASE " + json.dumps(dict(phase=phase, monotonic_seconds=time.perf_counter(), **values),
                               allow_nan=False), flush=True)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def identity(path):
    s = path.stat()
    return dict(size_bytes=s.st_size, mtime_ns=s.st_mtime_ns, device=s.st_dev, inode=s.st_ino)


def observation():
    """No Torch imports. A supervisor-owned short subprocess bounds file I/O."""
    paths = set((ROOT / "qin").glob("*.py")) | {ROOT / p for p in SOURCE_PINS}
    paths.add(Path(__file__).resolve())
    sources = {p.relative_to(ROOT).as_posix(): digest(p.read_bytes()) for p in sorted(paths)}
    before = identity(CHECKPOINT)
    if before["size_bytes"] < 2 * EDGE_BYTES:
        raise RuntimeError("installed checkpoint is unexpectedly small")
    with CHECKPOINT.open("rb") as handle:
        first = handle.read(EDGE_BYTES)
        handle.seek(-EDGE_BYTES, os.SEEK_END)
        last = handle.read(EDGE_BYTES)
    after = identity(CHECKPOINT)
    if before != after or len(first) != EDGE_BYTES or len(last) != EDGE_BYTES:
        raise RuntimeError("checkpoint identity changed during bounded observation")
    reference_path = ROOT / "benchmarks/results" / REFERENCE_NAME
    raw_reference = reference_path.read_bytes()
    return dict(source_sha256=sources, checkpoint_identity=after,
        checkpoint_fingerprint=dict(scope="first64KiB_and_last64KiB_only", bytes_read=2 * EDGE_BYTES,
            first_offset=0, last_offset=before["size_bytes"] - EDGE_BYTES,
            first_sha256=digest(first), last_sha256=digest(last)),
        full_checkpoint_sha256_recomputed=False,
        reference_sha256=digest(raw_reference),
        reference_identity=json.loads(raw_reference)["source_identity_after"])


@contextmanager
def trace_weight_work():
    from qin.weight_memory import WeightMemory
    old_prepare = WeightMemory._prepare
    old_source = WeightMemory._source_bytes
    old_gpu = WeightMemory._gpu_tensor

    def prepare(self, name):
        token = _CURRENT_TENSOR.set(name)
        try:
            return old_prepare(self, name)
        finally:
            _CURRENT_TENSOR.reset(token)

    def source(self, absolute, count, *, pin_memory=False):
        logged = count > SOURCE_COPY_THRESHOLD
        if logged:
            emit("source_copy_before", name=_CURRENT_TENSOR.get(), count=count, pin=pin_memory)
        value = old_source(self, absolute, count, pin_memory=pin_memory)
        if logged:
            emit("source_copy_after", name=_CURRENT_TENSOR.get(), count=count, pin=pin_memory)
        return value

    def gpu(self, key, absolute, size, host):
        emit("gpu_admission_before", name=key[0], count=size)
        value = old_gpu(self, key, absolute, size, host)
        emit("gpu_admission_after", name=key[0], count=size, admitted=value is not None,
             gpu_resident_bytes=self._gpu_bytes)
        return value

    WeightMemory._prepare, WeightMemory._source_bytes, WeightMemory._gpu_tensor = prepare, source, gpu
    try:
        yield
    finally:
        WeightMemory._prepare, WeightMemory._source_bytes, WeightMemory._gpu_tensor = old_prepare, old_source, old_gpu


def worker(deadline):
    result = dict(schema="qin.cold_stall_worker.v1", completed=False,
        performance_claim=False, runtime_created=False, runtime_closed=False,
        callback_changes_validation_scheduling=True, completed_layers=[])
    runtime = None
    cancel = threading.Event()
    timer = threading.Timer(max(0, deadline - time.perf_counter()), cancel.set)
    timer.daemon = True
    timer.start()
    try:
        emit("preflight_import_psutil_before")
        import psutil
        emit("preflight_listener_before")
        if any(c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == 8261
               for c in psutil.net_connections(kind="tcp")):
            raise RuntimeError("QIN service is present; refusing a duplicate model runtime")
        available = psutil.virtual_memory().available
        emit("preflight_after", available_ram_bytes=available)
        if available < 32 << 30:
            raise RuntimeError("less than32GiB available RAM")
        emit("import_torch_before")
        import torch
        emit("import_torch_after", version=str(torch.__version__))
        emit("native_imports_before")
        from qin.runtime import QINRuntime
        from qin.qwen35_checkpoint import STAGING_ROOT, EXPECTED_BLOB_DIGESTS
        from qin.device_memory import NvmlDeviceMemory, cuda_device_uuid
        emit("native_imports_after")
        if CHECKPOINT != STAGING_ROOT / ("sha256-" + EXPECTED_BLOB_DIGESTS[0]):
            raise RuntimeError("checkpoint constants differ from pinned diagnostic")
        emit("cuda_device_before")
        index = torch.cuda.current_device()
        emit("cuda_device_after", index=index)
        emit("physical_gpu_preflight_before")
        monitor = NvmlDeviceMemory(cuda_device_uuid(index))
        try:
            result["initial_global_memory"] = monitor.read()
        finally:
            monitor.close()
        emit("physical_gpu_preflight_after", **result["initial_global_memory"])
        if result["initial_global_memory"]["free_bytes"] < int(7.5 * (1 << 30)):
            raise RuntimeError("less than7.5GiB observed global GPU headroom")
        with trace_weight_work():
            emit("model_construction_before")
            runtime = QINRuntime(CHECKPOINT, device="cuda", host_budget_gib=24,
                gpu_budget_gib=6, pinned_host_budget_gib=12, workspace_mib=256,
                max_context=2048, prefill_chunk_size=8)
            result["runtime_created"] = True
            memory = runtime.decoder.weight_memory
            result["initialization_seconds"] = runtime.initialization_seconds
            emit("model_construction_after", initialization_seconds=runtime.initialization_seconds)
            if (memory.host_transfer_mode != "blocking" or memory._fused_backend is None
                    or memory._fused_backend.kernel_variant != "legacy"
                    or runtime.tokenizer.encode("The") != [760]):
                raise RuntimeError("original native execution or tokenization gate failed")
            original_forward = runtime.decoder.forward_token

            def layer_done(layer, hidden, kind):
                result["completed_layers"].append(layer)
                emit("layer_completed", layer=layer, kind=kind)

            def forward(*args, **kwargs):
                if kwargs.get("on_block") is not None:
                    raise RuntimeError("unexpected diagnostic callback")
                kwargs["on_block"] = layer_done
                return original_forward(*args, **kwargs)

            runtime.decoder.forward_token = forward
            try:
                emit("cold_forward_before", prompt="The", max_new_tokens=1)
                observed = runtime.generate("The", max_new_tokens=1, temperature=0, cancel=cancel)
                emit("cold_forward_returned", finish_reason=observed["finish_reason"],
                     token_ids=observed["token_ids"])
                emit("final_cuda_sync_before")
                torch.cuda.synchronize(memory.device)
                emit("final_cuda_sync_after")
                result["generation"] = observed
                result["memory_before_close"] = memory.stats()
                result["completed"] = (observed["finish_reason"] != "cancelled"
                    and len(observed["token_ids"]) == 1
                    and result["completed_layers"] == list(range(64)))
            finally:
                runtime.decoder.forward_token = original_forward
    except Exception as exc:
        result["failure"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=12))
        emit("worker_exception", type=type(exc).__name__, message=str(exc))
    finally:
        cancel.set()
        timer.cancel()
        emit("close_before", runtime_created=runtime is not None)
        try:
            if runtime is not None:
                runtime.close()
                result["memory_after_close"] = runtime.decoder.weight_memory.stats()
            result["runtime_closed"] = True
            emit("close_after")
        except Exception as exc:
            result["cleanup_error"] = str(exc)
            result["completed"] = False
            emit("close_failed", message=str(exc))
        faulthandler.cancel_dump_traceback_later()
    return result


def short_observation(args, deadline):
    timeout = min(3, deadline - time.perf_counter())
    if timeout <= 0:
        return dict(ok=False, failure="no remaining preservation-observation budget")
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--output", args.output, "--observe"]
    try:
        p = subprocess.run(command, cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True,
                           text=True, timeout=timeout)
        if p.returncode != 0:
            return dict(ok=False, returncode=p.returncode, stderr=p.stderr[-8192:])
        value = json.loads(p.stdout)
        return dict(ok=True, value=value)
    except Exception as exc:
        return dict(ok=False, failure=type(exc).__name__ + ": " + str(exc))


def log_excerpt(path):
    size = path.stat().st_size
    with path.open("rb") as handle:
        head = handle.read(32 << 10)
        handle.seek(max(0, size - (96 << 10)))
        tail = handle.read(96 << 10)
    return dict(path=str(path), bytes=size, head=head.decode("utf-8", "replace"),
                tail=tail.decode("utf-8", "replace"), full_log_preserved=True)


def gpu_after(deadline):
    timeout = min(3, deadline - time.perf_counter())
    command = shutil.which("nvidia-smi")
    if timeout <= 0 or command is None:
        return dict(observed=False, reason="no remaining budget or nvidia-smi unavailable", torch_imported=False)
    try:
        p = subprocess.run([command, "--query-gpu=uuid,name,memory.total,memory.used,memory.free,utilization.gpu",
                            "--format=csv,noheader,nounits"], stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=timeout)
        return dict(observed=p.returncode == 0, returncode=p.returncode,
                    stdout=p.stdout[:8192], stderr=p.stderr[:8192], torch_imported=False)
    except Exception as exc:
        return dict(observed=False, reason=type(exc).__name__ + ": " + str(exc), torch_imported=False)


def main(argv=None):
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output")
    parser.add_argument("--observe", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-result", help=argparse.SUPPRESS)
    parser.add_argument("--work-deadline", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--startup-probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.startup_probe:
        emit("startup_probe_complete", torch_imported="torch" in sys.modules, model_started=False)
        faulthandler.cancel_dump_traceback_later()
        return 0
    if not args.output or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}\.json", args.output):
        raise ValueError("output must be a new plain JSON basename")
    if args.observe:
        print(json.dumps(observation(), allow_nan=False), flush=True)
        return 0
    final = ROOT / "benchmarks/results" / args.output
    if args.worker_result:
        target = Path(args.worker_result).resolve()
        if (target.name != "worker.json" or not target.parent.name.startswith("qin-stall-")
                or target.parent.parent != (ROOT / "runtime/verification").resolve()
                or target.exists() or args.work_deadline is None or not math.isfinite(args.work_deadline)
                or not 0 < args.work_deadline - time.perf_counter() <= COOPERATIVE_LIMIT):
            raise ValueError("invalid supervised worker request")
        value = worker(args.work_deadline)
        with target.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, allow_nan=False)
        emit("worker_receipt_written")
        return 0 if value["completed"] and value["runtime_closed"] else 1
    if args.work_deadline is not None:
        raise ValueError("work deadline is private to the supervisor")
    stdout = final.with_suffix(".stdout.log")
    stderr = final.with_suffix(".stderr.log")
    if any(p.exists() for p in (final, stdout, stderr)):
        raise FileExistsError("preserve every existing diagnostic receipt/log")
    final.parent.mkdir(parents=True, exist_ok=True)
    receipt = dict(schema="qin.cold_stall_diagnostic.v1", started_utc=datetime.now(timezone.utc).isoformat(),
        performance_claim=False, full_checkpoint_sha256_recomputed=False, source_pins=SOURCE_PINS,
        worker_hard_limit_seconds=WORKER_LIMIT, overall_limit_seconds=TOTAL_LIMIT,
        worker_started=False, worker_killed=False, service_processes_touched=False)
    process = None
    try:
        emit("supervisor_preservation_before")
        receipt["before"] = short_observation(args, min(started + 8, started + TOTAL_LIMIT))
        if not receipt["before"]["ok"]:
            raise RuntimeError("preflight preservation observation failed")
        before = receipt["before"]["value"]
        if (any(before["source_sha256"].get(p) != expected for p, expected in SOURCE_PINS.items())
                or before["reference_sha256"] != REFERENCE_SHA256
                or before["checkpoint_identity"] != before["reference_identity"]):
            raise RuntimeError("critical source, reference or checkpoint identity gate failed")
        emit("supervisor_preservation_before_complete")
        verification = ROOT / "runtime/verification"
        verification.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="qin-stall-", dir=verification) as directory:
            target = Path(directory) / "worker.json"
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "--output", args.output,
                       "--worker-result", str(target), "--work-deadline", str(started + COOPERATIVE_LIMIT)]
            emit("supervisor_worker_launch_before")
            with stdout.open("xb") as out, stderr.open("xb") as err:
                process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=err)
                receipt.update(worker_started=True, worker_pid=process.pid)
                emit("supervisor_worker_launch_after", pid=process.pid)
                try:
                    process.wait(timeout=max(.01, started + WORKER_LIMIT - time.perf_counter()))
                except subprocess.TimeoutExpired:
                    receipt["worker_killed"] = True
                    process.kill()  # Only this diagnostic's Popen-owned child.
                    process.wait(timeout=1)
                finally:
                    if process.poll() is None:
                        receipt["worker_killed"] = True
                        process.kill()
                        process.wait(timeout=1)
                receipt.update(worker_exited=process.poll() is not None, worker_returncode=process.returncode)
            if target.exists() and 0 < target.stat().st_size <= 2 << 20:
                receipt["worker"] = json.loads(target.read_bytes())
            else:
                receipt["worker_receipt_missing"] = True
    except Exception as exc:
        receipt["supervisor_failure"] = dict(type=type(exc).__name__, message=str(exc))
    finally:
        # These observations belong to the supervisor, including after a hard
        # worker kill. Each helper is itself bounded and never creates Torch CUDA.
        emit("supervisor_preservation_after")
        receipt["after"] = short_observation(args, started + TOTAL_LIMIT - 4)
        emit("supervisor_gpu_observation_after")
        receipt["gpu_after"] = gpu_after(started + TOTAL_LIMIT - 1)
        for label, path in (("stdout", stdout), ("stderr", stderr)):
            if path.exists():
                receipt[label] = log_excerpt(path)
        receipt["preservation_verified"] = (receipt.get("before", {}).get("ok") is True
            and receipt["after"].get("ok") is True
            and receipt["before"]["value"] == receipt["after"]["value"])
        receipt["elapsed_seconds"] = time.perf_counter() - started
        receipt["overall_deadline_met"] = receipt["elapsed_seconds"] <= TOTAL_LIMIT
        receipt["completed"] = (receipt.get("worker", {}).get("completed") is True
            and receipt.get("worker", {}).get("runtime_closed") is True
            and receipt.get("worker_returncode") == 0 and not receipt["worker_killed"]
            and receipt["preservation_verified"] and receipt["overall_deadline_met"]
            and "supervisor_failure" not in receipt)
        with final.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, allow_nan=False)
        print("RESULT " + str(final), flush=True)
    return 0 if receipt["completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
