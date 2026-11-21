"""Isolated CPython watchdog comparison; no Torch, QIN, model or CUDA imports.

Two supervised children run the same six-second frame/code-object churn.
Only periodic stack dumping differs: native dump_traceback_later versus a
Python thread calling dump_traceback while holding the GIL. Retained output
is bounded while every byte, line and native timeout header is counted.

Primary evidence: python/cpython issues116008 (3.11 frame-walk crash) and
158200 (native watchdog/code metadata reproducer on current CPython).
Neither report alone establishes this owner's crash cause.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import types

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "qin.watchdog_frame_race_diagnostic.v1"
DURATION, INTERVAL, CHILD_LIMIT, TOTAL_LIMIT = 6., .001, 12., 30.
HEAD_BYTES, TAIL_BYTES = 8192, 24576
MARKER = b"Timeout ("
ACCESS_VIOLATION = 3221225477
CHILD_ERROR_MODE_FLAGS = 0x0001 | 0x0002  # critical-error UI + crash-report UI


class BoundedCapture:
    """Keep fixed head/tail bytes; continue draining after retention fills."""
    def __init__(self):
        self.head = bytearray()
        self.tail = bytearray()
        self.bytes = self.lines = self.native_timeout_headers = 0
        self.overlap = b""
        self.error = None

    def add(self, block):
        self.bytes += len(block)
        self.lines += block.count(b"\n")
        combined = self.overlap + block
        self.native_timeout_headers += combined.count(MARKER)
        self.overlap = combined[-(len(MARKER)-1):]
        if len(self.head) < HEAD_BYTES:
            self.head.extend(block[:HEAD_BYTES-len(self.head)])
        self.tail.extend(block)
        del self.tail[:-TAIL_BYTES]

    def drain(self, pipe):
        try:
            while True:
                block = pipe.read(8192)
                if not block:
                    break
                self.add(block)
        except Exception as exc:
            self.error = str(exc)
        finally:
            pipe.close()

    def result(self):
        return dict(bytes=self.bytes, lines=self.lines,
            native_timeout_headers=self.native_timeout_headers,
            head=self.head.decode("utf-8", "replace"),
            tail=self.tail.decode("utf-8", "replace"),
            retained_limit_bytes=HEAD_BYTES+TAIL_BYTES,
            truncated=self.bytes > HEAD_BYTES+TAIL_BYTES, reader_error=self.error)


def _leaf(value):
    return value + 1


def _nested(function, value, depth):
    return _nested(function, value, depth-1) if depth else function(value)


def suppress_child_error_dialogs():
    """Change only this isolated child's Windows error UI policy."""
    import ctypes
    kernel = ctypes.WinDLL("kernel32.dll", use_last_error=True, winmode=0x800)
    get_mode = kernel.GetErrorMode
    get_mode.argtypes, get_mode.restype = [], ctypes.c_uint
    set_mode = kernel.SetErrorMode
    set_mode.argtypes, set_mode.restype = [ctypes.c_uint], ctypes.c_uint
    prior = int(get_mode())
    effective = prior | CHILD_ERROR_MODE_FLAGS
    returned_prior = int(set_mode(effective))
    observed = int(get_mode())
    if observed & CHILD_ERROR_MODE_FLAGS != CHILD_ERROR_MODE_FLAGS:
        raise RuntimeError("isolated child could not suppress Windows error dialogs")
    return dict(previous_flags=prior, requested_added_flags=CHILD_ERROR_MODE_FLAGS,
                effective_flags=effective, observed_flags=observed, returned_previous_flags=returned_prior,
                scope="isolated diagnostic child only")


def child(mode, report):
    started = time.perf_counter()
    error_mode = suppress_child_error_dialogs()
    faulthandler.enable(file=sys.stderr, all_threads=True)
    stop = threading.Event()
    counts = [0, 0]
    errors = []
    periodic_dumps = [0]

    def churn(index):
        try:
            while not stop.is_set():
                for _ in range(64):
                    code = _leaf.__code__.replace()
                    function = types.FunctionType(code, {})
                    if _nested(function, counts[index], 8) != counts[index]+1:
                        raise AssertionError("pure Python workload result changed")
                    function = code = None
                    counts[index] += 1
        except Exception:
            errors.append(traceback.format_exc(limit=5))
            stop.set()

    def gil_watchdog():
        try:
            while not stop.wait(INTERVAL):
                # Entered through Python with the GIL, unlike the native
                # dump_traceback_later watchdog's unsynchronized frame walk.
                faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
                periodic_dumps[0] += 1
        except Exception:
            errors.append(traceback.format_exc(limit=5))
            stop.set()

    workers = [threading.Thread(target=churn, args=(index,), daemon=True)
               for index in range(2)]
    watchdog = None
    for worker in workers:
        worker.start()
    print("CHILD_STARTED " + json.dumps(dict(mode=mode, pid=os.getpid(), duration_seconds=DURATION,
                                            windows_error_mode=error_mode)), flush=True)
    try:
        if mode == "native":
            faulthandler.dump_traceback_later(INTERVAL, repeat=True, file=sys.stderr)
        else:
            watchdog = threading.Thread(target=gil_watchdog, daemon=True)
            watchdog.start()
        while not stop.wait(.5) and time.perf_counter()-started < DURATION:
            print("PROGRESS " + json.dumps(dict(elapsed_seconds=time.perf_counter()-started,
                iterations=list(counts), gil_dumps=periodic_dumps[0])), flush=True)
    finally:
        stop.set()
        if mode == "native":
            faulthandler.cancel_dump_traceback_later()
        if watchdog is not None:
            watchdog.join(timeout=1)
        for worker in workers:
            worker.join(timeout=1)
    observed = dict(mode=mode, python=sys.version, platform=sys.platform,
        elapsed_seconds=time.perf_counter()-started, iterations=counts,
        gil_periodic_dumps=periodic_dumps[0], errors=errors, windows_error_mode=error_mode,
        threads_joined=all(not worker.is_alive() for worker in workers)
            and (watchdog is None or not watchdog.is_alive()),
        forbidden_modules_loaded=any(n == "torch" or n == "qin" or n.startswith("qin.") for n in sys.modules))
    observed["completed"] = (not errors and observed["threads_joined"]
        and not observed["forbidden_modules_loaded"] and min(counts) > 0
        and DURATION <= observed["elapsed_seconds"] <= CHILD_LIMIT)
    with report.open("x", encoding="utf-8") as handle:
        json.dump(observed, handle, indent=2, allow_nan=False)
    print("CHILD_RESULT " + json.dumps(observed), flush=True)
    return 0 if observed["completed"] else 1


def run_child(mode, directory, output, overall_deadline):
    target = directory / (mode + ".json")
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--output", output,
               "--child-mode", mode, "--child-report", str(target)]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    captures = [BoundedCapture(), BoundedCapture()]
    readers = [threading.Thread(target=capture.drain, args=(pipe,), daemon=True)
               for capture, pipe in zip(captures, (process.stdout, process.stderr))]
    for reader in readers:
        reader.start()
    timed_out = False
    try:
        process.wait(timeout=max(.01, min(CHILD_LIMIT, overall_deadline-time.perf_counter()-4)))
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=2)
        for reader in readers:
            reader.join(timeout=1)
    result = dict(mode=mode, command=command, cwd=str(ROOT), environment_overrides={"PYTHONDONTWRITEBYTECODE": "1"},
        pid=process.pid, return_code=process.returncode, timed_out=timed_out,
        process_exited=process.poll() is not None, output_readers_joined=all(not t.is_alive() for t in readers),
        stdout=captures[0].result(), stderr=captures[1].result())
    for line in result["stdout"]["head"].splitlines():
        if line.startswith("CHILD_STARTED "):
            result["child_started"] = json.loads(line[len("CHILD_STARTED "):])
    for line in result["stdout"]["tail"].splitlines():
        if line.startswith("PROGRESS "):
            result["last_completed_progress"] = json.loads(line[len("PROGRESS "):])
    if target.exists():
        if not 0 < target.stat().st_size <= 16384:
            raise RuntimeError("child report exceeded its fixed bound")
        result["report"] = json.loads(target.read_bytes())
    return result


def assess(children):
    if len(children) != 2 or [c["mode"] for c in children] != ["native", "gil"]:
        return dict(comparison_complete=False, native_watchdog_fault_reproduced=False, hypothesis_supported=False)
    native, gil = children
    complete = all(c["process_exited"] and c["output_readers_joined"] and not c["timed_out"]
        and not c["stdout"]["reader_error"] and not c["stderr"]["reader_error"] for c in children)
    native_fault = (native["return_code"] == ACCESS_VIOLATION
        and native["stderr"]["native_timeout_headers"] > 0
        and "Windows fatal exception: access violation" in native["stderr"]["tail"])
    gil_clean = (gil["return_code"] == 0 and gil.get("report", {}).get("completed") is True
        and gil["report"]["gil_periodic_dumps"] > 0)
    return dict(comparison_complete=complete, native_watchdog_fault_reproduced=native_fault,
                gil_held_control_completed=gil_clean, hypothesis_supported=complete and native_fault and gil_clean,
                non_reproduction_does_not_exonerate_watchdog=True)


def main(argv=None):
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--child-mode", choices=("native", "gil"), help=argparse.SUPPRESS)
    parser.add_argument("--child-report", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}\.json", args.output):
        raise ValueError("require a new plain JSON basename")
    final = ROOT / "benchmarks/results" / args.output
    if final.exists():
        raise FileExistsError(final)
    if args.child_mode:
        target = Path(args.child_report).resolve()
        if (target.name != args.child_mode+".json" or target.parent.parent != (ROOT/"runtime/verification").resolve()
                or not target.parent.name.startswith("qin-watchdog-") or target.exists()):
            raise ValueError("invalid supervised child report")
        return child(args.child_mode, target)
    if args.child_report:
        raise ValueError("child report is private to supervisor")
    source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    receipt = dict(schema=SCHEMA, started_utc=datetime.now(timezone.utc).isoformat(), python=sys.version,
        executable=sys.executable, platform=sys.platform, children=[], completed=False,
        torch_imported=False, qin_imported=False, model_loaded=False, cuda_used=False,
        duration_per_child_seconds=DURATION, dump_interval_seconds=INTERVAL,
        child_timeout_seconds=CHILD_LIMIT, overall_limit_seconds=TOTAL_LIMIT,
        source_sha256_before=source,
        references=["https://github.com/python/cpython/issues/116008", "https://github.com/python/cpython/issues/158200"],
        python_frame_workload="two threads: create/call/release Python function+code objects through8 nested frames",
        deliberate_invalid_pointer_access=False, child_windows_error_mode_added_flags=CHILD_ERROR_MODE_FLAGS)
    try:
        if sys.version_info[:3] != (3, 11, 9) or sys.platform != "win32":
            raise RuntimeError("diagnostic must use the verified owner Windows CPython3.11.9 interpreter")
        verification = ROOT / "runtime/verification"
        verification.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="qin-watchdog-", dir=verification) as temporary:
            for mode in ("native", "gil"):
                receipt["children"].append(run_child(mode, Path(temporary), args.output, started+TOTAL_LIMIT))
        receipt["temporary_files_removed"] = not Path(temporary).exists()
        receipt.update(assess(receipt["children"]))
    except Exception as exc:
        receipt["error"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=5))
    receipt["source_sha256_after"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    receipt["elapsed_seconds"] = time.perf_counter()-started
    receipt["completed"] = (receipt.get("comparison_complete") is True and receipt.get("temporary_files_removed") is True
        and "error" not in receipt and receipt["source_sha256_after"] == source and receipt["elapsed_seconds"] <= TOTAL_LIMIT)
    final.parent.mkdir(parents=True, exist_ok=True)
    with final.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
    print("RESULT " + str(final), flush=True)
    return 0 if receipt["completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
