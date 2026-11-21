"""Run the frozen cache qualifier with a Python-thread stack-dump watchdog.

The original qualifier, helpers, QIN modules, cache plan, model requests,
admission rules and process deadlines remain byte-for-byte unchanged.
Suppress import-time native watchdog arming by hiding only --worker-result
while importing the frozen driver. Worker subprocesses reenter this wrapper;
both wrapper and original driver remain in the source-identity checks.
Fatal exception reporting stays enabled. Periodic dumps enter from Python
while holding the GIL, rather than from the native no-GIL watchdog thread.
"""
from __future__ import annotations

from contextlib import contextmanager
import faulthandler
import hashlib
import importlib.util
from pathlib import Path
import sys
import threading
import traceback

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_NAME = "benchmarks/qualify_cache_budget_20261121.py"
ORIGINAL_SHA = "ac2ac18460b6864f5770ce8dc216d16b5bfb2829e504595fc9a776a1ed912200"
PERIOD_SECONDS = 30.


def without_worker_result(arguments):
    kept = []
    index = 0
    while index < len(arguments):
        item = arguments[index]
        if item == "--worker-result":
            index += 2
        elif item.startswith("--worker-result="):
            index += 1
        else:
            kept.append(item)
            index += 1
    return kept


@contextmanager
def imports_without_native_watchdog():
    original_arguments = sys.argv
    sys.argv = without_worker_result(original_arguments)
    try:
        yield
    finally:
        sys.argv = original_arguments


class PythonThreadWatchdog:
    def __init__(self, interval=PERIOD_SECONDS):
        self.interval = interval
        self.stop_event = threading.Event()
        self.thread = None
        self.dumps = 0
        self.errors = []

    def _run(self):
        try:
            while not self.stop_event.wait(self.interval):
                # This C call starts from Python with the GIL. It does not
                # arm faulthandler's native dump_traceback_later thread.
                faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
                self.dumps += 1
        except Exception:
            self.errors.append(traceback.format_exc(limit=5))

    def start(self):
        self.thread = threading.Thread(target=self._run, name="qin-gil-traceback", daemon=True)
        self.thread.start()

    def finish(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
        return dict(kind="python_thread_gil_held_dump_traceback", interval_seconds=self.interval,
            completed_dumps=self.dumps, errors=list(self.errors),
            thread_joined=self.thread is None or not self.thread.is_alive(),
            native_dump_traceback_later_used=False, fatal_exception_reporting_enabled=faulthandler.is_enabled())


def worker_with_watchdog(original_worker, deadline):
    # Imports have not armed the native timer. Cancel defensively before
    # entering any model work, retaining real fatal-exception reporting.
    faulthandler.cancel_dump_traceback_later()
    faulthandler.enable(file=sys.stderr, all_threads=True)
    watchdog = PythonThreadWatchdog()
    watchdog.start()
    try:
        receipt = original_worker(deadline)
    finally:
        observed = watchdog.finish()
    receipt["diagnostic_watchdog"] = observed
    receipt["qualification_bootstrap"] = dict(original_driver=ORIGINAL_NAME, original_driver_sha256=ORIGINAL_SHA,
        import_worker_flag_hidden=True, child_reentry_uses_wrapper=True,
        original_model_and_admission_gates_unchanged=True, original_process_deadlines_unchanged=True)
    if observed["errors"] or not observed["thread_joined"] or not observed["fatal_exception_reporting_enabled"]:
        receipt["qualified"] = receipt["correctness_qualified"] = receipt["eligible_for_enablement"] = False
        receipt["watchdog_cleanup_failure"] = True
    return receipt


def configure_original(module):
    # The original main builds its subprocess command from __file__, and its
    # source_hashes also adds __file__. Redirect only that global and add the
    # original's explicit pin, so neither executable source is omitted.
    module.SOURCE_PINS = {**module.SOURCE_PINS, ORIGINAL_NAME: ORIGINAL_SHA}
    module.__file__ = str(Path(__file__).resolve())
    original_worker = module.worker
    module.worker = lambda deadline: worker_with_watchdog(original_worker, deadline)
    return module


def load_original():
    path = ROOT / ORIGINAL_NAME
    if hashlib.sha256(path.read_bytes()).hexdigest() != ORIGINAL_SHA:
        raise RuntimeError("preserved original cache qualifier differs from its frozen SHA")
    spec = importlib.util.spec_from_file_location("qin_frozen_cache_budget_qualification", path)
    module = importlib.util.module_from_spec(spec)
    with imports_without_native_watchdog():
        spec.loader.exec_module(module)
    faulthandler.cancel_dump_traceback_later()
    return configure_original(module)


def main(argv=None):
    return load_original().main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
