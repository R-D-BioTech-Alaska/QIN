"""Bootstrap protocol checks without watchdog threads, CUDA or model loads."""
from importlib import util
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / "benchmarks/qualify_cache_budget_gil_watchdog_20261121.py"
spec = util.spec_from_file_location("cache_gil_watchdog", PATH)
wrapper = util.module_from_spec(spec)
spec.loader.exec_module(wrapper)


class BootstrapTests(unittest.TestCase):
    def test_only_worker_result_flag_is_hidden_and_argv_object_is_restored(self):
        arguments = ["driver", "--output", "result.json", "--worker-result", "private.json",
                     "--work-deadline", "999", "--worker-result=another.json"]
        with patch.object(sys, "argv", arguments):
            with self.assertRaises(LookupError):
                with wrapper.imports_without_native_watchdog():
                    self.assertEqual(sys.argv, ["driver", "--output", "result.json", "--work-deadline", "999"])
                    raise LookupError("synthetic import failure")
            self.assertIs(sys.argv, arguments)

    def test_all_three_real_import_guards_are_suppressed_and_both_drivers_are_bound(self):
        # Remove only benchmark-helper entries to exercise all import guards.
        names = ("qualify_pipelined_memory_20261121", "verify_bounded_host_staging_observable_20261121",
                 "qualify_streamlined_runtime_20261121")
        saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
        args = ["wrapper", "--output", "unused.json", "--worker-result", "unused-private.json"]
        try:
            with patch.object(sys, "argv", args), \
                    patch.object(wrapper.faulthandler, "dump_traceback_later") as arm, \
                    patch.object(wrapper.faulthandler, "cancel_dump_traceback_later"):
                module = wrapper.load_original()
                arm.assert_not_called()
                self.assertIs(sys.argv, args)
            self.assertEqual(module.SOURCE_PINS[wrapper.ORIGINAL_NAME], wrapper.ORIGINAL_SHA)
            self.assertEqual(module.__file__, str(PATH.resolve()))
            self.assertEqual(module.ROOT, PATH.parents[1])
            hashes = module.source_hashes()
            self.assertEqual(hashes[wrapper.ORIGINAL_NAME], wrapper.ORIGINAL_SHA)
            self.assertIn("benchmarks/qualify_cache_budget_gil_watchdog_20261121.py", hashes)
            self.assertEqual((module.WORK_LIMIT, module.WORKER_LIMIT, module.TOTAL_LIMIT), (270, 290, 300))
        finally:
            for name in names:
                sys.modules.pop(name, None)
            sys.modules.update(saved)

    def test_subprocess_reentry_reads_the_wrapper_path(self):
        module = SimpleNamespace(SOURCE_PINS={"qin/runtime.py": "unchanged"},
                                 __file__="original.py", worker=lambda deadline: {})
        wrapper.configure_original(module)
        self.assertEqual(Path(module.__file__).resolve(), PATH.resolve())
        self.assertEqual(module.SOURCE_PINS["qin/runtime.py"], "unchanged")
        self.assertEqual(module.SOURCE_PINS[wrapper.ORIGINAL_NAME], wrapper.ORIGINAL_SHA)

    def test_worker_failure_still_stops_and_joins_watchdog(self):
        events = []
        class Watchdog:
            def start(self): events.append("start")
            def finish(self):
                events.append("finish")
                return dict(errors=[], thread_joined=True, fatal_exception_reporting_enabled=True)
        def failed(deadline):
            raise LookupError("original worker failure")
        with patch.object(wrapper, "PythonThreadWatchdog", Watchdog), \
                patch.object(wrapper.faulthandler, "enable"), \
                patch.object(wrapper.faulthandler, "cancel_dump_traceback_later"), self.assertRaises(LookupError):
            wrapper.worker_with_watchdog(failed, 123)
        self.assertEqual(events, ["start", "finish"])

    def test_failed_watchdog_cleanup_cannot_leave_qualification_true(self):
        class Watchdog:
            def start(self): pass
            def finish(self):
                return dict(errors=[], thread_joined=False, fatal_exception_reporting_enabled=True)
        with patch.object(wrapper, "PythonThreadWatchdog", Watchdog), \
                patch.object(wrapper.faulthandler, "enable"), \
                patch.object(wrapper.faulthandler, "cancel_dump_traceback_later"):
            receipt = wrapper.worker_with_watchdog(lambda deadline: dict(qualified=True,
                correctness_qualified=True, eligible_for_enablement=True), 123)
        self.assertFalse(receipt["qualified"])
        self.assertFalse(receipt["correctness_qualified"])
        self.assertFalse(receipt["eligible_for_enablement"])
        self.assertTrue(receipt["watchdog_cleanup_failure"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
