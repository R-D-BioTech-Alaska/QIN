"""Pure tests only: no watchdog, model, CUDA, or subprocess execution."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / "benchmarks/diagnose_watchdog_frame_race_20261121.py"
spec = importlib.util.spec_from_file_location("watchdog_diagnostic", PATH)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def children(native_code=0, gil_code=0, timeout=False):
    records = []
    for mode, code in (("native", native_code), ("gil", gil_code)):
        records.append(dict(mode=mode, return_code=code, timed_out=timeout, process_exited=True,
            output_readers_joined=True, stdout=dict(reader_error=None),
            stderr=dict(reader_error=None, native_timeout_headers=1 if mode == "native" else 0,
                        tail="Windows fatal exception: access violation" if code == driver.ACCESS_VIOLATION else ""),
            report=dict(completed=code == 0, gil_periodic_dumps=10 if mode == "gil" else 0)))
    return records


class DiagnosticProtocolTests(unittest.TestCase):
    def test_capture_is_bounded_but_counts_headers_split_across_reads(self):
        capture = driver.BoundedCapture()
        payload = b"begin\nTime" + b"out (0:00:00.001)!\n" + b"x" * 100000 + b"Timeout (end)\n"
        for offset in range(0, len(payload), 7):
            capture.add(payload[offset:offset+7])
        result = capture.result()
        self.assertEqual(result["bytes"], len(payload))
        self.assertEqual(result["lines"], payload.count(b"\n"))
        self.assertEqual(result["native_timeout_headers"], 2)
        self.assertEqual(len(capture.head), driver.HEAD_BYTES)
        self.assertEqual(len(capture.tail), driver.TAIL_BYTES)
        self.assertTrue(result["truncated"])

    def test_clean_nonreproduction_stays_inconclusive(self):
        result = driver.assess(children())
        self.assertTrue(result["comparison_complete"])
        self.assertTrue(result["gil_held_control_completed"])
        self.assertFalse(result["hypothesis_supported"])
        self.assertTrue(result["non_reproduction_does_not_exonerate_watchdog"])

    def test_only_native_fault_with_completed_gil_control_supports_hypothesis(self):
        self.assertTrue(driver.assess(children(driver.ACCESS_VIOLATION))["hypothesis_supported"])
        self.assertFalse(driver.assess(children(driver.ACCESS_VIOLATION, 1))["hypothesis_supported"])
        self.assertFalse(driver.assess(children(driver.ACCESS_VIOLATION, timeout=True))["hypothesis_supported"])
        missing_dump = children(driver.ACCESS_VIOLATION)
        missing_dump[0]["stderr"]["native_timeout_headers"] = 0
        self.assertFalse(driver.assess(missing_dump)["hypothesis_supported"])

    def test_error_mode_preserves_prior_flags_and_binds_only_two_documented_functions(self):
        state = [0x8000]
        def get_mode():
            return state[0]
        def set_mode(flags):
            old, state[0] = state[0], flags
            return old
        dll = SimpleNamespace(GetErrorMode=get_mode, SetErrorMode=set_mode)
        integer_type = object()
        ctypes = SimpleNamespace(c_uint=integer_type, WinDLL=lambda *args, **kwargs: dll)
        with patch.dict(sys.modules, ctypes=ctypes):
            result = driver.suppress_child_error_dialogs()
        self.assertEqual(result["requested_added_flags"], 3)
        self.assertEqual(result["effective_flags"], 0x8003)
        self.assertEqual(result["observed_flags"], 0x8003)
        self.assertEqual(result["returned_previous_flags"], 0x8000)
        self.assertEqual(get_mode.argtypes, [])
        self.assertEqual(set_mode.argtypes, [integer_type])


if __name__ == "__main__":
    unittest.main(verbosity=2)
