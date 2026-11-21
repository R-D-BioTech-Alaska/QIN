"""Managed stop safety tests: all processes/signals/HTTP observations are fakes."""
from copy import deepcopy
from datetime import datetime, timezone
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / "scripts" / "manage_server.py"
SPEC = importlib.util.spec_from_file_location("qin_manage_server_tested", SOURCE)
manager = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(manager)


class FakeProcess:
    def __init__(self, record):
        self.pid = record["pid"]
        self.record = deepcopy(record)
        self.birth = record.get("process_create_time", 1000.0)
        self.command = list(record["command"])
        self.directory = record["cwd"]
        self.executable = record["command"][0]
        self.listeners = [SimpleNamespace(laddr=(manager.HOST, record["port"]), status="LISTEN")]
        self.running = True
        self.terminate_calls = 0
        self.wait_error = None

    def create_time(self): return self.birth
    def cmdline(self): return self.command
    def exe(self): return self.executable
    def cwd(self): return self.directory
    def net_connections(self, kind):
        assert kind == "tcp"
        return self.listeners
    def is_running(self): return self.running
    def terminate(self): self.terminate_calls += 1
    def wait(self, timeout):
        assert timeout > 0
        if self.wait_error:
            raise self.wait_error
        self.running = False
        return 0


class ManagerSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="qin_manager_test_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.runtime = self.root / "runtime"
        self.runtime.mkdir()
        self.args = SimpleNamespace(port=8261, wait_seconds=1, expected_pid=123456,
                                    device="cuda", host_budget_gib=24, gpu_budget_gib=6,
                                    pinned_host_gib=0)
        self.record = {"schema": "qin.local_server.v1", "pid": 123456,
                       "process_create_time": 1000.0,
                       "started_at": datetime.fromtimestamp(1000.1, timezone.utc).isoformat(),
                       "host": manager.HOST, "port": 8261, "model": manager.MODEL_ID,
                       "cwd": str(self.root), "health_verified": True,
                       "command": [manager.sys.executable, "-u", "-m", "qin.server",
                                   "--port", "8261", "--device", "cuda",
                                   "--host-budget-gib", "24.0", "--gpu-budget-gib", "6.0"]}
        self.process = FakeProcess(self.record)
        self.psutil = SimpleNamespace(Process=lambda pid: self.process, CONN_LISTEN="LISTEN")
        self.healthy = {"kind": "qin", "healthy": True, "listening": True,
                        "health": {"busy": False},
                        "runtime_status": {"busy": False, "server": {"busy": False}}}
        self.absent = {"kind": "absent", "healthy": False, "listening": False}
        self.patches = [patch.object(manager, "PROJECT_ROOT", self.root),
                        patch.object(manager, "_process_module", return_value=self.psutil)]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        manager.save_info(self.runtime, self.record)
        (self.runtime / "server.log").write_text("existing service log\n")

    def verify(self):
        return manager.verify_process_identity(self.record, 8261, 123456)

    def test_exact_identity_is_read_only_and_reports_birth(self):
        process, identity = self.verify()
        self.assertIs(process, self.process)
        self.assertEqual(identity["birth_check"], "exact_process_create_time")
        self.assertEqual(process.terminate_calls, 0)

    def test_pinned_extension_retains_exact_identity_and_pid_reuse_checks(self):
        self.record["command"] += ["--pinned-host-gib", "6.0"]
        self.process.command = list(self.record["command"])
        process, identity = self.verify()
        self.assertIs(process, self.process)
        self.assertTrue(identity["verified"])
        self.process.birth += 1
        with self.assertRaisesRegex(manager.ProcessIdentityError, "PID may have been reused"):
            self.verify()
        self.assertEqual(self.process.terminate_calls, 0)

    def test_pinned_extension_requires_known_flag_and_bounded_subset(self):
        original = list(self.record["command"])
        invalid = [["--unknown-option", "1"], ["--pinned-host-gib"],
                   ["--pinned-host-gib", "1", "--extra"],
                   *[["--pinned-host-gib", value]
                     for value in ("nan", "inf", "-1", "24.01", "bad")]]
        for extension in invalid:
            with self.subTest(extension=extension):
                self.record["command"] = original + extension
                self.process.command = list(self.record["command"])
                with self.assertRaises(manager.ProcessIdentityError):
                    self.verify()
        self.assertEqual(self.process.terminate_calls, 0)

    def test_pinned_record_does_not_match_process_without_that_option(self):
        self.record["command"] += ["--pinned-host-gib", "6.0"]
        with self.assertRaisesRegex(manager.ProcessIdentityError, "arguments"):
            self.verify()
        self.assertEqual(self.process.terminate_calls, 0)

    def test_legacy_record_requires_startup_birth_window(self):
        del self.record["process_create_time"]
        self.assertEqual(self.verify()[1]["birth_check"], "legacy_popen_start_within_5_seconds")
        self.process.birth = 1006.0
        with self.assertRaisesRegex(manager.ProcessIdentityError, "legacy startup"):
            self.verify()

    def test_missing_startup_identity_is_refused(self):
        del self.record["process_create_time"]
        del self.record["started_at"]
        with self.assertRaisesRegex(manager.ProcessIdentityError, "startup time"):
            self.verify()

    def test_pid_reuse_is_refused_even_when_command_and_listener_match(self):
        self.process.birth += 60
        with self.assertRaisesRegex(manager.ProcessIdentityError, "PID may have been reused"):
            self.verify()
        self.assertEqual(self.process.terminate_calls, 0)

    def test_changed_process_or_record_identity_is_refused(self):
        for field, value in (("directory", str(self.root / "elsewhere")),
                             ("executable", str(self.root / "other-python")),
                             ("command", [manager.sys.executable, "-m", "other.server"])):
            with self.subTest(field=field):
                original = getattr(self.process, field)
                setattr(self.process, field, value)
                with self.assertRaises(manager.ProcessIdentityError):
                    self.verify()
                setattr(self.process, field, original)
        self.record["model"] = "another-model"
        with self.assertRaises(manager.ProcessIdentityError):
            self.verify()

    def test_unowned_or_public_listener_is_refused(self):
        for listeners in ([], [SimpleNamespace(laddr=("0.0.0.0", 8261), status="LISTEN")]):
            with self.subTest(listeners=listeners):
                self.process.listeners = listeners
                with self.assertRaisesRegex(manager.ProcessIdentityError, "listener"):
                    self.verify()

    def test_expected_pid_mismatch_is_refused(self):
        with self.assertRaisesRegex(manager.ProcessIdentityError, "expected-pid"):
            manager.verify_process_identity(self.record, 8261, 987654)

    def test_exited_process_is_refused(self):
        self.process.running = False
        with self.assertRaisesRegex(manager.ProcessIdentityError, "exited"):
            self.verify()

    def test_busy_at_any_lock_is_refused_without_signalling(self):
        for location in ("health", "runtime", "server"):
            observed = deepcopy(self.healthy)
            target = (observed["health"] if location == "health" else
                      observed["runtime_status"] if location == "runtime" else
                      observed["runtime_status"]["server"])
            target["busy"] = True
            with self.subTest(location=location), patch.object(manager, "inspect_service", return_value=observed):
                report, code = manager.stop_service(self.args)
                self.assertEqual(code, 2)
                self.assertEqual(report["result"], "stop_refused")
        self.assertEqual(self.process.terminate_calls, 0)

    def test_becoming_busy_after_identity_check_is_refused(self):
        busy = deepcopy(self.healthy)
        busy["runtime_status"]["server"]["busy"] = True
        with patch.object(manager, "inspect_service", side_effect=[self.healthy, busy]):
            report, code = manager.stop_service(self.args)
        self.assertEqual(code, 2)
        self.assertFalse(report["signal_sent"])
        self.assertEqual(self.process.terminate_calls, 0)

    def test_identity_change_between_checks_is_refused(self):
        observations = 0
        def observe(port):
            nonlocal observations
            observations += 1
            if observations == 2:
                self.process.birth += 60
            return self.healthy
        with patch.object(manager, "inspect_service", side_effect=observe):
            report, code = manager.stop_service(self.args)
        self.assertEqual(code, 2)
        self.assertEqual(self.process.terminate_calls, 0)

    def test_stop_preserves_log_and_records_confirmed_exit(self):
        with patch.object(manager, "inspect_service", side_effect=[self.healthy, self.healthy, self.absent]):
            report, code = manager.stop_service(self.args)
        self.assertEqual(code, 0)
        self.assertEqual(report["result"], "stopped")
        self.assertEqual(self.process.terminate_calls, 1)
        saved = manager.read_info(self.runtime)
        self.assertEqual(saved["last_stop"]["result"], "stopped")
        self.assertEqual(saved["command"], self.record["command"])
        self.assertEqual(saved["process_create_time"], 1000.0)
        self.assertTrue((self.runtime / "server.log").read_text().startswith("existing service log\n"))

    def test_timeout_never_escalates_or_reports_success(self):
        self.process.wait_error = TimeoutError("still running")
        with patch.object(manager, "inspect_service", return_value=self.healthy):
            report, code = manager.stop_service(self.args)
        self.assertEqual(code, 1)
        self.assertEqual(report["result"], "stop_unverified")
        self.assertEqual(self.process.terminate_calls, 1)
        self.assertEqual(manager.read_info(self.runtime)["last_stop"]["result"], "stop_unverified")

    def test_unknown_listener_and_missing_record_never_receive_signal(self):
        unknown = {"kind": "unknown", "healthy": False, "listening": True}
        with patch.object(manager, "inspect_service", return_value=unknown):
            self.assertEqual(manager.stop_service(self.args)[1], 2)
        (self.runtime / "server_info.json").unlink()
        with patch.object(manager, "inspect_service", return_value=self.healthy):
            self.assertEqual(manager.stop_service(self.args)[1], 2)
        self.assertEqual(self.process.terminate_calls, 0)

    def test_absent_listener_requires_no_process_signal(self):
        with patch.object(manager, "inspect_service", return_value=self.absent):
            report, code = manager.stop_service(self.args)
        self.assertEqual(code, 0)
        self.assertEqual(report["result"], "already_absent")
        self.assertEqual(self.process.terminate_calls, 0)

    def test_status_keeps_health_result_when_process_inspection_fails(self):
        with (patch.object(manager, "inspect_service", return_value=self.healthy),
              patch.object(manager, "recorded_pid_alive", return_value=True),
              patch.object(manager, "_process_module", side_effect=manager.ProcessIdentityError("unavailable"))):
            report, code = manager.service_status(self.args)
        self.assertEqual(code, 0)
        self.assertTrue(report["healthy"])
        self.assertFalse(report["process_identity"]["verified"])

    def test_start_keeps_existing_listener_and_does_not_spawn(self):
        with (patch.object(manager, "inspect_service", return_value=self.healthy),
              patch.object(manager.subprocess, "Popen") as spawn):
            report, code = manager.start_service(self.args)
        self.assertEqual(code, 0)
        self.assertEqual(report["result"], "already_running")
        spawn.assert_not_called()

    def test_new_start_captures_exact_process_birth(self):
        (self.root / "qin").mkdir()
        (self.root / "qin" / "server.py").write_text("# fake module for manager path check\n")
        for pinned in (0.0, 6.0):
            with self.subTest(pinned=pinned):
                (self.runtime / "server_info.json").unlink()
                self.args.pinned_host_gib = pinned
                child = SimpleNamespace(pid=654321, poll=lambda: None)
                with (patch.object(manager.sys, "version_info", (3, 11, 9)),
                      patch.object(manager, "inspect_service", side_effect=[self.absent, self.absent, self.healthy]),
                      patch.object(manager, "process_birth_time", return_value=1234.5),
                      patch.object(manager.subprocess, "Popen", return_value=child) as spawn):
                    report, code = manager.start_service(self.args)
                self.assertEqual(code, 0)
                self.assertEqual(report["process_create_time"], 1234.5)
                self.assertEqual(manager.read_info(self.runtime)["process_create_time"], 1234.5)
                command = spawn.call_args.args[0]
                self.assertEqual(len(command), 14 if pinned else 12)
                if pinned:
                    self.assertEqual(command[-2:], ["--pinned-host-gib", "6.0"])
                else:
                    self.assertNotIn("--pinned-host-gib", command)
                self.assertEqual(manager.read_info(self.runtime)["command"], command)

    def test_cli_rejects_invalid_pinned_budget_before_management(self):
        for value in ("nan", "inf", "-1", "2.01"):
            with (self.subTest(value=value),
                  patch.object(manager, "start_service") as start,
                  patch.object(manager.sys, "stderr", io.StringIO())):
                with self.assertRaises(SystemExit) as caught:
                    manager.main(["start", "--host-budget-gib", "2",
                                  "--pinned-host-gib", value])
                self.assertEqual(caught.exception.code, 2)
                start.assert_not_called()

    def test_cli_default_and_explicit_pinned_budget_reach_start(self):
        for extra, expected in (([], 0), (["--pinned-host-gib", "2"], 2)):
            with (self.subTest(expected=expected),
                  patch.object(manager, "start_service", return_value=({}, 0)) as start,
                  patch.object(manager.sys, "stdout", io.StringIO())):
                self.assertEqual(manager.main(["start", *extra]), 0)
                self.assertEqual(start.call_args.args[0].pinned_host_gib, expected)


if __name__ == "__main__":
    unittest.main()
