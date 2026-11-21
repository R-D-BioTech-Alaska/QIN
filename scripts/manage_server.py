"""Manage QIN's persistent localhost server without replacing other listeners.

Run with the existing Python 3.11 installation. The child retains the normal
Windows job relationship: this script does not request job breakaway. A later
status invocation is required to establish survival after a managed task exits.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
MODEL_ID = "huihui_ai/Qwen3.8-abliterated:27b"
MAX_JSON_BYTES = 131_072
HOST_TRANSFER_MODES = ("blocking", "staged_blocking", "staged_async", "pipelined_async")
KERNEL_VARIANTS = ("legacy", "streamlined")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_info(runtime_dir):
    path = runtime_dir / "server_info.json"
    try:
        if path.stat().st_size > MAX_JSON_BYTES:
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def save_info(runtime_dir, value):
    """Replace only QIN's own runtime record; never store prompt text."""
    temporary = runtime_dir / ("server_info.json.tmp." + str(os.getpid()))
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n",
                             encoding="utf-8")
        os.replace(temporary, runtime_dir / "server_info.json")
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def port_is_open(port, timeout=0.4):
    try:
        with socket.create_connection((HOST, port), timeout=timeout):
            return True
    except OSError:
        return False


def recorded_pid_alive(info):
    """Read process state only; never signal or terminate a process."""
    if not info or info.get("schema") != "qin.local_server.v1":
        return None
    pid = info.get("pid")
    if type(pid) is not int or pid <= 0:
        return None
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.GetExitCodeProcess.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        handle = kernel.OpenProcess(0x1000, False, pid)  # query-limited access
        if not handle:
            return False if ctypes.get_last_error() == 87 else None
        try:
            code = wintypes.DWORD()
            return bool(code.value == 259) if kernel.GetExitCodeProcess(handle, ctypes.byref(code)) else None
        finally:
            kernel.CloseHandle(handle)
    path = Path("/proc") / str(pid) / "stat"
    try:
        return path.read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False
    except (OSError, IndexError):
        return None


class ProcessIdentityError(ValueError):
    """The managed process cannot be safely identified for a stop request."""


def _same_path(left, right):
    return os.path.normcase(os.path.realpath(left)) == os.path.normcase(os.path.realpath(right))


def _process_module():
    try:
        import psutil
    except ImportError as exc:
        raise ProcessIdentityError("Process identity inspection requires the existing psutil installation.") from exc
    return psutil


def process_birth_time(pid):
    """Capture an exact process birth time when inspection is available."""
    try:
        return float(_process_module().Process(pid).create_time())
    except Exception:
        # Starting/observing remains usable when optional inspection is absent.
        # Stopping still requires the complete fail-closed identity check below.
        return None


def verify_process_identity(info, port, expected_pid=None):
    """Return an inspected process only when record, birth and listener agree.

    The pre-existing v1 record predates exact birth-time capture. Its creation
    timestamp was written immediately after Popen, so it is accepted only
    within five seconds after the inspected process birth, with every other
    identity check still required. New records use exact process creation time.
    No signal is sent here. psutil also checks PID reuse before terminate().
    """
    if not isinstance(info, dict) or info.get("schema") != "qin.local_server.v1":
        raise ProcessIdentityError("No managed QIN process record is available.")
    pid = info.get("pid")
    if type(pid) is not int or pid <= 0 or pid == os.getpid():
        raise ProcessIdentityError("Invalid managed QIN process ID.")
    if expected_pid is not None and pid != expected_pid:
        raise ProcessIdentityError("Managed process ID differs from --expected-pid.")
    if (info.get("host") != HOST or info.get("port") != port or
            info.get("model") != MODEL_ID or not isinstance(info.get("cwd"), str) or
            not _same_path(info["cwd"], PROJECT_ROOT)):
        raise ProcessIdentityError("Managed record does not identify this QIN workspace/model/port.")
    command = info.get("command")
    if (not isinstance(command, list) or not all(isinstance(x, str) for x in command) or
            not 12 <= len(command) <= 18 or len(command) % 2 or
            not _same_path(command[0], sys.executable) or
            command[1:4] != ["-u", "-m", "qin.server"] or
            command[4:6] != ["--port", str(port)] or
            command[6] != "--device" or command[7] not in ("cpu", "cuda") or
            command[8] != "--host-budget-gib" or command[10] != "--gpu-budget-gib"):
        raise ProcessIdentityError("Recorded command is not the managed QIN server command.")
    options = {}
    for offset in range(12, len(command), 2):
        flag, value = command[offset:offset + 2]
        if flag not in ("--pinned-host-gib", "--host-transfer-mode", "--kernel-variant") or flag in options:
            raise ProcessIdentityError("Recorded command has an unknown or duplicate option.")
        options[flag] = value
    if options.get("--host-transfer-mode", "blocking") not in HOST_TRANSFER_MODES:
        raise ProcessIdentityError("Recorded host transfer mode is invalid.")
    if options.get("--kernel-variant", "legacy") not in KERNEL_VARIANTS:
        raise ProcessIdentityError("Recorded kernel variant is invalid.")
    try:
        budgets = [float(command[9]), float(command[11]),
                   float(options.get("--pinned-host-gib", "0"))]
    except ValueError as exc:
        raise ProcessIdentityError("Recorded memory budgets are invalid.") from exc
    if not all(math.isfinite(value) and value >= 0 for value in budgets):
        raise ProcessIdentityError("Recorded memory budgets are invalid.")
    if budgets[2] > budgets[0]:
        raise ProcessIdentityError("Recorded pinned host budget exceeds the host budget.")
    try:
        psutil = _process_module()
        process = psutil.Process(pid)
        created = float(process.create_time())
        if not math.isfinite(created) or created <= 0:
            raise ProcessIdentityError("Process creation time is unavailable.")
        stored = info.get("process_create_time")
        if stored is not None:
            if (type(stored) not in (int, float) or not math.isfinite(stored) or
                    abs(created - stored) > 0.001):
                raise ProcessIdentityError("Process birth differs from the record; PID may have been reused.")
            birth_check = "exact_process_create_time"
        else:
            try:
                started = datetime.fromisoformat(info["started_at"])
                if started.tzinfo is None:
                    raise ValueError("missing timezone")
                age = started.timestamp() - created
            except (KeyError, TypeError, ValueError) as exc:
                raise ProcessIdentityError("Legacy record has no verifiable startup time.") from exc
            if not 0 <= age <= 5:
                raise ProcessIdentityError("Process birth differs from the legacy startup record.")
            birth_check = "legacy_popen_start_within_5_seconds"
        actual = process.cmdline()
        if (not actual or not _same_path(actual[0], command[0]) or actual[1:] != command[1:] or
                not _same_path(process.exe(), command[0]) or
                not _same_path(process.cwd(), PROJECT_ROOT)):
            raise ProcessIdentityError("Live interpreter, module, arguments or workspace differs from the record.")
        connections = process.net_connections(kind="tcp")
        listeners = [(item.laddr[0], item.laddr[1]) for item in connections
                     if item.status == psutil.CONN_LISTEN and item.laddr and item.laddr[1] == port]
        if listeners != [(HOST, port)]:
            raise ProcessIdentityError("Recorded process does not exclusively own the expected localhost listener.")
        if not process.is_running():
            raise ProcessIdentityError("The inspected process exited or its PID was reused.")
    except ProcessIdentityError:
        raise
    except Exception as exc:
        raise ProcessIdentityError("Live process identity inspection failed: " + type(exc).__name__) from exc
    return process, {"verified": True, "pid": pid, "process_create_time": created,
                     "birth_check": birth_check, "listener": f"{HOST}:{port}",
                     "interpreter": command[0], "module": "qin.server", "cwd": str(PROJECT_ROOT)}


def idle_service(observed):
    """Require both runtime and HTTP-generation locks to be explicitly idle."""
    status = observed.get("runtime_status") or {}
    server = status.get("server") or {}
    health = observed.get("health") or {}
    return (observed.get("kind") == "qin" and observed.get("healthy") is True and
            health.get("busy") is False and status.get("busy") is False and
            server.get("busy") is False)


def _json_get(port, endpoint, timeout):
    # Local management must not inherit a network proxy from the environment.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(f"http://{HOST}:{port}{endpoint}",
                                 headers={"Accept": "application/json"})
    with opener.open(req, timeout=max(0.05, timeout)) as response:
        raw = response.read(MAX_JSON_BYTES + 1)
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError("Local status response exceeded its size limit.")
    value = json.loads(raw.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Local status response was not a JSON object.")
    return value


def inspect_service(port, deadline=None):
    def remaining():
        if deadline is None:
            return 1.0
        value = deadline - time.monotonic()
        if value <= 0:
            raise TimeoutError("Status deadline reached.")
        return min(value, 1.0)

    try:
        listening = port_is_open(port, min(0.4, remaining()))
    except TimeoutError:
        return {"kind": "unverified", "healthy": False, "listening": None}
    if not listening:
        return {"kind": "absent", "healthy": False, "listening": False}
    try:
        health = _json_get(port, "/health", remaining())
        status = _json_get(port, "/api/status", remaining())
    except (OSError, ValueError, TimeoutError, urllib.error.URLError) as exc:
        return {"kind": "unknown", "healthy": False, "listening": True,
                "reason": "Listener did not provide QIN health and status.",
                "detail": str(exc)}
    server = status.get("server") or {}
    if not isinstance(server, dict):
        server = {}
    identified = (
        health.get("engine") == "qin_native" and
        status.get("engine") == "qin_native" and
        status.get("model") == MODEL_ID and
        server.get("host") == HOST and server.get("port") == port
    )
    if not identified:
        return {"kind": "unknown", "healthy": False, "listening": True,
                "reason": "Listener identity does not match the selected native QIN model."}
    return {"kind": "qin", "healthy": bool(health.get("ok") and status.get("ready")),
            "listening": True, "health": health, "runtime_status": status}


@contextmanager
def start_lock(runtime_dir):
    """An OS-released advisory lock prevents duplicate concurrent starts."""
    handle = (runtime_dir / "server_start.lock").open("a+b")
    acquired = False
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        acquired = True
        yield
    finally:
        if acquired:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def log_tail(log_path, maximum_bytes=8192):
    try:
        with log_path.open("rb") as source:
            source.seek(0, os.SEEK_END)
            source.seek(max(0, source.tell() - maximum_bytes))
            return source.read(maximum_bytes).decode("utf-8", errors="replace")
    except OSError as exc:
        return "Log unavailable: " + str(exc)


def service_status(args):
    result = inspect_service(args.port)
    info = read_info(PROJECT_ROOT / "runtime")
    record = info if info and info.get("port") == args.port else None
    report = {"action": "status", "checked_at": utc_now(),
              "url": f"http://{HOST}:{args.port}", **result,
              "recorded_process": record,
              "recorded_pid_alive": recorded_pid_alive(record),
              "pid_identity_verified_by_http": False}
    try:
        _, report["process_identity"] = verify_process_identity(record, args.port)
    except ProcessIdentityError as exc:
        report["process_identity"] = {"verified": False, "reason": str(exc)}
    # Health is observed now. The record alone is never evidence of a live PID.
    return report, 0 if result.get("healthy") else 1


def stop_service(args):
    """Stop only the verified, idle process this workspace's manager started.

    Windows DETACHED_PROCESS has no console for a reliable CTRL_BREAK handoff.
    Normal terminate is therefore used after two independent idle checks; on
    POSIX it is SIGTERM. There is no force-kill fallback or process-tree signal.
    A new request can race the last observation, so clients should stay idle
    during maintenance. Unknown or busy services are always left untouched.
    """
    runtime_dir = PROJECT_ROOT / "runtime"
    report = {"action": "stop", "checked_at": utc_now(),
              "url": f"http://{HOST}:{args.port}", "signal_sent": False}
    observed = inspect_service(args.port)
    if observed.get("kind") == "absent":
        return {**report, "result": "already_absent", "observed": observed}, 0
    if not runtime_dir.is_dir():
        return {**report, "result": "stop_refused", "reason": "No QIN runtime directory."}, 2
    try:
        with start_lock(runtime_dir):
            info = read_info(runtime_dir)
            if not idle_service(observed):
                return {**report, "result": "stop_refused", "reason": "QIN listener is not verified healthy and idle.",
                        "observed": observed}, 2
            process, identity = verify_process_identity(info, args.port, getattr(args, "expected_pid", None))
            # Recheck both endpoint locks after inspecting the live process.
            observed = inspect_service(args.port)
            if not idle_service(observed):
                return {**report, "result": "stop_refused", "reason": "QIN became busy or unavailable before stop.",
                        "observed": observed}, 2
            _, current_identity = verify_process_identity(info, args.port, identity["pid"])
            if current_identity["process_create_time"] != identity["process_create_time"]:
                raise ProcessIdentityError("Process identity changed during stop verification.")
            report["process_identity"] = identity
            info["process_create_time"] = identity["process_create_time"]
            process.terminate()
            report["signal_sent"] = True
            report["method"] = "terminate_verified_idle_process"
            try:
                report["return_code"] = process.wait(timeout=max(0.05, args.wait_seconds))
            except Exception as exc:
                report.update(result="stop_unverified", reason=type(exc).__name__,
                              note="No additional signal was sent; inspect the same process before retrying.")
                info["last_stop"] = {**report, "finished_at": utc_now()}
                save_info(runtime_dir, info)
                return report, 1
            after = inspect_service(args.port)
            report["observed_after"] = after
            report["result"] = "stopped" if after.get("kind") == "absent" else "stopped_but_port_not_absent"
            report["finished_at"] = utc_now()
            info["health_verified"] = False
            info["result"] = report["result"]
            info["last_stop"] = report
            save_info(runtime_dir, info)
            with (runtime_dir / "server.log").open("ab") as output:
                output.write(("\nQIN managed server stop " + report["finished_at"] +
                              " pid=" + str(identity["pid"]) + " result=" + report["result"] + "\n").encode())
            return report, 0 if report["result"] == "stopped" else 1
    except BlockingIOError:
        return {**report, "result": "stop_refused", "reason": "Another server management action holds the lock."}, 2
    except ProcessIdentityError as exc:
        return {**report, "result": "stop_refused", "reason": str(exc)}, 2


def requested_execution_config(args):
    """Startup choices only; status and stop do not reconfigure a provider."""
    transfer = getattr(args, "host_transfer_mode", "blocking")
    kernel = getattr(args, "kernel_variant", "legacy")
    if type(transfer) is not str or transfer not in HOST_TRANSFER_MODES:
        raise ValueError("Invalid requested host transfer mode.")
    if type(kernel) is not str or kernel not in KERNEL_VARIANTS:
        raise ValueError("Invalid requested kernel variant.")
    return {"host_transfer_mode": transfer, "kernel_variant": kernel}


def execution_config_observation(args, observed):
    """Report configured and active variants separately; absent data is unknown."""
    requested = requested_execution_config(args)
    status = observed.get("runtime_status")
    memory = status.get("weight_memory") if isinstance(status, dict) else None
    memory = memory if isinstance(memory, dict) else {}
    transfer = memory.get("host_transfer_mode")
    variant = memory.get("kernel_variant_requested")
    active = memory.get("kernel_variant_active")
    transfer = transfer if transfer in HOST_TRANSFER_MODES else None
    variant = variant if variant in KERNEL_VARIANTS else None
    active_known = ("kernel_variant_active" in memory and
                    (active is None or active in KERNEL_VARIANTS))
    active = active if active in KERNEL_VARIANTS else None
    comparisons = [None if transfer is None else transfer == requested["host_transfer_mode"],
                   None if variant is None else variant == requested["kernel_variant"]]
    matches = False if False in comparisons else (None if None in comparisons else True)
    return {"requested_execution_config": requested,
            "observed_execution_config": {"host_transfer_mode": transfer,
                                          "kernel_variant_requested": variant,
                                          "kernel_variant_active": active},
            "execution_config_matches": matches,
            "active_kernel_matches_requested": (
                active == requested["kernel_variant"] if active_known else None)}


def execution_config_issue(observation):
    """A known mismatch or unverified opt-in must not look like activation."""
    requested = observation["requested_execution_config"]
    if observation["execution_config_matches"] is False:
        return "different_execution_config"
    active = observation["observed_execution_config"]["kernel_variant_active"]
    if (observation["active_kernel_matches_requested"] is False and
            (requested["kernel_variant"] != "legacy" or active is not None)):
        return "requested_kernel_not_active"
    nondefault = (requested["host_transfer_mode"] != "blocking" or
                  requested["kernel_variant"] != "legacy")
    if (nondefault and observation["execution_config_matches"] is None or
            requested["kernel_variant"] != "legacy" and
            observation["active_kernel_matches_requested"] is None):
        return "execution_config_unverified"
    return None


def existing_result(args, observed):
    if observed.get("kind") == "qin":
        configuration = execution_config_observation(args, observed)
        issue = execution_config_issue(configuration) if observed["healthy"] else None
        return {"action": "start", "started_new_process": False,
                "result": ("already_running_" + issue if issue else
                           "already_running" if observed["healthy"] else "qin_not_ready"),
                "url": f"http://{HOST}:{args.port}", **observed, **configuration,
                "execution_config_applied_by_start": False,
                "note": "The existing listener was left untouched; startup options were not applied."}, (
                    0 if observed["healthy"] and issue is None else 1)
    if observed.get("listening"):
        return {"action": "start", "started_new_process": False,
                "result": "blocked_by_unrecognized_listener",
                "url": f"http://{HOST}:{args.port}", **observed,
                "note": "The existing listener was left untouched."}, 2
    return None


def start_service(args):
    observed = inspect_service(args.port)
    existing = existing_result(args, observed)
    if existing is not None:
        return existing
    if sys.version_info[:2] != (3, 11):
        return {"action": "start", "started_new_process": False,
                "result": "wrong_python", "python": sys.executable,
                "note": "Run this script with the existing Python 3.11 installation."}, 2
    if not (PROJECT_ROOT / "qin" / "server.py").is_file():
        return {"action": "start", "started_new_process": False,
                "result": "missing_server_module", "project_root": str(PROJECT_ROOT)}, 2
    runtime_dir = PROJECT_ROOT / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    try:
        with start_lock(runtime_dir):
            # Another process may have started while the lock was acquired.
            observed = inspect_service(args.port)
            existing = existing_result(args, observed)
            if existing is not None:
                return existing
            previous = read_info(runtime_dir)
            if previous and previous.get("port") == args.port:
                alive = recorded_pid_alive(previous)
                if alive is not False:
                    return {"action": "start", "started_new_process": False,
                            "result": "recorded_process_not_yet_healthy",
                            "recorded_pid_alive": alive, "recorded_process": previous,
                            "note": "A recorded process may still be starting. Inspect status and its log; no second process was started.",
                            "log_tail": log_tail(runtime_dir / "server.log")}, 1
            command = [sys.executable, "-u", "-m", "qin.server",
                       "--port", str(args.port), "--device", args.device,
                       "--host-budget-gib", str(args.host_budget_gib),
                       "--gpu-budget-gib", str(args.gpu_budget_gib)]
            if args.pinned_host_gib > 0:
                command += ["--pinned-host-gib", str(args.pinned_host_gib)]
            requested = requested_execution_config(args)
            if requested["host_transfer_mode"] != "blocking":
                command += ["--host-transfer-mode", requested["host_transfer_mode"]]
            if requested["kernel_variant"] != "legacy":
                command += ["--kernel-variant", requested["kernel_variant"]]
            spawn = {"cwd": str(PROJECT_ROOT), "stdin": subprocess.DEVNULL,
                     "stderr": subprocess.STDOUT, "close_fds": True, "shell": False}
            if os.name == "nt":
                # Ordinary detached startup, retaining inherited job controls.
                spawn["creationflags"] = (subprocess.CREATE_NEW_PROCESS_GROUP |
                                          subprocess.DETACHED_PROCESS)
            else:
                spawn["start_new_session"] = True
            log_path = runtime_dir / "server.log"
            try:
                with log_path.open("ab", buffering=0) as output:
                    output.write(("\nQIN server start " + utc_now() + "\n").encode())
                    process = subprocess.Popen(command, stdout=output, **spawn)
            except OSError as exc:
                return {"action": "start", "started_new_process": False,
                        "result": "spawn_failed", "command": command,
                        "detail": str(exc), "log_tail": log_tail(log_path)}, 1
            info = {"schema": "qin.local_server.v1", "pid": process.pid,
                    "process_create_time": process_birth_time(process.pid),
                    "manager_pid": os.getpid(), "started_at": utc_now(),
                    "host": HOST, "port": args.port, "model": MODEL_ID,
                    "command": command, "cwd": str(PROJECT_ROOT),
                    "requested_execution_config": requested,
                    "log_path": str(log_path), "health_verified": False,
                    "job_breakaway_requested": False,
                    "survival_after_manager_exit_verified": False}
            save_info(runtime_dir, info)
            deadline = time.monotonic() + args.wait_seconds
            observed = {"kind": "unverified", "healthy": False, "listening": None}
            while time.monotonic() < deadline:
                return_code = process.poll()
                if return_code is not None:
                    info["return_code"] = return_code
                    info["result"] = "child_exited"
                    save_info(runtime_dir, info)
                    return {"action": "start", "started_new_process": True, **info,
                            "healthy": False, "log_tail": log_tail(log_path)}, 1
                observed = inspect_service(args.port, deadline)
                if observed.get("healthy"):
                    configuration = execution_config_observation(args, observed)
                    issue = execution_config_issue(configuration)
                    info["health_verified"] = True
                    info["health_verified_at"] = utc_now()
                    info.update(configuration)
                    info["result"] = ("startup_" + issue if issue else "health_verified_during_start")
                    save_info(runtime_dir, info)
                    return {"action": "start", "started_new_process": True, **info,
                            "url": f"http://{HOST}:{args.port}", **observed,
                            "note": ("Run status in a later task to confirm the child survived manager exit."
                                     if issue is None else
                                     "The child is healthy but the requested execution settings are not verified active; no signal was sent.")}, (
                                         0 if issue is None else 1)
                time.sleep(min(0.25, max(0, deadline - time.monotonic())))
            info["result"] = "startup_unverified"
            info["return_code"] = process.poll()
            save_info(runtime_dir, info)
            return {"action": "start", "started_new_process": True, **info,
                    "observed": observed, "log_tail": log_tail(log_path),
                    "note": "Health was not verified within the startup wait; inspect status and logs before retrying."}, 1
    except BlockingIOError:
        return {"action": "start", "started_new_process": False,
                "result": "another_start_is_active", "recorded_process": read_info(runtime_dir)}, 2


def main(argv=None):
    parser = argparse.ArgumentParser(description="Manage QIN's local native server")
    parser.add_argument("action", choices=("start", "status", "stop"))
    parser.add_argument("--port", type=int, default=8261)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--host-budget-gib", type=float, default=24)
    parser.add_argument("--gpu-budget-gib", type=float, default=6)
    parser.add_argument("--pinned-host-gib", type=float, default=0,
                        help="Pinned subset of the host budget (GiB; default 0)")
    parser.add_argument("--host-transfer-mode", choices=HOST_TRANSFER_MODES, default="blocking",
                        help="Packed host transfer path (default: blocking)")
    parser.add_argument("--kernel-variant", choices=KERNEL_VARIANTS, default="legacy",
                        help="Packed CUDA kernel variant (default: legacy)")
    parser.add_argument("--wait-seconds", type=float, default=45)
    parser.add_argument("--request-id", help="Identifier for this management observation")
    parser.add_argument("--expected-pid", type=int, help="Refuse stop if the managed PID has changed")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    if not math.isfinite(args.wait_seconds) or not 0 <= args.wait_seconds <= 45:
        parser.error("wait-seconds must be between 0 and 45")
    if args.request_id is not None and not 1 <= len(args.request_id) <= 128:
        parser.error("request-id must contain 1 to 128 characters")
    if args.expected_pid is not None and (args.action != "stop" or args.expected_pid <= 0):
        parser.error("expected-pid is a positive PID supported only for stop")
    for value in (args.host_budget_gib, args.gpu_budget_gib, args.pinned_host_gib):
        if not math.isfinite(value) or value < 0:
            parser.error("memory budgets must be finite and nonnegative")
    if args.pinned_host_gib > args.host_budget_gib:
        parser.error("pinned host memory budget must not exceed host memory budget")
    try:
        action = {"status": service_status, "start": start_service, "stop": stop_service}[args.action]
        report, code = action(args)
    except Exception as exc:
        report, code = {"action": args.action, "result": "management_error",
                        "error_type": type(exc).__name__, "detail": str(exc)}, 1
    if args.request_id is not None:
        report["request_id"] = args.request_id
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())

