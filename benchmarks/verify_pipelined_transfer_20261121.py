"""Run a fixed97-case synthetic CPU/CUDA gate in one bounded child.

No installed model, service process, training artifact, or reference runtime
is opened. The supervisor does not import Torch or create a CUDA context.
Only a complete, unskipped, source-preserved97-case run can pass.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import traceback
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
CHILD_LIMIT_SECONDS = 75
TOTAL_LIMIT_SECONDS = 85
MAX_LOG_CHARS = 64000
EXPECTED_BY_FILE = {'tests/test_pipelined_host_staging.py': 10, 'tests/test_pipelined_host_staging_cuda.py': 6, 'tests/test_bounded_host_staging.py': 8, 'tests/test_bounded_host_staging_cuda.py': 4, 'tests/test_memory_budget_options.py': 13, 'tests/test_manage_server.py': 34, 'tests/test_weight_memory.py': 22}
SOURCE_PINS = {'qin/weight_memory.py': 'e363990af262d65bdd850a3b50f1e3d5880f16562206fa116b4f618de997705f', 'qin/runtime.py': '55067dc82876a93f7dae705378db82e9465c0898de49acf4f15ecfa7d66ffcbb', 'qin/cli.py': 'eb7e4b43fdaa73da64a1035e93913521e244a91a49ccfa23889e0b1376ef227f', 'qin/server.py': '4a13ab464f6524b6a242bb4dbd34d06619f4d61dc266b93ba0a4a0bebe5d3a65', 'scripts/manage_server.py': '8f545d1e01e106790e6c72a6b43ae0657934b789b4aacffdc64e843aa8911837', 'qin/gguf_cuda.py': '70590ab8b3a9c2c80b6371cb5dbe8ae4012c46d95e27da7b8649c27004107174', 'tests/test_pipelined_host_staging.py': '68d4fdf7115aa88185b67e114191e1b16a7add5bd81fc45dac0a13358fd61426', 'tests/test_pipelined_host_staging_cuda.py': '4e28ec249ef33e6c01cd8735edd1023c5458b8a0251538c37e1a1eecb1d02d2f', 'tests/test_bounded_host_staging.py': '33ecb0293bee7265ba995ebacb1cad27f693c78e86978245cd58ea5d4e7e9d8a', 'tests/test_bounded_host_staging_cuda.py': 'e668cdab00d1f4df87c10a06f0c4176abd985d0298cb1911464f853cb99504cd', 'tests/test_memory_budget_options.py': 'de55443eeccfe8e7afde244e266d6fa8cffbb7309ad31a0747880c699db58776', 'tests/test_manage_server.py': '49d87e095ae30f8cc292954a1d25a6fe5f4f55bf8329c3d8031b81a355ece33c', 'tests/test_weight_memory.py': 'f885233d66c243454c6296f9d0976e218e2c41d5ca2766abb18e178b93333efd'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    names = set(SOURCE_PINS) | {p.relative_to(ROOT).as_posix() for p in (ROOT / "qin").glob("*.py")}
    names.add(Path(__file__).resolve().relative_to(ROOT).as_posix())
    return {name: digest(ROOT / name) for name in sorted(names)}


def text(value):
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return (value or "")[:MAX_LOG_CHARS]


def acceptance(xml_text, exit_code):
    tree = ET.fromstring(xml_text)
    expected = {Path(name).stem: count for name, count in EXPECTED_BY_FILE.items()}
    by_module = dict.fromkeys(expected, 0)
    outcomes = []
    for case in tree.findall(".//testcase"):
        classname, name = case.get("classname", ""), case.get("name", "")
        matches = [part for part in classname.split(".") if part in expected]
        module = matches[0] if len(matches) == 1 else "unknown"
        by_module[module] = by_module.get(module, 0) + 1
        status = ("failed" if case.find("failure") is not None else
                  "error" if case.find("error") is not None else
                  "skipped" if case.find("skipped") is not None else "passed")
        outcomes.append(dict(classname=classname, name=name, status=status, seconds=float(case.get("time", "0"))))
    counts = {name: sum(case["status"] == name for case in outcomes)
              for name in ("passed", "failed", "error", "skipped")}
    identities = [(case["classname"], case["name"]) for case in outcomes]
    counts.update(total=len(outcomes), duplicate_cases=len(identities)-len(set(identities)))
    passed = (exit_code == 0 and len(outcomes) == sum(expected.values()) and by_module == expected
        and counts["passed"] == len(outcomes) and counts["duplicate_cases"] == 0
        and not tree.findall(".//failure") and not tree.findall(".//error") and not tree.findall(".//skipped"))
    return dict(passed=passed, counts=counts, expected_by_module=expected,
                actual_by_module=by_module, cases=outcomes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}\.json", args.output):
        raise ValueError("require a new plain JSON basename")
    output = ROOT / "benchmarks/results" / args.output
    if output.exists():
        raise FileExistsError("preserve previous verification receipt")
    started = time.perf_counter()
    failure, temporary = None, None
    receipt = dict(schema="qin.pipelined_transfer_verification.v1", started_utc=datetime.now(timezone.utc).isoformat(),
        passed=False, expected_tests=sum(EXPECTED_BY_FILE.values()), selection=list(EXPECTED_BY_FILE),
        child_timeout_seconds=CHILD_LIMIT_SECONDS, total_limit_seconds=TOTAL_LIMIT_SECONDS,
        source_pins=SOURCE_PINS, installed_checkpoint_opened=False, model_generation=False,
        service_processes_touched=False, performance_qualified=False, supervisor_cuda_context_created=False,
        subprocess_exited=False, supervisor_environment=dict(python=sys.version, executable=sys.executable))
    try:
        receipt["source_hashes_before"] = hashes()
        if any(receipt["source_hashes_before"].get(name) != value for name, value in SOURCE_PINS.items()):
            raise RuntimeError("frozen candidate/source/test hash mismatch")
        scratch = ROOT / "runtime/verification"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="qin-pipelined-tests-", dir=scratch) as directory:
            temporary = Path(directory)
            report = temporary / "pytest.xml"
            selection = ["-q", "-ra", *EXPECTED_BY_FILE, "--junitxml="+str(report),
                         "--basetemp="+str(temporary / "fixtures")]
            child_code = (
                "import json,sys,torch; import pytest; "
                "available=torch.cuda.is_available(); "
                "print('QIN_VERIFICATION_ENV '+json.dumps(dict(python=sys.version,executable=sys.executable,"
                "torch=str(torch.__version__),cuda_runtime=torch.version.cuda,cuda_available=available)),flush=True); "
                "assert available, 'physical CUDA is required for this gate'; "
                "torch.set_num_threads(4); sys.exit(pytest.main("+repr(selection)+"))")
            command = [sys.executable, "-u", "-c", child_code]
            environment = os.environ.copy()
            environment["PYTHONDONTWRITEBYTECODE"] = "1"
            receipt.update(command=command, cwd=str(ROOT), environment_overrides={"PYTHONDONTWRITEBYTECODE": "1"})
            try:
                completed = subprocess.run(command, cwd=ROOT, env=environment,
                    stdin=subprocess.DEVNULL, capture_output=True, text=True,
                    encoding="utf-8", errors="replace", timeout=CHILD_LIMIT_SECONDS)
                receipt["subprocess_exited"] = True
                receipt["pytest"] = dict(exit_code=completed.returncode, timed_out=False,
                    stdout=text(completed.stdout), stderr=text(completed.stderr))
            except subprocess.TimeoutExpired as exc:
                receipt["subprocess_exited"] = True  # run() kills and reaps its own child.
                receipt["pytest"] = dict(exit_code=None, timed_out=True,
                    stdout=text(exc.stdout), stderr=text(exc.stderr))
                raise
            for line in completed.stdout.splitlines():
                if line.startswith("QIN_VERIFICATION_ENV "):
                    receipt["test_environment"] = json.loads(line.split(" ", 1)[1])
                    break
            if not report.is_file() or report.stat().st_size > 1 << 20:
                raise RuntimeError("missing or oversized pytest XML report")
            xml_text = report.read_text(encoding="utf-8")
            receipt["pytest"]["junit_xml"] = xml_text
            receipt["pytest"]["acceptance"] = acceptance(xml_text, completed.returncode)
            receipt["passed"] = (receipt["pytest"]["acceptance"]["passed"]
                and receipt.get("test_environment", {}).get("cuda_available") is True)
            receipt["native_legacy_cuda_cases_passed"] = receipt["passed"]
    except Exception as exc:
        failure = exc
        receipt["failure"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=8))
    finally:
        try:
            receipt["source_hashes_after"] = hashes()
            receipt["source_unchanged"] = receipt.get("source_hashes_before") == receipt["source_hashes_after"]
            receipt["temporary_fixtures_removed"] = temporary is None or not temporary.exists()
        except Exception as exc:
            failure = failure or exc
            receipt["final_verification_error"] = str(exc)
        receipt["elapsed_seconds"] = time.perf_counter()-started
        receipt["overall_deadline_met"] = receipt["elapsed_seconds"] <= TOTAL_LIMIT_SECONDS
        receipt["passed"] &= failure is None and all(receipt.get(key) is True for key in
            ("source_unchanged", "temporary_fixtures_removed", "subprocess_exited", "overall_deadline_met"))
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, allow_nan=False)
        print("RESULT "+str(output), flush=True)
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
