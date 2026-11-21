"""Bounded CPU timing of unchanged full-output MPOs; no fitting or model run.

Uses fixed synthetic batch-four inputs and already prepared routing features.
The exact original, group-four, and group-eight schedules share one student.
The owner must retain its 120-second external process limit. This supervisor
also kills and waits for its fixed child after 105 seconds; child work checks
stop after 90 seconds. No checkpoint, real replay, server, or CUDA is touched.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
WORK_SECONDS, CHILD_SECONDS, RSS_LIMIT = 90., 105., 512 << 20
MARKER = "QIN_GROUPED_MEASUREMENT "
MODES = ("original", "group4", "group8")
EXPECTED = {
    "benchmarks/ffn_grouped_contraction.py": "beedee50b6ac2b8d83dafcc02c8ee80c2cad54e6ea48e62fe2609ac707a95b2e",
    "benchmarks/ffn_output_local_student.py": "55c7a25ac09bbbb34c6bbc18fca09868a5fc848e2fcb5892054029e1df9f23e6",
    "benchmarks/distill_ffn_up_replay_20261121.py": "58a262921fe906ded91e0e98b621aa5824ccf41e688d32e8655e145f545bdbbd",
    "qin/rectangular_subbit.py": "3dd7904c5a4cd2f8f85560374b8548e5961dc481a2c941b16776523900b7fe77",
    "qin/subbit.py": "27e3dacbab4bd7e9192e12711735a904671343de8b18328a09f8cf10a293aa77",
    "tests/test_ffn_grouped_contract.py": "aa5f7f832a2a5f086dec639e47a9e0950555b1b1ecd308f95a63d3a1d69a138c",
    "tests/test_ffn_grouped_numerics.py": "125cafa4f5ea315952f3327d582818b31cc545e54838975dd887904dc6785cc0",
}


def source_hashes():
    paths = {ROOT / name for name in EXPECTED} | set((ROOT / "qin").glob("*.py"))
    paths.add(Path(__file__).resolve())
    return {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)}


def validate_sources(observed):
    for name, expected in EXPECTED.items():
        if observed.get(name) != expected:
            raise ValueError("frozen benchmark dependency differs: " + name)


def tensor_digest(value):
    return hashlib.sha256(value.detach().contiguous().numpy().tobytes()).hexdigest()


def parameter_digest(student):
    digest = hashlib.sha256()
    for name, value in student.named_parameters():
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def worker():
    receipt = dict(schema="qin.grouped_ffn_execution_measurement.v1", passed=False,
        started_utc=datetime.now(timezone.utc).isoformat(), work_limit_seconds=WORK_SECONDS,
        real_replay_loaded=False, pretrained_checkpoint_loaded=False,
        optimizer_updates=0, training_performed=False, model_generation=False,
        production_enabled=False, quality_qualified=False, speed_qualified=False,
        selected_group_size=None, repeatable_speedup_established=False,
        cases=[], reference=None)
    started, failure, torch, student, monitor = time.perf_counter(), None, None, None, None
    def phase(stage, **extra):
        receipt["last_stage"] = stage
        print("PHASE " + json.dumps(dict(stage=stage,
            elapsed_seconds=time.perf_counter()-started, **extra)), flush=True)
    try:
        receipt["source_sha256_before"] = source_hashes()
        validate_sources(receipt["source_sha256_before"])
        phase("imports")
        import psutil
        import torch
        from ffn_output_local_student import EXPECTED_SCALARS, backward_full_output, make_student
        import ffn_grouped_contraction as grouped
        if torch.cuda.is_initialized():
            raise RuntimeError("CPU benchmark refuses an initialized CUDA context")
        torch.set_num_threads(4)
        process = psutil.Process()
        rss_start = process.memory_info().rss
        work_started = time.perf_counter()
        monitor = dict(calls=0, sampled_peak_rss_bytes=rss_start,
                       rss_baseline_bytes=rss_start, max_process_lifetime_peak_rss_bytes=rss_start)
        def check(stage):
            # Same checks as the original fit, including their per-call cost.
            if torch.cuda.is_initialized():
                raise RuntimeError("CPU benchmark observed CUDA initialization")
            info = process.memory_info()
            monitor["calls"] += 1
            monitor["sampled_peak_rss_bytes"] = max(monitor["sampled_peak_rss_bytes"], info.rss)
            lifetime_peak = getattr(info, "peak_wset", info.rss)
            monitor["max_process_lifetime_peak_rss_bytes"] = max(
                monitor["max_process_lifetime_peak_rss_bytes"], lifetime_peak)
            if info.rss-rss_start > RSS_LIMIT:
                raise MemoryError("sampled CPU RSS growth exceeds 512 MiB: " + stage)
            if time.perf_counter()-work_started >= WORK_SECONDS:
                raise TimeoutError("90-second cooperative work deadline: " + stage)
        receipt["environment"] = dict(python=sys.version, torch=str(torch.__version__),
            threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
            cpu_count=psutil.cpu_count(logical=True), cuda_initialized_before=False,
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
        phase("construct_fixed_student")
        student = make_student(20261121)
        with torch.no_grad():
            student.head.copy_(torch.linspace(-.3, .4, 28).reshape(2, 14))
            student.biases.copy_(torch.tensor([.17, -.23]))
        generator = torch.Generator(device="cpu").manual_seed(753)
        x = torch.randn(4, 5120, generator=generator, dtype=torch.float32)
        features = torch.randn(4, 14, generator=generator, dtype=torch.float32)
        targets = .2*torch.randn(4, 17408, generator=generator, dtype=torch.float32)
        scale = .7
        named = tuple(student.named_parameters())
        if len(named) != 1498 or sum(value.numel() for _, value in named) != EXPECTED_SCALARS:
            raise RuntimeError("full student parameter accounting differs")
        receipt["fixture"] = dict(student_seed=20261121, input_seed=753, batch=4,
            input_shape=[4, 5120], output_shape=[4, 17408], parameters=EXPECTED_SCALARS,
            parameter_tensors=len(named), scalar_dtype="float32", scale=scale,
            inputs_sha256=tensor_digest(x), features_sha256=tensor_digest(features),
            targets_sha256=tensor_digest(targets), unequal_fixed_router=True,
            feature_preparation_timed=False,
            routing_scope="prepared synthetic14features; learned FP32 router and mixing are timed")
        receipt["parameter_sha256_before"] = parameter_digest(student)
        initial_rng = torch.random.get_rng_state().clone()
        receipt["workspace"] = {mode: grouped.workspace_record(student.layout, batch=4,
            group_size=size) for mode, size in (("group4", 4), ("group8", 8))}
        reference_output, reference_grads, reference_loss = None, None, None

        def forward(mode):
            check("evaluate full target batch")
            if mode == "original":
                with torch.inference_mode():
                    return student(x, features)
            return grouped.predict_grouped(student, x, features,
                group_size=int(mode[-1]), check=check)

        def backward(mode):
            # Include zero_grad: the original trainer does this before every
            # minibatch. No optimizer step or changed parameter value follows.
            student.zero_grad(set_to_none=True)
            if mode == "original":
                return backward_full_output(student, x, features, targets, scale, check)
            return grouped.backward_grouped_full_output(student, x, features,
                targets, scale, group_size=int(mode[-1]), check=check)

        def one(mode, iteration, measured):
            nonlocal reference_output, reference_grads, reference_loss
            check("before timing case")
            phase("case", mode=mode, iteration=iteration, measured=measured)
            calls_before = monitor["calls"]
            rss_before = process.memory_info().rss
            begin = time.perf_counter()
            output = forward(mode)
            forward_seconds = time.perf_counter()-begin
            forward_calls = monitor["calls"]-calls_before
            calls_before = monitor["calls"]
            begin = time.perf_counter()
            loss = backward(mode)
            backward_seconds = time.perf_counter()-begin
            backward_calls = monitor["calls"]-calls_before
            rss_after = process.memory_info().rss
            # Equivalence and hashing stay outside both timed regions.
            grads = []
            for index, (name, parameter) in enumerate(named):
                if index % 64 == 0:
                    check("verify all parameter gradients")
                if parameter.grad is None:
                    raise RuntimeError("missing parameter gradient: " + name)
                grads.append(parameter.grad.detach().reshape(-1))
            gradient = torch.cat(grads)
            if not bool(torch.isfinite(output).all()) or not bool(torch.isfinite(gradient).all()):
                raise ValueError("nonfinite output or gradient")
            if reference_output is None:
                if mode != "original" or measured:
                    raise RuntimeError("original warmup must establish numerical reference")
                reference_output = output.clone()
                reference_grads = gradient.clone()
                reference_loss = loss
                receipt["reference"] = dict(output_sha256=tensor_digest(output),
                    gradients_sha256=tensor_digest(gradient), loss=loss)
            output_difference = output.double()-reference_output.double()
            gradient_difference = gradient.double()-reference_grads.double()
            gradient_norm = float(reference_grads.double().norm())
            if not math.isfinite(gradient_norm) or gradient_norm <= 0:
                raise ValueError("nonzero finite reference gradient required")
            relative_gradient_error = float(gradient_difference.norm())/gradient_norm
            numerical = dict(output_close=bool(torch.allclose(output, reference_output, atol=3e-6, rtol=3e-5)),
                gradients_close=bool(torch.allclose(gradient, reference_grads, atol=2e-7, rtol=3e-4)),
                full_gradient_relative_l2=relative_gradient_error,
                gradient_relative_gate=relative_gradient_error <= 3e-5,
                max_output_absolute_error=float(output_difference.abs().max()),
                max_gradient_absolute_error=float(gradient_difference.abs().max()),
                loss_absolute_error=abs(loss-reference_loss),
                loss_close=math.isclose(loss, reference_loss, rel_tol=3e-5, abs_tol=1e-6),
                covered_parameter_tensors=len(grads), covered_gradient_scalars=gradient.numel())
            passed = all(numerical[key] for key in (
                "output_close", "gradients_close", "gradient_relative_gate", "loss_close"))
            record = dict(mode=mode, iteration=iteration, measured=measured,
                forward_seconds=forward_seconds, full_backward_seconds=backward_seconds,
                timing_includes_checks=True, backward_includes_zero_grad=True,
                optimizer_step_included=False, forward_check_calls=forward_calls,
                backward_check_calls=backward_calls, rss_before_bytes=rss_before,
                rss_after_bytes=rss_after, numerical=numerical, passed=passed)
            receipt["cases"].append(record)
            print("CASE " + json.dumps(record), flush=True)
            if not passed:
                raise RuntimeError("grouped numerical comparison failed: " + mode)
            del grads, gradient, output, output_difference, gradient_difference
            check("after numerical comparison")

        for mode in MODES:
            one(mode, 0, False)
        for repetition in range(3):
            order = MODES[repetition:]+MODES[:repetition]
            for mode in order:
                one(mode, repetition+1, True)
        receipt["timing_summary"] = {}
        for mode in MODES:
            rows = [row for row in receipt["cases"] if row["mode"] == mode and row["measured"]]
            receipt["timing_summary"][mode] = dict(
                forward_samples_seconds=[row["forward_seconds"] for row in rows],
                backward_samples_seconds=[row["full_backward_seconds"] for row in rows],
                median_forward_seconds=statistics.median(row["forward_seconds"] for row in rows),
                median_full_backward_seconds=statistics.median(row["full_backward_seconds"] for row in rows))
        baseline = receipt["timing_summary"]["original"]
        for mode in ("group4", "group8"):
            row = receipt["timing_summary"][mode]
            row["median_forward_speedup_vs_original"] = baseline["median_forward_seconds"]/row["median_forward_seconds"]
            row["median_backward_speedup_vs_original"] = baseline["median_full_backward_seconds"]/row["median_full_backward_seconds"]
        receipt["parameter_sha256_after"] = parameter_digest(student)
        receipt["parameters_unchanged"] = receipt["parameter_sha256_before"] == receipt["parameter_sha256_after"]
        receipt["rng_unchanged"] = bool(torch.equal(initial_rng, torch.random.get_rng_state()))
        receipt["passed"] = (len(receipt["cases"]) == 12
            and all(row["passed"] for row in receipt["cases"])
            and receipt["parameters_unchanged"] and receipt["rng_unchanged"])
        check("measurement complete")
        receipt["active_work_seconds"] = time.perf_counter()-work_started
    except BaseException as exc:
        failure = exc
        receipt["failure"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=8))
    finally:
        if student is not None:
            student.zero_grad(set_to_none=True)
        receipt["memory_observations"] = monitor
        receipt["memory_observation_scope"] = "callback-sampled RSS and process-lifetime peak where exposed; not allocation-exact per-case peaks"
        receipt["elapsed_seconds"] = time.perf_counter()-started
        receipt["cuda_initialized_after"] = bool(torch is not None and torch.cuda.is_initialized())
        try:
            receipt["source_sha256_after"] = source_hashes()
            receipt["source_unchanged"] = receipt.get("source_sha256_before") == receipt["source_sha256_after"]
        except Exception as exc:
            receipt["final_identity_error"] = str(exc)
            failure = failure or exc
        receipt["passed"] &= failure is None and not receipt["cuda_initialized_after"] and receipt.get("source_unchanged", False)
        print(MARKER + json.dumps(receipt, allow_nan=False), flush=True)
    return 0 if receipt["passed"] else 1


def decoded(value):
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else (value or "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output")
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker()
    if Path(args.output).name != args.output or not args.output.endswith(".json") or len(args.output) > 120:
        raise ValueError("a new bounded JSON receipt basename is required")
    output = ROOT / "benchmarks/results" / args.output
    if output.exists():
        raise FileExistsError("preserve previous benchmark receipt")
    started = time.perf_counter()
    receipt = dict(schema="qin.grouped_ffn_execution_supervisor.v1", passed=False,
        started_utc=datetime.now(timezone.utc).isoformat(), child_limit_seconds=CHILD_SECONDS,
        external_limit_seconds_required=120, worker_work_limit_seconds=WORK_SECONDS,
        service_processes_touched=False, pretrained_checkpoint_loaded=False,
        real_replay_loaded=False, training_performed=False, production_enabled=False)
    environment = os.environ.copy()
    overrides = dict(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                     PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    environment.update(overrides)
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker"]
    receipt.update(command=command, child_environment_overrides=overrides)
    try:
        run = subprocess.run(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=CHILD_SECONDS)
        receipt["child"] = dict(return_code=run.returncode, timed_out=False,
            stdout=run.stdout[-131072:], stderr=run.stderr[-131072:],
            output_truncated=len(run.stdout) > 131072 or len(run.stderr) > 131072,
            exited=True)
        records = [line[len(MARKER):] for line in run.stdout.splitlines() if line.startswith(MARKER)]
        if len(records) != 1:
            raise RuntimeError("expected exactly one structured worker result")
        receipt["measurement"] = json.loads(records[0])
        receipt["passed"] = run.returncode == 0 and receipt["measurement"].get("passed") is True
    except subprocess.TimeoutExpired as exc:
        # subprocess.run kills and waits for the fixed child before raising.
        receipt["child"] = dict(return_code=None, timed_out=True, exited=True,
            stdout=decoded(exc.stdout)[-131072:], stderr=decoded(exc.stderr)[-131072:])
        receipt["failure"] = dict(type=type(exc).__name__, message=str(exc))
    except BaseException as exc:
        receipt["failure"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=6))
    finally:
        receipt["elapsed_seconds"] = time.perf_counter()-started
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, allow_nan=False)
        print("RESULT " + json.dumps(dict(output=str(output), passed=receipt["passed"],
            elapsed_seconds=receipt["elapsed_seconds"])), flush=True)
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
