"""One bounded offline full-FFN control; no production loader or model run.

Complete controls resume by immutable reuse. Graceful job deadlines preserve
the optimizer and pre-minibatch RNG state. An unclosed running checkpoint is
retained and marked failed, never silently granted another time allowance.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
from qin.activation_replay import file_digest, store_lock, value_digest
from qin.learned_projection import MODES, routing_features
from ffn_output_local_student import EXPECTED_SCALARS, backward_full_output, layout_record, make_student

STEPS, BATCH, CONTROL_SECONDS, SEED = 200, 4, 300., 20261121
RSS_GROWTH_LIMIT = 512 << 20
TERMINAL = ("completed", "budget_exhausted", "failed")


class PauseTraining(RuntimeError):
    pass


def recipe():
    return dict(schema="qin.full_ffn_replay_training.v1", tensor="blk.63.ffn_up.weight",
        layout=layout_record(), controls=list(MODES), steps=STEPS, batch=BATCH,
        control_seconds=CONTROL_SECONDS, seed=SEED, cpu_threads=4,
        budget_basis="cumulative active control work; checkpoint reads and final checkpoint/receipt persistence are outside the allowance",
        optimizer="Adam", learning_rate=.01, betas=[.9, .999], epsilon=1e-8,
        gradient_norm_clip=1., validation_interval=10, selection="validation_normalized_mse_only",
        split_unit="predeclared document identity; all16train,4validation,4heldout documents required",
        replay_scope="at most first32 raw tokens per document; no claim about longer contexts or other prompts",
        limits=dict(max_relative_error=.02, max_absolute_error=.02),
        objective="full17408-output summed squared error divided by all minibatch coordinates and training target mean square",
        heldout_role="decoded only after all200steps and validation selection",
        production_loader_available=False, model_qualification=False)


def heldout_gate(measured, parameter_bytes):
    """Both full-vector relative error and every-coordinate absolute cap apply."""
    names = ("max_relative_error", "max_absolute_error")
    return (type(parameter_bytes) is int and parameter_bytes > 0
        and 50_135_040 >= 1.1*parameter_bytes
        and all(type(measured.get(name)) in (int, float)
                and math.isfinite(measured[name]) and 0 <= measured[name] <= .02
                for name in names))


def training_code_hashes():
    names = ("distill_ffn_up_replay_20261121.py", "ffn_output_local_student.py",
             "ffn_replay_training_store.py", "distill_learned_projection.py")
    return {"benchmarks/"+name: file_digest(ROOT / "benchmarks" / name) for name in names}


def feature_tensor(values, mode, check):
    import torch
    rows = []
    for row in values:
        check("prepare routing features")
        rows.append(routing_features(row.tolist(), mode))
    return torch.tensor(rows, dtype=torch.float32, device="cpu")


def predict(student, inputs, features, check):
    import torch
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(inputs), BATCH):
            check("evaluate full target batch")
            outputs.append(student(inputs[start:start+BATCH], features[start:start+BATCH]))
    return torch.cat(outputs)


def snapshot(student, optimizer, generator, best, step):
    import numpy as np
    arrays = {"rng_state": generator.get_state().numpy().copy()}
    for name, parameter in student.named_parameters():
        arrays["model__"+name] = parameter.detach().numpy().copy()
        if step:
            state = optimizer.state[parameter]
            if int(state["step"]) != step:
                raise RuntimeError("optimizer step differs across full-target parameters")
            arrays["adam_m__"+name] = state["exp_avg"].numpy().copy()
            arrays["adam_v__"+name] = state["exp_avg_sq"].numpy().copy()
        if best is not None:
            arrays["best__"+name] = np.array(best[name], dtype=np.float32, copy=True)
    return arrays


def restore(student, optimizer, generator, metadata, arrays):
    import numpy as np
    import torch
    step = metadata["step"]
    parameters = dict(student.named_parameters())
    prefixes = ["model__"] + (["adam_m__", "adam_v__"] if step else [])
    if metadata.get("best_at_step", 0):
        prefixes.append("best__")
    expected = {prefix+name for prefix in prefixes for name in parameters} | {"rng_state"}
    if set(arrays) != expected or arrays["rng_state"].dtype != np.uint8:
        raise ValueError("checkpoint parameter/RNG coverage differs")
    best = {} if "best__" in prefixes else None
    with torch.no_grad():
        for name, parameter in parameters.items():
            for prefix in prefixes:
                value = arrays[prefix+name]
                if value.dtype != np.float32 or value.shape != tuple(parameter.shape) or not np.isfinite(value).all():
                    raise ValueError("invalid checkpoint parameter tensor")
            parameter.copy_(torch.from_numpy(arrays["model__"+name]))
            if step:
                if np.any(arrays["adam_v__"+name] < 0):
                    raise ValueError("invalid Adam second moment")
                optimizer.state[parameter] = dict(step=torch.tensor(float(step), device="cpu"),
                    exp_avg=torch.from_numpy(arrays["adam_m__"+name].copy()),
                    exp_avg_sq=torch.from_numpy(arrays["adam_v__"+name].copy()))
            if best is not None:
                best[name] = arrays["best__"+name].copy()
    generator.set_state(torch.from_numpy(arrays["rng_state"].copy()))
    return best


def candidate_digest(best, mode, data_identity):
    digest = hashlib.sha256()
    digest.update(value_digest(dict(mode=mode, layout=layout_record(), data=data_identity)).encode())
    for name in sorted(best):
        value = best[name]
        digest.update(name.encode()); digest.update(value_digest(list(value.shape)).encode())
        digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def run_control(data, store, mode, job_deadline, phase, process, rss_start, *, expected_code):
    prior = store.read(mode)
    if prior is not None and prior[0]["status"] in TERMINAL:
        return dict(reused_terminal=True, control=mode, metadata=prior[0])
    if prior is not None and prior[0]["status"] == "running":
        metadata, arrays = prior
        metadata = dict(metadata, status="failed", interruption="unclosed prior running checkpoint; no automatic retry",
                        activation_gate_passed=False, model_gate_passed=False)
        store.write(mode, metadata, arrays)
        return dict(reused_terminal=False, control=mode, metadata=metadata)
    previous_spent = 0. if prior is None else float(prior[0]["spent_seconds"])
    if previous_spent >= CONTROL_SECONDS:
        metadata = dict(prior[0], status="budget_exhausted", training_completed=False,
                        activation_gate_passed=False, model_gate_passed=False,
                        reason="cumulative control allowance already exhausted")
        store.write(mode, metadata, prior[1])
        return dict(reused_terminal=False, control=mode, metadata=metadata)
    import torch
    from distill_learned_projection import errors
    active_started = time.perf_counter()
    def spent():
        return previous_spent + time.perf_counter()-active_started
    def check(stage):
        if torch.cuda.is_initialized():
            raise RuntimeError("offline CPU training refuses an initialized CUDA context")
        if process.memory_info().rss-rss_start > RSS_GROWTH_LIMIT:
            raise MemoryError("CPU training RSS growth exceeds512MiB")
        if spent() >= CONTROL_SECONDS:
            raise PauseTraining("control budget exhausted: "+stage)
        if time.perf_counter() >= job_deadline:
            raise PauseTraining("graceful job deadline: "+stage)
    student = make_student(SEED)
    if student.layout != layout_record() or student.layout["stored_scalars"] != EXPECTED_SCALARS:
        raise RuntimeError("full-target recipe/layout differs")
    optimizer = torch.optim.Adam(student.parameters(), lr=.01, betas=(.9, .999), eps=1e-8, foreach=False)
    generator = torch.Generator(device="cpu").manual_seed(SEED+1)
    metadata = dict(control=mode, status="running", step=0, spent_seconds=0., best_at_step=0,
        best_validation_score=None, validation_history=[], last_validated_step=0,
        activation_gate_passed=False, model_gate_passed=False, learned_replacement_admitted=False,
        model_generation=False, heldout_values_decoded=False, trained_language_capacity_verified=False)
    best = None
    if prior is not None:
        metadata = dict(prior[0], status="running")
        best = restore(student, optimizer, generator, metadata, prior[1])
    # An initial valid state makes unexpected failures preservable without
    # serializing nonfinite or partly updated optimizer state.
    metadata["spent_seconds"] = spent()
    store.write(mode, metadata, snapshot(student, optimizer, generator, best, metadata["step"]))
    batch_rng_before = None
    try:
        check("before replay loading")
        train_x, train_y, train_ids = data.load_split("train")
        val_x, val_y, val_ids = data.load_split("validation")
        x, y = torch.from_numpy(train_x), torch.from_numpy(train_y)
        vx, vy = torch.from_numpy(val_x), torch.from_numpy(val_y)
        if not 256 <= len(x) <= 512 or not 64 <= len(vx) <= 128:
            raise ValueError("full-corpus calibration counts are insufficient or exceed recipe bounds")
        features = feature_tensor(train_x, mode, check)
        vfeatures = feature_tensor(val_x, mode, check)
        scale = float(y.square().mean().clamp_min(1e-12))
        metadata.update(train_samples=len(x), validation_samples=len(vx),
            train_sample_ids_sha256=value_digest(train_ids), validation_sample_ids_sha256=value_digest(val_ids))
        while True:
            step = metadata["step"]
            if step and step % 10 == 0 and metadata["last_validated_step"] < step:
                phase("validation", control=mode, step=step)
                score = errors(predict(student, vx, vfeatures, check), vy)
                check("after validation")
                metadata["last_validated_step"] = step
                metadata["validation_history"].append(dict(step=step, errors=score))
                if metadata["best_validation_score"] is None or score["normalized_mse"] < metadata["best_validation_score"]:
                    best = {name: value.detach().numpy().copy() for name, value in student.named_parameters()}
                    metadata.update(best_validation_score=score["normalized_mse"], best_at_step=step,
                        best_validation_errors=score, candidate_sha256=candidate_digest(best, mode, data.identity))
                metadata["spent_seconds"] = spent()
                store.write(mode, metadata, snapshot(student, optimizer, generator, best, step))
            if step == STEPS:
                break
            check("before minibatch")
            batch_rng_before = generator.get_state().clone()
            indices = torch.randint(len(x), (BATCH,), generator=generator)
            optimizer.zero_grad(set_to_none=True)
            batch_loss = backward_full_output(student, x[indices], features[indices], y[indices], scale, check)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1., error_if_nonfinite=True)
            check("before optimizer step")
            optimizer.step()
            metadata["step"] += 1
            metadata["last_minibatch_training_normalized_mse"] = batch_loss
            batch_rng_before = None
            if not all(bool(torch.isfinite(parameter).all()) for parameter in student.parameters()):
                raise ValueError("nonfinite trained parameter")
        if best is None:
            raise RuntimeError("completed training has no validation-selected candidate")
        check("before final heldout loading")
        phase("heldout_final", control=mode, selected_step=metadata["best_at_step"])
        held_x, held_y, held_ids = data.load_split("heldout")
        metadata["heldout_values_decoded"] = True
        if not 64 <= len(held_x) <= 128:
            raise ValueError("heldout count differs from fixed full-corpus bounds")
        hfeatures = feature_tensor(held_x, mode, check)
        last = {name: parameter.detach().numpy().copy() for name, parameter in student.named_parameters()}
        try:
            with torch.no_grad():
                for name, parameter in student.named_parameters():
                    parameter.copy_(torch.from_numpy(best[name]))
            heldout = errors(predict(student, torch.from_numpy(held_x), hfeatures, check), torch.from_numpy(held_y))
        finally:
            with torch.no_grad():
                for name, parameter in student.named_parameters():
                    parameter.copy_(torch.from_numpy(last[name]))
        check("after heldout evaluation")
        data.verify_unchanged()
        if training_code_hashes() != expected_code:
            raise RuntimeError("training code changed before terminal qualification")
        check("after final data/source verification")
        storage_ok = 50_135_040 >= 1.1*layout_record()["stored_parameter_bytes"]
        metadata.update(status="completed", training_completed=True, heldout=heldout,
            heldout_samples=len(held_x), heldout_sample_ids_sha256=value_digest(held_ids),
            fidelity_metrics=dict(relative="L2 error of each complete17408-output vector divided by its full target L2 norm",
                                  absolute="maximum absolute error over every coordinate of every heldout vector"),
            activation_gate_passed=heldout_gate(heldout, layout_record()["stored_parameter_bytes"]),
            storage_gate_passed=storage_ok, source_data_unchanged=True, spent_seconds=spent())
        store.write(mode, metadata, snapshot(student, optimizer, generator, best, STEPS))
        return dict(reused_terminal=False, control=mode, metadata=metadata)
    except PauseTraining as exc:
        if batch_rng_before is not None:
            generator.set_state(batch_rng_before)
        optimizer.zero_grad(set_to_none=True)
        metadata.update(status="budget_exhausted" if spent() >= CONTROL_SECONDS else "paused",
            spent_seconds=spent(), reason=str(exc), training_completed=False, activation_gate_passed=False)
        store.write(mode, metadata, snapshot(student, optimizer, generator, best, metadata["step"]))
        return dict(reused_terminal=False, control=mode, metadata=metadata)
    except BaseException as exc:
        valid_metadata, valid_arrays = store.read(mode)
        valid_metadata = dict(valid_metadata, status="failed", spent_seconds=spent(),
            activation_gate_passed=False, training_completed=False,
            failure=dict(type=type(exc).__name__, message=str(exc)))
        store.write(mode, valid_metadata, valid_arrays)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--control", choices=MODES, default="full_phase")
    parser.add_argument("--max-seconds", type=int, default=330)
    args = parser.parse_args()
    if (any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value) for value in (args.dataset, args.run))
            or Path(args.output).name != args.output or not args.output.endswith(".json")
            or not 30 <= args.max_seconds <= 330):
        raise ValueError("bounded training basenames and30..330-second job limit required")
    output = ROOT / "benchmarks/results" / args.output
    if output.exists():
        raise FileExistsError("preserve previous training job receipt")
    import numpy as np
    import psutil
    import torch
    from ffn_replay_training_store import ControlStore, ReplayDataset
    started, failure = time.perf_counter(), None
    process = psutil.Process(); rss_start = process.memory_info().rss
    receipt = dict(schema="qin.full_ffn_training_job.v1", started_utc=datetime.now(timezone.utc).isoformat(),
        control=args.control, completed=False, device="cpu", cuda_initialized=False,
        model_generation=False, model_gate_passed=False, learned_replacement_admitted=False,
        quality_qualified=False, speed_qualified=False, coherent_advantage_established=False,
        recipe=recipe(), job_limit_seconds=args.max_seconds,
        deadline_kind="cooperative at output-group/batch boundaries; owner process timeout remains required")
    def phase(stage, **extra):
        receipt["last_stage"] = stage
        print("PHASE "+json.dumps(dict(stage=stage, elapsed_seconds=time.perf_counter()-started, **extra)), flush=True)
    data = None
    try:
        if torch.cuda.is_initialized():
            raise RuntimeError("CPU-only training requires no initialized CUDA context")
        torch.set_num_threads(4)
        receipt["training_code_before"] = training_code_hashes()
        dataset_root = ROOT / "runtime/activation_replay" / args.dataset
        run_root = ROOT / "runtime/structured/full_ffn_training" / args.run
        with store_lock(run_root), store_lock(dataset_root):
            phase("verify_complete_replay")
            data = ReplayDataset(ROOT, dataset_root)
            run_identity = dict(data=data.identity, recipe=recipe(), training_code=receipt["training_code_before"],
                torch_version=str(torch.__version__), numpy_version=np.__version__, python_version=sys.version)
            store = ControlStore(run_root, run_identity)
            receipt["run_identity_sha256"] = value_digest(run_identity)
            receipt["data_identity"] = data.identity
            phase("control_start", control=args.control)
            receipt["control_result"] = run_control(data, store, args.control,
                started+args.max_seconds, phase, process, rss_start,
                expected_code=receipt["training_code_before"])
            receipt["completed"] = receipt["control_result"]["metadata"]["status"] == "completed"
    except BaseException as exc:
        failure = exc
        receipt["failure"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=8))
    finally:
        try:
            if data is not None:
                data.verify_unchanged()
                receipt["data_source_unchanged"] = True
            receipt["training_code_after"] = training_code_hashes()
            receipt["training_code_unchanged"] = receipt.get("training_code_before") == receipt["training_code_after"]
        except Exception as exc:
            receipt["final_verification_error"] = str(exc); failure = failure or exc
        receipt["elapsed_seconds"] = time.perf_counter()-started
        receipt["cuda_initialized"] = torch.cuda.is_initialized()
        receipt["rss_growth_bytes_final"] = process.memory_info().rss-rss_start
        receipt["completed"] &= failure is None and not receipt["cuda_initialized"] and all(
            receipt.get(key, False) for key in ("data_source_unchanged", "training_code_unchanged"))
        if not receipt["completed"] and "control_result" in receipt:
            metadata = receipt["control_result"]["metadata"]
            metadata.update(activation_gate_passed=False, model_gate_passed=False,
                            job_qualification_invalidated=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, allow_nan=False)
        print("RESULT "+str(output), flush=True)
    if failure:
        raise failure
    if receipt.get("control_result", {}).get("metadata", {}).get("status") == "paused":
        return 0  # Successful checkpointed pause is explicitly not completion.
    return 0 if receipt["completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
