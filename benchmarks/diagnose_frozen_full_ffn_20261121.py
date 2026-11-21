"""Read-only train/validation diagnosis of one fixed rejected FFN candidate.

No optimizer, new candidate, heldout value decoding, teacher weight decoding,
GPU context, production changes, or writable training-store helper is used.
Teacher-label oracles and the minimum-norm predictor are diagnostics only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback

# Set before NumPy/Torch imports in this dedicated offline process.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]

RECEIPT_NAME = "qin_grouped_ffn_full_phase_training_20261121_r1.json"
RECEIPT_SHA = "ac41d835c6f7cbc1ed6939c21d23da8deaddceb8644ed7338622169dcbaef12a"
RUN_SHA = "9491866ac4e773e7e5a7711da108d7ae94450b12c88fdac2a1f72519ef0cb239"
CANDIDATE_SHA = "456e95dee88bb589ec8f88c7c7fcab33415e277ddf669d78a6624f06f5452f01"
EXPECTED_TRAINING = {
    "benchmarks/distill_ffn_up_replay_20261121.py": "58a262921fe906ded91e0e98b621aa5824ccf41e688d32e8655e145f545bdbbd",
    "benchmarks/ffn_output_local_student.py": "55c7a25ac09bbbb34c6bbc18fca09868a5fc848e2fcb5892054029e1df9f23e6",
    "benchmarks/ffn_replay_training_store.py": "cb7de11cd09261b9f6afaf0e12b61eefd1ed0a4c001fdfc7641ea016f2bc9a2c",
    "benchmarks/distill_learned_projection.py": "e45a02276e28aae3accd8ff0a7d77cfaf4c9ba516824da21dd699ab3b6e0159f",
    "benchmarks/ffn_grouped_contraction.py": "beedee50b6ac2b8d83dafcc02c8ee80c2cad54e6ea48e62fe2609ac707a95b2e",
    "benchmarks/distill_grouped_ffn_replay_20261121.py": "0db564ba1c7a450d2f950c54911c0965f03e00c7e7be89b6d2ec0048f5c17fb0",
}
RSS_LIMIT = 512 << 20
RELATIVE_LIMIT = ABSOLUTE_LIMIT = .02


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def source_snapshot():
    names = set(EXPECTED_TRAINING)
    names.add("benchmarks/diagnose_frozen_full_ffn_20261121.py")
    names.update(path.relative_to(ROOT).as_posix() for path in (ROOT / "qin").rglob("*.py"))
    result = {}
    for name in sorted(names):
        path = ROOT / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("source is not a regular file: " + name)
        result[name] = digest(path)
    if any(result[name] != expected for name, expected in EXPECTED_TRAINING.items()):
        raise ValueError("frozen training source differs")
    return result


def tree_snapshot(root):
    """Read every training-store byte, including previous slots; never clean up."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("training run must be an existing regular directory")
    result, total = {}, 0
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("training run contains a symlink")
        if path.is_file():
            total += path.stat().st_size
            if total > 256 << 20 or len(result) >= 64:
                raise ValueError("training run exceeds its existing storage bound")
            result[path.relative_to(root).as_posix()] = digest(path)
    return result


def read_frozen_checkpoint(run_root, prior, data_identity):
    """Do not construct ControlStore: its path helpers delete pending files."""
    import numpy as np
    from qin.activation_replay import read_json, value_digest
    from ffn_replay_training_store import _metadata_checked, _npz_headers
    run = read_json(run_root / "run.json")
    identity = run.get("identity", {})
    if (run.get("schema") != "qin.ffn_replay_training_run.v1"
            or run.get("identity_sha256") != RUN_SHA or value_digest(identity) != RUN_SHA
            or identity.get("data") != data_identity or identity.get("recipe") != prior["recipe"]
            or identity.get("training_code") != EXPECTED_TRAINING):
        raise ValueError("immutable training identity differs")
    pointer = read_json(run_root / "full_phase/state.json")
    current = pointer.get("current", {})
    slot = current.get("slot")
    if (pointer.get("schema") != "qin.ffn_replay_checkpoint_pointer.v1"
            or pointer.get("control") != "full_phase" or pointer.get("run_sha256") != RUN_SHA
            or type(slot) is not int or slot not in (0, 1)
            or type(current.get("generation")) is not int
            or not 1 <= current["generation"] <= 1024):
        raise ValueError("committed checkpoint pointer differs")
    meta_path = run_root / "full_phase" / f"slot{slot}.json"
    array_path = meta_path.with_suffix(".npz")
    if digest(meta_path) != current.get("metadata_sha256"):
        raise ValueError("committed checkpoint metadata hash differs")
    record = read_json(meta_path)
    if (record.get("schema") != "qin.ffn_replay_checkpoint.v1"
            or record.get("control") != "full_phase" or record.get("run_sha256") != RUN_SHA
            or record.get("generation") != current["generation"]
            or record.get("arrays_sha256") != digest(array_path)
            or record.get("arrays_bytes") != array_path.stat().st_size):
        raise ValueError("committed checkpoint arrays/identity differ")
    metadata = _metadata_checked(record["metadata"])
    if (metadata != prior["control_result"]["metadata"] or metadata.get("status") != "completed"
            or metadata.get("step") != 200 or metadata.get("best_at_step") != 160
            or metadata.get("candidate_sha256") != CANDIDATE_SHA):
        raise ValueError("checkpoint is not the frozen validation-selected candidate")
    headers, payload = _npz_headers(array_path, checkpoint=True)
    if len(headers) != record.get("array_count") or payload != record.get("tensor_payload_bytes"):
        raise ValueError("checkpoint header accounting differs")
    # Decode only the selected bank/router tensors and sampler state, not Adam.
    with np.load(array_path, allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in headers
                  if name.startswith("best__") or name == "rng_state"}
    if digest(array_path) != record["arrays_sha256"]:
        raise ValueError("checkpoint changed while being read")
    return metadata, arrays, dict(pointer=pointer, metadata_sha256=digest(meta_path),
                                 arrays_sha256=record["arrays_sha256"], arrays_bytes=record["arrays_bytes"])


def _matrix(values):
    import numpy as np
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) < 1 or not np.isfinite(values).all():
        raise ValueError("finite nonempty two-dimensional values required")
    return values


class RowErrors:
    """Accumulate complete-vector errors across coordinate blocks in FP64."""
    def __init__(self, rows):
        import numpy as np
        self.sse = np.zeros(rows, dtype=np.float64)
        self.energy = np.zeros(rows, dtype=np.float64)
        self.maximum = np.zeros(rows, dtype=np.float64)
        self.coordinates = np.zeros(rows, dtype=np.int64)

    def add(self, prediction, truth, rows=slice(None)):
        import numpy as np
        prediction, truth = _matrix(prediction), _matrix(truth)
        if prediction.shape != truth.shape or len(self.sse[rows]) != len(truth):
            raise ValueError("metric dimensions differ")
        difference = prediction-truth
        self.sse[rows] += np.square(difference).sum(axis=1)
        self.energy[rows] += np.square(truth).sum(axis=1)
        self.maximum[rows] = np.maximum(self.maximum[rows], np.abs(difference).max(axis=1))
        self.coordinates[rows] += truth.shape[1]

    def summary(self, rows=slice(None)):
        import numpy as np
        sse, energy, maximum, coordinates = (value[rows] for value in
            (self.sse, self.energy, self.maximum, self.coordinates))
        if not len(sse):
            return dict(samples=0, errors=None)
        if np.any(coordinates <= 0):
            raise ValueError("metric row has no observed coordinates")
        relative = np.sqrt(sse)/np.maximum(np.sqrt(energy), 1e-12)
        return dict(samples=len(sse), max_relative_error=float(relative.max()),
            mean_relative_error=float(relative.mean()), max_absolute_error=float(maximum.max()),
            normalized_mse=float(sse.sum()/max(float(energy.sum()), 1e-12*int(coordinates.sum()))),
            samples_passing_both_caps=int(np.count_nonzero(
                (relative <= RELATIVE_LIMIT) & (maximum <= ABSOLUTE_LIMIT))))


def convex_oracle(first, second, truth, *, relative=.02, absolute=.02):
    """Exact one-alpha convex L2 oracle and joint-cap feasibility, in FP64.

    The oracle's L2 value is a lower bound for THESE frozen bank outputs only.
    Its absolute error is not the minimum possible absolute error. Joint
    feasibility therefore intersects coordinate intervals and the L2 ball.
    Floating-point boundary conflicts within64*FP64eps times their scale are
    undetermined. This guard never relaxes either cap for a feasible witness.
    """
    import numpy as np
    first, second, truth = _matrix(first), _matrix(second), _matrix(truth)
    if first.shape != second.shape or truth.shape != first.shape:
        raise ValueError("oracle shapes differ")
    if any(not math.isfinite(value) or value < 0 for value in (relative, absolute)):
        raise ValueError("oracle limits must be finite and nonnegative")
    direction, offset = first-second, truth-second
    a = np.square(direction).sum(axis=1)
    b = (direction*offset).sum(axis=1)
    center = np.divide(b, a, out=np.full_like(b, .5), where=a > 0)
    alpha = np.clip(center, 0, 1)
    prediction = second+alpha[:, None]*direction
    records = []
    guard = 64*np.finfo(np.float64).eps
    for index in range(len(first)):
        d, wanted = direction[index], offset[index]
        nonzero = d != 0
        lo, hi, clear_empty, uncertain = 0., 1., False, False
        constant_error = np.abs(wanted[~nonzero])
        constant_margin = guard*np.maximum(np.maximum(constant_error, absolute), 1e-300)
        clear_empty |= bool(np.any(constant_error-absolute > constant_margin))
        uncertain |= bool(np.any((constant_error > absolute) & (constant_error-absolute <= constant_margin)))
        if np.any(nonzero):
            bounds0 = (wanted[nonzero]-absolute)/d[nonzero]
            bounds1 = (wanted[nonzero]+absolute)/d[nonzero]
            lo = max(lo, float(np.minimum(bounds0, bounds1).max()))
            hi = min(hi, float(np.maximum(bounds0, bounds1).min()))
        if lo > hi:
            if lo-hi > guard*max(abs(lo), abs(hi), 1.):
                clear_empty = True
            else:
                uncertain = True
        allowed = (relative*max(float(np.linalg.norm(truth[index])), 1e-12))**2
        relative_uncertain = False
        if a[index] == 0:
            error = float(np.square(wanted).sum())
            margin = guard*max(error, allowed, 1e-300)
            clear_empty |= error-allowed > margin
            uncertain |= 0 < error-allowed <= margin
        else:
            # Direct residual at the unconstrained center avoids C-B²/A cancellation.
            minimum = float(np.square(center[index]*d-wanted).sum())
            slack = allowed-minimum
            margin = guard*max(allowed, minimum, float(np.square(wanted).sum()), float(a[index]), 1e-300)
            if slack < -margin:
                clear_empty = True
            else:
                relative_uncertain = slack < 0
                uncertain |= relative_uncertain
                radius = math.sqrt(max(slack, 0.)/float(a[index]))
                lo, hi = max(lo, float(center[index])-radius), min(hi, float(center[index])+radius)
        if lo > hi:
            if not relative_uncertain and lo-hi > guard*max(abs(lo), abs(hi), 1.):
                clear_empty = True
            else:
                uncertain = True
        witness, verified = None, False
        if not clear_empty and lo <= hi:
            witness = lo+(hi-lo)/2
            residual = second[index]+witness*d-truth[index]
            verified = (float(np.linalg.norm(residual)) <= math.sqrt(allowed)
                        and float(np.abs(residual).max()) <= absolute)
        records.append(dict(feasible=bool(not clear_empty and verified),
            infeasible=bool(clear_empty), boundary_undetermined=bool(not clear_empty and not verified),
            lower=None if clear_empty else lo, upper=None if clear_empty else hi,
            witness_alpha=witness))
    return prediction, alpha, records


def coverage_baseline(train_x, train_y, validation_x, validation_y, check=lambda _: None):
    """Cutoff-dependent training-only minimum-norm baseline; never save W.

    The FP64 Gram spectrum is thresholded at eps*max(X.shape)*lambda_max,
    rather than a squared SVD cutoff. No universal generalization bound follows.
    """
    import numpy as np
    train_x, validation_x = _matrix(train_x), _matrix(validation_x)
    if (len(train_x) > 512 or len(validation_x) > 128 or train_x.shape[1] > 5120
            or train_x.shape[1] != validation_x.shape[1]
            or train_y.shape[0] != len(train_x) or validation_y.shape[0] != len(validation_x)
            or train_y.ndim != 2 or validation_y.ndim != 2
            or train_y.shape[1] != validation_y.shape[1] or train_y.shape[1] > 17408):
        raise ValueError("coverage dimensions exceed the fixed corpus")
    check("before training Gram")
    gram = train_x @ train_x.T
    eigenvalues, vectors = np.linalg.eigh(gram)
    check("after training Gram eigendecomposition")
    largest = float(eigenvalues[-1])
    tolerance = largest*max(train_x.shape)*np.finfo(np.float64).eps
    if largest <= 0 or float(eigenvalues[0]) < -10*max(tolerance, 1e-30):
        raise ValueError("invalid training Gram spectrum")
    keep = eigenvalues > tolerance
    retained, basis = eigenvalues[keep], vectors[:, keep]
    cross = validation_x @ train_x.T @ basis
    total_energy = np.square(validation_x).sum(axis=1)
    span_energy = np.square(cross/np.sqrt(retained)).sum(axis=1)
    fractions = span_energy/np.maximum(total_energy, 1e-30)
    if not np.isfinite(fractions).all() or fractions.max() > 1+1e-7:
        raise ValueError("training-span projection exceeds input energy")
    train_coeff = (gram @ basis)/retained
    val_coeff = cross/retained
    train_errors, val_errors = RowErrors(len(train_x)), RowErrors(len(validation_x))
    for start in range(0, train_y.shape[1], 256):
        check("minimum-norm output block")
        ty = _matrix(train_y[:, start:start+256])
        vy = _matrix(validation_y[:, start:start+256])
        projected = basis.T @ ty
        train_errors.add(train_coeff @ projected, ty)
        val_errors.add(val_coeff @ projected, vy)
    positive = eigenvalues.clip(min=0)
    return dict(numerical_training_span_rank=int(keep.sum()), train_samples=len(train_x),
        validation_samples=len(validation_x), input_width=train_x.shape[1],
        gram_eigenvalue_cutoff=tolerance, minimum_gram_eigenvalue=float(eigenvalues[0]),
        retained_gram_condition=float(retained[-1]/retained[0]),
        normalized_gram_energy=(positive/positive.sum()).tolist(),
        validation_input_energy_in_training_span=dict(mean=float(fractions.mean()),
            minimum=float(fractions.min()), maximum=float(fractions.max())),
        minimum_norm_train_errors=train_errors.summary(),
        minimum_norm_validation_errors=val_errors.summary(),
        output_coordinate_block=256, dense_weight_matrix_materialized=False,
        predictor_saved=False, structural_model_error_lower_bound=False,
        interpretation="training-only cutoff-dependent coverage diagnostic; structured priors can generalize beyond this predictor")


def exposure_counts(rows, selected_step, final_rng):
    import numpy as np
    import torch
    generator = torch.Generator(device="cpu").manual_seed(20261122)
    selected, complete = np.zeros(rows, dtype=np.int64), np.zeros(rows, dtype=np.int64)
    for step in range(1, 201):
        indices = torch.randint(rows, (4,), generator=generator).numpy()
        np.add.at(complete, indices, 1)
        if step <= selected_step:
            np.add.at(selected, indices, 1)
    if not np.array_equal(generator.get_state().numpy(), final_rng):
        raise ValueError("reconstructed sampler does not match the frozen final RNG")
    return selected, dict(selected_step=selected_step, selected_draws=int(selected.sum()),
        selected_unique_rows=int(np.count_nonzero(selected)), selected_unseen_rows=int(np.count_nonzero(selected == 0)),
        selected_counts=selected.tolist(), final_draws=int(complete.sum()),
        final_unique_rows=int(np.count_nonzero(complete)), final_unseen_rows=int(np.count_nonzero(complete == 0)),
        final_rng_exactly_reproduced=True)


def audit_student(student, inputs, targets, features, check, phase, *, split, counts=None):
    import numpy as np
    import torch
    rows = len(inputs)
    accum = {name: RowErrors(rows) for name in ("candidate", "uniform", "oracle_shared", "oracle_per_output_group")}
    feasibility = dict(feasible=0, infeasible=0, boundary_undetermined=0)
    alphas, actual_alphas = [], []
    with torch.inference_mode():
        for start in range(0, rows, 4):
            check("frozen candidate batch")
            if start % 64 == 0:
                phase("frozen_bank_outputs", split=split, completed_rows=start, total_rows=rows)
            x, f = inputs[start:start+4], features[start:start+4]
            values = []
            for bank in range(2):
                pieces = []
                for operator in student.operators[bank]:
                    check("frozen original bank group")
                    pieces.append(operator.matvec(x))
                values.append(torch.cat(pieces, dim=1))
            gates = torch.softmax(f @ student.head.T + student.biases, dim=-1)
            prediction = values[0]*gates[:, 0:1]+values[1]*gates[:, 1:2]
            first, second = (value.numpy() for value in values)
            truth = targets[start:start+len(x)]
            oracle, alpha, possibilities = convex_oracle(first, second, truth)
            row_slice = slice(start, start+len(x))
            accum["candidate"].add(prediction.numpy(), truth, row_slice)
            accum["uniform"].add((first.astype(np.float64)+second)/2, truth, row_slice)
            accum["oracle_shared"].add(oracle, truth, row_slice)
            if np.any(np.square(oracle-truth).sum(axis=1) >
                      np.square(prediction.numpy().astype(np.float64)-truth).sum(axis=1)
                      +1e-6*np.maximum(np.square(truth.astype(np.float64)).sum(axis=1), 1e-12)):
                raise ValueError("shared convex oracle does not bound actual L2 error")
            # A relaxed68-alpha diagnostic isolates shared-router coupling.
            aa = first.astype(np.float64).reshape(len(x), 68, 256)
            bb = second.astype(np.float64).reshape(len(x), 68, 256)
            yy = truth.astype(np.float64).reshape(len(x), 68, 256)
            direction = aa-bb
            denominator = np.square(direction).sum(axis=2)
            group_alpha = np.clip(np.divide(((yy-bb)*direction).sum(axis=2), denominator,
                out=np.full_like(denominator, .5), where=denominator > 0), 0, 1)
            relaxed = (bb+group_alpha[:, :, None]*direction).reshape(len(x), 17408)
            accum["oracle_per_output_group"].add(relaxed, truth, row_slice)
            if np.any(np.square(relaxed-truth).sum(axis=1) > np.square(oracle-truth).sum(axis=1)
                      +1e-9*np.maximum(np.square(truth.astype(np.float64)).sum(axis=1), 1e-12)):
                raise ValueError("relaxed group oracle does not bound shared-oracle L2 error")
            alphas.extend(alpha.tolist()); actual_alphas.extend(gates[:, 0].numpy().tolist())
            for item in possibilities:
                for key in feasibility:
                    feasibility[key] += int(item[key])
    result = {name: value.summary() for name, value in accum.items()}
    result.update(shared_alpha_both_gate_feasibility=feasibility,
        shared_oracle_alpha_range=[min(alphas), max(alphas)],
        candidate_alpha_range=[min(actual_alphas), max(actual_alphas)],
        oracle_uses_teacher_labels=True, oracle_is_deployable=False,
        oracle_lower_bound_scope="L2 error achievable from these frozen two bank outputs with one convex alpha per vector",
        oracle_absolute_error_is_not_an_absolute_lower_bound=True,
        boundary_guard=dict(fp64_epsilon_multiplier=64, caps_relaxed=False,
            interpretation="scale-aware near-boundary conflicts are undetermined; feasible requires a direct strict witness"),
        per_output_group_oracle_changes_routing_architecture=True,
        per_output_group_oracle_qualified=False)
    if counts is not None:
        result["sample_exposure_strata"] = {label: {name: value.summary(mask) for name, value in accum.items()}
            for label, mask in (("seen_by_selected_step", counts > 0), ("unseen_by_selected_step", counts == 0))}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-seconds", type=int, default=150)
    args = parser.parse_args()
    if (any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value) for value in (args.dataset, args.run))
            or not args.run.startswith("grouped_") or Path(args.output).name != args.output
            or not args.output.endswith(".json") or not 120 <= args.max_seconds <= 180):
        raise ValueError("bounded names and120..180-second diagnostic budget required")
    output = ROOT / "benchmarks/results" / args.output
    if output.exists():
        raise FileExistsError("preserve the previous diagnostic receipt")
    started = time.perf_counter()
    receipt = dict(schema="qin.frozen_full_ffn_diagnostic.v1", completed=False,
        started_utc=datetime.now(timezone.utc).isoformat(), device="cpu", cpu_threads=4,
        limits=dict(max_relative_error=.02, max_absolute_error=.02),
        work_limit_seconds=args.max_seconds, owner_external_timeout_required=True,
        training_performed=False, optimizer_updates=0, candidate_saved=False,
        heldout_values_decoded=False, teacher_weights_decoded=False, model_generation=False,
        learned_replacement_admitted=False, production_enabled=False,
        source_training_receipt_sha256=RECEIPT_SHA, run_identity_sha256=RUN_SHA,
        candidate_sha256=CANDIDATE_SHA, rss_growth_limit_bytes=RSS_LIMIT)
    def phase(stage, **extra):
        receipt["last_stage"] = stage
        print("PHASE "+json.dumps(dict(stage=stage, elapsed_seconds=time.perf_counter()-started, **extra)), flush=True)
    import numpy as np
    import psutil
    import torch
    from qin.activation_replay import read_json, value_digest
    from ffn_output_local_student import make_student, layout_record
    from ffn_replay_training_store import ReplayDataset
    from distill_ffn_up_replay_20261121 import candidate_digest, feature_tensor
    process = psutil.Process(); rss_start = process.memory_info().rss
    peak, failure, data, student, selected, run_before, source_before = rss_start, None, None, None, None, None, None
    run_root = ROOT / "runtime/structured/full_ffn_training" / args.run
    def check(stage):
        nonlocal peak
        if torch.cuda.is_initialized():
            raise RuntimeError("offline diagnosis refuses an initialized CUDA context")
        peak = max(peak, process.memory_info().rss)
        if peak-rss_start > RSS_LIMIT:
            raise MemoryError("frozen diagnostic RSS growth exceeded512MiB")
        if time.perf_counter()-started >= args.max_seconds:
            raise TimeoutError("cooperative diagnostic deadline: "+stage)
    try:
        torch.set_num_threads(4)
        check("imports")
        phase("verify_source_and_frozen_run")
        source_before = source_snapshot()
        receipt["source_sha256_before"] = source_before
        prior_path = ROOT / "benchmarks/results" / RECEIPT_NAME
        if digest(prior_path) != RECEIPT_SHA:
            raise ValueError("completed training receipt differs")
        prior = read_json(prior_path)
        if (prior.get("completed") is not True or prior.get("run_identity_sha256") != RUN_SHA
                or prior.get("training_code_before") != EXPECTED_TRAINING
                or prior.get("training_code_after") != EXPECTED_TRAINING):
            raise ValueError("completed training source/identity differs")
        run_before = tree_snapshot(run_root)
        receipt["training_store_sha256_before"] = run_before
        data = ReplayDataset(ROOT, ROOT / "runtime/activation_replay" / args.dataset)
        if data.identity != prior["data_identity"]:
            raise ValueError("replay identity differs from the frozen fit")
        metadata, arrays, binding = read_frozen_checkpoint(run_root, prior, data.identity)
        receipt["checkpoint"] = binding
        student = make_student(20261121)
        parameters = dict(student.named_parameters())
        expected = {"best__"+name for name in parameters} | {"rng_state"}
        if set(arrays) != expected or arrays["rng_state"].dtype != np.uint8:
            raise ValueError("selected checkpoint parameter/RNG coverage differs")
        selected = {name: arrays["best__"+name] for name in parameters}
        with torch.no_grad():
            for name, parameter in parameters.items():
                value = selected[name]
                if value.dtype != np.float32 or value.shape != tuple(parameter.shape) or not np.isfinite(value).all():
                    raise ValueError("invalid frozen selected parameter")
                parameter.copy_(torch.from_numpy(value))
        if (student.layout != layout_record() or candidate_digest(selected, "full_phase", data.identity) != CANDIDATE_SHA):
            raise ValueError("selected candidate content digest differs")
        phase("load_train_and_validation_only")
        train_x, train_y, train_ids = data.load_split("train")
        val_x, val_y, val_ids = data.load_split("validation")
        if (train_x.shape != (512, 5120) or val_x.shape != (128, 5120)
                or train_y.shape != (512, 17408) or val_y.shape != (128, 17408)
                or value_digest(train_ids) != metadata["train_sample_ids_sha256"]
                or value_digest(val_ids) != metadata["validation_sample_ids_sha256"]):
            raise ValueError("complete fixed train/validation sample coverage differs")
        counts, receipt["training_exposure"] = exposure_counts(512, metadata["best_at_step"], arrays["rng_state"])
        receipt["training_exposure"]["by_document"] = {f"train_{index:02d}": dict(
            draws=int(counts[index*32:(index+1)*32].sum()),
            unique_rows=int(np.count_nonzero(counts[index*32:(index+1)*32]))) for index in range(16)}
        for split, x, y, exposure in (("train", train_x, train_y, counts), ("validation", val_x, val_y, None)):
            check("before frozen "+split)
            features = feature_tensor(x, "full_phase", check)
            receipt[split] = audit_student(student, torch.from_numpy(x), y, features, check, phase,
                                          split=split, counts=exposure)
        reproduced = receipt["validation"]["candidate"]
        original = metadata["best_validation_errors"]
        if not all(math.isclose(reproduced[key], original[key], rel_tol=2e-6, abs_tol=2e-6) for key in original):
            raise ValueError("frozen candidate validation does not reproduce the grouped receipt")
        receipt["validation_receipt_reproduced"] = True
        phase("training_span_and_minimum_norm_baseline")
        receipt["coverage"] = coverage_baseline(train_x, train_y, val_x, val_y, check)
        check("after full diagnostic")
        receipt["completed"] = True
    except BaseException as exc:
        failure = exc
        receipt["failure"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=8))
    finally:
        phase("verify_read_only_preservation")
        try:
            if data is not None:
                data.verify_unchanged()
                if data.decoded_splits != {"train", "validation"}:
                    raise ValueError("unexpected decoded split set")
                receipt["decoded_splits"] = sorted(data.decoded_splits)
                receipt["data_source_unchanged"] = True
            if student is not None and selected is not None:
                if any(not np.array_equal(parameter.detach().numpy(), selected[name])
                       for name, parameter in student.named_parameters()):
                    raise ValueError("ephemeral selected student changed")
                receipt["ephemeral_student_unchanged"] = True
            if source_before is not None:
                receipt["source_sha256_after"] = source_snapshot()
                if receipt["source_sha256_after"] != source_before:
                    raise ValueError("source bytes changed")
                receipt["source_unchanged"] = True
            if run_before is not None:
                receipt["training_store_sha256_after"] = tree_snapshot(run_root)
                if receipt["training_store_sha256_after"] != run_before:
                    raise ValueError("training run/checkpoint bytes changed")
                receipt["training_store_unchanged"] = True
            if digest(ROOT / "benchmarks/results" / RECEIPT_NAME) != RECEIPT_SHA:
                raise ValueError("training receipt bytes changed")
        except BaseException as exc:
            failure = failure or exc
            receipt["preservation_failure"] = dict(type=type(exc).__name__, message=str(exc))
        peak = max(peak, process.memory_info().rss)
        receipt.update(elapsed_seconds=time.perf_counter()-started, rss_peak_bytes=peak,
            rss_growth_bytes=peak-rss_start, cuda_initialized=torch.cuda.is_initialized())
        receipt["completed"] &= (failure is None and not receipt["cuda_initialized"]
            and peak-rss_start <= RSS_LIMIT and all(receipt.get(key, False) for key in
                ("source_unchanged", "training_store_unchanged", "data_source_unchanged", "ephemeral_student_unchanged")))
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, allow_nan=False)
        print("RESULT "+str(output), flush=True)
    return 0 if receipt["completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
