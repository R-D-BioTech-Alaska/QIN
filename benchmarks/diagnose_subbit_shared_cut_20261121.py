"""A fixed single-cut capacity diagnostic; no structured-candidate fit.

The old square rank-4 bank and the exact rectangle share one fully observed
960-by-256 teacher unfolding. Analyze only ranks 4 and 8; the latter bounds
a CONSTANT mixture of two rank-4 banks, not activation-dependent Tripair
routing. A training-only minimum-norm closed-form baseline provides coverage
context; neither it nor the relaxed SVD operators are inference candidates.
A global Frobenius bound is not a task/admission impossibility proof.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
from distill_learned_projection import errors, ids_digest
from qin.gguf_matrix import GGUFMatrixRows
from qin.learned_projection import (MODES, activation_qualified, load_artifact,
                                    routing_features, source_binding)
from qin.qwen35_checkpoint import STAGING_ROOT, EXPECTED_BLOB_DIGESTS
from qin.qwen35_ffn import qwen35_rmsnorm

TRAIN_RECEIPT = "qin_learned_projection_distillation_20261121_r1.json"
TRAIN_SHA256 = "78d9f591100fc71993c1a26ba84b9985f58fb55c9b9eda481f9158abf5232f11"
ORACLE_RECEIPT = "qin_learned_bank_fit_20261121.json"
ORACLE_SHA256 = "2cdb320c9b9a6d64232f721a8afc7dd3719ae5330e2944dff8c6f70b1af7257f"
ARTIFACT_SHA256 = "fa1915e14b8326c1967853bf8b0bbfade096370dd857ab1dc7b995c2c4de0d44"
MAX_INPUT_ELEMENTS = 320*5120
MAX_WEIGHT_ELEMENTS = 48*5120
WORKSPACE_LIMIT = 128 << 20
RSS_GROWTH_LIMIT = 256 << 20
SOURCE_PATHS = (
    "benchmarks/diagnose_subbit_shared_cut_20261121.py",
    "benchmarks/distill_learned_projection.py",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(path):
    stat = path.stat()
    return dict(size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                device=stat.st_dev, inode=stat.st_ino)


def source_hashes():
    paths = [ROOT / name for name in SOURCE_PATHS] + sorted((ROOT / "qin").glob("*.py"))
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in paths}


def tensor_digest(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def unfold_cut(weight, output_suffix=16, input_suffix=16):
    """Permute a fully observed matrix; never create the padded 8192 axis."""
    if (weight.ndim != 2 or min(weight.shape) < 1 or weight.numel() > MAX_WEIGHT_ELEMENTS
            or type(output_suffix) is not int or type(input_suffix) is not int
            or min(output_suffix, input_suffix) < 1
            or weight.shape[0] % output_suffix or weight.shape[1] % input_suffix):
        raise ValueError("invalid bounded fully observed cut")
    outputs, inputs = weight.shape
    return weight.reshape(outputs//output_suffix, output_suffix,
                          inputs//input_suffix, input_suffix).permute(0, 2, 1, 3).reshape(
                              (outputs//output_suffix)*(inputs//input_suffix),
                              output_suffix*input_suffix)


def fold_cut(matrix, shape, output_suffix=16, input_suffix=16):
    outputs, inputs = shape
    if (type(outputs) is not int or type(inputs) is not int or outputs*inputs > MAX_WEIGHT_ELEMENTS
            or outputs < 1 or inputs < 1 or type(output_suffix) is not int
            or type(input_suffix) is not int or min(output_suffix, input_suffix) < 1
            or outputs % output_suffix or inputs % input_suffix
            or tuple(matrix.shape) != ((outputs//output_suffix)*(inputs//input_suffix),
                                       output_suffix*input_suffix)):
        raise ValueError("invalid bounded inverse cut")
    return matrix.reshape(outputs//output_suffix, inputs//input_suffix,
                          output_suffix, input_suffix).permute(0, 2, 1, 3).reshape(outputs, inputs)


def workspace_estimate(samples, train_samples, width=5120, outputs=48):
    if (type(samples) is not int or type(train_samples) is not int
            or type(width) is not int or type(outputs) is not int
            or not 1 <= width <= 5120 or not 1 <= outputs <= 48
            or not 1 <= train_samples <= 256 or not train_samples < samples <= 320
            or samples*width > MAX_INPUT_ELEMENTS or outputs*width > MAX_WEIGHT_ELEMENTS):
        raise ValueError("diagnostic matrix dimensions exceed fixed bounds")
    # Eight FP64-sized copies of each main activation, source/cut and Gram
    # matrix conservatively cover explicit live tensors and decompositions.
    # LAPACK-private workspace is not an allocator reservation; observe RSS too.
    estimated = 8*8*(samples*width + outputs*width + train_samples*train_samples)
    if estimated > WORKSPACE_LIMIT:
        raise ValueError("diagnostic tensor-storage estimate exceeds 128 MiB")
    return estimated


def validate_workload(inputs, targets, train_samples):
    import torch
    if (inputs.ndim != 2 or targets.ndim != 2 or inputs.shape[0] != targets.shape[0]
            or inputs.device.type != "cpu" or targets.device.type != "cpu"
            or inputs.dtype not in (torch.float32, torch.float64)
            or targets.dtype not in (torch.float32, torch.float64)):
        raise ValueError("diagnostic requires matched FP32/FP64 CPU matrices")
    workspace_estimate(inputs.shape[0], train_samples, inputs.shape[1], targets.shape[1])
    if not bool(torch.isfinite(inputs).all()) or not bool(torch.isfinite(targets).all()):
        raise ValueError("diagnostic workload must be finite")


def analyze_cut(weight, inputs, targets, train_samples, check):
    import torch
    validate_workload(inputs, targets, train_samples)
    if (tuple(weight.shape) != (48, 5120) or weight.device.type != "cpu"
            or weight.dtype not in (torch.float32, torch.float64)
            or not bool(torch.isfinite(weight).all())
            or inputs.shape[1] != 5120 or targets.shape[1] != 48):
        raise ValueError("expected the original full 5120-to-48 workload")
    check("before shared-cut SVD")
    matrix = unfold_cut(weight.double())
    if not torch.equal(fold_cut(matrix, (48, 5120)), weight.double()):
        raise RuntimeError("cut permutation did not preserve every source coefficient")
    u, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
    check("after shared-cut SVD")
    energy = singular.square()
    total = energy.sum()
    if not bool(torch.isfinite(singular).all()) or not float(total) > 0:
        raise RuntimeError("invalid source singular spectrum")
    if not torch.allclose(total, matrix.square().sum(), rtol=1e-10, atol=1e-12):
        raise RuntimeError("source Frobenius energy was not preserved")
    cases = []
    for rank in (4, 8):
        check("before fixed rank " + str(rank))
        relaxed = (u[:, :rank]*singular[:rank]) @ vh[:rank]
        lower = float(torch.sqrt(energy[rank:].sum()/total))
        actual = float(torch.linalg.vector_norm(matrix-relaxed)/torch.sqrt(total))
        if not math.isclose(actual, lower, rel_tol=1e-8, abs_tol=1e-10):
            raise RuntimeError("single-cut optimal-residual sanity check failed")
        approximation = fold_cut(relaxed, (48, 5120))
        prediction = inputs.double() @ approximation.T
        cases.append(dict(rank=rank, global_relative_frobenius_lower_bound=lower,
            relaxed_reconstruction_relative_frobenius=actual,
            bound_scope=("one rank-4 MPO bank" if rank == 4 else
                         "constant input-independent mixture of two rank-4 MPO banks"),
            dynamic_tripair_mixture_bound=False,
            relaxed_reconstruction_is_an_mpo=False,
            train_activation_errors=errors(prediction[:train_samples], targets[:train_samples]),
            validation_activation_errors=errors(prediction[train_samples:], targets[train_samples:]),
            activation_errors_are_lower_bounds=False))
        del relaxed, approximation, prediction
        check("after fixed rank " + str(rank))
    return dict(matrix_shape=list(matrix.shape), output_prefix=3, input_prefix=320,
        output_suffix=16, input_suffix=16, square_cut_after_sites=9,
        rectangular_cut_after_sites=7, fully_observed_coefficients=int(matrix.numel()),
        rectangular_input_modes=[5]+[2]*10, rectangular_output_modes=[1]*6+[3]+[2]*4,
        rectangular_bank_is_untrained=True, svd_uses_full_teacher_operator=True,
        normalized_singular_energy=(energy/total).tolist(), cases=cases,
        global_weight_bound_is_not_activation_admission_bound=True)


def analyze_coverage(inputs, targets, train_samples, check):
    """A training-only minimum-norm linear diagnostic, never a deployment model.

    Coverage and its predictor's error are not lower bounds for a structured
    model with a useful inductive prior. No held-out inputs or labels enter.
    """
    import torch
    validate_workload(inputs, targets, train_samples)
    x, y = inputs.double(), targets.double()
    train, validation = x[:train_samples], x[train_samples:]
    gram = train @ train.T
    check("before training Gram eigendecomposition")
    values, vectors = torch.linalg.eigh(gram)
    check("after training Gram eigendecomposition")
    tolerance = float(values[-1])*max(train.shape)*torch.finfo(torch.float64).eps
    if not float(values[-1]) > 0 or float(values[0]) < -10*max(tolerance, 1e-30):
        raise RuntimeError("invalid training covariance spectrum")
    keep = values > tolerance
    retained, basis = values[keep], vectors[:, keep]
    # X_valid @ X_train.T @ basis / sqrt(eigenvalues) are coordinates in
    # the retained orthonormal training-input span; no 5120-square covariance.
    cross = x @ train.T @ basis
    span_energy = (cross.square()/retained).sum(dim=1)
    full_energy = x.square().sum(dim=1)
    fractions = span_energy/full_energy.clamp_min(1e-30)
    if not bool(torch.isfinite(fractions).all()) or float(fractions.max()) > 1.+1e-7:
        raise RuntimeError("training-span energy exceeds total input energy")
    prediction = cross @ ((basis.T @ y[:train_samples])/retained[:, None])
    positive_energy = values.clamp_min(0)
    result = dict(train_samples=train_samples, validation_samples=len(validation),
        input_width=inputs.shape[1], numerical_training_span_rank=int(keep.sum()),
        gram_eigenvalue_tolerance=tolerance,
        normalized_training_gram_energy=(positive_energy/positive_energy.sum()).tolist(),
        validation_input_energy_in_training_span=dict(
            mean=float(fractions[train_samples:].mean()),
            minimum=float(fractions[train_samples:].min()), maximum=float(fractions[train_samples:].max())),
        minimum_norm_train_errors=errors(prediction[:train_samples], y[:train_samples]),
        minimum_norm_validation_errors=errors(prediction[train_samples:], y[train_samples:]),
        structural_model_error_lower_bound=False, predictor_saved=False,
        interpretation="observed input coverage; structured priors can generalize beyond this predictor")
    check("after coverage diagnostic")
    return result


def main():
    import numpy as np
    import psutil
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-seconds", type=int, default=120)
    args = parser.parse_args()
    if (Path(args.output).name != args.output or not args.output.endswith(".json")
            or not 20 <= args.max_seconds <= 180):
        raise ValueError("require a new JSON basename and 20..180 second deadline")
    output = ROOT / "benchmarks/results" / args.output
    if output.exists():
        raise FileExistsError("preserve prior diagnostic receipt")
    train_path = ROOT / "benchmarks/results" / TRAIN_RECEIPT
    oracle_path = ROOT / "benchmarks/results" / ORACLE_RECEIPT
    artifact_path = ROOT / "runtime/structured" / TRAIN_RECEIPT
    checkpoint = STAGING_ROOT / ("sha256-" + EXPECTED_BLOB_DIGESTS[0])
    started, failure = time.perf_counter(), None
    process = psutil.Process()
    rss_start = process.memory_info().rss
    receipt = dict(schema="qin.subbit_shared_cut_capacity.v1", device="cpu", torch_threads=4,
        started_utc=datetime.now(timezone.utc).isoformat(), completed=False,
        fixed_ranks=[4, 8], optimization_steps=0, model_generation=False,
        structured_candidate_fit=False, minimum_norm_closed_form_diagnostic=True,
        diagnostic_not_deployable=True, operator_values_published=False,
        learned_replacement_admitted=False, model_quality_established=False,
        activation_gate_changed=False, heldout_embeddings_or_labels_loaded=False,
        phase_rss_max_bytes=rss_start, rss_growth_limit_bytes=RSS_GROWTH_LIMIT,
        workspace_limit_bytes=WORKSPACE_LIMIT, workspace_is_allocator_reservation=False,
        deadline_kind="cooperative before/after bounded CPU operations")
    def check(stage):
        receipt["last_stage"] = stage
        rss = process.memory_info().rss
        receipt["phase_rss_max_bytes"] = max(receipt["phase_rss_max_bytes"], rss)
        if rss-rss_start > RSS_GROWTH_LIMIT:
            raise MemoryError("CPU diagnostic RSS growth exceeded 256 MiB")
        if time.perf_counter()-started > args.max_seconds:
            raise TimeoutError("CPU diagnostic deadline reached: " + stage)
        if torch.cuda.is_initialized():
            raise RuntimeError("CPU diagnostic refuses an initialized CUDA context")
    try:
        check("preflight")
        torch.set_num_threads(4)
        receipt["source_code_sha256_before"] = source_hashes()
        for path, expected in ((train_path, TRAIN_SHA256), (oracle_path, ORACLE_SHA256),
                               (artifact_path, ARTIFACT_SHA256)):
            if digest(path) != expected:
                raise ValueError("historical evidence changed: " + path.name)
        prior = json.loads(train_path.read_text(encoding="utf-8"))
        oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
        artifact = load_artifact(artifact_path)
        if (artifact["source"] != prior["source"] or artifact["source"] != oracle["source"]
                or artifact["candidate_sha256"] != prior["candidate_sha256"]
                or not oracle["published_fit_reproduced"] or artifact["candidate"]["bits"] != 13
                or artifact["candidate"]["mode"] != "full_phase"
                or any(bank[8]["shape"][3] != 4 for bank in artifact["candidate"]["banks"])):
            raise ValueError("saved source, candidate, or rank-4 evidence differs")
        splits = [prior[name+"_token_ids"] for name in ("train", "validation", "heldout")]
        if [len(ids) for ids in splits] != [256, 64, 64] or len(set(sum(splits, []))) != 384:
            raise ValueError("original fixed split/cardinality differs")
        for name, ids in zip(("train", "validation", "heldout"), splits):
            if (any(type(token) is not int or token < 0 for token in ids)
                    or ids_digest(ids) != artifact["validation"][name+"_ids_sha256"]):
                raise ValueError("original token identities differ: " + name)
        selected = splits[0] + splits[1]  # Held-out embeddings/labels are not read.
        receipt["workspace_estimate_bytes"] = workspace_estimate(len(selected), len(splits[0]))
        receipt["source_identity_before"] = identity(checkpoint)
        reader = GGUFMatrixRows(checkpoint, architecture="qwen35")
        source = source_binding(reader, artifact["source"]["tensor_name"])
        if (source != artifact["source"] or source["tensor_dims"] != [5120, 48]
                or source["tensor_name"] != "blk.0.ssm_beta.weight"):
            raise ValueError("full pretrained teacher source differs")
        embedding_info = reader.tensor_info("token_embd.weight")
        if (embedding_info["input_width"] != 5120
                or max(selected) >= embedding_info["output_width"]):
            raise ValueError("original embedding token identities are out of bounds")
        norm_spec = reader.gguf.tensors["blk.0.attn_norm.weight"]
        if tuple(norm_spec.dims) != (5120,) or norm_spec.ggml_type != 0:
            raise ValueError("original normalization tensor differs")
        norm_raw = reader.gguf._read(reader.gguf.data_start+norm_spec.offset, 5120*4)
        norm = torch.from_numpy(np.frombuffer(norm_raw, dtype="<f4").copy())
        with torch.inference_mode():
            rows = []
            for token in selected:
                check("collect train/validation activation")
                rows.append(qwen35_rmsnorm(torch.from_numpy(reader.rows("token_embd.weight", token, 1)[0]), norm))
            inputs = torch.stack(rows)
            del rows
            weight = torch.from_numpy(reader.rows(source["tensor_name"], 0, 48))
            targets = (inputs.double() @ weight.double().T).float()
            if not bool(torch.isfinite(inputs).all()) or not bool(torch.isfinite(targets).all()):
                raise RuntimeError("nonfinite original calibration workload")
            receipt.update(source=source, source_receipt_sha256=TRAIN_SHA256,
                oracle_receipt_sha256=ORACLE_SHA256, artifact_file_sha256=ARTIFACT_SHA256,
                candidate_sha256=artifact["candidate_sha256"], limits_unchanged=dict(artifact["limits"]),
                original_activation_gate=activation_qualified(artifact), train_token_ids=splits[0],
                validation_token_ids=splits[1], normalized_inputs_sha256=tensor_digest(inputs),
                teacher_targets_sha256=tensor_digest(targets), norm_packed_sha256=hashlib.sha256(norm_raw).hexdigest(),
                split_ids_sha256={name: ids_digest(ids) for name, ids in
                                  zip(("train", "validation", "heldout"), splits)},
                historical_oracle_fit_reproduced=oracle["published_fit_reproduced"],
                teacher="full 48-row source projection; FP64 accumulation rounded to original FP32 targets")
            controls = {}
            for mode in MODES:
                check("prepare original routing control " + mode)
                prepared = []
                for row in inputs:
                    check("prepare original routing control " + mode)
                    prepared.append(routing_features(row.tolist(), mode))
                features = torch.tensor(prepared, dtype=torch.float32, device="cpu")
                controls[mode] = dict(shape=list(features.shape), sha256=tensor_digest(features), used_for_fitting=False)
                del prepared, features
            receipt["unchanged_control_preparation"] = controls
            receipt["shared_cut"] = analyze_cut(weight, inputs, targets, len(splits[0]), check)
            receipt["activation_coverage"] = analyze_coverage(inputs, targets, len(splits[0]), check)
            if source_binding(reader, source["tensor_name"]) != source:
                raise ValueError("teacher changed during capacity diagnostic")
            check("diagnostic complete")
            receipt["completed"] = True
    except Exception as exc:
        failure = exc
        receipt["failure"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=8))
    finally:
        try:
            receipt["source_code_sha256_after"] = source_hashes()
            receipt["source_code_unchanged"] = receipt.get("source_code_sha256_before") == receipt["source_code_sha256_after"]
            receipt["source_identity_after"] = identity(checkpoint)
            receipt["source_identity_unchanged"] = receipt.get("source_identity_before") == receipt["source_identity_after"]
            receipt["artifact_unchanged"] = digest(artifact_path) == ARTIFACT_SHA256
            receipt["historical_receipts_unchanged"] = digest(train_path) == TRAIN_SHA256 and digest(oracle_path) == ORACLE_SHA256
        except OSError as exc:
            receipt["final_identity_error"] = str(exc)
            receipt["source_identity_unchanged"] = False
        receipt["elapsed_seconds"] = time.perf_counter()-started
        receipt["cuda_initialized"] = torch.cuda.is_initialized()
        receipt["completed"] &= (failure is None and receipt.get("source_identity_unchanged", False)
            and receipt.get("artifact_unchanged", False) and receipt.get("historical_receipts_unchanged", False)
            and receipt.get("source_code_unchanged", False)
            and not receipt["cuda_initialized"] and receipt["elapsed_seconds"] <= args.max_seconds)
        receipt["benchmark_sha256"] = digest(Path(__file__).resolve())
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, allow_nan=False)
        print("RESULT " + str(output), flush=True)
    if failure:
        raise failure
    return 0 if receipt["completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
