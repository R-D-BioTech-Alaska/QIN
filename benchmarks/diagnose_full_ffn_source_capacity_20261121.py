"""Read-only source-complete capacity bounds for the current full FFN layout.

No TT-SVD reconstruction, fitting, replay-array decoding, CUDA, model inference,
or deployment occurs. Spectral bounds concern static linear MPO operators and
constant mixtures only; they are not activation-error or dynamic-router bounds.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

INPUT_MODES = (5,) + (2,)*10
OUTPUT_MODES = (1,)*3 + (2,)*8
GROUPS, GROUP_ROWS, INPUT_WIDTH, OUTPUT_WIDTH = 68, 256, 5120, 17408
TARGET = "blk.63.ffn_up.weight"
PACKED_BYTES = 50_135_040
PACKED_SHA = "8e0a9772e414eaeae1c22b2f280ccd797e4682c8505f932e41556abb47131339"
TEACHER_IDENTITY_SHA = "c052431afed861627b4e00e1197589c76588d74ca03cf05ab93ceb132918107d"
MANIFEST_SHA = "fdaf2f709126023982cb2fcbec9e01d2a4536728da91f4d58895ecf29be47dab"
TRAIN_RECEIPT = "qin_grouped_ffn_full_phase_training_20261121_r1.json"
TRAIN_RECEIPT_SHA = "ac41d835c6f7cbc1ed6939c21d23da8deaddceb8644ed7338622169dcbaef12a"
DIAGNOSTIC_RECEIPT = "qin_frozen_full_ffn_diagnostic_20261121_r1.json"
DIAGNOSTIC_RECEIPT_SHA = "d2b2e95a299368d19599432ec5645525ac21ba443b4cdca4df885f7be34e452d"
PINNED_SOURCE = {
    "qin/__init__.py": "c04c4edf2a2d6e8023199a85f87304a63c1eaa470955a6dee1ce6e18e8a5e74a",
    "qin/gguf_native.py": "8a4ece3110aab8d765aea249b591ccac47e63239a5512f0353c6a46704187782",
    "benchmarks/ffn_output_local_student.py": "55c7a25ac09bbbb34c6bbc18fca09868a5fc848e2fcb5892054029e1df9f23e6",
}
WORK_SECONDS = 100
RSS_LIMIT = 512 << 20
EXPLICIT_WORKSPACE_LIMIT = 128 << 20
OPERATOR_FROBENIUS_TARGET = .02
CURRENT_BANK_RANK = 16
CENTRAL_CUT = 6
MAX_JSON_BYTES = 4 << 20


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def value_digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError("bounded regular JSON file required")
    return json.loads(path.read_text(encoding="utf-8"),
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))


def file_identity(path):
    info = Path(path).stat()
    return dict(size_bytes=info.st_size, mtime_ns=info.st_mtime_ns,
                device=info.st_dev, inode=info.st_ino)


def source_snapshot(root):
    root = Path(root)
    names = set(PINNED_SOURCE)
    names.add("benchmarks/diagnose_full_ffn_source_capacity_20261121.py")
    names.update(path.relative_to(root).as_posix() for path in (root / "qin").rglob("*.py"))
    result = {}
    for name in sorted(names):
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("analysis source is not a regular file: " + name)
        result[name] = digest(path)
    if any(result[name] != expected for name, expected in PINNED_SOURCE.items()):
        raise ValueError("required decoder/layout source differs")
    return result


def replay_provenance(manifest_path, training_receipt):
    """Read historical identity only; never invoke the mutable training store.

    The original teacher source hashes need not equal current runtime hashes.
    Both versions are recorded separately, without changing replay provenance.
    """
    if digest(manifest_path) != MANIFEST_SHA:
        raise ValueError("original replay manifest bytes differ")
    manifest = read_json(manifest_path)
    identity = manifest.get("identity", {})
    if (manifest.get("schema") != "qin.ffn_up_replay.v1"
            or manifest.get("identity_sha256") != TEACHER_IDENTITY_SHA
            or value_digest(identity) != TEACHER_IDENTITY_SHA):
        raise ValueError("original teacher identity differs")
    data = training_receipt.get("data_identity", {})
    source = identity.get("source", {})
    if (data.get("teacher_identity_sha256") != TEACHER_IDENTITY_SHA
            or data.get("teacher_source") != source
            or data.get("teacher_code_sha256") != identity.get("source_code_sha256")
            or data.get("file_sha256", {}).get("manifest.json") != MANIFEST_SHA):
        raise ValueError("training receipt and original teacher identity disagree")
    if (source.get("tensor_name") != TARGET or source.get("tensor_dims") != [INPUT_WIDTH, OUTPUT_WIDTH]
            or source.get("tensor_ggml_type") != 12 or source.get("tensor_packed_bytes") != PACKED_BYTES
            or source.get("tensor_packed_sha256") != PACKED_SHA):
        raise ValueError("source is not the complete declared FFN tensor")
    return source, identity["source_code_sha256"]


def paired_tensor(weight, input_modes, output_modes):
    """Exact physical-axis permutation of every coefficient, without padding."""
    import numpy as np
    modes = (*input_modes, *output_modes)
    if (not 2 <= len(input_modes) == len(output_modes) <= 11
            or any(type(value) is not int or not 1 <= value <= 16 for value in modes)):
        raise ValueError("invalid bounded physical modes")
    weight = np.asarray(weight, dtype=np.float64)
    if (weight.shape != (math.prod(output_modes), math.prod(input_modes))
            or weight.size > GROUP_ROWS*INPUT_WIDTH or not np.isfinite(weight).all()):
        raise ValueError("source group shape/value exceeds bound")
    sites = len(input_modes)
    axes = tuple(axis for index in range(sites) for axis in (index, sites+index))
    return weight.reshape((*output_modes, *input_modes)).transpose(axes).copy().reshape(
        tuple(left*right for left, right in zip(output_modes, input_modes)))


def unpair_tensor(paired, input_modes, output_modes):
    import numpy as np
    paired = np.asarray(paired)
    if paired.shape != tuple(left*right for left, right in zip(output_modes, input_modes)):
        raise ValueError("paired physical shape differs")
    sites = len(input_modes)
    shape = tuple(value for pair in zip(output_modes, input_modes) for value in pair)
    axes = tuple(range(0, 2*sites, 2))+tuple(range(1, 2*sites, 2))
    return paired.reshape(shape).transpose(axes).reshape(math.prod(output_modes), math.prod(input_modes))


def cut_analysis(matrix, *, moments_only=False):
    """One smaller-side FP64 Gram; no singular vectors or reconstruction."""
    import numpy as np
    matrix = np.asarray(matrix, dtype=np.float64)
    if (matrix.ndim != 2 or min(matrix.shape) < 1 or matrix.size > GROUP_ROWS*INPUT_WIDTH
            or min(matrix.shape) > 1024 or not np.isfinite(matrix).all()):
        raise ValueError("cut exceeds source-complete group bounds")
    energy = float(np.einsum("ij,ij->", matrix, matrix))
    if not math.isfinite(energy) or energy <= 0:
        raise ValueError("positive finite source energy required")
    gram = matrix @ matrix.T if matrix.shape[0] <= matrix.shape[1] else matrix.T @ matrix
    guard = 256*np.finfo(np.float64).eps*max(matrix.shape)
    margin = guard*energy
    if (not np.isfinite(gram).all() or not np.allclose(gram, gram.T, rtol=0, atol=margin)
            or abs(float(np.trace(gram))-energy) > margin):
        raise ValueError("Gram symmetry or source-energy preservation failed")
    record = dict(shape=list(matrix.shape), energy=energy, numerical_energy_margin=margin,
                  method="central_gram_moments" if moments_only else "smaller_gram_spectrum")
    if moments_only:
        moment = float(np.einsum("ij,ij->", gram, gram))
        if not math.isfinite(moment) or moment <= 0:
            raise ValueError("invalid Gram second moment")
        # Use an upper second moment and subtract an energy guard, ensuring
        # near-threshold roundoff cannot strengthen the reported lower bound.
        record.update(gram_trace_squared_sum=moment,
            moment_upper=moment*(1+guard), eigensolve_performed=False,
            participation_rank=energy*energy/moment)
    else:
        eigenvalues = np.linalg.eigvalsh(gram)[::-1]
        if (not np.isfinite(eigenvalues).all() or float(eigenvalues[-1]) < -margin
                or abs(float(eigenvalues.sum())-energy) > margin):
            raise ValueError("Gram spectrum failed energy/PSD checks")
        clipped = np.maximum(eigenvalues, 0)
        record.update(eigenvalues=clipped.tolist(), eigensolve_performed=True,
            minimum_raw_eigenvalue=float(eigenvalues[-1]),
            spectrum_sha256=hashlib.sha256(clipped.astype("<f8").tobytes()).hexdigest())
    return record


def residual_energy_lower_bound(cut, rank):
    if type(rank) is not int or rank < 0:
        raise ValueError("nonnegative integer cut rank required")
    energy, margin = cut["energy"], cut["numerical_energy_margin"]
    if rank >= min(cut["shape"]):
        return 0.
    if cut["method"] == "central_gram_moments":
        captured_upper = math.sqrt(rank*cut["moment_upper"])
        return max(0., energy-captured_upper-margin)
    # Subtract the guard from the computed tail, never amplify tiny negatives.
    return max(0., math.fsum(cut["eigenvalues"][rank:])-margin)


def necessary_cut_rank(cut, tolerance=OPERATOR_FROBENIUS_TARGET):
    if not math.isfinite(tolerance) or not 0 <= tolerance < 1:
        raise ValueError("operator tolerance must be in[0,1)")
    allowed = tolerance*tolerance*cut["energy"]
    for rank in range(min(cut["shape"])+1):
        if residual_energy_lower_bound(cut, rank) <= allowed:
            return rank
    raise AssertionError("full cut rank must meet its lower bound")


def family_bytes(rank):
    """Exact current two-bank,68-group uniform-rank FP32 family accounting."""
    if type(rank) is not int or not 1 <= rank <= 1024:
        raise ValueError("uniform rank exceeds diagnostic bound")
    return 4*(136*(32*rank*rank+9*rank)+30)


def aggregate_capacity(groups, *, expected_groups=GROUPS):
    """Sum disjoint group residual bounds; never sum different cuts of a group."""
    if (type(expected_groups) is not int or not 1 <= expected_groups <= GROUPS
            or len(groups) != expected_groups or [group["group"] for group in groups] != list(range(expected_groups))):
        raise ValueError("complete consecutive output-group coverage required")
    if any([cut["cut_after_sites"] for cut in group["cuts"]] != list(range(1, 11)) for group in groups):
        raise ValueError("all ten declared paired cuts are required")
    total_energy = math.fsum(group["energy"] for group in groups)
    def floor(effective_cut_rank):
        # Every group's error exceeds every one of its cut bounds. Taking
        # its maximum is valid; summing its cuts would double-count energy.
        residual = math.fsum(max(residual_energy_lower_bound(cut, effective_cut_rank)
                                 for cut in group["cuts"]) for group in groups)
        return math.sqrt(residual/total_energy)
    budget = (PACKED_BYTES*10)//11  # Original minimum1.1× storage reduction.
    max_rank = max(rank for rank in range(1, 1025) if family_bytes(rank) <= budget)
    lower, upper = 1, 512
    while lower < upper:
        middle = (lower+upper)//2
        if floor(2*middle) <= OPERATOR_FROBENIUS_TARGET:
            upper = middle
        else:
            lower = middle+1
    necessary = lower
    result = dict(total_source_frobenius_energy=total_energy,
        diagnostic_operator_relative_frobenius_target=OPERATOR_FROBENIUS_TARGET,
        target_is_not_activation_gate=True,
        current_single_bank_rank16_floor=floor(16),
        current_constant_two_bank_rank16_floor=floor(32),
        family="two independent MPO banks per output group; same uniform bond cap in both banks and all groups",
        current_family_parameter_bytes=family_bytes(CURRENT_BANK_RANK),
        packed_source_bytes=PACKED_BYTES, minimum_storage_reduction=1.1,
        maximum_parameter_bytes=budget, maximum_uniform_bank_rank_within_storage=max_rank,
        best_budget_family_frobenius_floor=floor(2*max_rank),
        necessary_uniform_bank_rank=necessary,
        necessary_uniform_family_parameter_bytes=family_bytes(necessary),
        necessary_rank_is_sufficient=False,
        constant_mixture_only=True, activation_error_lower_bound=False,
        dynamic_tripair_mixture_bound=False, arbitrary_subbit_architecture_bound=False)
    rejected = result["best_budget_family_frobenius_floor"] > OPERATOR_FROBENIUS_TARGET
    result.update(bounded_uniform_static_family_rejected=rejected,
        decision=("do_not_fit_this_uniform_static_family_at_the_declared_weight_error_and_storage_targets"
                  if rejected else "capacity_bound_inconclusive_no_fit_or_admission_authorized_by_this_result"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.dataset)
            or Path(args.output).name != args.output or not args.output.endswith(".json")):
        raise ValueError("bounded dataset name and result basename required")
    output = ROOT / "benchmarks/results" / args.output
    if output.exists():
        raise FileExistsError("preserve existing capacity receipt")
    import numpy as np
    import psutil
    started = time.perf_counter()
    process = psutil.Process()
    rss_start = process.memory_info().rss
    peak = rss_start
    receipt = dict(schema="qin.full_ffn_source_capacity.v1", completed=False,
        started_utc=datetime.now(timezone.utc).isoformat(), device="cpu", cpu_threads=4,
        work_limit_seconds=WORK_SECONDS, external_timeout_seconds_required=120,
        rss_growth_limit_bytes=RSS_LIMIT, explicit_workspace_limit_bytes=EXPLICIT_WORKSPACE_LIMIT,
        explicit_workspace_is_allocator_reservation=False, groups=[], packed_bytes_read=0,
        teacher_weights_decoded=False, teacher_groups_decoded=0,
        replay_arrays_decoded=False, heldout_values_decoded=False,
        training_performed=False, optimizer_updates=0, candidate_saved=False,
        tt_svd_reconstruction_performed=False, model_generation=False, cuda_requested=False,
        learned_replacement_admitted=False, production_enabled=False,
        old_cropped_tt_svd_repeated=False, old_rank4_shared_cut_repeated=False,
        original_teacher_identity_sha256=TEACHER_IDENTITY_SHA,
        original_replay_manifest_sha256=MANIFEST_SHA,
        source_training_receipt_sha256=TRAIN_RECEIPT_SHA,
        source_frozen_diagnostic_sha256=DIAGNOSTIC_RECEIPT_SHA)
    source_before = historical_before = model_before = None
    model_path = manifest_path = None
    failure = None
    def check(stage):
        nonlocal peak
        receipt["last_stage"] = stage
        peak = max(peak, process.memory_info().rss)
        if "torch" in sys.modules:
            raise RuntimeError("NumPy-only capacity analysis refuses a Torch import")
        if peak-rss_start > RSS_LIMIT:
            raise MemoryError("capacity RSS growth exceeds512MiB")
        if time.perf_counter()-started >= WORK_SECONDS:
            raise TimeoutError("cooperative source-capacity deadline: "+stage)
    def phase(stage, **extra):
        check(stage)
        print("PHASE "+json.dumps(dict(stage=stage, elapsed_seconds=time.perf_counter()-started, **extra)), flush=True)
    try:
        phase("verify_analysis_and_historical_provenance")
        source_before = source_snapshot(ROOT)
        receipt["analysis_source_sha256_before"] = source_before
        train_path, previous_path = (ROOT / "benchmarks/results" / name
                                     for name in (TRAIN_RECEIPT, DIAGNOSTIC_RECEIPT))
        if digest(train_path) != TRAIN_RECEIPT_SHA or digest(previous_path) != DIAGNOSTIC_RECEIPT_SHA:
            raise ValueError("completed training/diagnostic receipt identity differs")
        training, previous = read_json(train_path), read_json(previous_path)
        if training.get("completed") is not True or previous.get("completed") is not True:
            raise ValueError("prior full-target evidence must be completed")
        manifest_path = ROOT / "runtime/activation_replay" / args.dataset / "manifest.json"
        source, teacher_code = replay_provenance(manifest_path, training)
        historical_before = {str(path): digest(path) for path in (train_path, previous_path, manifest_path)}
        receipt["historical_metadata_sha256_before"] = historical_before
        receipt["original_teacher_code_sha256"] = teacher_code
        receipt["current_source_changes_since_teacher"] = {name: dict(teacher=old, current=source_before[name])
            for name, old in teacher_code.items() if name in source_before and source_before[name] != old}
        receipt["teacher_identity_rebound_to_current_source"] = False
        spec = importlib.util.spec_from_file_location("capacity_original_student", ROOT / "benchmarks/ffn_output_local_student.py")
        student_module = importlib.util.module_from_spec(spec); spec.loader.exec_module(student_module)
        layout = student_module.layout_record()
        if (layout["input_modes"] != list(INPUT_MODES) or layout["output_modes"] != list(OUTPUT_MODES)
                or layout["groups"] != GROUPS or layout["rank"] != CURRENT_BANK_RANK
                or layout["stored_parameter_bytes"] != family_bytes(CURRENT_BANK_RANK)):
            raise ValueError("current original student layout/accounting differs")
        receipt["layout"] = layout
        model_path = Path(source["checkpoint_path"])
        if model_path.is_symlink():
            raise ValueError("teacher checkpoint must be a regular source")
        model_before = file_identity(model_path)
        offset = source.get("tensor_file_offset")
        if (model_before != source.get("checkpoint_identity") or type(offset) is not int
                or offset < 0 or offset+PACKED_BYTES > model_before["size_bytes"]):
            raise ValueError("teacher checkpoint identity or exact target interval differs")
        receipt["source"] = source
        receipt["source_identity_before"] = model_before
        # Eight FP64 group-sized arrays plus four maximum Gram-sized arrays
        # conservatively cover explicit temporaries; actual RSS remains guarded.
        estimate = 8*8*GROUP_ROWS*INPUT_WIDTH+4*8*1024*1024+(PACKED_BYTES//GROUPS)
        if estimate > EXPLICIT_WORKSPACE_LIMIT:
            raise ValueError("explicit source-capacity workspace estimate exceeds bound")
        receipt["explicit_workspace_estimate_bytes"] = estimate
        from qin.gguf_native import dequantize_k
        packed_hash = hashlib.sha256()
        per_group = PACKED_BYTES//GROUPS
        with model_path.open("rb") as handle:
            handle.seek(offset)
            for group in range(GROUPS):
                phase("source_group", group=group, total_groups=GROUPS)
                if file_identity(model_path) != model_before:
                    raise ValueError("teacher source identity changed")
                raw = handle.read(per_group)
                if len(raw) != per_group:
                    raise ValueError("truncated complete source group")
                receipt["packed_bytes_read"] += len(raw); packed_hash.update(raw)
                weight = dequantize_k(raw, 12).reshape(GROUP_ROWS, INPUT_WIDTH).astype(np.float64)
                receipt["teacher_weights_decoded"] = True
                receipt["teacher_groups_decoded"] += 1
                paired = paired_tensor(weight, INPUT_MODES, OUTPUT_MODES)
                if not np.array_equal(unpair_tensor(paired, INPUT_MODES, OUTPUT_MODES), weight):
                    raise ValueError("paired permutation did not preserve every coefficient")
                energy = float(np.einsum("ij,ij->", weight, weight))
                del weight
                record = dict(group=group, output_rows=[group*GROUP_ROWS, (group+1)*GROUP_ROWS],
                              full_input_columns=[0, INPUT_WIDTH], energy=energy, cuts=[])
                for cut in range(1, len(INPUT_MODES)):
                    check("before group%d cut%d" % (group, cut))
                    left = math.prod(paired.shape[:cut])
                    matrix = paired.reshape(left, paired.size//left)
                    measured = cut_analysis(matrix, moments_only=cut == CENTRAL_CUT)
                    if not math.isclose(measured["energy"], energy, rel_tol=1e-12, abs_tol=1e-12):
                        raise ValueError("cut changed source-group Frobenius energy")
                    measured["cut_after_sites"] = cut
                    measured["necessary_rank_for_per_group_operator_target"] = necessary_cut_rank(measured)
                    measured["rank16_relative_frobenius_floor"] = math.sqrt(residual_energy_lower_bound(measured, 16)/energy)
                    measured["rank32_relative_frobenius_floor"] = math.sqrt(residual_energy_lower_bound(measured, 32)/energy)
                    record["cuts"].append(measured)
                    del matrix
                    check("after group%d cut%d" % (group, cut))
                receipt["groups"].append(record)
                del paired, raw
        receipt["packed_sha256"] = packed_hash.hexdigest()
        if receipt["packed_bytes_read"] != PACKED_BYTES or receipt["packed_sha256"] != PACKED_SHA:
            raise ValueError("complete target packed bytes/hash differ")
        phase("complete_source_capacity_aggregation")
        receipt["capacity"] = aggregate_capacity(receipt["groups"])
        receipt["complete_operator_coefficients_observed"] = INPUT_WIDTH*OUTPUT_WIDTH
        receipt["full_dense_operator_materialized"] = False
        receipt["central_eigensolves"] = 0
        receipt["completed"] = True
    except BaseException as exc:
        failure = exc
        receipt["failure"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=8))
    finally:
        try:
            if source_before is not None:
                receipt["analysis_source_sha256_after"] = source_snapshot(ROOT)
                receipt["analysis_source_unchanged"] = receipt["analysis_source_sha256_after"] == source_before
                if not receipt["analysis_source_unchanged"]:
                    raise ValueError("analysis source changed")
            if historical_before is not None:
                after = {name: digest(name) for name in historical_before}
                receipt["historical_metadata_unchanged"] = after == historical_before
                if not receipt["historical_metadata_unchanged"]:
                    raise ValueError("historical receipt/replay manifest changed")
            if model_before is not None:
                receipt["source_identity_after"] = file_identity(model_path)
                receipt["source_identity_unchanged"] = receipt["source_identity_after"] == model_before
                if not receipt["source_identity_unchanged"]:
                    raise ValueError("teacher source identity changed")
        except BaseException as exc:
            failure = failure or exc
            receipt["preservation_failure"] = dict(type=type(exc).__name__, message=str(exc))
        peak = max(peak, process.memory_info().rss)
        receipt.update(elapsed_seconds=time.perf_counter()-started, rss_peak_bytes=peak,
            rss_growth_bytes=peak-rss_start, torch_imported="torch" in sys.modules,
            cuda_initialized=False if "torch" not in sys.modules else None)
        receipt["completed"] &= (failure is None and not receipt["torch_imported"]
            and peak-rss_start <= RSS_LIMIT and receipt["elapsed_seconds"] < WORK_SECONDS
            and all(receipt.get(name, False) for name in
                ("analysis_source_unchanged", "historical_metadata_unchanged", "source_identity_unchanged")))
        if not receipt["completed"]:
            receipt.pop("capacity", None)  # Partial scans never become capacity decisions.
        raw = json.dumps(receipt, indent=2, allow_nan=False).encode("utf-8")
        if len(raw) > MAX_JSON_BYTES:
            raise ValueError("bounded capacity receipt exceeded4MiB")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as handle:
            handle.write(raw)
        print("RESULT "+str(output), flush=True)
    return 0 if receipt["completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
