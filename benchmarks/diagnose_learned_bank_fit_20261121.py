"""Evaluate one saved student; no optimization, GPU, or full-model generation.

The oracle uses teacher labels and cannot be deployed. Its per-sample convex
mixture gives the lowest L2 error available from these two already fitted banks,
separating their current output limitations from avoidable routing error.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
from qin.learned_projection import LearnedProjection, load_artifact, source_binding
from qin.qwen35_checkpoint import STAGING_ROOT
from distill_learned_projection import collect_workload, errors


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-seconds", type=int, default=120)
    args = parser.parse_args()
    if Path(args.output).name != args.output or not args.output.endswith(".json") or not 20 <= args.max_seconds <= 300:
        raise ValueError("require a new JSON basename and 20..300 second bound")
    root = Path(__file__).resolve().parents[1]
    output = root/"benchmarks/results"/args.output
    if output.exists(): raise FileExistsError("preserve existing result: "+str(output))
    source_receipt = root/"benchmarks/results/qin_learned_projection_distillation_20261121_r1.json"
    artifact_path = root/"runtime/structured/qin_learned_projection_distillation_20261121_r1.json"
    prior = json.loads(source_receipt.read_text(encoding="utf-8"))
    artifact = load_artifact(artifact_path)
    artifact_hash, prior_hash = digest(artifact_path), digest(source_receipt)
    if artifact_hash != prior["artifact_file_sha256"] or artifact["candidate_sha256"] != prior["candidate_sha256"]:
        raise ValueError("saved candidate differs from completed training receipt")
    if artifact["source"] != prior["source"] or artifact["candidate"]["mode"] != "full_phase":
        raise ValueError("source or saved control identity differs")
    counts = [len(prior[k+"_token_ids"]) for k in ("train", "validation", "heldout")]
    if counts[0] > 512 or max(counts[1:]) > 256: raise ValueError("saved workload exceeds bounded probe")
    checkpoint = STAGING_ROOT/artifact["source"]["checkpoint_file_name"]
    stat = checkpoint.stat()
    checkpoint_identity = (stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino)
    started, failure = time.perf_counter(), None
    receipt = dict(schema="qin.learned_bank_fit_diagnostic.v1", device="cpu", trained_parameters_changed=False,
        optimization_steps=0, full_model_generation=False, oracle_uses_teacher_labels=True,
        oracle_is_deployable=False, source_receipt_sha256=prior_hash, artifact_file_sha256=artifact_hash,
        candidate_sha256=artifact["candidate_sha256"], source=artifact["source"],
        published_controls=[dict(mode=c["mode"], validation=c["validation"], heldout=c["heldout"],
            training_fit=None, oracle_fit=None,
            missing_reason="only full_phase trained values were saved; no retraining performed")
            for c in prior["controls"] if c["mode"] != "full_phase"])
    try:
        torch.set_num_threads(4)
        source, ids, inputs, targets, _, slices = collect_workload(checkpoint,
            artifact["source"]["tensor_name"], *counts, artifact["validation"]["seed"])
        expected = sum([prior[k+"_token_ids"] for k in ("train", "validation", "heldout")], [])
        if source != artifact["source"] or ids != expected: raise ValueError("original source/split replay differs")
        student = LearnedProjection(artifact, device="cpu")
        values, banks = [], [[], []]
        with torch.inference_mode():
            for row in inputs:
                if time.perf_counter()-started > args.max_seconds: raise TimeoutError("CPU diagnostic time bound reached")
                values.append(student(row))
                padded = F.pad(row, (0, (1 << student.bits)-student.input_width))
                for index, operator in enumerate(student.operators):
                    banks[index].append(operator.matvec(padded)[:student.output_width])
        prediction = torch.stack(values).double()
        first, second = [torch.stack(items).double() for items in banks]
        truth = targets.double()
        direction = first-second
        norm2 = direction.square().sum(dim=1)
        alpha = torch.where(norm2 > 0,
            ((truth-second)*direction).sum(dim=1)/norm2.clamp_min(1e-30), .5).clamp(0, 1)
        oracle = second+alpha[:, None]*direction
        uniform = (first+second)/2
        actual_errors = (prediction-truth).square().sum(dim=1)
        oracle_errors = (oracle-truth).square().sum(dim=1)
        slack = 1e-6*truth.square().sum(dim=1).clamp_min(1e-12)
        if not bool((oracle_errors <= actual_errors+slack).all()):
            raise RuntimeError("oracle lower-bound sanity check failed")
        receipt["splits"] = {}
        for name, selection in zip(("train", "validation", "heldout"), slices):
            fitted, lower = errors(prediction[selection], truth[selection]), errors(oracle[selection], truth[selection])
            receipt["splits"][name] = dict(samples=len(inputs[selection]), learned_router=fitted,
                uniform_router=errors(uniform[selection], truth[selection]), oracle_convex_mixture=lower,
                bank0=errors(first[selection], truth[selection]), bank1=errors(second[selection], truth[selection]),
                oracle_weight_range=[float(alpha[selection].min()), float(alpha[selection].max())],
                routing_regret_fraction=(fitted["normalized_mse"]-lower["normalized_mse"])/max(fitted["normalized_mse"], 1e-30),
                any_router_can_meet_relative_gate_with_these_banks=lower["max_relative_error"] <= artifact["limits"]["max_relative_error"])
        original = next(c["heldout"] for c in prior["controls"] if c["mode"] == "full_phase")
        recomputed = receipt["splits"]["heldout"]["learned_router"]
        receipt["published_fit_reproduced"] = all(abs(recomputed[k]-original[k]) <= 2e-5 for k in original)
        final_stat = checkpoint.stat()
        leading_fixed_output_bits = student.bits-(student.output_width-1).bit_length()
        inactive = sum(len(core["values"])//2 for bank in artifact["candidate"]["banks"]
                       for core in bank[:leading_fixed_output_bits])
        receipt.update(stored_trainable_scalars=artifact["candidate"]["stored_scalars"],
            structurally_unused_output_slice_scalars=inactive,
            padded_output_width=1 << student.bits, used_output_width=student.output_width,
            admission_gate_changed=False, model_quality_established=False,
            source_identity_unchanged=checkpoint_identity == (final_stat.st_size, final_stat.st_mtime_ns, final_stat.st_dev, final_stat.st_ino),
            oracle_lower_bound_relative_slack=1e-6, elapsed_seconds=time.perf_counter()-started)
    except Exception as exc:
        failure = exc
        receipt["failure"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=6))
    finally:
        receipt["artifact_unchanged"] = digest(artifact_path) == artifact_hash
        receipt["source_receipt_unchanged"] = digest(source_receipt) == prior_hash
        receipt["elapsed_seconds"] = time.perf_counter()-started
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle: json.dump(receipt, handle, indent=2, allow_nan=False)
        print("RESULT "+str(output), flush=True)
    if failure: raise failure
    return 0 if receipt["published_fit_reproduced"] and receipt["artifact_unchanged"] and receipt["source_receipt_unchanged"] and receipt["source_identity_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
