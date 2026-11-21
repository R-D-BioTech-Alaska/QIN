"""Bounded CPU distillation on a full real first-layer GDN projection.

No TT-SVD, synthetic Gaussian teacher, model rewrite, or GPU allocation.
Real input is RMSNorm of staged token embeddings. Exact target is the full
48-output pretrained alpha/beta projection. Reports never imply model parity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.nn.functional as F

from qin.gguf_matrix import GGUFMatrixRows
from qin.qwen35_checkpoint import STAGING_ROOT, EXPECTED_BLOB_DIGESTS
from qin.qwen35_ffn import qwen35_rmsnorm
from qin.subbit import SubBitOperator
from qin.learned_projection import (SCHEMA, MODES, activation_qualified,
    candidate_digest, routing_features, source_binding, validate_artifact)


def ids_digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def collect_workload(checkpoint, tensor, train_count, validation_count, test_count, seed):
    reader = GGUFMatrixRows(checkpoint, architecture="qwen35")
    info = reader.tensor_info(tensor)
    if info["input_width"] != 5120 or info["output_width"] != 48:
        raise ValueError("expected full Qwen35 5120-to-48 recurrent projection")
    source = source_binding(reader, tensor)
    vocab = reader.tensor_info("token_embd.weight")["output_width"]
    count = train_count + validation_count + test_count
    ids = random.Random(seed).sample(range(vocab), count)
    norm_spec = reader.gguf.tensors["blk.0.attn_norm.weight"]
    if tuple(norm_spec.dims) != (5120,) or norm_spec.ggml_type != 0:
        raise ValueError("invalid real first-block normalization")
    norm_raw = reader.gguf._read(reader.gguf.data_start + norm_spec.offset, 5120*4)
    gamma = torch.from_numpy(np.frombuffer(norm_raw, dtype="<f4").copy())
    inputs = torch.stack([qwen35_rmsnorm(torch.from_numpy(
        reader.rows("token_embd.weight", token, 1)[0]), gamma) for token in ids])
    weight = torch.from_numpy(reader.rows(tensor, 0, 48))
    # Independent high-precision accumulation over the real decoded weights.
    outputs = (inputs.double() @ weight.double().T).float()
    if source_binding(reader, tensor) != source:
        raise ValueError("source changed while collecting workload")
    train = slice(0, train_count)
    valid = slice(train_count, train_count+validation_count)
    test = slice(train_count+validation_count, count)
    return source, ids, inputs, outputs, weight, (train, valid, test)


class Student(torch.nn.Module):
    def __init__(self, input_width, output_width, rank, seed):
        super().__init__()
        self.input_width, self.output_width = input_width, output_width
        self.bits = max(input_width, output_width).bit_length()
        if max(input_width, output_width) == 1 << (self.bits-1):
            self.bits -= 1
        generator = torch.Generator().manual_seed(seed)
        self.banks = torch.nn.ModuleList()
        self.operators = []
        for _ in range(2):
            cores = []
            left = 1
            for site in range(self.bits):
                right = 1 if site == self.bits-1 else rank
                core = torch.randn(left, 2, 2, right, generator=generator) / math.sqrt(2*left)
                if site == self.bits-1:
                    core *= .05
                cores.append(torch.nn.Parameter(core.contiguous()))
                left = right
            params = torch.nn.ParameterList(cores)
            self.banks.append(params)
            self.operators.append(SubBitOperator(list(params), provenance="activation-distillation"))
        self.head = torch.nn.Parameter(torch.zeros(2, 14))
        self.biases = torch.nn.Parameter(torch.zeros(2))

    def forward(self, x, features):
        padded = F.pad(x, (0, (1 << self.bits)-self.input_width))
        gates = torch.softmax(features @ self.head.T + self.biases, dim=-1)
        values = [op.matvec(padded)[:, :self.output_width] for op in self.operators]
        return sum(value*gates[:, bank:bank+1] for bank, value in enumerate(values))

    def serialize(self, mode):
        return dict(mode=mode, bits=self.bits,
            banks=[[dict(shape=list(core.shape), values=core.detach().reshape(-1).tolist())
                    for core in bank] for bank in self.banks],
            head=self.head.detach().tolist(), biases=self.biases.detach().tolist(),
            stored_scalars=sum(p.numel() for p in self.parameters()))


def errors(prediction, truth):
    with torch.no_grad():
        delta = prediction.double() - truth.double()
        relative = torch.linalg.vector_norm(delta, dim=-1) / torch.linalg.vector_norm(
            truth.double(), dim=-1).clamp_min(1e-12)
        return dict(max_relative_error=float(relative.max()),
                    mean_relative_error=float(relative.mean()),
                    max_absolute_error=float(delta.abs().max()),
                    normalized_mse=float(delta.square().mean() /
                        truth.double().square().mean().clamp_min(1e-12)))


def predict_bounded(model, x, features, batch):
    with torch.no_grad():
        return torch.cat([model(x[i:i+batch], features[i:i+batch])
                          for i in range(0, len(x), batch)])


def train_control(mode, inputs, targets, slices, *, steps, rank, batch, seed, seconds):
    started = time.perf_counter()
    features = torch.tensor([routing_features(row.tolist(), mode) for row in inputs], dtype=torch.float32)
    train, valid, test = slices
    model = Student(inputs.shape[1], targets.shape[1], rank, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    generator = torch.Generator().manual_seed(seed+1)
    scale = targets[train].square().mean().clamp_min(1e-12)
    best_loss, best, actual_steps = float("inf"), None, 0
    for step in range(steps):
        if time.perf_counter()-started >= seconds:
            break
        index = torch.randint(len(inputs[train]), (batch,), generator=generator)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(inputs[train][index], features[train][index])
        loss = (prediction-targets[train][index]).square().mean() / scale
        if not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite learned objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        actual_steps += 1
        if (step+1) % 10 == 0 or step+1 == steps:
            prediction = predict_bounded(model, inputs[valid], features[valid], batch)
            score = errors(prediction, targets[valid])["normalized_mse"]
            if score < best_loss:
                best_loss = score
                best = {key: value.detach().clone() for key, value in model.state_dict().items()}
    if best is not None:
        model.load_state_dict(best)
    validation = errors(predict_bounded(model, inputs[valid], features[valid], batch), targets[valid])
    test_started = time.perf_counter()
    heldout = errors(predict_bounded(model, inputs[test], features[test], batch), targets[test])
    return model, dict(mode=mode, requested_steps=steps, executed_steps=actual_steps,
        training_completed=actual_steps == steps, validation=validation, heldout=heldout,
        elapsed_seconds=time.perf_counter()-started,
        heldout_candidate_seconds=time.perf_counter()-test_started,
        trainable_scalars=sum(p.numel() for p in model.parameters()),
        stored_parameter_bytes=4*sum(p.numel() for p in model.parameters()),
        checkpoint_selection="validation-only", independent_test_split=True)


def exclusive_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, help="new result JSON basename")
    parser.add_argument("--tensor", choices=("blk.0.ssm_alpha.weight", "blk.0.ssm_beta.weight"),
                        default="blk.0.ssm_beta.weight")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--train-samples", type=int, default=256)
    parser.add_argument("--validation-samples", type=int, default=64)
    parser.add_argument("--heldout-samples", type=int, default=64)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--max-seconds", type=int, default=240)
    parser.add_argument("--seed", type=int, default=20261121)
    args = parser.parse_args()
    if (Path(args.output).name != args.output or not args.output.endswith(".json")
            or not 1 <= args.steps <= 1000 or not 1 <= args.rank <= 16
            or not 32 <= args.train_samples <= 512 or not 32 <= args.validation_samples <= 256
            or not 32 <= args.heldout_samples <= 256 or not 1 <= args.batch <= 32
            or not 20 <= args.max_seconds <= 1200):
        raise ValueError("distillation arguments exceed bounded experiment")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    project = Path(__file__).resolve().parents[1]
    result_path = project / "benchmarks" / "results" / args.output
    artifact_path = project / "runtime" / "structured" / args.output
    if result_path.exists() or artifact_path.exists():
        raise FileExistsError("preserve earlier receipt/artifact; choose a new basename")
    checkpoint = STAGING_ROOT / ("sha256-"+EXPECTED_BLOB_DIGESTS[0])
    started = time.perf_counter()
    source, ids, inputs, targets, weight, slices = collect_workload(checkpoint, args.tensor,
        args.train_samples, args.validation_samples, args.heldout_samples, args.seed)
    train, valid, test = slices
    print("WORKLOAD_READY "+json.dumps(dict(tensor=args.tensor, samples=len(ids),
        input_width=inputs.shape[1], output_width=targets.shape[1], device="cpu")), flush=True)
    controls, artifact = [], None
    for mode in MODES:
        model, report = train_control(mode, inputs, targets, slices, steps=args.steps,
            rank=args.rank, batch=args.batch, seed=args.seed, seconds=args.max_seconds/len(MODES))
        controls.append(report)
        print("CONTROL "+json.dumps(report, allow_nan=False), flush=True)
        if mode == "full_phase":
            artifact = dict(schema=SCHEMA, source=source, input_width=inputs.shape[1],
                output_width=targets.shape[1], candidate=model.serialize(mode),
                limits=dict(max_relative_error=.02, max_absolute_error=.02),
                model_validation=dict(completed=False, reason="no full-model candidate run yet"))
            artifact["candidate_sha256"] = candidate_digest(artifact)
            artifact["validation"] = dict(candidate_sha256=artifact["candidate_sha256"],
                training_completed=report["training_completed"], split_disjoint=True,
                train_samples=args.train_samples, validation_samples=args.validation_samples,
                heldout_samples=args.heldout_samples,
                train_ids_sha256=ids_digest(ids[train]),
                validation_ids_sha256=ids_digest(ids[valid]), heldout_ids_sha256=ids_digest(ids[test]),
                heldout_max_relative_error=report["heldout"]["max_relative_error"],
                heldout_max_absolute_error=report["heldout"]["max_absolute_error"],
                teacher="full source projection with FP64 accumulation", seed=args.seed)
        del model
    assert artifact is not None
    validate_artifact(artifact)
    dense_started = time.perf_counter()
    for _ in range(20):
        _ = inputs[test] @ weight.T
    dense_seconds = (time.perf_counter()-dense_started)/20
    report = dict(schema="qin.learned_projection_distillation.v1", source=source,
        model="huihui_ai/Qwen3.8-abliterated:27b", device="cpu", source_read_only=True,
        source_modified=False, full_projection_not_crop=True,
        workload="first-block RMSNorm of real GGUF token embeddings",
        token_sampling="fixed uniform vocabulary IDs; not a natural-language corpus",
        train_token_ids=ids[train], validation_token_ids=ids[valid], heldout_token_ids=ids[test],
        controls=controls, same_initial_parameters_and_batches=True,
        controls_parameter_matched=len({r["trainable_scalars"] for r in controls}) == 1,
        exact_dense_heldout_batch_seconds=dense_seconds,
        dense_timing_excludes_source_load=True,
        activation_gate_passed=activation_qualified(artifact),
        model_gate_passed=False, default_enabled=False,
        coherent_advantage_established=False, acceleration_claimed=False,
        candidate_sha256=artifact["candidate_sha256"], artifact_path=str(artifact_path),
        artifact_role="learned values; experimental shadow qualification only",
        elapsed_seconds=time.perf_counter()-started)
    # Write artifact and receipt only to new paths. Neither changes the checkpoint.
    exclusive_json(artifact_path, artifact)
    report["artifact_file_sha256"] = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    report["artifact_file_bytes"] = artifact_path.stat().st_size
    exclusive_json(result_path, report)
    print("RESULT "+str(result_path), flush=True)
    print("ACTIVATION_GATE "+str(report["activation_gate_passed"]), flush=True)


if __name__ == "__main__":
    main()
