"""Deployment mechanics on explicitly synthetic identity teachers only.

Offline evidence fixtures exercise admission plumbing; they are not learned
language-quality evidence. The real failed Qwen artifact remains unqualified.
"""
from copy import deepcopy
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from qin import learned_projection as learned
from qin.gguf_native import GGUFWeightError


class TinyReader:
    def __init__(self, path, torch):
        self.path = path
        self.weight_reads = 0
        self.weight_bytes = 0
        self.info = {name: dict(name=name, input_width=8, output_width=8,
                     tensor_bytes=256, ggml_type=0, offset=offset, row_bytes=32)
                     for name, offset in (("target", 0), ("other", 256))}
        weights = torch.cat((torch.eye(8).reshape(-1),
                             2*torch.eye(8).reshape(-1)))
        import struct
        path.write_bytes(struct.pack("<128f", *weights.tolist()))
        self.gguf = SimpleNamespace(path=path, data_start=0, _read=self.read)

    def tensor_info(self, name):
        return self.info[name].copy()

    def read(self, offset, count):
        self.weight_reads += 1
        self.weight_bytes += count
        with self.path.open("rb") as file:
            file.seek(offset)
            return file.read(count)


class ExactMemory:
    def __init__(self, reader, torch):
        self.reader, self.torch = reader, torch
        self.device = torch.device("cpu")
        self.host_budget_bytes = 1 << 20
        self._host_bytes = 0
        self.workspace_bytes = 1 << 20
        self.calls, self.batch_calls = 0, 0
        self.source_checks, self.workspace_checks = 0, 0
        self.closed = False
        self.workspace_available = True
        self.identity = self.stat_identity()

    def stat_identity(self):
        stat = self.reader.path.stat()
        return stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino

    def _target(self, device):
        if device is not None and self.torch.device(device) != self.device:
            raise GGUFWeightError("weight provider cannot switch execution devices")
        return self.device

    def assert_source(self):
        self.source_checks += 1
        if self.closed or self.stat_identity() != self.identity:
            raise GGUFWeightError("checkpoint identity changed or memory closed")

    def _check_workspace(self):
        self.workspace_checks += 1
        if not self.workspace_available:
            raise GGUFWeightError("insufficient free CUDA memory for bounded decode workspace")

    def projection(self, name, x, *, device=None, block_rows=None):
        self._target(device)
        self.assert_source()
        self._check_workspace()
        self.calls += 1
        info = self.reader.tensor_info(name)
        raw = self.reader.read(info["offset"], info["tensor_bytes"])
        matrix = self.torch.frombuffer(bytearray(raw), dtype=self.torch.float32).reshape(8, 8)
        return matrix @ self.torch.as_tensor(x, dtype=self.torch.float32)

    def projection_batch(self, name, inputs, *, device=None):
        self.batch_calls += 1
        return self.torch.stack([self.projection(name, row, device=device)
                                for row in inputs])

    def stats(self):
        return dict(projections=self.calls, projection_batches=self.batch_calls,
                    host_resident_bytes=self._host_bytes,
                    host_budget_bytes=self.host_budget_bytes,
                    source_fetch_bytes=self.reader.weight_bytes)

    def close(self):
        self.closed = True


def artifact_for(reader, *, scale=1.001, qualified=True):
    cores = [dict(shape=[1, 2, 2, 1], values=[1., 0., 0., 1.]) for _ in range(3)]
    cores[-1]["values"] = [scale, 0., 0., scale]
    artifact = dict(schema=learned.SCHEMA, source=learned.source_binding(reader, "target"),
        input_width=8, output_width=8,
        candidate=dict(mode="full_phase", bits=3,
            banks=[deepcopy(cores), deepcopy(cores)], head=[[0.]*14, [0.]*14],
            biases=[0., 0.], stored_scalars=54),
        limits=dict(max_relative_error=.02, max_absolute_error=.02))
    artifact["candidate_sha256"] = learned.candidate_digest(artifact)
    artifact["validation"] = dict(candidate_sha256=artifact["candidate_sha256"],
        training_completed=True, split_disjoint=True, heldout_samples=32,
        train_ids_sha256="b"*64, heldout_ids_sha256="c"*64,
        heldout_max_relative_error=.001, heldout_max_absolute_error=.008)
    if qualified:
        artifact["model_validation"] = dict(candidate_sha256=artifact["candidate_sha256"],
            completed=True, case_count=2, failed_cases=0, exact_token_ids=True,
            independent_baseline=True, suite_sha256="d"*64,
            receipt_path="synthetic-only://deployment-unit-fixture")
    return artifact


@pytest.fixture
def setup_memory(tmp_path):
    torch = pytest.importorskip("torch")
    reader = TinyReader(tmp_path/"synthetic-only.gguf", torch)
    base = ExactMemory(reader, torch)
    artifact = artifact_for(reader)
    return torch, reader, base, artifact


@pytest.mark.parametrize("failed_gate", ["activation", "model", "model_digest", "candidate_digest"])
def test_deployment_rejects_unqualified_before_budget_or_candidate_load(setup_memory, monkeypatch, failed_gate):
    _, reader, base, artifact = setup_memory
    if failed_gate == "activation":
        artifact["validation"]["heldout_max_relative_error"] = .5
    elif failed_gate == "model":
        artifact.pop("model_validation")
    elif failed_gate == "model_digest":
        artifact["model_validation"]["candidate_sha256"] = "f"*64
    else:
        artifact["candidate"]["banks"][0][0]["values"][0] = 2.
    reads = reader.weight_reads
    monkeypatch.setattr(learned, "LearnedProjection", lambda *a, **k: pytest.fail("candidate must not load"))
    with pytest.raises(learned.LearnedProjectionError):
        learned.GuardedStructuredMemory(base, artifact, mode="deploy")
    assert base.host_budget_bytes == 1 << 20
    assert reader.weight_reads == reads
    assert base.calls == 0


def test_deployment_returns_candidate_without_exact_weight_reads(setup_memory):
    torch, reader, base, artifact = setup_memory
    memory = learned.GuardedStructuredMemory(base, artifact, mode="deploy")
    reads, byte_count = reader.weight_reads, reader.weight_bytes
    x = torch.arange(1., 9.)
    output = memory.projection("target", x)
    torch.testing.assert_close(output, x*1.001)
    assert not torch.equal(output, x)
    assert reader.weight_reads == reads and reader.weight_bytes == byte_count
    assert base.calls == 0
    stats = memory.stats()
    assert stats["projections"] == 1
    assert stats["structured"]["exact_projections_avoided"] == 1
    assert stats["structured"]["replacements"] == 1
    assert stats["structured"]["max_relative_error"] is None
    assert stats["structured"]["exact_verification_per_projection"] is False
    assert stats["structured"]["acceleration_claimed"] is False
    assert base.source_checks >= 2 and base.workspace_checks == 1


def test_other_projections_and_batches_delegate_unchanged(setup_memory):
    torch, _, base, artifact = setup_memory
    memory = learned.GuardedStructuredMemory(base, artifact, mode="deploy")
    x = torch.arange(1., 9.)
    assert torch.equal(memory.projection("other", x), 2*x)
    values = torch.stack((x, 2*x))
    assert torch.equal(memory.projection_batch("other", values), 2*values)
    assert base.calls == 3 and base.batch_calls == 1
    assert memory.stats()["structured"]["deployment_calls"] == 0


@pytest.mark.parametrize("mutation", ["renamed_target", "missing_source"])
def test_other_tensors_delegate_even_after_runtime_source_metadata_changes(setup_memory, mutation):
    torch, _, base, artifact = setup_memory
    memory = learned.GuardedStructuredMemory(base, artifact, mode="deploy")
    if mutation == "renamed_target":
        memory.artifact["source"]["tensor_name"] = "other"
    else:
        memory.artifact["source"] = None
    x = torch.arange(1., 9.)
    assert torch.equal(memory.projection("other", x), 2*x)
    values = torch.stack((x, 2*x))
    assert torch.equal(memory.projection_batch("other", values), 2*values)
    assert base.calls == 3 and base.batch_calls == 1
    stats = memory.stats()
    assert stats["projections"] == 3 and stats["projection_batches"] == 1
    assert stats["structured"]["attempts"] == 0
    # The originally qualified target must still enter deployment preflight,
    # where changed evidence refuses execution instead of redirecting the target.
    with pytest.raises(learned.LearnedProjectionError):
        memory.projection("target", x)
    with pytest.raises(learned.LearnedProjectionError):
        memory.projection_batch("target", values)
    assert base.calls == 3


@pytest.mark.parametrize("bad_input", ["width", "rank", "nan", "infinity", "overflow", "grad", "sparse"])
def test_invalid_input_fails_before_candidate_or_exact(setup_memory, bad_input, monkeypatch):
    torch, reader, base, artifact = setup_memory
    memory = learned.GuardedStructuredMemory(base, artifact, mode="deploy")
    x = torch.ones(8)
    if bad_input == "width": x = torch.ones(7)
    elif bad_input == "rank": x = x[None, :]
    elif bad_input == "nan": x[0] = float("nan")
    elif bad_input == "infinity": x[0] = float("inf")
    elif bad_input == "overflow": x = torch.full((8,), 1e300, dtype=torch.float64)
    elif bad_input == "grad": x.requires_grad_(True)
    elif bad_input == "sparse": x = x.to_sparse()
    reads = reader.weight_reads
    monkeypatch.setattr(learned.LearnedProjection, "__call__", lambda *a: pytest.fail("candidate must not run"))
    with pytest.raises(GGUFWeightError): memory.projection("target", x)
    assert base.calls == 0 and reader.weight_reads == reads


@pytest.mark.parametrize("window", [0, -1, 1.5, True])
def test_invalid_row_window_and_unknown_options_are_rejected(setup_memory, window):
    torch, _, base, artifact = setup_memory
    memory = learned.GuardedStructuredMemory(base, artifact, mode="deploy")
    with pytest.raises(GGUFWeightError):
        memory.projection("target", torch.ones(8), block_rows=window)
    with pytest.raises(TypeError):
        memory.projection("target", torch.ones(8), unsupported_option=1)
    assert base.calls == 0


@pytest.mark.parametrize("failure", ["closed", "source", "device", "headroom", "metadata", "workspace"])
def test_original_memory_contracts_remain_required(setup_memory, failure, monkeypatch):
    torch, reader, base, artifact = setup_memory
    memory = learned.GuardedStructuredMemory(base, artifact, mode="deploy")
    args = {}
    if failure == "closed": base.closed = True
    elif failure == "source":
        stat = reader.path.stat()
        os.utime(reader.path, ns=(stat.st_atime_ns, stat.st_mtime_ns+1_000_000))
    elif failure == "device": args["device"] = "cuda:0"
    elif failure == "headroom": base.workspace_available = False
    elif failure == "metadata": reader.info["target"]["output_width"] = 7
    elif failure == "workspace": base.workspace_bytes = 4096
    monkeypatch.setattr(learned.LearnedProjection, "__call__", lambda *a: pytest.fail("candidate must not run"))
    with pytest.raises((GGUFWeightError, learned.LearnedProjectionError)):
        memory.projection("target", torch.ones(8), **args)
    assert base.calls == 0


@pytest.mark.parametrize("failure", ["exception", "nonfinite", "shape", "dtype", "not_tensor"])
def test_candidate_failure_performs_exact_fallback_once(setup_memory, monkeypatch, failure):
    torch, reader, base, artifact = setup_memory
    memory = learned.GuardedStructuredMemory(base, artifact, mode="deploy")
    x = torch.arange(1., 9.)
    def bad(self, values):
        if failure == "exception":
            values.zero_()
            raise RuntimeError("synthetic candidate failure after mutating private input")
        if failure == "nonfinite": return torch.full_like(values, float("nan"))
        if failure == "shape": return values[:7]
        if failure == "dtype": return values.double()
        return [1.]*8
    monkeypatch.setattr(learned.LearnedProjection, "__call__", bad)
    before = reader.weight_reads
    assert torch.equal(memory.projection("target", x), torch.arange(1., 9.))
    assert torch.equal(x, torch.arange(1., 9.))
    assert base.calls == 1 and reader.weight_reads == before+1
    stats = memory.stats()
    assert stats["projections"] == 1
    assert stats["structured"]["fallbacks"] == 1
    assert stats["structured"]["exact_projections_avoided"] == 0


def test_batch_skips_exact_for_successes_and_falls_back_only_failed_rows(setup_memory, monkeypatch):
    torch, reader, base, artifact = setup_memory
    memory = learned.GuardedStructuredMemory(base, artifact, mode="deploy")
    real_call = learned.LearnedProjection.__call__
    def one_failure(self, values):
        if float(values[0]) == 2.:
            raise RuntimeError("one synthetic row fails")
        return real_call(self, values)
    monkeypatch.setattr(learned.LearnedProjection, "__call__", one_failure)
    values = torch.stack((torch.ones(8), torch.full((8,), 2.), torch.full((8,), 3.)))
    before = reader.weight_reads
    result = memory.projection_batch("target", values)
    expected = values*1.001
    expected[1] = values[1]
    torch.testing.assert_close(result, expected)
    assert base.calls == 1 and reader.weight_reads == before+1
    stats = memory.stats()
    assert stats["projections"] == 3 and stats["projection_batches"] == 1
    assert stats["structured"]["exact_projections_avoided"] == 2
    assert stats["structured"]["fallbacks"] == 1


@pytest.mark.parametrize("shape", [(8,), (0, 8), (17, 8), (2, 7), (2, 2, 8)])
def test_batch_boundaries_reject_before_weight_reads(setup_memory, shape):
    torch, reader, base, artifact = setup_memory
    memory = learned.GuardedStructuredMemory(base, artifact, mode="deploy")
    before = reader.weight_reads
    with pytest.raises(GGUFWeightError):
        memory.projection_batch("target", torch.ones(shape))
    assert base.calls == 0 and reader.weight_reads == before


def test_external_artifact_mutation_cannot_change_loaded_deployment(setup_memory):
    torch, _, base, artifact = setup_memory
    memory = learned.GuardedStructuredMemory(base, artifact, mode="deploy")
    artifact["candidate"]["banks"][0][0]["values"][0] = 99.
    artifact["model_validation"]["failed_cases"] = 1
    x = torch.ones(8)
    torch.testing.assert_close(memory.projection("target", x), x*1.001)
    assert base.calls == 0


def test_deployment_uses_loaded_parameters_without_reserializing_archive(setup_memory, monkeypatch):
    torch, reader, base, artifact = setup_memory
    memory = learned.GuardedStructuredMemory(base, artifact, mode="deploy")
    original_digest = memory.stats()["structured"]["candidate_sha256"]
    class ForbiddenParameterScan(list):
        def __iter__(self):
            pytest.fail("deployment must not scan archived parameter lists")
        def __getitem__(self, index):
            pytest.fail("deployment must not read archived parameter lists")
    # Loaded tensors and immutable routing tuples already own the original
    # qualified values; this JSON archive is not a second executable model.
    memory.artifact["candidate"]["banks"] = ForbiddenParameterScan()
    memory.artifact["candidate"]["head"][0][0] = 99.
    memory.artifact["candidate"]["biases"][0] = 99.
    monkeypatch.setattr(learned, "_canonical", lambda *a: pytest.fail(
        "target execution must not serialize the full artifact"))
    reads = reader.weight_reads
    x = torch.arange(1., 9.)
    torch.testing.assert_close(memory.projection("target", x), x*1.001)
    values = torch.stack((x, 2*x))
    torch.testing.assert_close(memory.projection_batch("target", values), values*1.001)
    assert base.calls == 0 and reader.weight_reads == reads
    stats = memory.stats()
    assert stats["projections"] == 3 and stats["projection_batches"] == 1
    assert stats["structured"]["candidate_sha256"] == original_digest
    assert stats["structured"]["exact_projections_avoided"] == 3


@pytest.mark.parametrize("section,key,value", [
    ("limits", "max_relative_error", .05),
    ("validation", "heldout_max_relative_error", .5),
    ("model_validation", "failed_cases", 1),
    ("model_validation", "failed_cases", False),
    ("source", "tensor_packed_sha256", "f"*64),
    ("source", "tensor_dims", [8, 7]),
    ("candidate", "bits", 4),
])
def test_mutation_of_runtime_evidence_refuses_deployment(setup_memory, section, key, value):
    torch, _, base, artifact = setup_memory
    memory = learned.GuardedStructuredMemory(base, artifact, mode="deploy")
    memory.artifact[section][key] = value
    with pytest.raises(learned.LearnedProjectionError, match="evidence changed"):
        memory.projection("target", torch.ones(8))
    assert base.calls == 0


@pytest.mark.parametrize("mutation", ["core", "head", "program", "replacement"])
def test_runtime_candidate_mutation_restores_exact_fallback(setup_memory, mutation):
    torch, _, base, artifact = setup_memory
    memory = learned.GuardedStructuredMemory(base, artifact, mode="deploy")
    if mutation == "core": memory.candidate.operators[0].cores[0].mul_(2.)
    elif mutation == "head": memory.candidate.head.gain = 2.
    elif mutation == "program": memory.candidate.bank.tripair.mode = "phase_ablation"
    else: memory.candidate = lambda x: x*99
    x = torch.ones(8)
    assert torch.equal(memory.projection("target", x), x)
    assert base.calls == 1
    assert memory.stats()["structured"]["exact_projections_avoided"] == 0


def test_constructor_inside_inference_mode_and_budget_release(setup_memory):
    torch, _, base, artifact = setup_memory
    with torch.inference_mode():
        memory = learned.GuardedStructuredMemory(base, artifact, mode="deploy")
        memory.projection("target", torch.ones(8))
    assert base.host_budget_bytes == (1 << 20)-216
    memory.close()
    assert base.host_budget_bytes == 1 << 20
    assert memory.stats()["structured"]["stored_parameter_bytes"] == 216


def test_workspace_estimate_covers_batch_outputs_fp64_routing_and_padding(setup_memory):
    torch, _, _, artifact = setup_memory
    candidate = learned.LearnedProjection(artifact)
    one = candidate.deployment_workspace_estimate_bytes(1)
    sixteen = candidate.deployment_workspace_estimate_bytes(16)
    assert one >= 8*artifact["input_width"] + 4*(1 << candidate.bits)
    assert sixteen >= one+4*15*(artifact["input_width"]+artifact["output_width"])
    for invalid in (0, 17, True):
        with pytest.raises(learned.LearnedProjectionError):
            candidate.deployment_workspace_estimate_bytes(invalid)


@pytest.mark.parametrize("rows", [1, 3])
def test_persistent_packed_staging_shares_deployment_workspace_budget(setup_memory, rows):
    torch, reader, base, artifact = setup_memory
    memory = learned.GuardedStructuredMemory(base, artifact, mode="deploy")
    candidate_bytes = memory.candidate.deployment_workspace_estimate_bytes(rows)
    base._staging_capacity = 16384
    base.workspace_bytes = candidate_bytes+base._staging_capacity-1
    values = torch.ones(8) if rows == 1 else torch.ones(rows, 8)
    project = memory.projection if rows == 1 else memory.projection_batch
    reads = reader.weight_reads
    with pytest.raises(GGUFWeightError, match="plus packed staging"):
        project("target", values)
    assert base.calls == 0 and reader.weight_reads == reads
    assert memory.stats()["structured"]["attempts"] == 0
    base.workspace_bytes += 1
    torch.testing.assert_close(project("target", values), values*1.001)
    stats = memory.stats()["structured"]
    assert stats["peak_deployment_workspace_estimate"] == base.workspace_bytes
    assert stats["peak_deployment_candidate_workspace_estimate"] == candidate_bytes
    assert stats["deployment_staging_reservation_bytes"] == 16384
    assert stats["deployment_workspace_includes_packed_staging"] is True


@pytest.mark.parametrize("staging", [-1, True, 1.5])
def test_invalid_packed_staging_reservation_refuses_execution(setup_memory, staging):
    torch, _, base, artifact = setup_memory
    memory = learned.GuardedStructuredMemory(base, artifact, mode="deploy")
    base._staging_capacity = staging
    with pytest.raises(GGUFWeightError, match="staging workspace reservation"):
        memory.projection("target", torch.ones(8))
    assert base.calls == 0 and memory.stats()["structured"]["attempts"] == 0


@pytest.mark.parametrize("mode", ["shadow", "canary", "admitted"])
@pytest.mark.parametrize("has_counts", [True, False])
def test_legacy_modes_keep_original_exact_counts_and_optional_stats(setup_memory, mode, has_counts):
    torch, _, base, artifact = setup_memory
    if not has_counts:
        base.stats = lambda: dict(host_resident_bytes=base._host_bytes,
                                 host_budget_bytes=base.host_budget_bytes)
    memory = learned.GuardedStructuredMemory(base, artifact, mode=mode)
    memory.projection("target", torch.ones(8))
    memory.projection_batch("target", torch.ones(3, 8))
    assert base.calls == 4 and base.batch_calls == 1
    stats = memory.stats()
    if has_counts:
        assert stats["projections"] == 4 and stats["projection_batches"] == 1
    else:
        assert "projections" not in stats and "projection_batches" not in stats
    assert stats["structured"]["attempts"] == 4
    assert stats["structured"]["exact_projections_avoided"] == 0
    assert stats["structured"]["deployment_calls"] == 0
