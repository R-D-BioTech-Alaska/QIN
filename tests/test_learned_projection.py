"""Meaningful fail-closed/real-output routing tests with tiny synthetic fixtures.

These tests prove adapter mechanics only, never real-model student quality.
"""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
from qin import learned_projection as learned


def fixture_artifact(scale=1.):
    cores = [dict(shape=[1, 2, 2, 1], values=[1., 0., 0., 1.]) for _ in range(3)]
    cores[-1]["values"] = [scale, 0., 0., scale]
    value = dict(schema=learned.SCHEMA,
        source=dict(checkpoint_file_name="synthetic-fixture.gguf", checkpoint_size_bytes=512,
            checkpoint_mtime_ns=1, tensor_name="target", tensor_offset=0,
            tensor_ggml_type=0, tensor_dims=[8, 8], tensor_packed_bytes=256,
            tensor_packed_sha256="a"*64),
        input_width=8, output_width=8,
        candidate=dict(mode="full_phase", bits=3, banks=[deepcopy(cores), deepcopy(cores)],
            head=[[0.]*14, [0.]*14], biases=[0., 0.], stored_scalars=54),
        limits=dict(max_relative_error=.02, max_absolute_error=.02))
    value["candidate_sha256"] = learned.candidate_digest(value)
    value["validation"] = dict(candidate_sha256=value["candidate_sha256"],
        training_completed=True, split_disjoint=True, heldout_samples=32,
        train_ids_sha256="b"*64, heldout_ids_sha256="c"*64,
        heldout_max_relative_error=.001, heldout_max_absolute_error=.008)
    return value


def test_json_digest_rejects_modified_learned_values(tmp_path):
    artifact = fixture_artifact()
    path = tmp_path / "candidate.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    assert learned.load_artifact(path)["candidate_sha256"] == artifact["candidate_sha256"]
    artifact["candidate"]["banks"][0][0]["values"][0] = 9.
    with pytest.raises(learned.LearnedProjectionError, match="digest mismatch"):
        learned.validate_artifact(artifact)


@pytest.mark.parametrize("mutation", [
    lambda a: a["candidate"]["banks"][0][0].update(shape=[1, 2, 2, 100]),
    lambda a: a["candidate"]["banks"][0][0].update(values=[float("nan")]*4),
    lambda a: a["candidate"].update(stored_scalars=1),
    lambda a: a["source"].update(tensor_dims=[9, 8]),
    lambda a: a["candidate"].update(mode="untrusted-code"),
])
def test_malformed_or_unbounded_artifacts_rejected(mutation):
    artifact = fixture_artifact()
    mutation(artifact)
    with pytest.raises(learned.LearnedProjectionError):
        learned.validate_artifact(artifact)


def test_training_and_holdout_gate_cannot_be_replaced_with_passed_flag():
    artifact = fixture_artifact()
    assert learned.activation_qualified(artifact)
    artifact["validation"] = {"passed": True}
    assert not learned.activation_qualified(artifact)


@pytest.mark.parametrize("field", ("validation", "limits"))
@pytest.mark.parametrize("value", (None, [], "invalid"))
def test_nonmapping_quality_metadata_fails_closed(field, value):
    artifact = fixture_artifact()
    artifact[field] = value
    assert not learned.activation_qualified(artifact)
    assert not learned.model_qualified(artifact)


@pytest.mark.parametrize("key,value", [
    ("training_completed", False), ("split_disjoint", False),
    ("heldout_max_relative_error", .9), ("heldout_max_absolute_error", .9),
    ("heldout_samples", 1), ("candidate_sha256", "d"*64),
])
def test_failed_activation_evidence_never_admits(key, value):
    artifact = fixture_artifact()
    artifact["validation"][key] = value
    assert not learned.activation_qualified(artifact)


def test_local_projection_gate_is_not_model_quality():
    artifact = fixture_artifact()
    assert learned.activation_qualified(artifact)
    assert not learned.model_qualified(artifact)
    artifact["model_validation"] = {"passed": True}
    assert not learned.model_qualified(artifact)


def test_routing_control_features_share_inputs_and_are_phase_sensitive():
    inputs = [.2, -.6, 1.3, .9, -.8, .7, .4, -.5]
    features = [learned.routing_features(inputs, mode) for mode in learned.MODES]
    assert all(len(row) == 14 for row in features)
    assert features[0] != pytest.approx(features[1])
    assert features[0] != pytest.approx(features[2])


class ExactMemory:
    def __init__(self, torch):
        self.device = torch.device("cpu")
        self.reader = object()
        self.calls = 0
        self.torch = torch
        self.host_budget_bytes = 1 << 20
        self._host_bytes = 0

    def assert_source(self):
        return None

    def projection(self, name, x, **kwargs):
        self.calls += 1
        return self.torch.as_tensor(x).clone()

    def stats(self):
        return dict(projections=self.calls, host_resident_bytes=self._host_bytes,
                    host_budget_bytes=self.host_budget_bytes)

    def close(self):
        self.closed = True


def make_memory(monkeypatch, artifact, mode):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(learned, "source_binding", lambda reader, name: artifact["source"])
    return learned.GuardedStructuredMemory(ExactMemory(torch), artifact, mode=mode)


def test_shadow_cannot_change_original_output(monkeypatch):
    torch = pytest.importorskip("torch")
    memory = make_memory(monkeypatch, fixture_artifact(1.001), "shadow")
    x = torch.arange(1., 9.)
    assert torch.equal(memory.projection("target", x), x)
    assert memory.stats()["structured"]["shadow_calls"] == 1
    assert memory.stats()["structured"]["replacements"] == 0


def test_qualified_canary_really_returns_learned_value(monkeypatch):
    torch = pytest.importorskip("torch")
    memory = make_memory(monkeypatch, fixture_artifact(1.001), "canary")
    x = torch.arange(1., 9.)
    result = memory.projection("target", x)
    assert not torch.equal(result, x)
    torch.testing.assert_close(result, x*1.001)
    assert memory.stats()["structured"]["replacements"] == 1
    assert memory.base.calls == 1  # exact audit is measured, never hidden


def test_bad_request_candidate_returns_exact_even_after_offline_gate(monkeypatch):
    torch = pytest.importorskip("torch")
    memory = make_memory(monkeypatch, fixture_artifact(), "canary")
    memory.candidate = lambda x: x*2
    x = torch.arange(1., 9.)
    assert torch.equal(memory.projection("target", x), x)
    assert memory.stats()["structured"]["fallbacks"] == 1


def test_candidate_exception_does_not_damage_exact_inference(monkeypatch):
    torch = pytest.importorskip("torch")
    memory = make_memory(monkeypatch, fixture_artifact(), "canary")
    def fail(x):
        raise RuntimeError("candidate failed")
    memory.candidate = fail
    x = torch.ones(8)
    assert torch.equal(memory.projection("target", x), x)
    assert memory.stats()["structured"]["candidate_errors"] == 1


def test_admitted_mode_requires_model_gate_not_just_activation_gate(monkeypatch):
    torch = pytest.importorskip("torch")
    memory = make_memory(monkeypatch, fixture_artifact(1.001), "admitted")
    x = torch.ones(8)
    assert torch.equal(memory.projection("target", x), x)
    assert memory.stats()["structured"]["fallbacks"] == 1


def test_source_binding_mismatch_fails_before_loading_student(monkeypatch):
    torch = pytest.importorskip("torch")
    artifact = fixture_artifact()
    mismatch = deepcopy(artifact["source"])
    mismatch["tensor_packed_sha256"] = "d"*64
    monkeypatch.setattr(learned, "source_binding", lambda reader, name: mismatch)
    with pytest.raises(learned.LearnedProjectionError, match="another source"):
        learned.GuardedStructuredMemory(ExactMemory(torch), artifact)


def test_candidate_parameters_share_existing_host_budget(monkeypatch):
    memory = make_memory(monkeypatch, fixture_artifact(), "shadow")
    assert memory.base.host_budget_bytes == (1 << 20)-216
    assert memory.stats()["host_resident_bytes"] == 216
    assert memory.stats()["host_budget_bytes"] == 1 << 20
    memory.close()
    assert memory.base.closed
    assert memory.base.host_budget_bytes == 1 << 20


def test_malformed_quality_metadata_preserves_exact_and_releases_budget(monkeypatch):
    torch = pytest.importorskip("torch")
    artifact = fixture_artifact(1.001)
    artifact["validation"] = None
    memory = make_memory(monkeypatch, artifact, "canary")
    x = torch.ones(8)
    assert torch.equal(memory.projection("target", x), x)
    assert not memory.stats()["structured"]["activation_qualified"]
    assert memory.stats()["structured"]["fallbacks"] == 1
    memory.close()
    assert memory.base.host_budget_bytes == 1 << 20


def test_default_attachment_is_disabled_and_preserves_provider():
    original = object()
    decoder = SimpleNamespace(weight_memory=original)
    assert learned.attach_learned_projection(decoder) is original
    assert decoder.weight_memory is original


def test_attachment_uses_one_existing_provider(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    artifact = fixture_artifact()
    monkeypatch.setattr(learned, "source_binding", lambda reader, name: artifact["source"])
    base = ExactMemory(torch)
    decoder = SimpleNamespace(weight_memory=base,
        delta=SimpleNamespace(base=SimpleNamespace(weight_memory=base)),
        attention=SimpleNamespace(model=SimpleNamespace(weight_memory=base)))
    path = tmp_path / "candidate.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    wrapper = learned.attach_learned_projection(decoder, path, mode="shadow")
    assert wrapper.base is base
    assert decoder.delta.base.weight_memory is wrapper
    assert decoder.attention.model.weight_memory is wrapper
    with pytest.raises(learned.LearnedProjectionError, match="already attached"):
        learned.attach_learned_projection(decoder, path, mode="shadow")


def test_serialized_learned_mpo_matches_training_forward():
    torch = pytest.importorskip("torch")
    # Import only the Student definition: the real-checkpoint collection code
    # is not called by this synthetic serialization/autograd regression.
    from benchmarks.distill_learned_projection import Student
    student = Student(8, 8, 2, seed=13)
    x = torch.tensor([[.2, -.6, 1.3, .9, -.8, .7, .4, -.5],
                      [.1, .3, -.8, .4, 1.1, -.1, .8, -.3]])
    for mode in learned.MODES:
        features = torch.tensor([learned.routing_features(row.tolist(), mode) for row in x])
        prediction = student(x, features)
        artifact = fixture_artifact()
        artifact["candidate"] = student.serialize(mode)
        artifact["candidate_sha256"] = learned.candidate_digest(artifact)
        loaded = learned.LearnedProjection(artifact)
        actual = torch.stack([loaded(row) for row in x])
        torch.testing.assert_close(actual, prediction, atol=1e-6, rtol=1e-5)
    loss = student(x, features).square().sum()
    loss.backward()
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all())
               for p in student.parameters())
