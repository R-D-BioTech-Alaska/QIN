"""Bounded prompt batching, prefix lifetime, and per-row learned safeguards.

These small fixtures test runtime and adapter mechanics, not model quality.
"""
from copy import deepcopy
import threading

import pytest

torch = pytest.importorskip("torch")

from qin import learned_projection as learned
from qin.qwen35_text_decoder import QINPrefillCancelled
from qin.runtime import QINRuntime


class CountingMemory:
    def __init__(self):
        self.tokens = 0

    def stats(self):
        return {"processed_tokens": self.tokens, "host_resident_bytes": 100}


class BatchDecoder:
    def __init__(self):
        self.weight_memory = CountingMemory()
        self.calls = []
        self.after_batch = None

    def _result(self, ids, state, include_logits):
        state = tuple(state or ()) + tuple(ids)
        self.weight_memory.tokens += len(ids)
        logits = None
        if include_logits:
            logits = torch.full((128,), -10.)
            logits[33 + sum(state) % 90] = 10.
        return None, state, logits

    def forward_token(self, token, state, *, include_logits=True):
        self.calls.append(("single", [token], include_logits))
        return self._result([token], state, include_logits)

    def forward_tokens(self, ids, state, *, include_logits=True, cancel=None):
        assert 2 <= len(ids) <= 16
        assert callable(cancel)
        self.calls.append(("batch", list(ids), include_logits))
        result = self._result(ids, state, include_logits)
        if self.after_batch is not None:
            result = self.after_batch(result, cancel)
        return result

    def close(self):
        pass


class Tokenizer:
    def encode(self, text, **kwargs):
        return [ord(char) for char in text]

    def decode_bytes(self, ids):
        return bytes(ids)


def runtime(chunk_size=1):
    engine = QINRuntime.__new__(QINRuntime)
    engine.decoder = BatchDecoder()
    engine.tokenizer = Tokenizer()
    engine.model = "fixture"
    engine.device = "cpu"
    engine.max_context = 128
    engine.prefill_chunk_size = chunk_size
    engine._lock = threading.Lock()
    engine._closed = False
    engine._last_generation = None
    engine.initialization_seconds = 0.
    engine.stop_ids = {127}
    engine.reset_sequence()
    return engine


@pytest.mark.parametrize("size,length,parts", [
    (1, 7, [1]*7), (3, 7, [3, 3, 1]), (4, 7, [4, 3]),
    (16, 17, [16, 1]), (16, 1, [1]),
])
def test_mixed_prompt_chunks_match_single_tokens_and_keep_decode_single(size, length, parts):
    prompt = "abcdefghijklmnopq"[:length]
    reference = runtime().generate(prompt, max_new_tokens=3)
    engine = runtime(size)
    result = engine.generate(prompt, max_new_tokens=3)
    assert result["token_ids"] == reference["token_ids"]
    assert result["text"] == reference["text"]
    assert result["usage"] == reference["usage"]
    prefill = engine.decoder.calls[:len(parts)]
    assert [len(call[1]) for call in prefill] == parts
    assert [call[0] for call in prefill] == ["single" if n == 1 else "batch" for n in parts]
    assert [call[2] for call in prefill] == [False]*(len(parts)-1) + [True]
    assert [call[0] for call in engine.decoder.calls[len(parts):]] == ["single", "single"]
    assert engine._processed_ids == list(map(ord, prompt)) + result["token_ids"][:-1]
    assert engine._state == tuple(engine._processed_ids)
    assert engine.status()["prefill_chunk_size"] == size
    assert not engine._lock.locked()


def test_partial_chunk_prefix_and_fully_reused_prompt():
    engine = runtime(4)
    engine.generate("abc", max_new_tokens=1)
    prior_calls = len(engine.decoder.calls)
    result = engine.generate("abcdefghi", max_new_tokens=1)
    assert result["metrics"]["reused_prefix_tokens"] == 3
    assert engine.decoder.calls[prior_calls:] == [
        ("batch", list(map(ord, "defg")), False),
        ("batch", list(map(ord, "hi")), True),
    ]
    assert result["token_ids"] == runtime().generate("abcdefghi", max_new_tokens=1)["token_ids"]
    prior_calls = len(engine.decoder.calls)
    reused = engine.generate("abcdefghi", max_new_tokens=1)
    assert reused["metrics"]["reused_prefix_tokens"] == 9
    assert reused["token_ids"] == result["token_ids"]
    assert len(engine.decoder.calls) == prior_calls


def test_decoder_without_batch_method_uses_single_token_path():
    engine = runtime(4)
    engine.decoder.forward_tokens = None
    result = engine.generate("abcdefg", max_new_tokens=3)
    assert all(call[0] == "single" for call in engine.decoder.calls)
    assert result["token_ids"] == runtime().generate("abcdefg", max_new_tokens=3)["token_ids"]
    assert engine._state == tuple(engine._processed_ids)


def test_legacy_runtime_fixture_defaults_to_one():
    engine = runtime()
    del engine.prefill_chunk_size
    engine.generate("abc", max_new_tokens=1)
    assert all(call[0] == "single" for call in engine.decoder.calls)
    assert engine.status()["prefill_chunk_size"] == 1


@pytest.mark.parametrize("size", [True, False, 0, 17, -1, 1.5, "4", None])
def test_constructor_rejects_invalid_chunk_size_before_opening_checkpoint(monkeypatch, size):
    def unexpected(*args, **kwargs):
        pytest.fail("invalid chunk size opened a checkpoint")
    monkeypatch.setattr("qin.qwen35_text_decoder.Qwen35NativeTextDecoder", unexpected)
    with pytest.raises(ValueError, match="prefill chunk size"):
        QINRuntime(device="cpu", prefill_chunk_size=size)


@pytest.mark.parametrize("raises", [False, True])
def test_cancelled_chunk_discards_existing_prefix_and_releases_runtime(raises):
    engine = runtime(2)
    engine.generate("ab", max_new_tokens=1)
    cached_state = engine._state
    event = threading.Event()
    seen = 0

    def interrupt(result, cancelled):
        nonlocal seen
        seen += 1
        if seen == 2:
            event.set()
            assert cancelled()
            if raises:
                raise QINPrefillCancelled("fixture interrupt inside a layer")
        return result

    engine.decoder.after_batch = interrupt
    result = engine.generate("abcdefgh", max_new_tokens=3, cancel=event)
    assert result["finish_reason"] == "cancelled"
    assert result["token_ids"] == []
    assert result["usage"]["completion_tokens"] == 0
    assert result["metrics"]["reused_prefix_tokens"] == 2
    assert cached_state == (ord("a"), ord("b"))
    assert seen == 2
    assert engine._state is None and engine._logits is None
    assert engine._processed_ids == []
    assert not engine._lock.locked()
    engine.decoder.after_batch = None
    recovered = engine.generate("xy", max_new_tokens=1)
    assert recovered["metrics"]["reused_prefix_tokens"] == 0
    assert recovered["finish_reason"] == "length"


def test_cancelled_fully_reused_prompt_clears_cached_state():
    engine = runtime(4)
    engine.generate("abcd", max_new_tokens=1)
    calls = len(engine.decoder.calls)
    event = threading.Event()
    event.set()
    result = engine.generate("abcd", max_new_tokens=1, cancel=event)
    assert result["finish_reason"] == "cancelled"
    assert len(engine.decoder.calls) == calls
    assert engine._state is None and engine._processed_ids == []


@pytest.mark.parametrize("failure", ["exception", "nonfinite", "missing_logits"])
def test_batch_failure_or_invalid_logits_clears_sequence(failure):
    engine = runtime(2)
    seen = 0

    def fail(result, cancelled):
        nonlocal seen
        seen += 1
        if seen == 2:
            if failure == "exception":
                raise RuntimeError("fixture batch failure")
            hidden, state, logits = result
            if failure == "nonfinite":
                logits[0] = float("nan")
            else:
                logits = None
            return hidden, state, logits
        return result

    engine.decoder.after_batch = fail
    with pytest.raises(RuntimeError, match="fixture batch failure|finite logits"):
        engine.generate("abcd", max_new_tokens=1)
    assert seen == 2
    assert engine._state is None and engine._logits is None
    assert engine._processed_ids == []
    assert not engine._lock.locked()
    assert engine.decoder.weight_memory.tokens == 4


def fixture_artifact():
    cores = [dict(shape=[1, 2, 2, 1], values=[1., 0., 0., 1.]) for _ in range(3)]
    artifact = dict(schema=learned.SCHEMA,
        source=dict(checkpoint_file_name="synthetic-batch.gguf", checkpoint_size_bytes=512,
            checkpoint_mtime_ns=1, tensor_name="target", tensor_offset=0,
            tensor_ggml_type=0, tensor_dims=[8, 8], tensor_packed_bytes=256,
            tensor_packed_sha256="a"*64), input_width=8, output_width=8,
        candidate=dict(mode="full_phase", bits=3, banks=[deepcopy(cores), deepcopy(cores)],
            head=[[0.]*14, [0.]*14], biases=[0., 0.], stored_scalars=54),
        limits=dict(max_relative_error=.02, max_absolute_error=.02))
    artifact["candidate_sha256"] = learned.candidate_digest(artifact)
    artifact["validation"] = dict(candidate_sha256=artifact["candidate_sha256"],
        training_completed=True, split_disjoint=True, heldout_samples=32,
        train_ids_sha256="b"*64, heldout_ids_sha256="c"*64,
        heldout_max_relative_error=.001, heldout_max_absolute_error=.008)
    return artifact


class ExactBatchMemory:
    def __init__(self):
        self.device = torch.device("cpu")
        self.reader = object()
        self.host_budget_bytes = 1 << 20
        self._host_bytes = 0
        self.single_calls = 0
        self.batch_calls = 0

    def assert_source(self):
        pass

    def projection(self, name, values, *, device=None):
        self.single_calls += 1
        return torch.as_tensor(values, dtype=torch.float32, device=device).clone()

    def projection_batch(self, name, values, *, device=None):
        self.batch_calls += 1
        self.last_batch = torch.as_tensor(values, dtype=torch.float32, device=device).clone()
        return self.last_batch

    def stats(self):
        return dict(host_resident_bytes=0, host_budget_bytes=self.host_budget_bytes)


def learned_memory(monkeypatch, mode="shadow", legacy=False):
    artifact = fixture_artifact()
    monkeypatch.setattr(learned, "source_binding", lambda reader, name: artifact["source"])
    base = ExactBatchMemory()
    if legacy:
        base.projection_batch = None
    return learned.GuardedStructuredMemory(base, artifact, mode=mode)


def test_learned_shadow_batch_audits_each_row_without_repeating_exact_projection(monkeypatch):
    memory = learned_memory(monkeypatch)
    values = torch.arange(1., 25.).reshape(3, 8)
    actual = memory.projection_batch("target", values, device="cpu")
    assert actual is memory.base.last_batch
    assert torch.equal(actual, values)
    assert memory.base.batch_calls == 1 and memory.base.single_calls == 0
    counts = memory.stats()["structured"]
    assert counts["attempts"] == counts["shadow_calls"] == 3
    assert counts["replacements"] == counts["fallbacks"] == counts["candidate_errors"] == 0


def test_learned_non_target_batch_delegates_without_candidate(monkeypatch):
    memory = learned_memory(monkeypatch)
    memory.candidate = lambda _: pytest.fail("non-target executed the student")
    values = torch.ones(3, 8)
    actual = memory.projection_batch("other", values)
    assert actual is memory.base.last_batch
    assert torch.equal(actual, values)
    assert memory.base.batch_calls == 1 and memory.base.single_calls == 0
    assert memory.stats()["structured"]["attempts"] == 0


@pytest.mark.parametrize("mode", ["shadow", "canary", "admitted"])
def test_learned_batch_retains_per_row_quality_and_exception_fallback(monkeypatch, mode):
    memory = learned_memory(monkeypatch, mode=mode)
    values = torch.stack([torch.full((8,), float(i)) for i in (1, 2, 3)])

    def candidate(row):
        if row[0] == 3:
            raise RuntimeError("fixture student failure")
        return row*(1.001 if row[0] == 1 else 3.)

    memory.candidate = candidate
    actual = memory.projection_batch("target", values)
    counts = memory.stats()["structured"]
    assert counts["attempts"] == 3 and counts["candidate_errors"] == 1
    assert memory.base.batch_calls == 1 and memory.base.single_calls == 0
    assert torch.equal(memory.base.last_batch, values)
    assert torch.equal(actual[1:], values[1:])
    if mode == "canary":
        torch.testing.assert_close(actual[0], values[0]*1.001)
        assert not torch.equal(actual[0], values[0])
        assert counts["replacements"] == 1 and counts["fallbacks"] == 2
    else:
        assert actual is memory.base.last_batch
        assert torch.equal(actual, values)
        assert counts["replacements"] == 0
        assert counts["fallbacks"] == (1 if mode == "shadow" else 3)
        assert counts["shadow_calls"] == (2 if mode == "shadow" else 0)


def test_learned_batch_legacy_exact_provider_still_audits_all_rows(monkeypatch):
    memory = learned_memory(monkeypatch, legacy=True)
    values = torch.ones(3, 8)
    assert torch.equal(memory.projection_batch("target", values), values)
    assert memory.base.single_calls == 3 and memory.base.batch_calls == 0
    assert memory.stats()["structured"]["shadow_calls"] == 3
