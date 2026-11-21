"""Numerical guards remain fail-closed when CUDA synchronization is batched."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import torch

from qin.gguf_native import GGUFWeightError
from qin.qwen35_delta import Qwen35DeltaState
from qin.validation import (
    _ACTIVE_BATCH,
    _ValidationBatch,
    deferred_cuda_validation,
    require_finite,
    require_true,
    validate_cuda_before_return,
    validate_pending,
)


def test_cpu_checks_still_fail_at_original_call_inside_scope():
    reached = []
    with pytest.raises(GGUFWeightError, match="invalid input"):
        with deferred_cuda_validation():
            require_finite(torch.tensor([float("nan")]), "invalid input")
            reached.append(True)
    assert reached == []
    assert _ACTIVE_BATCH.get() is None


def test_batch_reports_original_first_error_and_clears_pending():
    batch = _ValidationBatch()
    batch.add(torch.tensor(True), "first okay")
    batch.add(torch.tensor(False), "first invalid")
    batch.add(torch.tensor(False), "later invalid")
    with pytest.raises(GGUFWeightError, match="first invalid"):
        batch.validate()
    assert batch.pending == []
    batch.add(torch.tensor(True), "recovery")
    batch.validate()


def test_exception_and_nested_scope_restore_original_context():
    assert _ACTIVE_BATCH.get() is None
    with deferred_cuda_validation():
        outer = _ACTIVE_BATCH.get()
        with pytest.raises(RuntimeError, match="probe"):
            with deferred_cuda_validation():
                assert _ACTIVE_BATCH.get() is not outer
                raise RuntimeError("probe")
        assert _ACTIVE_BATCH.get() is outer
        require_finite(torch.ones(2), "valid outer")
    assert _ACTIVE_BATCH.get() is None


def test_validation_contexts_are_isolated_between_request_threads():
    barrier = Barrier(2)

    def worker():
        with deferred_cuda_validation():
            batch = _ACTIVE_BATCH.get()
            barrier.wait(timeout=5)
            assert _ACTIVE_BATCH.get() is batch
            return batch

    with ThreadPoolExecutor(max_workers=2) as executor:
        left = executor.submit(worker)
        right = executor.submit(worker)
        assert left.result(timeout=10) is not right.result(timeout=10)
    assert _ACTIVE_BATCH.get() is None


def test_decorator_preserves_values_and_does_not_return_invalid_cpu_output():
    @validate_cuda_before_return
    def forward(value):
        require_finite(value, "invalid input")
        output = value.square() + value
        require_finite(output, "invalid output")
        return output

    x = torch.tensor([-2.0, 0.0, 3.0])
    torch.testing.assert_close(forward(x), x.square() + x, rtol=0, atol=0)
    with pytest.raises(GGUFWeightError, match="invalid output"):
        forward(torch.tensor([torch.finfo(torch.float32).max]))
    assert _ACTIVE_BATCH.get() is None


def test_delta_state_guard_remains_immediate_outside_full_token():
    state = Qwen35DeltaState.zero("cpu")
    state.memory[0, 0, 0] = float("nan")
    with pytest.raises(GGUFWeightError, match="nonfinite delta memory"):
        state.validate(torch.device("cpu"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("failure", ["input", "output", "state", "decay"])
def test_cuda_guards_defer_but_reject_before_token_return(failure):
    reached = []
    returned = []

    @validate_cuda_before_return
    def forward():
        value = torch.ones(16, device="cuda")
        if failure == "input":
            value[0] = float("nan")
        require_finite(value, "invalid input")
        if failure == "state":
            state = Qwen35DeltaState.zero("cuda")
            state.memory[0, 0, 0] = float("inf")
            state.validate(torch.device("cuda", torch.cuda.current_device()))
        if failure == "decay":
            require_true(torch.tensor(False, device="cuda"), "invalid decay factors")
        output = value * 2
        if failure == "output":
            output[0] = float("inf")
        require_finite(output, "invalid output")
        reached.append(True)
        return output

    with pytest.raises(GGUFWeightError):
        returned.append(forward())
    assert reached == [True]  # No scalar host read occurred at the bad check.
    assert returned == []     # Invalid logits/state cannot escape.
    assert _ACTIVE_BATCH.get() is None
    require_finite(torch.ones(16, device="cuda"), "subsequent request")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_nondefault_stream_and_callback_boundary():
    stream = torch.cuda.Stream()
    callbacks = []

    @validate_cuda_before_return
    def forward(value, bad=False):
        result = value * 3 - value
        require_finite(result, "invalid intermediate")
        if bad:
            require_true(torch.tensor(False, device=value.device), "invalid callback state")
        validate_pending()
        callbacks.append(True)
        return result

    with torch.cuda.stream(stream):
        value = torch.arange(32, dtype=torch.float32, device="cuda")
        torch.testing.assert_close(forward(value), value * 3 - value, rtol=0, atol=0)
        with pytest.raises(GGUFWeightError, match="invalid callback state"):
            forward(value, bad=True)
    assert callbacks == [True]
    assert _ACTIVE_BATCH.get() is None

