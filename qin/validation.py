"""Batch CUDA numerical validation at a complete token boundary.

All original finite/decay predicates still run on their execution device.
Outside a complete decoder token they retain immediate failure semantics.
Inside one token only their scalar boolean results are retained; one
host-visible aggregate check occurs before returning logits or updated state.
No weight, activation, reduction, source check, or budget check is changed.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

from .gguf_native import GGUFWeightError


_MAX_PENDING_FLAGS = 4096
_ACTIVE_BATCH = ContextVar("qin_cuda_validation_batch", default=None)


class _ValidationBatch:
    def __init__(self):
        self.pending = []

    def add(self, condition, message):
        # Conditions are newly computed scalar booleans, never mutable model
        # tensors. Retaining them cannot retain a full weight or state tensor.
        self.pending.append((condition, message))
        if len(self.pending) >= _MAX_PENDING_FLAGS:
            self.validate()

    def validate(self):
        import torch

        pending, self.pending = self.pending, []
        if not pending:
            return
        by_device = {}
        for condition, message in pending:
            by_device.setdefault(condition.device, []).append((condition, message))
        for entries in by_device.values():
            flags = torch.stack([condition for condition, _ in entries])
            if not bool(flags.all()):
                # Preserve the first failed predicate's diagnostic. Additional
                # host transfer is confined to the exceptional failure path.
                failed = flags.detach().cpu().tolist()
                for passed, (_, message) in zip(failed, entries):
                    if not passed:
                        raise GGUFWeightError(message)


def require_true(condition, message):
    """Require a scalar predicate, deferring only CUDA within a token."""
    batch = _ACTIVE_BATCH.get()
    if (batch is not None and getattr(getattr(condition, "device", None), "type", None) == "cuda"):
        if condition.ndim != 0:
            raise GGUFWeightError("validation predicate must be a scalar")
        batch.add(condition, message)
    elif not bool(condition):
        raise GGUFWeightError(message)


def require_finite(value, message):
    """Evaluate the same isfinite/all predicate as immediate validation."""
    import torch

    require_true(torch.isfinite(value).all(), message)


def validate_pending():
    """Flush before a diagnostic callback exposes intermediate computation."""
    batch = _ACTIVE_BATCH.get()
    if batch is not None:
        batch.validate()


@contextmanager
def deferred_cuda_validation():
    """One independent validation scope; exceptions never leak queued flags."""
    batch = _ValidationBatch()
    context_token = _ACTIVE_BATCH.set(batch)
    try:
        yield
        batch.validate()
    finally:
        batch.pending.clear()
        _ACTIVE_BATCH.reset(context_token)


def validate_cuda_before_return(function):
    """Prevent unvalidated token logits/state from escaping their call."""
    @wraps(function)
    def checked(*args, **kwargs):
        with deferred_cuda_validation():
            result = function(*args, **kwargs)
        return result
    return checked

