"""Opt-in, source-bound learned SubBit projections with exact verification.

This qualification path intentionally computes the original projection too.
It measures learned candidates inside inference, not an inference speedup.
No candidate is enabled by default and no pickle or executable artifact loads.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .subbit import SubBitOperator
from .rectangular_subbit import RectangularSubBitOperator
from .tripair import TripairProgram, TripairRoutingHead
from .structured_moe import TripairSubBitBank

SCHEMA = "qin.learned_projection.v1"
MODES = ("full_phase", "phase_ablation", "classical_separable", "classical_features")
MAX_ARTIFACT_BYTES = 4 << 20
MAX_STORED_SCALARS = 200_000
SQUARE_REPRESENTATION = "square_mpo"
RECTANGULAR_REPRESENTATION = "rectangular_mpo"


class LearnedProjectionError(ValueError):
    pass


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


def candidate_digest(artifact):
    """Bind quality evidence to these source bytes and these learned values."""
    payload = {key: artifact[key] for key in
               ("schema", "source", "input_width", "output_width", "candidate")}
    return hashlib.sha256(_canonical(payload)).hexdigest()


def source_binding(reader, tensor_name):
    """Hash only the bounded target tensor; never modify the GGUF file."""
    info = reader.tensor_info(tensor_name)
    if info["tensor_bytes"] > 16 << 20:
        raise LearnedProjectionError("learned target exceeds 16 MiB source bound")
    gguf = reader.gguf
    path = Path(gguf.path)
    before = path.stat()
    raw = gguf._read(gguf.data_start + info["offset"], info["tensor_bytes"])
    after = path.stat()
    identity = lambda s: (s.st_size, s.st_mtime_ns, s.st_dev, s.st_ino)
    if identity(before) != identity(after):
        raise LearnedProjectionError("source changed during binding")
    return dict(checkpoint_file_name=path.name,
                checkpoint_size_bytes=before.st_size,
                checkpoint_mtime_ns=before.st_mtime_ns,
                tensor_name=tensor_name, tensor_offset=info["offset"],
                tensor_ggml_type=info["ggml_type"],
                tensor_dims=[info["input_width"], info["output_width"]],
                tensor_packed_bytes=info["tensor_bytes"],
                tensor_packed_sha256=hashlib.sha256(raw).hexdigest())


def activation_angles(values):
    """Six bounded activation summaries, without a stored random projection."""
    if len(values) < 6 or not all(math.isfinite(float(v)) for v in values):
        raise LearnedProjectionError("invalid activation for structured routing")
    # Scale invariance prevents large magnitudes from saturating every feature.
    rms = math.sqrt(math.fsum(float(v) ** 2 for v in values) / len(values))
    scale = max(rms, 1e-12)
    summaries = []
    for lane in range(6):
        section = values[lane::6]
        mean = math.fsum(float(v) for v in section) / len(section)
        summaries.append(2 * math.atan(mean * math.sqrt(len(section)) / scale))
    return tuple(summaries[:3]), tuple(summaries[3:])


def routing_features(values, mode):
    theta, phase = activation_angles(values)
    if mode not in MODES:
        raise LearnedProjectionError("unknown routing control")
    if mode != "classical_features":
        return TripairProgram(mode=mode).evaluate(theta, phase).observables
    # Fourteen fixed classical features from exactly the same six inputs.
    # The learned head and both MPO banks have identical parameter counts.
    a = tuple(v / math.pi for v in (*theta, *phase))
    return (*a, *(v * v for v in a), a[0] * a[3] + a[1] * a[4],
            a[2] * a[5])


def _finite_numbers(values):
    return isinstance(values, list) and all(type(v) in (int, float)
           and math.isfinite(v) for v in values)


def validate_artifact(artifact):
    """Validate structure and hard budgets without importing torch."""
    if not isinstance(artifact, dict) or artifact.get("schema") != SCHEMA:
        raise LearnedProjectionError("unsupported learned projection schema")
    try:
        size = len(_canonical(artifact))
        candidate = artifact["candidate"]
        source = artifact["source"]
        n_in, n_out = artifact["input_width"], artifact["output_width"]
        banks = candidate["banks"]
    except (KeyError, TypeError, ValueError) as exc:
        raise LearnedProjectionError("malformed learned projection artifact") from exc
    if size > MAX_ARTIFACT_BYTES:
        raise LearnedProjectionError("learned artifact size exceeds bound")
    if (type(n_in) is not int or type(n_out) is not int
            or not 1 <= n_in <= 16384 or not 1 <= n_out <= 16384):
        raise LearnedProjectionError("invalid learned projection dimensions")
    if not isinstance(source, dict):
        raise LearnedProjectionError("invalid source binding")
    if not isinstance(candidate, dict):
        raise LearnedProjectionError("invalid learned candidate record")
    representation = candidate.get("representation", SQUARE_REPRESENTATION)
    if representation == SQUARE_REPRESENTATION:
        bits = candidate.get("bits")
        if (type(bits) is not int or not 1 <= bits <= 14
                or n_in > (1 << bits) or n_out > (1 << bits)):
            raise LearnedProjectionError("invalid learned projection dimensions")
        input_modes = output_modes = [2]*bits
    elif representation == RECTANGULAR_REPRESENTATION:
        input_modes, output_modes = candidate.get("input_modes"), candidate.get("output_modes")
        if ("bits" in candidate or not isinstance(input_modes, list)
                or not isinstance(output_modes, list) or not 1 <= len(input_modes) <= 14
                or len(input_modes) != len(output_modes)
                or any(type(d) is not int or not 1 <= d <= 16 for d in input_modes+output_modes)
                or math.prod(input_modes) != n_in or math.prod(output_modes) != n_out):
            raise LearnedProjectionError("invalid exact rectangular projection modes")
    else:
        raise LearnedProjectionError("unknown learned operator representation")
    if candidate.get("mode") not in MODES or not isinstance(banks, list) or len(banks) != 2:
        raise LearnedProjectionError("expected two learned banks and a known control")
    total = 0
    for bank in banks:
        if not isinstance(bank, list) or len(bank) != len(input_modes):
            raise LearnedProjectionError("invalid MPO site count")
        left = 1
        for site, core in enumerate(bank):
            if not isinstance(core, dict):
                raise LearnedProjectionError("invalid core record")
            shape, values = core.get("shape"), core.get("values")
            if (not isinstance(shape, list) or len(shape) != 4
                    or any(type(d) is not int for d in shape)
                    or shape[:3] != [left, output_modes[site], input_modes[site]]
                    or not 1 <= shape[3] <= 16
                    or not _finite_numbers(values) or len(values) != math.prod(shape)):
                raise LearnedProjectionError("invalid bounded MPO core")
            left = shape[3]
            total += len(values)
        if left != 1:
            raise LearnedProjectionError("MPO terminal rank must be one")
    head, biases = candidate.get("head"), candidate.get("biases")
    if (not isinstance(head, list) or len(head) != 2
            or any(not _finite_numbers(row) or len(row) != 14 for row in head)
            or not _finite_numbers(biases) or len(biases) != 2):
        raise LearnedProjectionError("invalid learned routing head")
    total += 30
    if total > MAX_STORED_SCALARS or candidate.get("stored_scalars") != total:
        raise LearnedProjectionError("stored scalar count mismatch or excessive size")
    if source.get("tensor_dims") != [n_in, n_out]:
        raise LearnedProjectionError("source/candidate dimensions differ")
    digest = source.get("tensor_packed_sha256", "")
    if (not isinstance(digest, str) or len(digest) != 64
            or any(ch not in "0123456789abcdef" for ch in digest)
            or type(source.get("tensor_packed_bytes")) is not int
            or not 1 <= source["tensor_packed_bytes"] <= 16 << 20):
        raise LearnedProjectionError("invalid source tensor digest or size")
    if (not isinstance(source.get("checkpoint_file_name"), str)
            or not source["checkpoint_file_name"]
            or not isinstance(source.get("tensor_name"), str) or not source["tensor_name"]
            or any(type(source.get(key)) is not int or source[key] < 0 for key in
                ("checkpoint_size_bytes", "checkpoint_mtime_ns", "tensor_offset", "tensor_ggml_type"))):
        raise LearnedProjectionError("incomplete source identity")
    if artifact.get("candidate_sha256") != candidate_digest(artifact):
        raise LearnedProjectionError("learned candidate digest mismatch")
    return artifact


def load_artifact(path):
    path = Path(path)
    if path.stat().st_size > MAX_ARTIFACT_BYTES:
        raise LearnedProjectionError("learned artifact exceeds file limit")
    try:
        artifact = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError) as exc:
        raise LearnedProjectionError("learned artifact must be finite JSON") from exc
    return validate_artifact(artifact)


def activation_qualified(artifact):
    evidence = artifact.get("validation", {})
    limits = artifact.get("limits", {})
    if not isinstance(evidence, dict) or not isinstance(limits, dict):
        return False
    try:
        rel, absolute = limits["max_relative_error"], limits["max_absolute_error"]
        if (not 0 < rel <= .05 or not 0 < absolute <= .05
                or evidence.get("candidate_sha256") != candidate_digest(artifact)
                or not evidence.get("training_completed")
                or evidence.get("split_disjoint") is not True
                or evidence.get("heldout_samples", 0) < 32
                or not evidence.get("heldout_ids_sha256")
                or not evidence.get("train_ids_sha256")):
            return False
        errors = (evidence["heldout_max_relative_error"],
                  evidence["heldout_max_absolute_error"])
        if not all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in errors):
            return False
        original = artifact["source"]["tensor_packed_bytes"]
        storage_ok = original >= 1.1 * 4 * artifact["candidate"]["stored_scalars"]
        return errors[0] <= rel and errors[1] <= absolute and storage_ok
    except (KeyError, TypeError, ValueError):
        return False


def model_qualified(artifact):
    evidence = artifact.get("model_validation", {})
    return bool(isinstance(evidence, dict) and activation_qualified(artifact)
                and evidence.get("candidate_sha256") == candidate_digest(artifact)
                and evidence.get("completed") is True
                and type(evidence.get("case_count")) is int and evidence["case_count"] >= 2
                and evidence.get("failed_cases") == 0
                and evidence.get("exact_token_ids") is True
                and evidence.get("independent_baseline") is True
                and isinstance(evidence.get("suite_sha256"), str)
                and len(evidence["suite_sha256"]) == 64
                and isinstance(evidence.get("receipt_path"), str) and evidence["receipt_path"])


class LearnedProjection:
    def __init__(self, artifact, *, device="cpu"):
        import torch
        self.artifact = validate_artifact(artifact)
        c = artifact["candidate"]
        self.mode = c["mode"]
        self.input_width = artifact["input_width"]
        self.output_width = artifact["output_width"]
        self.representation = c.get("representation", SQUARE_REPRESENTATION)
        self.bits = c.get("bits")  # Only the legacy square representation uses padding.
        operator = (RectangularSubBitOperator if self.representation == RECTANGULAR_REPRESENTATION
                    else SubBitOperator)
        self.operators = tuple(operator([
            torch.tensor(core["values"], dtype=torch.float32, device=device).reshape(core["shape"])
            for core in bank], provenance="activation-distilled-source-bound")
            for bank in c["banks"])
        self.head = TripairRoutingHead(c["head"], gain=1.)
        self.biases = tuple(c["biases"])
        self.bank = None if self.mode == "classical_features" else TripairSubBitBank(
            self.operators, self.head, TripairProgram(mode=self.mode))

    def __call__(self, x):
        import torch
        import torch.nn.functional as F
        if x.ndim != 1 or x.numel() != self.input_width or not bool(torch.isfinite(x).all()):
            raise LearnedProjectionError("learned input shape or finite-value failure")
        values = x.detach().to(device="cpu", dtype=torch.float64).tolist()
        # Routing features always see the same original activation. Legacy
        # binary-axis padding is separate from the exact rectangular operator.
        operator_input = (x if self.representation == RECTANGULAR_REPRESENTATION else
                          F.pad(x, (0, (1 << self.bits) - self.input_width)))
        if self.bank is not None:
            theta, phase = activation_angles(values)
            result = self.bank.matvec(operator_input, theta, phase, self.biases, top_k=2)
        else:
            features = routing_features(values, self.mode)
            logits = [bias + sum(a*b for a, b in zip(row, features))
                      for bias, row in zip(self.biases, self.head.matrix)]
            maximum = max(logits)
            weights = [math.exp(v-maximum) for v in logits]
            result = sum(op.matvec(operator_input) * (w/sum(weights))
                         for op, w in zip(self.operators, weights))
        return result if self.representation == RECTANGULAR_REPRESENTATION else result[:self.output_width]


class GuardedStructuredMemory:
    """Delegate all original operations, guarding one optional learned target.

    shadow: always return the original output, collecting errors.
    canary: return qualified candidates only after an exact per-call check;
            model-level quality remains explicitly unqualified.
    admitted: additionally require independent model-level qualification.
    All three modes compute the exact fallback first. This costs extra work.
    """
    def __init__(self, base, artifact, *, mode="shadow"):
        if mode not in ("shadow", "canary", "admitted"):
            raise LearnedProjectionError("invalid structured execution mode")
        self.base, self.mode = base, mode
        self.artifact = validate_artifact(artifact)
        base.assert_source()
        if source_binding(base.reader, artifact["source"]["tensor_name"]) != artifact["source"]:
            raise LearnedProjectionError("learned artifact belongs to another source")
        # Keep this small experimental operator on CPU and reserve its stored
        # parameter bytes from the same host weight budget. Full GPU hot sets
        # are preserved; no unbudgeted device weights are added by attachment.
        self._parameter_bytes = 4*artifact["candidate"]["stored_scalars"]
        self._original_host_budget = base.host_budget_bytes
        if base._host_bytes+self._parameter_bytes > self._original_host_budget:
            raise LearnedProjectionError("no host weight budget for learned parameters")
        base.host_budget_bytes -= self._parameter_bytes
        try:
            self.candidate = LearnedProjection(artifact, device="cpu")
        except Exception:
            base.host_budget_bytes = self._original_host_budget
            raise
        self._counts = dict(attempts=0, shadow_calls=0, replacements=0,
                            fallbacks=0, candidate_errors=0, max_relative_error=0.,
                            max_absolute_error=0.)
        self._activation_qualified = activation_qualified(artifact)
        self._model_qualified = model_qualified(artifact)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def projection(self, name, x, **kwargs):
        # Original provider owns device, source, shape, workspace and finite checks.
        exact = self.base.projection(name, x, **kwargs)
        if name != self.artifact["source"]["tensor_name"]:
            return exact
        return self._audit_projection(x, exact)

    def projection_batch(self, name, inputs, *, device=None):
        """Reuse one exact batch while preserving every row's learned gate.

        An explicit method prevents attribute delegation from bypassing the
        shadow/admission path during bounded prompt prefill. Shadow returns
        the original batch object unchanged, including when a candidate fails.
        """
        import torch
        batch = getattr(self.base, "projection_batch", None)
        if callable(batch):
            exact = batch(name, inputs, device=device)
        else:
            vectors = torch.as_tensor(inputs)
            if vectors.ndim != 2 or not 1 <= vectors.shape[0] <= 16:
                raise LearnedProjectionError("projection batch must contain 1..16 rows")
            exact = torch.stack([self.base.projection(name, row, device=device)
                                 for row in vectors])
        if name != self.artifact["source"]["tensor_name"]:
            return exact
        vectors = torch.as_tensor(inputs)
        if (vectors.ndim != 2 or not 1 <= vectors.shape[0] <= 16
                or exact.ndim != 2 or exact.shape[0] != vectors.shape[0]):
            raise LearnedProjectionError("learned projection batch shape mismatch")
        result = exact
        for index, vector in enumerate(vectors):
            expected = exact[index]
            audited = self._audit_projection(vector, expected)
            if audited is not expected:
                if result is exact:
                    result = exact.clone()
                result[index] = audited
        return result

    def _audit_projection(self, x, exact):
        import torch
        self._counts["attempts"] += 1
        try:
            vector = torch.as_tensor(x, dtype=torch.float32, device="cpu")
            predicted = self.candidate(vector).to(exact.device)
            if predicted.shape != exact.shape or not bool(torch.isfinite(predicted).all()):
                raise LearnedProjectionError("invalid learned projection output")
            delta = predicted - exact
            relative = float(torch.linalg.vector_norm(delta) /
                             torch.linalg.vector_norm(exact).clamp_min(1e-12))
            absolute = float(delta.abs().max())
            self._counts["max_relative_error"] = max(self._counts["max_relative_error"], relative)
            self._counts["max_absolute_error"] = max(self._counts["max_absolute_error"], absolute)
            limits = self.artifact.get("limits", {})
            safe = (self._activation_qualified
                    and relative <= limits.get("max_relative_error", 0.)
                    and absolute <= limits.get("max_absolute_error", 0.))
            if self.mode == "shadow":
                self._counts["shadow_calls"] += 1
                return exact
            if safe and (self.mode == "canary" or self._model_qualified):
                self._counts["replacements"] += 1
                return predicted
        except (LearnedProjectionError, RuntimeError, ValueError, ArithmeticError):
            self._counts["candidate_errors"] += 1
        self._counts["fallbacks"] += 1
        return exact

    def stats(self):
        result = self.base.stats()
        result["packed_host_resident_bytes"] = result["host_resident_bytes"]
        result["host_resident_bytes"] += self._parameter_bytes
        result["host_budget_bytes"] = self._original_host_budget
        result["structured"] = dict(self._counts, mode=self.mode,
            candidate_sha256=self.artifact["candidate_sha256"],
            activation_qualified=self._activation_qualified,
            model_qualified=self._model_qualified,
            exact_verification_per_projection=True,
            stored_scalars=self.artifact["candidate"]["stored_scalars"],
            stored_parameter_bytes=4*self.artifact["candidate"]["stored_scalars"],
            candidate_device="cpu", host_parameter_budget_reserved=True,
            trained_language_capacity_verified=False,
            acceleration_claimed=False)
        return result

    def close(self):
        self.candidate = None
        self.base.close()
        self.base.host_budget_bytes = self._original_host_budget
        self._parameter_bytes = 0


def attach_learned_projection(decoder, artifact_path=None, *, mode="disabled"):
    """Explicitly wrap the existing shared provider; never construct a decoder."""
    if mode == "disabled":
        return decoder.weight_memory
    if artifact_path is None or decoder.weight_memory is None:
        raise LearnedProjectionError("opt-in structured execution needs artifact and memory")
    base = decoder.weight_memory
    if isinstance(base, GuardedStructuredMemory):
        raise LearnedProjectionError("structured provider is already attached")
    wrapped = GuardedStructuredMemory(base, load_artifact(artifact_path), mode=mode)
    decoder.weight_memory = wrapped
    decoder.delta.base.weight_memory = wrapped
    decoder.attention.model.weight_memory = wrapped
    return wrapped
