"""Opt-in, source-bound learned SubBit projections with exact verification.

Qualification modes intentionally compute the original projection too.
Explicit deployment requires source-bound activation and model evidence;
successful deployment skips the original projection. Offline empirical
qualification is not a per-request numerical oracle or a throughput claim.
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
from .gguf_native import GGUFWeightError
from .validation import require_finite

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


def _deployment_metadata(artifact):
    """Bounded identity/evidence fields; never walk learned parameter values.

    Full artifact validation and its candidate digest run once at attachment.
    Loaded tensor versions and routing signatures protect the executable
    parameters afterward. The copied JSON bank values are an archive, not
    the executable model. Mutating that archive cannot change loaded cores.
    Qualification metadata remains checked on each target request.
    """
    fields = (
        (None, ("schema", "input_width", "output_width", "candidate_sha256")),
        ("source", ("checkpoint_file_name", "checkpoint_size_bytes", "checkpoint_mtime_ns",
                    "tensor_name", "tensor_offset", "tensor_ggml_type", "tensor_dims",
                    "tensor_packed_bytes", "tensor_packed_sha256")),
        ("candidate", ("mode", "representation", "bits", "input_modes", "output_modes",
                       "stored_scalars")),
        ("limits", ("max_relative_error", "max_absolute_error")),
        ("validation", ("candidate_sha256", "training_completed", "split_disjoint",
                        "heldout_samples", "heldout_ids_sha256", "train_ids_sha256",
                        "heldout_max_relative_error", "heldout_max_absolute_error")),
        ("model_validation", ("candidate_sha256", "completed", "case_count", "failed_cases",
                              "exact_token_ids", "independent_baseline", "suite_sha256",
                              "receipt_path")),
    )
    metadata = []
    if type(artifact) is not dict:
        raise LearnedProjectionError("deployment evidence must remain a mapping")
    for section, names in fields:
        record = artifact if section is None else artifact.get(section)
        if type(record) is not dict:
            raise LearnedProjectionError("deployment evidence mapping changed")
        for name in names:
            value = record.get(name)
            if type(value) is list and name in ("tensor_dims", "input_modes", "output_modes"):
                if len(value) > 14 or any(type(item) is not int or item.bit_length() > 128
                                          for item in value):
                    raise LearnedProjectionError("deployment identity modes exceed metadata bound")
                value = tuple(value)
            elif type(value) not in (str, int, float, bool, type(None)):
                raise LearnedProjectionError("deployment evidence must use bounded scalar metadata")
            if type(value) is str and len(value) > 4096:
                raise LearnedProjectionError("deployment evidence string exceeds metadata bound")
            if type(value) is int and value.bit_length() > 128:
                raise LearnedProjectionError("deployment evidence integer exceeds metadata bound")
            if type(value) is float and not math.isfinite(value):
                raise LearnedProjectionError("nonfinite deployment evidence")
            # Preserve scalar types: for example False must not compare equal
            # to a qualified numeric zero after a metadata edit.
            metadata.append((section, name, type(value), value))
    return tuple(metadata)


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

    def deployment_workspace_estimate_bytes(self, batch=1):
        """Conservative explicit storage for rowwise CPU deployment.

        Includes batch conversions/results, FP64 routing input, legacy
        padding, both banks' contraction stages and full-width outputs.
        A 64-byte/input routing-container allowance plus 4096 bytes bounds
        the small Python routing objects on the supported CPython runtime.
        BLAS/allocator implementation workspace is not an allocator reserve.
        """
        if type(batch) is not int or not 1 <= batch <= 16:
            raise LearnedProjectionError("deployment batch must contain 1..16 rows")
        width = self.operators[0].input_width
        out = self.operators[0].output_width
        estimate = (12*batch*(self.input_width+self.output_width)
                    + 8*self.input_width + 4*width + 16*out
                    + 4*max(batch*self.input_width, batch*self.output_width)
                    + 64*self.input_width + 4096)
        for operator in self.operators:
            remaining, outputs = operator.input_width, 1
            state_elements = remaining
            estimate += 4*state_elements + operator.raw_core_bytes
            for core in operator.cores:
                remaining //= core.shape[2]
                outputs *= core.shape[1]
                next_elements = core.shape[3]*outputs*remaining
                estimate += 4*(2*state_elements+2*next_elements+core.numel())
                state_elements = next_elements
        return int(estimate)

    def deployment_signature(self):
        """Detect replacement or normal in-place mutation after qualification.

        This guards accidental runtime mutation, not hostile Python code.
        Deployment cores are created outside inference mode so their version
        counters remain available even when generation uses inference mode.
        """
        cores = tuple((id(op), tuple((id(c), c.data_ptr(), c._version,
                      tuple(c.shape), c.dtype, c.device) for c in op.cores))
                      for op in self.operators)
        bank = None if self.bank is None else (
            id(self.bank), tuple(id(op) for op in self.bank.operators),
            id(self.bank.head), self.bank.head.matrix, self.bank.head.gain,
            id(self.bank.tripair), self.bank.tripair.mode, self.bank.tripair.angles)
        return (id(self), self.mode, self.representation, self.bits,
                self.input_width, self.output_width, cores, self.head.matrix,
                self.head.gain, self.biases, bank)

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
    deploy: require both offline gates before attachment, then skip exact
            computation on successful candidate calls; candidate failures
            use exact fallback. There is no per-call error oracle in deploy.
    """
    def __init__(self, base, artifact, *, mode="shadow"):
        if mode not in ("shadow", "canary", "admitted", "deploy"):
            raise LearnedProjectionError("invalid structured execution mode")
        self.base, self.mode = base, mode
        self.artifact = validate_artifact(artifact)
        self._activation_qualified = activation_qualified(self.artifact)
        self._model_qualified = model_qualified(self.artifact)
        if mode == "deploy":
            if not (self._activation_qualified and self._model_qualified):
                raise LearnedProjectionError("deployment requires activation and model qualification")
            # External edits to the caller's JSON object cannot alter the
            # evidence or model that this already-qualified session loads.
            self.artifact = json.loads(_canonical(self.artifact))
            self._deployment_evidence_metadata = _deployment_metadata(self.artifact)
            self._deployed_target = self.artifact["source"]["tensor_name"]
            self._deployed_candidate_digest = self.artifact["candidate_sha256"]
            self._deployed_stored_scalars = self.artifact["candidate"]["stored_scalars"]
            for name in ("_target", "assert_source", "_check_workspace"):
                if not callable(getattr(base, name, None)):
                    raise LearnedProjectionError("deployment requires the original memory contracts")
            if type(getattr(base, "workspace_bytes", None)) is not int or base.workspace_bytes < 1:
                raise LearnedProjectionError("deployment requires a bounded memory workspace")
        base.assert_source()
        if source_binding(base.reader, self.artifact["source"]["tensor_name"]) != self.artifact["source"]:
            raise LearnedProjectionError("learned artifact belongs to another source")
        # Keep this small experimental operator on CPU and reserve its stored
        # parameter bytes from the same host weight budget. Full GPU hot sets
        # are preserved; no unbudgeted device weights are added by attachment.
        self._parameter_bytes = 4*self.artifact["candidate"]["stored_scalars"]
        self._original_host_budget = base.host_budget_bytes
        if base._host_bytes+self._parameter_bytes > self._original_host_budget:
            raise LearnedProjectionError("no host weight budget for learned parameters")
        base.host_budget_bytes -= self._parameter_bytes
        try:
            if mode == "deploy":
                import torch
                with torch.inference_mode(False):
                    self.candidate = LearnedProjection(self.artifact, device="cpu")
                self._deployment_signature = self.candidate.deployment_signature()
                self._deployment_workspaces = tuple(
                    self.candidate.deployment_workspace_estimate_bytes(batch)
                    for batch in range(1, 17))
            else:
                self.candidate = LearnedProjection(artifact, device="cpu")
        except Exception:
            base.host_budget_bytes = self._original_host_budget
            raise
        self._counts = dict(attempts=0, shadow_calls=0, replacements=0,
                            fallbacks=0, candidate_errors=0, max_relative_error=0.,
                            max_absolute_error=0., deployment_calls=0,
                            deployment_batches=0, exact_projections_avoided=0,
                            peak_deployment_workspace_estimate=0,
                            peak_deployment_candidate_workspace_estimate=0,
                            deployment_staging_reservation_bytes=0)
        if mode == "deploy":
            self._counts["max_relative_error"] = None
            self._counts["max_absolute_error"] = None

    def __getattr__(self, name):
        return getattr(self.base, name)

    def projection(self, name, x, **kwargs):
        if self.mode == "deploy":
            if name == self._deployed_target:
                # Explicit helper signature retains rejection of unknown kwargs.
                return self._deploy_projection(name, x, **kwargs)
            return self.base.projection(name, x, **kwargs)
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
        if self.mode == "deploy" and name == self._deployed_target:
            vectors = self._deployment_inputs(name, inputs, device=device, batch=True)
            self._counts["deployment_batches"] += 1
            original = torch.as_tensor(inputs)
            results = [self._deploy_row(row, lambda i=i: self.base.projection(
                       name, original[i], device=device))
                       for i, row in enumerate(vectors)]
            return torch.stack(results)
        batch = getattr(self.base, "projection_batch", None)
        if callable(batch):
            exact = batch(name, inputs, device=device)
        else:
            vectors = torch.as_tensor(inputs)
            if vectors.ndim != 2 or not 1 <= vectors.shape[0] <= 16:
                raise LearnedProjectionError("projection batch must contain 1..16 rows")
            exact = torch.stack([self.base.projection(name, row, device=device)
                                 for row in vectors])
        if self.mode == "deploy" or name != self.artifact["source"]["tensor_name"]:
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

    def _deployment_inputs(self, name, inputs, *, device=None, batch=False,
                           block_rows=None):
        import torch

        self.base._target(device)
        self.base.assert_source()
        self.base._check_workspace()
        if _deployment_metadata(self.artifact) != self._deployment_evidence_metadata:
            raise LearnedProjectionError("deployment evidence changed after qualification")
        # The immutable source is checked without reading target weight data.
        info = self.base.reader.tensor_info(name)
        source = self.artifact["source"]
        if (info["input_width"], info["output_width"], info["tensor_bytes"],
                info["ggml_type"], info["offset"]) != (
                *source["tensor_dims"], source["tensor_packed_bytes"],
                source["tensor_ggml_type"], source["tensor_offset"]):
            raise LearnedProjectionError("deployment target metadata changed")
        if block_rows is not None and (type(block_rows) is not int or block_rows < 1):
            raise GGUFWeightError("projection row window must be a positive integer")
        values = torch.as_tensor(inputs)
        if batch:
            valid_shape = (values.ndim == 2 and 1 <= values.shape[0] <= 16
                           and values.shape[1] == info["input_width"])
        else:
            valid_shape = values.ndim == 1 and values.numel() == info["input_width"]
        if not valid_shape:
            raise GGUFWeightError("deployment activation shape mismatch")
        if values.layout != torch.strided or values.requires_grad:
            raise GGUFWeightError("deployment requires strided inference activations")
        count = values.shape[0] if batch else 1
        candidate_estimate = self._deployment_workspaces[count-1]
        staging = getattr(self.base, "_staging_capacity", 0)
        if type(staging) is not int or staging < 0:
            raise GGUFWeightError("invalid packed staging workspace reservation")
        estimate = candidate_estimate + staging
        if estimate > self.base.workspace_bytes:
            raise GGUFWeightError("deployment contraction plus packed staging exceeds memory workspace")
        self._counts["peak_deployment_workspace_estimate"] = max(
            self._counts["peak_deployment_workspace_estimate"], estimate)
        self._counts["peak_deployment_candidate_workspace_estimate"] = max(
            self._counts["peak_deployment_candidate_workspace_estimate"], candidate_estimate)
        self._counts["deployment_staging_reservation_bytes"] = staging
        # Immediate checks are needed before a CPU candidate. A private copy
        # protects exact fallback and caller inputs from candidate mutation.
        vectors = values.to(device="cpu", dtype=torch.float32).clone()
        if not bool(torch.isfinite(vectors).all()):
            raise GGUFWeightError("nonfinite deployment activation")
        return vectors if batch else vectors.unsqueeze(0)

    def _deploy_projection(self, name, x, *, block_rows=None, device=None):
        vectors = self._deployment_inputs(name, x, device=device, block_rows=block_rows)
        return self._deploy_row(vectors[0], lambda: self.base.projection(
            name, x, block_rows=block_rows, device=device))

    def _deploy_row(self, vector, fallback):
        import torch

        self._counts["attempts"] += 1
        self._counts["deployment_calls"] += 1
        try:
            if (not isinstance(self.candidate, LearnedProjection)
                    or self.candidate.deployment_signature() != self._deployment_signature):
                raise LearnedProjectionError("deployment candidate changed after qualification")
            with torch.inference_mode():
                predicted = self.candidate(vector)
                if (not isinstance(predicted, torch.Tensor)
                        or predicted.shape != (self.artifact["output_width"],)
                        or predicted.dtype != torch.float32
                        or predicted.device.type != "cpu"
                        or predicted.layout != torch.strided
                        or not bool(torch.isfinite(predicted).all())):
                    raise LearnedProjectionError("invalid deployed candidate output")
                result = predicted.to(self.base.device)
                require_finite(result, "nonfinite deployed projection output")
        except (LearnedProjectionError, RuntimeError, ValueError, ArithmeticError,
                TypeError, AttributeError):
            self._counts["candidate_errors"] += 1
            self._counts["fallbacks"] += 1
            return fallback()
        self._counts["replacements"] += 1
        self._counts["exact_projections_avoided"] += 1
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
        # Base counters still describe actual exact execution and traffic.
        # Logical projection totals also include successful deployed values.
        if self.mode == "deploy":
            result["projections"] += self._counts["exact_projections_avoided"]
            result["projection_batches"] = result.get("projection_batches", 0) + self._counts["deployment_batches"]
        result["structured"] = dict(self._counts, mode=self.mode,
            candidate_sha256=(self._deployed_candidate_digest if self.mode == "deploy"
                              else self.artifact["candidate_sha256"]),
            activation_qualified=self._activation_qualified,
            model_qualified=self._model_qualified,
            exact_verification_per_projection=self.mode != "deploy",
            per_call_error_observed=self.mode != "deploy",
            deployment_qualification="offline_empirical_activation_and_model" if self.mode == "deploy" else None,
            deployment_workspace_includes_packed_staging=self.mode == "deploy",
            stored_scalars=(self._deployed_stored_scalars if self.mode == "deploy"
                            else self.artifact["candidate"]["stored_scalars"]),
            stored_parameter_bytes=4*(self._deployed_stored_scalars if self.mode == "deploy"
                                     else self.artifact["candidate"]["stored_scalars"]),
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
