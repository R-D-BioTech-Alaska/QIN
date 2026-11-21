"""Checkpoint-bound SSD -> packed RAM -> packed VRAM inference memory.

Original GGUF bytes are mapped read-only. Fixed admission retains a hot set
instead of cycling an undersized LRU through every layer of a dense model.
Nonresident weights stream through a bounded workspace and are decoded on
the execution device. No pretrained weight is rewritten or approximated.

``source_fetch_bytes`` counts bytes copied from the mapping, not physical
disk traffic: operating-system file caching is outside this process's view.
The budgets cover provider-owned resident packed bytes and bounded decode
workspace; model state, activations, and allocator overhead are separate.
"""
from __future__ import annotations

import math
import mmap
import os
import time
from pathlib import Path

from .gguf_native import GGUFWeightError
from .gguf_torch import BLOCK_SCHEMES, decode_packed
from .validation import require_finite


def _host_available_bytes():
    """Current available physical RAM; unknown platforms decline admission."""
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except (ImportError, OSError):
        pass
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
                (name, ctypes.c_ulonglong) for name in (
                    "total_physical", "available_physical", "total_page_file",
                    "available_page_file", "total_virtual", "available_virtual",
                    "available_extended_virtual")
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        function = ctypes.windll.kernel32.GlobalMemoryStatusEx
        function.argtypes = [ctypes.POINTER(MemoryStatus)]
        function.restype = wintypes.BOOL
        return int(status.available_physical) if function(ctypes.byref(status)) else None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return None


def _physical_device_monitor(device):
    """Resolve CUDA identity before opening its device-wide NVML monitor."""
    from .device_memory import NvmlDeviceMemory, cuda_device_uuid

    return NvmlDeviceMemory(cuda_device_uuid(device.index))


class WeightMemory:
    """One shared, explicitly budgeted weight provider per model session."""

    def __init__(self, matrix_reader, *, device="cuda", host_budget_bytes=24 << 30,
                 gpu_budget_bytes=6 << 30, workspace_bytes=64 << 20,
                 reserve_free_bytes=768 << 20, reserve_host_free_bytes=2 << 30,
                 kernel_backend="auto", pinned_host_budget_bytes=0,
                 host_transfer_mode="blocking", kernel_variant="legacy"):
        import torch

        if type(host_transfer_mode) is not str or host_transfer_mode not in (
                "blocking", "staged_blocking", "staged_async", "pipelined_async"):
            raise GGUFWeightError("host transfer mode must be blocking, staged_blocking, staged_async or pipelined_async")
        if type(kernel_variant) is not str or kernel_variant not in ("legacy", "streamlined"):
            raise GGUFWeightError("kernel variant must be legacy or streamlined")
        for name, amount in (("host budget", host_budget_bytes),
                             ("GPU budget", gpu_budget_bytes),
                             ("workspace", workspace_bytes),
                             ("GPU reserve", reserve_free_bytes),
                             ("host reserve", reserve_host_free_bytes),
                             ("pinned host budget", pinned_host_budget_bytes)):
            if type(amount) is not int or amount < 0:
                raise GGUFWeightError(name + " must be a nonnegative integer")
        if pinned_host_budget_bytes > host_budget_bytes:
            raise GGUFWeightError("pinned host budget exceeds host budget")
        if workspace_bytes < 4096:
            raise GGUFWeightError("decode workspace must be at least 4096 bytes")
        target = torch.device(device)
        if target.type not in ("cpu", "cuda"):
            raise GGUFWeightError("weight memory supports CPU or CUDA")
        if target.type == "cuda":
            if not torch.cuda.is_available():
                raise GGUFWeightError("CUDA weight memory requested without CUDA")
            target = torch.device("cuda", target.index if target.index is not None
                                  else torch.cuda.current_device())
        self.device = target
        if kernel_backend not in ("auto", "torch"):
            raise GGUFWeightError("kernel backend must be auto or torch")
        self.kernel_variant = kernel_variant
        self._fused_backend = None
        self._backend_note = None
        if target.type == "cuda" and kernel_backend == "auto":
            from .gguf_cuda import get_fused_backend, CUDABackendUnavailable

            try:
                self._fused_backend = get_fused_backend(target, kernel_variant=kernel_variant)
            except CUDABackendUnavailable as exc:
                self._backend_note = str(exc)
        self.reader = matrix_reader
        self.gguf = matrix_reader.gguf
        self.path = Path(self.gguf.path).resolve()
        self.host_budget_bytes = host_budget_bytes
        self.pinned_host_budget_bytes = pinned_host_budget_bytes if target.type == "cuda" else 0
        self._pinned_host_bytes = self._pinned_host_tensors = 0
        self._pinning_note = None
        self.gpu_budget_bytes = gpu_budget_bytes if target.type == "cuda" else 0
        self.workspace_bytes = workspace_bytes
        self.host_transfer_mode = host_transfer_mode
        # Each slot is at most64MiB. The optional pipeline reserves two slots
        # inside the same workspace; existing staged modes reserve one.
        # The row-window cap stays one slot in every staged mode.
        self._staging_capacity = (min(64 << 20, workspace_bytes // 4)
            if target.type == "cuda" and host_transfer_mode != "blocking" else 0)
        self._staging = self._staging_stream = None
        self._copy_stream = None
        self._pipeline_ready = self._pipeline_consumed = None
        self._pipeline_consumed_valid = [False, False]
        self._pipeline_pending_slot = None
        self._pipeline_next_slot = 0
        self.reserve_free_bytes = reserve_free_bytes
        self.reserve_host_free_bytes = reserve_host_free_bytes
        self._host = {}
        self._gpu = {}
        self._host_bytes = self._gpu_bytes = 0
        self._physical_monitor = None
        self._physical_sample = None
        self._physical_free_bound = None
        self._physical_observed_at = None
        self._physical_memory_note = None
        self._closed = False
        self._counts = dict(
            projections=0, projection_batches=0, row_requests=0, small_tensor_requests=0,
            source_fetches=0, source_fetch_bytes=0, host_hits=0, host_misses=0,
            gpu_hits=0, gpu_misses=0, host_admission_rejections=0,
            gpu_admission_rejections=0, host_to_device_bytes=0,
            host_low_memory_rejections=0, pinned_host_allocation_failures=0,
            physical_gpu_queries=0,
            staged_transfer_windows=0, staged_transfer_bytes=0,
            asynchronous_transfer_windows=0, asynchronous_transfer_bytes=0,
            decoded_elements=0, fused_projections=0, fused_rows=0, fused_batch_windows=0,
            peak_staging_bytes=0, peak_decode_workspace_estimate=0,
        )
        self._file = self.path.open("rb")
        try:
            self._identity = self._stat_identity(os.fstat(self._file.fileno()))
            if self._identity[0] != self.gguf.file_bytes:
                raise GGUFWeightError("checkpoint changed after GGUF indexing")
            self._mapping = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            self.assert_source()
            if self.device.type == "cuda":
                from .device_memory import DeviceMemoryUnavailable

                try:
                    self._physical_monitor = _physical_device_monitor(self.device)
                except DeviceMemoryUnavailable as exc:
                    raise GGUFWeightError("global GPU memory accounting is unavailable: " + str(exc)) from exc
                self._refresh_physical_memory()
                self._check_workspace()
        except Exception:
            if hasattr(self, "_mapping"):
                self._mapping.close()
            self._file.close()
            if self._physical_monitor is not None:
                try:
                    self._physical_monitor.close()
                except Exception:
                    pass  # Preserve the primary initialization failure.
                self._physical_monitor = None
            raise

    @staticmethod
    def _stat_identity(stat):
        return (stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino)

    def _target(self, device):
        import torch

        target = self.device if device is None else torch.device(device)
        if target.type == "cuda" and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        if target != self.device:
            raise GGUFWeightError("weight provider cannot switch execution devices")
        self._check_transfer_stream()
        return target

    def _check_transfer_stream(self):
        """All staged modes keep every consumer on this device's default stream.

        Existing modes order copies there too. The optional pipeline uses
        explicit copy-ready and consumed fences for its private copy stream.
        Reject another consumer stream before provider work. Different
        serialized request threads may use this same default stream.
        """
        if not self._staging_capacity:
            return None
        import torch

        current = torch.cuda.current_stream(self.device)
        expected = torch.cuda.default_stream(self.device)
        if current.cuda_stream != expected.cuda_stream:
            raise GGUFWeightError("staged host transfers require the default CUDA stream")
        if (self._staging_stream is not None
                and current.cuda_stream != self._staging_stream.cuda_stream):
            raise GGUFWeightError("staging buffer belongs to a different CUDA stream")
        copy_stream = getattr(self, "_copy_stream", None)
        if ((copy_stream is not None and self.host_transfer_mode != "pipelined_async")
                or (self.host_transfer_mode == "pipelined_async"
                    and self._staging is not None and copy_stream is None)):
            raise GGUFWeightError("cannot change pipeline mode while staging storage is live")
        return current

    def _staging_reserved_bytes(self):
        return self._staging_capacity * (2 if self.host_transfer_mode == "pipelined_async" else 1)

    def _finish_pending_pipeline_use(self, stream):
        """Fence the preceding returned window after all its consumers queued.

        Provider callers finish enqueueing packed-byte consumers before their
        next _window call. Recording here covers projection kernels, result
        copies, portable decode, row clones and small-tensor clones alike.
        This is a GPU dependency; it does not synchronize the CPU.
        """
        slot = self._pipeline_pending_slot
        if slot is not None:
            self._pipeline_consumed[slot].record(stream)
            self._pipeline_consumed_valid[slot] = True
            self._pipeline_pending_slot = None

    def _pipeline_window(self, source, count, stream):
        """Acquire one of two persistent packed slots without overwriting a reader."""
        import torch

        if self._staging is None:
            self._check_workspace()
            self._staging_stream = stream
            # Allocation and reuse belong to the copy stream. Explicit events
            # connect that allocation stream to the sole consumer stream.
            self._copy_stream = torch.cuda.Stream(device=self.device)
            self._pipeline_ready = [torch.cuda.Event(enable_timing=False) for _ in range(2)]
            self._pipeline_consumed = [torch.cuda.Event(enable_timing=False) for _ in range(2)]
            with torch.cuda.stream(self._copy_stream):
                self._staging = torch.empty(self._staging_reserved_bytes(),
                    dtype=torch.uint8, device=self.device)
            self._physical_free_bound = max(0,
                self._physical_free_bound - self._staging_reserved_bytes())
        slot = self._pipeline_next_slot
        begin = slot * self._staging_capacity
        target = self._staging[begin:begin + count]
        with torch.cuda.stream(self._copy_stream):
            if self._pipeline_consumed_valid[slot]:
                self._copy_stream.wait_event(self._pipeline_consumed[slot])
            target.copy_(source, non_blocking=True)
            self._pipeline_ready[slot].record(self._copy_stream)
        stream.wait_event(self._pipeline_ready[slot])
        self._pipeline_pending_slot = slot
        self._pipeline_next_slot = 1 - slot
        return target

    def _stage_eligible(self, host, gpu, count):
        return (self._staging_capacity > 0 and gpu is None and host is not None
                and count <= self._staging_capacity and host.is_pinned())

    def assert_source(self):
        if self._closed:
            raise GGUFWeightError("weight memory is closed")
        try:
            current = self._stat_identity(self.path.stat())
            opened = self._stat_identity(os.fstat(self._file.fileno()))
        except OSError as exc:
            raise GGUFWeightError("checkpoint became unavailable") from exc
        if current != self._identity or opened != self._identity:
            raise GGUFWeightError("checkpoint identity changed; discard this memory session")

    def _info(self, name):
        spec = self.gguf.tensors.get(name)
        if spec is None or spec.ggml_type not in BLOCK_SCHEMES:
            raise GGUFWeightError("missing or unsupported GGUF tensor: " + name)
        group, block_bytes = BLOCK_SCHEMES[spec.ggml_type]
        elements = math.prod(spec.dims)
        if not spec.dims or elements <= 0 or elements % group:
            raise GGUFWeightError("GGUF tensor shape is not codec aligned")
        size = elements // group * block_bytes
        absolute = self.gguf.data_start + spec.offset
        if absolute < self.gguf.data_start or absolute + size > self.gguf.file_bytes:
            raise GGUFWeightError("GGUF tensor lies outside checkpoint")
        key = (name, spec.offset, spec.ggml_type, spec.dims)
        return spec, key, absolute, size

    def _source_bytes(self, absolute, count, *, pin_memory=False):
        import numpy as np
        import torch

        result = None
        if pin_memory:
            try:
                result = torch.empty(count, dtype=torch.uint8, pin_memory=True)
            except RuntimeError as exc:
                self._counts["pinned_host_allocation_failures"] += 1
                self._pinning_note = str(exc)[:512]
            if result is not None:
                # Copy directly from a read-only NumPy view into owned pinned
                # storage. No writable tensor aliases mmap and no full-size
                # second host allocation is retained or needed for staging.
                source = np.frombuffer(self._mapping, dtype=np.uint8,
                                       count=count, offset=absolute)
                np.copyto(result.numpy(), source)
                del source
        if result is None:
            values = np.frombuffer(self._mapping, dtype=np.uint8, count=count,
                                   offset=absolute).copy()
            result = torch.from_numpy(values)
        self._counts["source_fetches"] += 1
        self._counts["source_fetch_bytes"] += count
        return result

    def _host_tensor(self, key, absolute, size):
        if key in self._host:
            self._counts["host_hits"] += 1
            return self._host[key]
        self._counts["host_misses"] += 1
        if size > self.host_budget_bytes - self._host_bytes:
            self._counts["host_admission_rejections"] += 1
            return None
        available = _host_available_bytes()
        if available is None or available < size + self.reserve_host_free_bytes:
            self._counts["host_admission_rejections"] += 1
            self._counts["host_low_memory_rejections"] += 1
            return None
        # Pin streamed packed weights first. Pinning host copies of already
        # GPU-admissible weights would consume the budget without warm benefit.
        pin = (self.device.type == "cuda"
               and size <= self.pinned_host_budget_bytes - self._pinned_host_bytes
               and (size > self.gpu_budget_bytes - self._gpu_bytes
                    or self._cuda_available_bytes() < size + self.workspace_bytes + self.reserve_free_bytes))
        value = self._source_bytes(absolute, size, pin_memory=pin)
        if pin and value.is_pinned():
            self._pinned_host_bytes += size
            self._pinned_host_tensors += 1
        self._host[key] = value
        self._host_bytes += size
        return value

    def _refresh_physical_memory(self):
        """Refresh global accounting, never substituting an unknown positive value."""
        if self.device.type != "cuda":
            return
        from .device_memory import DeviceMemoryUnavailable

        if self._physical_monitor is None:
            raise GGUFWeightError("global GPU memory accounting is unavailable")
        self._counts["physical_gpu_queries"] += 1
        try:
            observation = self._physical_monitor.read()
        except DeviceMemoryUnavailable as exc:
            self._physical_sample = self._physical_free_bound = None
            self._physical_observed_at = None
            self._physical_memory_note = str(exc)
            raise GGUFWeightError("global GPU memory accounting is unavailable: " + str(exc)) from exc
        self._physical_sample = observation
        self._physical_free_bound = observation["free_bytes"]
        self._physical_observed_at = time.monotonic()
        self._physical_memory_note = None

    def begin_token(self):
        """One fresh global observation before native token execution."""
        self.assert_source()
        self._check_transfer_stream()
        if self.device.type == "cuda":
            self._refresh_physical_memory()
            self._check_workspace()

    def _cuda_available_bytes(self):
        import torch

        if self.device.type != "cuda":
            return 0
        if self._physical_free_bound is None:
            raise GGUFWeightError("global GPU memory accounting is unavailable")
        free, _ = torch.cuda.mem_get_info(self.device)
        # Allocator reserves may be reusable in this context, but under WDDM
        # they must not inflate device-wide physical free memory.
        # Read both counters from one fresh public allocator snapshot. The
        # scalar helpers each flatten the complete nested statistics in
        # PyTorch 2.6; neither flattening is needed for these two counters.
        reserved = allocated = None
        nested_stats = getattr(torch.cuda, "memory_stats_as_nested_dict", None)
        if callable(nested_stats):
            try:
                snapshot = nested_stats(self.device)
            except NotImplementedError:
                snapshot = None
            try:
                reserved = snapshot["reserved_bytes"]["all"]["current"]
                allocated = snapshot["allocated_bytes"]["all"]["current"]
            except (KeyError, TypeError):
                reserved = allocated = None
        if (type(reserved) is not int or reserved < 0
                or type(allocated) is not int or allocated < 0):
            # Preserve the previous public-API path on older/unsupported
            # builds or a changed schema. Never invent reusable capacity.
            reserved = torch.cuda.memory_reserved(self.device)
            allocated = torch.cuda.memory_allocated(self.device)
            if (type(reserved) is not int or reserved < 0
                    or type(allocated) is not int or allocated < 0):
                raise GGUFWeightError("invalid CUDA allocator byte counters")
        reusable = reserved - allocated
        return min(int(free + max(0, reusable)), self._physical_free_bound)

    def _gpu_tensor(self, key, absolute, size, host):
        import torch

        if self.device.type != "cuda":
            return None
        if key in self._gpu:
            self._counts["gpu_hits"] += 1
            return self._gpu[key]
        self._counts["gpu_misses"] += 1
        needed = size + self.workspace_bytes + self.reserve_free_bytes
        if (size > self.gpu_budget_bytes - self._gpu_bytes
                or self._cuda_available_bytes() < needed):
            self._counts["gpu_admission_rejections"] += 1
            return None
        # Only plausible new admissions query NVML. Warm cache hits and
        # budget/headroom misses use the conservative cached bound instead.
        self._refresh_physical_memory()
        if self._cuda_available_bytes() < needed:
            self._counts["gpu_admission_rejections"] += 1
            return None
        value = torch.empty(size, dtype=torch.uint8, device=self.device)
        # Avoid a full-size transient CPU copy if the host tier did not admit it.
        step = max(4096, self.workspace_bytes // 4)
        for begin in range(0, size, step):
            count = min(step, size - begin)
            source = host[begin:begin + count] if host is not None else self._source_bytes(absolute + begin, count)
            value[begin:begin + count].copy_(source, non_blocking=False)
            self._counts["host_to_device_bytes"] += count
            self._counts["peak_staging_bytes"] = max(self._counts["peak_staging_bytes"], count)
        self._gpu[key] = value
        self._gpu_bytes += size
        # A later admission cannot spend the same observation twice. This is
        # deliberately conservative if this allocation reused allocator space.
        self._physical_free_bound = max(0, self._physical_free_bound - size)
        return value

    def _prepare(self, name):
        spec, key, absolute, size = self._info(name)
        # A warm GPU resident does not need an additional host copy.
        if key in self._gpu:
            self._counts["gpu_hits"] += 1
            return spec, absolute, self._host.get(key), self._gpu[key]
        host = self._host_tensor(key, absolute, size)
        gpu = self._gpu_tensor(key, absolute, size, host)
        return spec, absolute, host, gpu

    def _window(self, absolute, start, count, host=None, gpu=None):
        stream = self._check_transfer_stream()
        if self.host_transfer_mode == "pipelined_async" and self._staging_capacity:
            self._finish_pending_pipeline_use(stream)
        if gpu is not None:
            return gpu[start:start + count]
        source = host[start:start + count] if host is not None else self._source_bytes(absolute + start, count)
        if self.device.type == "cuda":
            if self._stage_eligible(host, gpu, count):
                import torch

                if self.host_transfer_mode == "pipelined_async":
                    target = self._pipeline_window(source, count, stream)
                elif self._staging is None:
                    self._check_workspace()
                    self._staging = torch.empty(self._staging_capacity,
                        dtype=torch.uint8, device=self.device)
                    self._staging_stream = stream
                    self._physical_free_bound = max(0,
                        self._physical_free_bound - self._staging_capacity)
                # Only owned, immutable cached pinned bytes enter this path.
                # Existing one-slot modes keep copy and consumers ordered on
                # the default stream. The optional two-slot path above uses
                # an explicit consumed fence before its copy-stream overwrite.
                asynchronous = self.host_transfer_mode in ("staged_async", "pipelined_async")
                if self.host_transfer_mode != "pipelined_async":
                    target = self._staging[:count]
                    target.copy_(source, non_blocking=asynchronous)
                source = target
                self._counts["staged_transfer_windows"] += 1
                self._counts["staged_transfer_bytes"] += count
                self._counts["asynchronous_transfer_windows"] += int(asynchronous)
                self._counts["asynchronous_transfer_bytes"] += count * int(asynchronous)
            else:
                # Fresh source rows, pageable host bytes and noneligible
                # windows retain the original blocking transfer semantics.
                source = source.to(self.device, non_blocking=False)
            self._counts["host_to_device_bytes"] += count
        self._counts["peak_staging_bytes"] = max(self._counts["peak_staging_bytes"],
            count, self._staging_reserved_bytes() if self._staging is not None else 0)
        return source

    def _check_workspace(self):
        if (self.device.type == "cuda"
                and self._cuda_available_bytes() < self.workspace_bytes + self.reserve_free_bytes):
            raise GGUFWeightError("insufficient free CUDA memory for bounded decode workspace")

    def projection(self, name, x, *, block_rows=None, device=None):
        """Execute a real pretrained projection using the shared memory tiers."""
        import torch

        self._target(device)
        self.assert_source()
        self._check_workspace()
        info = self.reader.tensor_info(name)
        if block_rows is not None and (type(block_rows) is not int or block_rows < 1):
            raise GGUFWeightError("projection row window must be a positive integer")
        vector = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        if vector.ndim != 1 or vector.numel() != info["input_width"]:
            raise GGUFWeightError("memory projection activation width mismatch")
        require_finite(vector, "nonfinite memory projection activation")
        # The fused kernel reads original packed bytes and writes one FP32
        # value per row. The portable path bounds its decoded intermediates.
        use_fused = self._fused_backend is not None and info["ggml_type"] in (12, 14)
        bytes_per_row = info["row_bytes"] + 4 if use_fused else 16 * info["input_width"]
        reserved = self._staging_reserved_bytes()
        fixed_bytes = (4 * (2 * info["input_width"] + info["output_width"])
                       + 4 * max(info["input_width"], info["output_width"])) if reserved else 0
        rows = (self.workspace_bytes - reserved - fixed_bytes) // bytes_per_row
        if block_rows is not None:
            rows = min(rows, block_rows)
        if rows < 1:
            raise GGUFWeightError("one projection row exceeds decode workspace")
        spec, absolute, host, gpu = self._prepare(name)
        staged = self._stage_eligible(host, gpu, info["row_bytes"])
        if staged:
            rows = min(rows, self._staging_capacity // info["row_bytes"])
        result = torch.empty(info["output_width"], dtype=torch.float32, device=self.device)
        for begin in range(0, info["output_width"], rows):
            count = min(rows, info["output_width"] - begin)
            packed = self._window(absolute, begin * info["row_bytes"],
                                  count * info["row_bytes"], host, gpu)
            if use_fused:
                values = self._fused_backend.matvec(
                    packed, vector, spec.ggml_type, count, info["input_width"])
                result[begin:begin + count] = values
                self._counts["fused_rows"] += count
                del values
            else:
                decoded = decode_packed(packed, spec.ggml_type, check_finite=False)
                result[begin:begin + count] = decoded.reshape(count, info["input_width"]) @ vector
                self._counts["decoded_elements"] += decoded.numel()
                del decoded
            transient_per_row = (4 if use_fused else bytes_per_row) if staged else bytes_per_row
            estimate = reserved + fixed_bytes + count * transient_per_row
            self._counts["peak_decode_workspace_estimate"] = max(
                self._counts["peak_decode_workspace_estimate"], estimate)
            del packed
        require_finite(result, "nonfinite memory projection output")
        self._counts["projections"] += 1
        self._counts["fused_projections"] += int(use_fused)
        return result

    def projection_batch(self, name, inputs, *, device=None):
        """Project 1..16 input vectors, sharing each bounded packed window.

        Each vector uses the existing matvec reduction independently, with
        one CUDA batch launch per window when supported by the backend.
        Packed weights transfer once per window; the portable path decodes
        that window once. No GEMM or new weight representation is used.
        ``projections``/``fused_projections`` count logical input vectors,
        ``projection_batches`` counts calls, and byte/decode counters count
        actual packed-weight transfers and decoded elements, without a batch
        multiplier. This entry point is inference-only.
        """
        import torch

        self._target(device)
        self.assert_source()
        self._check_workspace()
        info = self.reader.tensor_info(name)
        # Inspect shape before converting or copying activations onto CUDA.
        values = torch.as_tensor(inputs)
        if (values.ndim != 2 or not 1 <= values.shape[0] <= 16
                or values.shape[1] != info["input_width"]):
            raise GGUFWeightError("memory projection batch requires 1..16 width-matched vectors")
        if values.layout != torch.strided or values.requires_grad:
            raise GGUFWeightError("memory projection batch requires strided inference activations")
        batch, width = values.shape
        output_width = info["output_width"]
        use_fused = self._fused_backend is not None and info["ggml_type"] in (12, 14)
        batch_kernel = getattr(self._fused_backend, "matvec_batch", None) if use_fused else None
        use_fused_batch = callable(batch_kernel)
        # Include the complete FP32 activation/output arrays, a potential
        # contiguous input copy (whole batch or original single vector), and an
        # FP32-sized allowance for finite-check scratch. Caller-owned model
        # state and allocator overhead remain outside the provider budget.
        contiguous_elements = batch * width if use_fused_batch else width
        fixed_bytes = (4 * (batch * width + batch * output_width + contiguous_elements)
                       + 4 * max(batch * width, batch * output_width))
        bytes_per_row = (info["row_bytes"] + 4 * (batch if use_fused_batch else 1) if use_fused else
                         16 * width + info["row_bytes"] + 4)
        reserved = self._staging_reserved_bytes()
        rows = (self.workspace_bytes - reserved - fixed_bytes) // bytes_per_row
        if rows < 1:
            raise GGUFWeightError("projection batch and one row exceed decode workspace")
        vectors = values.to(dtype=torch.float32, device=self.device)
        if use_fused_batch:
            vectors = vectors.contiguous()  # Copy once, not once per weight window.
        require_finite(vectors, "nonfinite memory projection batch activation")
        spec, absolute, host, gpu = self._prepare(name)
        staged = self._stage_eligible(host, gpu, info["row_bytes"])
        if staged:
            rows = min(rows, self._staging_capacity // info["row_bytes"])
        result = torch.empty((batch, output_width), dtype=torch.float32, device=self.device)
        for begin in range(0, output_width, rows):
            count = min(rows, output_width - begin)
            packed = self._window(absolute, begin * info["row_bytes"],
                                  count * info["row_bytes"], host, gpu)
            if use_fused_batch:
                projected = batch_kernel(packed, vectors, spec.ggml_type, count, width)
                result[:, begin:begin + count] = projected
                self._counts["fused_rows"] += batch * count
                self._counts["fused_batch_windows"] += 1
                del projected
            elif use_fused:
                for index in range(batch):
                    projected = self._fused_backend.matvec(
                        packed, vectors[index], spec.ggml_type, count, width)
                    result[index, begin:begin + count] = projected
                    self._counts["fused_rows"] += count
                    del projected
            else:
                decoded = decode_packed(packed, spec.ggml_type, check_finite=False)
                matrix = decoded.reshape(count, width)
                for index in range(batch):
                    result[index, begin:begin + count] = matrix @ vectors[index]
                self._counts["decoded_elements"] += decoded.numel()
                del matrix, decoded
            transient_per_row = bytes_per_row - info["row_bytes"] if staged else bytes_per_row
            estimate = reserved + fixed_bytes + count * transient_per_row
            self._counts["peak_decode_workspace_estimate"] = max(
                self._counts["peak_decode_workspace_estimate"], estimate)
            del packed
        require_finite(result, "nonfinite memory projection batch output")
        self._counts["projections"] += batch
        self._counts["projection_batches"] += 1
        self._counts["fused_projections"] += batch * int(use_fused)
        return result

    def row(self, name, index, *, device=None):
        """Sparse embedding lookup; do not admit its whole table for one row."""
        import torch

        self._target(device)
        self.assert_source()
        info = self.reader.tensor_info(name)
        if type(index) is not int or not 0 <= index < info["output_width"]:
            raise GGUFWeightError("embedding row index outside tensor")
        if self._staging_reserved_bytes() + info["input_width"] * 32 > self.workspace_bytes:
            raise GGUFWeightError("embedding row exceeds decode workspace")
        spec, key, absolute, _ = self._info(name)
        packed = self._window(absolute, index * info["row_bytes"], info["row_bytes"],
                              self._host.get(key), self._gpu.get(key))
        result = decode_packed(packed, spec.ggml_type).clone()
        self._counts["decoded_elements"] += result.numel()
        self._counts["row_requests"] += 1
        return result

    def tensor(self, name, *, device=None):
        """Return a small vector/conv tensor with GGUF axes reversed."""
        self._target(device)
        self.assert_source()
        spec, _, _, _ = self._info(name)
        if spec.ggml_type not in (0, 1):
            raise GGUFWeightError("small tensor access supports F32/F16 only")
        if self._staging_reserved_bytes() + math.prod(spec.dims) * 32 > self.workspace_bytes:
            raise GGUFWeightError("small tensor exceeds decode workspace")
        spec, absolute, host, gpu = self._prepare(name)
        size = math.prod(spec.dims) * BLOCK_SCHEMES[spec.ggml_type][1]
        packed = self._window(absolute, 0, size, host, gpu)
        result = decode_packed(packed, spec.ggml_type).reshape(tuple(reversed(spec.dims))).clone()
        self._counts["decoded_elements"] += result.numel()
        self._counts["small_tensor_requests"] += 1
        return result

    def stats(self):
        return dict(
            self._counts,
            checkpoint_path=str(self.path), checkpoint_size_bytes=self._identity[0],
            checkpoint_mtime_ns=self._identity[1], device=str(self.device),
            host_budget_bytes=self.host_budget_bytes, gpu_budget_bytes=self.gpu_budget_bytes,
            workspace_budget_bytes=self.workspace_bytes,
            host_transfer_mode=self.host_transfer_mode,
            packed_staging_capacity_bytes=self._staging_reserved_bytes(),
            packed_staging_slot_capacity_bytes=self._staging_capacity,
            packed_staging_slot_count=(2 if self.host_transfer_mode == "pipelined_async" else 1)
                if self._staging_capacity else 0,
            packed_staging_resident_bytes=self._staging_reserved_bytes() if self._staging is not None else 0,
            host_free_reserve_bytes=self.reserve_host_free_bytes,
            host_resident_bytes=self._host_bytes, gpu_resident_bytes=self._gpu_bytes,
            pinned_host_budget_bytes=self.pinned_host_budget_bytes,
            pinned_host_resident_bytes=self._pinned_host_bytes,
            pinned_host_resident_tensors=self._pinned_host_tensors,
            pinned_host_note=self._pinning_note,
            physical_gpu_memory=dict(
                self._physical_sample or {}, available_bound_bytes=self._physical_free_bound,
                observation_age_seconds=(None if self._physical_observed_at is None else
                                         max(0., time.monotonic() - self._physical_observed_at)),
                note=self._physical_memory_note,
                policy="startup_token_and_admission_observations_not_reservations"),
            host_resident_tensors=len(self._host), gpu_resident_tensors=len(self._gpu),
            policy="fixed_admission_nonpolluting_misses", packed_weights_preserved=True,
            source_counter_is_physical_disk_io=False, closed=self._closed,
            kernel_backend=self._fused_backend.name if self._fused_backend is not None else "torch_dequant_matvec",
            kernel_variant_requested=self.kernel_variant,
            kernel_variant_active=getattr(self._fused_backend, "kernel_variant", None),
            backend_note=self._backend_note,
        )

    def _release_staging(self):
        """Drain and discard transfer storage, retaining packed caches/counters.

        This private boundary permits isolated qualification to change a
        transfer mode between completed requests in one warmed runtime.
        Change host_transfer_mode and its slot-capacity only after this returns;
        begin_token refreshes physical headroom before the next native request.
        No free-memory credit is invented for allocator-retained storage.
        """
        # Preserve the pinned source owners and packed staging storage until
        # all queued copy/kernel consumers have finished, including on error.
        if self._staging_stream is not None:
            self._staging_stream.synchronize()
        # A copy may have queued before a later submission failed. Drain it
        # even if no consumer event was published. A failed drain deliberately
        # preserves both storage and pinned source owners for error handling.
        if getattr(self, "_copy_stream", None) is not None:
            self._copy_stream.synchronize()
        self._staging = self._staging_stream = None
        self._copy_stream = None
        self._pipeline_ready = self._pipeline_consumed = None
        self._pipeline_consumed_valid = [False, False]
        self._pipeline_pending_slot = None
        self._pipeline_next_slot = 0

    def close(self):
        if self._closed:
            return
        self._release_staging()
        self._gpu.clear()
        self._host.clear()
        self._gpu_bytes = self._host_bytes = 0
        self._pinned_host_bytes = self._pinned_host_tensors = 0
        self._mapping.close()
        self._file.close()
        self._closed = True
        if self._physical_monitor is not None:
            monitor, self._physical_monitor = self._physical_monitor, None
            monitor.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
