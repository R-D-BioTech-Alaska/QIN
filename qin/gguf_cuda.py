"""Original QIN fused packed Q4_K/Q6_K CUDA matrix-vector kernels.

NVRTC compiles the small self-contained source at runtime; no CUDA toolkit,
nvcc, host compiler, CuPy, or decoded weight matrix is required. PyTorch owns
all tensors and the execution stream. Importing this module does not load a
CUDA library or create a GPU context. The provider can retain its torch path
when ``get_fused_backend`` raises ``CUDABackendUnavailable``.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading


class CUDABackendUnavailable(RuntimeError):
    """Optional CUDA compiler/driver/device is not available on this host."""


class CUDAKernelError(RuntimeError):
    """Compilation, module loading, or launch failed; do not mask as fallback."""


_BLOCK_BYTES = {12: 144, 14: 210}
_THREADS = 256
_MAX_BATCH = 16
_MAX_PTX_BYTES = 16 * 1024 * 1024
_MAX_CACHE_VARIANTS = 4
_KERNEL_VARIANTS = ("legacy", "streamlined")
_BACKENDS = {}
_BACKEND_LOCK = threading.Lock()

# The byte addresses follow GGUF Q4_K/Q6_K, independently implemented here.
# Half decoding uses bit operations so the compiler needs no CUDA headers.
CUDA_SOURCE = r'''
__device__ __forceinline__ float qin_half(const unsigned char *p) {
    const unsigned int h = (unsigned int)p[0] | ((unsigned int)p[1] << 8);
    const unsigned int sign = (h & 0x8000u) << 16;
    unsigned int exponent = (h >> 10) & 31u;
    unsigned int mantissa = h & 1023u;
    unsigned int bits;
    if (exponent == 0u) {
        if (mantissa == 0u) {
            bits = sign;
        } else {
            exponent = 113u;
            while ((mantissa & 1024u) == 0u) {
                mantissa <<= 1;
                --exponent;
            }
            bits = sign | (exponent << 23) | ((mantissa & 1023u) << 13);
        }
    } else if (exponent == 31u) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    return __uint_as_float(bits);
}

__device__ __forceinline__ float qin_q4(const unsigned char *b, int j) {
    const int segment = j >> 5;
    const int offset = j & 31;
    const unsigned char *sc = b + 4;
    unsigned int scale, minimum;
    if (segment < 4) {
        scale = sc[segment] & 63u;
        minimum = sc[segment + 4] & 63u;
    } else {
        scale = (sc[segment + 4] & 15u) | ((sc[segment - 4] >> 6) << 4);
        minimum = (sc[segment + 4] >> 4) | ((sc[segment] >> 6) << 4);
    }
    const unsigned int packed = b[16 + (segment >> 1) * 32 + offset];
    const unsigned int q = (segment & 1) ? packed >> 4 : packed & 15u;
    const float scaled = (qin_half(b) * (float)scale) * (float)q;
    const float shift = qin_half(b + 2) * (float)minimum;
    return scaled - shift;
}

__device__ __forceinline__ float qin_q6(const unsigned char *b, int j) {
    const int half = j >> 7;
    const int segment = (j & 127) >> 5;
    const int offset = j & 31;
    const unsigned int low = b[half * 64 + (segment & 1) * 32 + offset];
    const unsigned int high = b[128 + half * 32 + offset];
    const unsigned int nibble = segment < 2 ? low & 15u : low >> 4;
    const int q = (int)(nibble | (((high >> (2 * segment)) & 3u) << 4)) - 32;
    const int raw_scale = (int)b[192 + half * 8 + segment * 2 + (offset >> 4)];
    const int scale = raw_scale < 128 ? raw_scale : raw_scale - 256;
    return (qin_half(b + 208) * (float)scale) * (float)q;
}

template<int Type>
__device__ __forceinline__ void qin_row(
        const unsigned char *packed, const float *x, float *out,
        int width, int rows) {
    const int row = (int)blockIdx.x;
    if (row >= rows) return;
    const int tid = (int)threadIdx.x;
    const int stride = Type == 12 ? 144 : 210;
    const unsigned long long row_bytes = (unsigned long long)(width >> 8) * stride;
    const unsigned char *base = packed + (unsigned long long)row * row_bytes;
    float sum = 0.0f;
    for (int column = tid; column < width; column += 256) {
        const unsigned char *block = base + (unsigned long long)(column >> 8) * stride;
        const float w = Type == 12 ? qin_q4(block, column & 255) : qin_q6(block, column & 255);
        sum = sum + w * x[column];
    }
    __shared__ float partial[256];
    partial[tid] = sum;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) partial[tid] = partial[tid] + partial[tid + step];
        __syncthreads();
    }
    if (tid == 0) out[row] = partial[0];
}

extern "C" __global__ void qin_q4k_matvec(
        const unsigned char *packed, const float *x, float *out, int width, int rows) {
    qin_row<12>(packed, x, out, width, rows);
}
extern "C" __global__ void qin_q6k_matvec(
        const unsigned char *packed, const float *x, float *out, int width, int rows) {
    qin_row<14>(packed, x, out, width, rows);
}
'''
CUDA_SOURCE += r'''// Bounded multi-vector entry points. The original row reduction is unchanged.
extern "C" __global__ void qin_q4k_matvec_batch(
        const unsigned char *packed, const float *x, float *out,
        int width, int rows, int batches) {
    const unsigned long long item = (unsigned long long)blockIdx.y;
    if (item >= (unsigned long long)batches) return;
    qin_row<12>(packed, x + item * (unsigned long long)width,
                out + item * (unsigned long long)rows, width, rows);
}
extern "C" __global__ void qin_q6k_matvec_batch(
        const unsigned char *packed, const float *x, float *out,
        int width, int rows, int batches) {
    const unsigned long long item = (unsigned long long)blockIdx.y;
    if (item >= (unsigned long long)batches) return;
    qin_row<14>(packed, x + item * (unsigned long long)width,
                out + item * (unsigned long long)rows, width, rows);
}
'''
STREAMLINED_CUDA_SOURCE = CUDA_SOURCE + r'''// Opt-in streamlined kernels; the original entry points above are preserved.
// Keep exceptional half bit patterns on the existing software path. Every
// finite binary16 value is exactly representable in binary32; no .ftz or
// rounding modifier is used here.
__device__ __forceinline__ float qin_half_streamlined(const unsigned char *p) {
    const unsigned short h = (unsigned short)((unsigned int)p[0] | ((unsigned int)p[1] << 8));
    if ((h & 0x7c00u) == 0x7c00u) return qin_half(p);
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(h));
    return value;
}

__device__ __forceinline__ float qin_q4_streamlined(const unsigned char *b, int j) {
    const int segment = j >> 5;
    const int offset = j & 31;
    const unsigned char *sc = b + 4;
    unsigned int scale, minimum;
    if (segment < 4) {
        scale = sc[segment] & 63u;
        minimum = sc[segment + 4] & 63u;
    } else {
        scale = (sc[segment + 4] & 15u) | ((sc[segment - 4] >> 6) << 4);
        minimum = (sc[segment + 4] >> 4) | ((sc[segment] >> 6) << 4);
    }
    const unsigned int packed = b[16 + (segment >> 1) * 32 + offset];
    const unsigned int q = (segment & 1) ? packed >> 4 : packed & 15u;
    const float scaled = (qin_half_streamlined(b) * (float)scale) * (float)q;
    const float shift = qin_half_streamlined(b + 2) * (float)minimum;
    return scaled - shift;
}

__device__ __forceinline__ float qin_q6_streamlined(const unsigned char *b, int j) {
    const int half = j >> 7;
    const int segment = (j & 127) >> 5;
    const int offset = j & 31;
    const unsigned int low = b[half * 64 + (segment & 1) * 32 + offset];
    const unsigned int high = b[128 + half * 32 + offset];
    const unsigned int nibble = segment < 2 ? low & 15u : low >> 4;
    const int q = (int)(nibble | (((high >> (2 * segment)) & 3u) << 4)) - 32;
    const int raw_scale = (int)b[192 + half * 8 + segment * 2 + (offset >> 4)];
    const int scale = raw_scale < 128 ? raw_scale : raw_scale - 256;
    return (qin_half_streamlined(b + 208) * (float)scale) * (float)q;
}

template<int Type>
__device__ __forceinline__ void qin_row_streamlined(
        const unsigned char *packed, const float *x, float *out,
        int width, int rows) {
    const int row = (int)blockIdx.x;
    if (row >= rows) return;
    const int tid = (int)threadIdx.x;
    const int stride = Type == 12 ? 144 : 210;
    const unsigned long long row_bytes = (unsigned long long)(width >> 8) * stride;
    const unsigned char *base = packed + (unsigned long long)row * row_bytes;
    float sum = 0.0f;
    for (int column = tid; column < width; column += 256) {
        const unsigned char *block = base + (unsigned long long)(column >> 8) * stride;
        const float w = Type == 12 ? qin_q4_streamlined(block, column & 255)
                                   : qin_q6_streamlined(block, column & 255);
        sum = sum + w * x[column];
    }
    __shared__ float partial[256];
    partial[tid] = sum;
    __syncthreads();
    // Preserve exactly the old 128,64,32,16,8,4,2,1 reduction tree. Only
    // transport within the final warp changes from shared memory to shuffle.
    if (tid < 128) partial[tid] = partial[tid] + partial[tid + 128];
    __syncthreads();
    if (tid < 64) partial[tid] = partial[tid] + partial[tid + 64];
    __syncthreads();
    if (tid < 32) {
        sum = partial[tid] + partial[tid + 32];
        for (int step = 16; step > 0; step >>= 1) {
            const float other = __shfl_down_sync(0xffffffffu, sum, step);
            // Inactive upper lanes retain their value, as in the original
            // shared-memory tree; all 32 lanes execute every shuffle.
            if (tid < step) sum = sum + other;
        }
        if (tid == 0) out[row] = sum;
    }
}

extern "C" __global__ void qin_q4k_matvec_streamlined(
        const unsigned char *packed, const float *x, float *out, int width, int rows) {
    qin_row_streamlined<12>(packed, x, out, width, rows);
}
extern "C" __global__ void qin_q6k_matvec_streamlined(
        const unsigned char *packed, const float *x, float *out, int width, int rows) {
    qin_row_streamlined<14>(packed, x, out, width, rows);
}
extern "C" __global__ void qin_q4k_matvec_batch_streamlined(
        const unsigned char *packed, const float *x, float *out,
        int width, int rows, int batches) {
    const unsigned long long item = (unsigned long long)blockIdx.y;
    if (item >= (unsigned long long)batches) return;
    qin_row_streamlined<12>(packed, x + item * (unsigned long long)width,
                           out + item * (unsigned long long)rows, width, rows);
}
extern "C" __global__ void qin_q6k_matvec_batch_streamlined(
        const unsigned char *packed, const float *x, float *out,
        int width, int rows, int batches) {
    const unsigned long long item = (unsigned long long)blockIdx.y;
    if (item >= (unsigned long long)batches) return;
    qin_row_streamlined<14>(packed, x + item * (unsigned long long)width,
                           out + item * (unsigned long long)rows, width, rows);
}
'''
_SOURCE_SHA256 = hashlib.sha256(CUDA_SOURCE.encode("utf-8")).hexdigest()
_STREAMLINED_SOURCE_SHA256 = hashlib.sha256(STREAMLINED_CUDA_SOURCE.encode("utf-8")).hexdigest()


def _source_variant(kernel_variant):
    if kernel_variant == "legacy":
        return CUDA_SOURCE, _SOURCE_SHA256
    if kernel_variant == "streamlined":
        return STREAMLINED_CUDA_SOURCE, _STREAMLINED_SOURCE_SHA256
    raise ValueError("unknown packed CUDA kernel variant")


def _bind(library, name, restype, argtypes):
    try:
        function = getattr(library, name)
    except AttributeError as exc:
        raise CUDABackendUnavailable("CUDA library lacks " + name) from exc
    function.restype = restype
    function.argtypes = argtypes
    return function


def _library_directories():
    """Inspect only installed package locations, not drives or user files."""
    result = []
    spec = importlib.util.find_spec("torch")
    if spec is not None and spec.origin:
        package = Path(spec.origin).parent
        result.extend([package / "lib", package.parent / "nvidia" / "cuda_nvrtc" / "lib"])
    # The official NVRTC wheel also supports CPU-only compilation without
    # installing/importing PyTorch or creating a CUDA context.
    try:
        nvrtc = importlib.util.find_spec("nvidia.cuda_nvrtc")
    except (ModuleNotFoundError, ValueError):
        nvrtc = None
    if nvrtc is not None:
        if nvrtc.origin:
            result.append(Path(nvrtc.origin).parent / "lib")
        elif nvrtc.submodule_search_locations:
            result.extend(Path(path) / "lib" for path in nvrtc.submodule_search_locations)
    return [path for path in result if path.is_dir()]


class NVRTCCompiler:
    """Compile PTX on the CPU without initializing the CUDA driver/device."""

    def __init__(self):
        if sys.platform not in ("win32", "linux"):
            raise CUDABackendUnavailable("NVRTC backend supports Windows and Linux")
        self._dll_directories = []
        directories = _library_directories()
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            for directory in directories:
                self._dll_directories.append(os.add_dll_directory(str(directory)))
        candidates = []
        for directory in directories:
            candidates.extend(sorted(directory.glob("nvrtc64*.dll" if os.name == "nt" else "libnvrtc.so*")))
        located = ctypes.util.find_library("nvrtc")
        if located:
            candidates.append(located)
        errors = []
        self.library = None
        for candidate in candidates:
            try:
                self.library = ctypes.CDLL(str(candidate))
                self.path = str(candidate)
                break
            except OSError as exc:
                errors.append(str(exc))
        if self.library is None:
            detail = errors[-1] if errors else "NVRTC was not found in installed CUDA/PyTorch libraries"
            raise CUDABackendUnavailable(detail)
        lib = self.library
        pvoid = ctypes.POINTER(ctypes.c_void_p)
        pchar = ctypes.POINTER(ctypes.c_char_p)
        self._error_string = _bind(lib, "nvrtcGetErrorString", ctypes.c_char_p, [ctypes.c_int])
        version = _bind(lib, "nvrtcVersion", ctypes.c_int,
                        [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)])
        major, minor = ctypes.c_int(), ctypes.c_int()
        self._check(version(ctypes.byref(major), ctypes.byref(minor)), "query NVRTC version")
        self.version = (major.value, minor.value)
        self._builtins = None
        if os.name == "nt":
            # NVRTC uses its own LoadLibrary lookup for builtins. Some wheels
            # do not apply Python's AddDllDirectory list to that nested lookup.
            # An absolute preload makes the installed matching DLL available
            # by basename without changing PATH or copying any library.
            name = "nvrtc-builtins64_" + str(major.value) + str(minor.value) + ".dll"
            for directory in [Path(self.path).parent, *directories]:
                candidate = directory / name
                if candidate.is_file():
                    try:
                        self._builtins = ctypes.CDLL(str(candidate))
                    except OSError as exc:
                        raise CUDABackendUnavailable("NVRTC builtins DLL could not load: " + str(exc)) from exc
                    break
        self._create = _bind(lib, "nvrtcCreateProgram", ctypes.c_int,
            [pvoid, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, pchar, pchar])
        self._compile = _bind(lib, "nvrtcCompileProgram", ctypes.c_int,
            [ctypes.c_void_p, ctypes.c_int, pchar])
        self._ptx_size = _bind(lib, "nvrtcGetPTXSize", ctypes.c_int,
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)])
        self._ptx = _bind(lib, "nvrtcGetPTX", ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p])
        self._log_size = _bind(lib, "nvrtcGetProgramLogSize", ctypes.c_int,
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)])
        self._log = _bind(lib, "nvrtcGetProgramLog", ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p])
        self._destroy = _bind(lib, "nvrtcDestroyProgram", ctypes.c_int, [pvoid])
        self.supported_architectures = None
        if hasattr(lib, "nvrtcGetNumSupportedArchs") and hasattr(lib, "nvrtcGetSupportedArchs"):
            count = ctypes.c_int()
            get_count = _bind(lib, "nvrtcGetNumSupportedArchs", ctypes.c_int, [ctypes.POINTER(ctypes.c_int)])
            get_values = _bind(lib, "nvrtcGetSupportedArchs", ctypes.c_int, [ctypes.POINTER(ctypes.c_int)])
            self._check(get_count(ctypes.byref(count)), "query NVRTC architectures")
            if not 0 < count.value <= 128:
                raise CUDAKernelError("invalid NVRTC supported architecture count")
            values = (ctypes.c_int * count.value)()
            self._check(get_values(values), "read NVRTC architectures")
            self.supported_architectures = tuple(values)

    def _check(self, result, operation):
        if result:
            raw = self._error_string(result)
            name = raw.decode("utf-8", "replace") if raw else str(result)
            raise CUDAKernelError(operation + ": " + name)

    def target_architecture(self, actual):
        if type(actual) is not int or actual < 50:
            raise CUDABackendUnavailable("CUDA compute capability below 5.0 is unsupported")
        if self.supported_architectures:
            candidates = [arch for arch in self.supported_architectures if arch <= actual]
            if not candidates:
                raise CUDABackendUnavailable("NVRTC has no PTX target compatible with this GPU")
            return max(candidates)
        return actual

    def compile_ptx(self, architecture, *, kernel_variant="legacy"):
        source, source_sha256 = _source_variant(kernel_variant)
        target = self.target_architecture(architecture)
        options = ["--std=c++11", "--gpu-architecture=compute_" + str(target), "--fmad=false"]
        program = ctypes.c_void_p()
        self._check(self._create(ctypes.byref(program), source.encode(), b"qin_gguf_matvec.cu", 0, None, None),
                    "create NVRTC program")
        try:
            args = (ctypes.c_char_p * len(options))(*(option.encode() for option in options))
            status = self._compile(program, len(options), args)
            log_size = ctypes.c_size_t()
            self._check(self._log_size(program, ctypes.byref(log_size)), "query NVRTC log")
            log = ""
            if 1 < log_size.value <= 1024 * 1024:
                buffer = ctypes.create_string_buffer(log_size.value)
                self._check(self._log(program, buffer), "read NVRTC log")
                log = buffer.value.decode("utf-8", "replace")
            if status:
                if "failed to open nvrtc-builtins" in log:
                    raise CUDABackendUnavailable("NVRTC builtins library is unavailable: " + log)
                raise CUDAKernelError("QIN CUDA compilation failed: " + log)
            size = ctypes.c_size_t()
            self._check(self._ptx_size(program, ctypes.byref(size)), "query PTX size")
            if not 0 < size.value <= _MAX_PTX_BYTES:
                raise CUDAKernelError("compiled PTX exceeds QIN size bounds")
            buffer = ctypes.create_string_buffer(size.value)
            self._check(self._ptx(program, buffer), "read compiled PTX")
            return buffer.raw, {"nvrtc_version": list(self.version), "target_architecture": target,
                                "options": options, "source_sha256": source_sha256,
                                "compile_log": log}
        finally:
            self._destroy(ctypes.byref(program))


def _cached_ptx(compiler, architecture, *, kernel_variant="legacy"):
    _, source_sha256 = _source_variant(kernel_variant)
    target = compiler.target_architecture(architecture)
    identity = {"source_sha256": source_sha256, "nvrtc_version": list(compiler.version),
                "target_architecture": target, "fmad": False, "standard": "c++11"}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
    directory = Path(__file__).resolve().parents[1] / "runtime" / "cuda"
    path = directory / ("qin_qk_" + key + ".ptx")
    manifest = path.with_suffix(".json")
    try:
        if path.is_file() and manifest.is_file() and 0 < path.stat().st_size <= _MAX_PTX_BYTES:
            if manifest.stat().st_size <= 65536:
                metadata = json.loads(manifest.read_text(encoding="utf-8"))
                ptx = path.read_bytes()
                if (metadata.get("identity") == identity
                        and metadata.get("ptx_sha256") == hashlib.sha256(ptx).hexdigest()):
                    return ptx, {**metadata["compile"], "ptx_cache_hit": True}
    except (OSError, ValueError, KeyError):
        pass
    ptx, info = (compiler.compile_ptx(architecture) if kernel_variant == "legacy" else
                 compiler.compile_ptx(architecture, kernel_variant=kernel_variant))
    metadata = {"identity": identity, "ptx_sha256": hashlib.sha256(ptx).hexdigest(), "compile": info}
    try:
        directory.mkdir(parents=True, exist_ok=True)
        # Refuse additional variants rather than deleting any existing file.
        if path.exists() or len(list(directory.glob("qin_qk_*.ptx"))) < _MAX_CACHE_VARIANTS:
            temporary = path.with_suffix(".ptx.tmp")
            temporary.write_bytes(ptx)
            os.replace(temporary, path)
            temporary = manifest.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            os.replace(temporary, manifest)
    except OSError:
        # Read-only installations may still compile once per process.
        pass
    return ptx, {**info, "ptx_cache_hit": False}


class _Driver:
    def __init__(self):
        try:
            self.library = (ctypes.WinDLL("nvcuda.dll") if os.name == "nt"
                            else ctypes.CDLL("libcuda.so.1"))
        except (OSError, AttributeError) as exc:
            raise CUDABackendUnavailable("CUDA driver library unavailable") from exc
        lib = self.library
        pvoid = ctypes.POINTER(ctypes.c_void_p)
        self._error_name = _bind(lib, "cuGetErrorName", ctypes.c_int,
                                [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)])
        self._error_text = _bind(lib, "cuGetErrorString", ctypes.c_int,
                                [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)])
        self.init = _bind(lib, "cuInit", ctypes.c_int, [ctypes.c_uint])
        self.context = _bind(lib, "cuCtxGetCurrent", ctypes.c_int, [pvoid])
        self.module_load = _bind(lib, "cuModuleLoadData", ctypes.c_int, [pvoid, ctypes.c_void_p])
        self.function = _bind(lib, "cuModuleGetFunction", ctypes.c_int,
                              [pvoid, ctypes.c_void_p, ctypes.c_char_p])
        self.launch = _bind(lib, "cuLaunchKernel", ctypes.c_int,
            [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
             ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
             ctypes.c_void_p, pvoid, pvoid])

    def check(self, status, operation):
        if status:
            name, description = ctypes.c_char_p(), ctypes.c_char_p()
            self._error_name(status, ctypes.byref(name))
            self._error_text(status, ctypes.byref(description))
            detail = ": ".join(value.value.decode("utf-8", "replace") for value in (name, description) if value.value)
            raise CUDAKernelError(operation + ": " + (detail or str(status)))


def _validate_layout(packed, x, ggml_type, rows, width):
    import torch
    if ggml_type not in _BLOCK_BYTES or type(ggml_type) is not int:
        raise ValueError("fused CUDA matvec supports only Q4_K (12) and Q6_K (14)")
    if (type(rows) is not int or not 1 <= rows <= 0x7fffffff
            or type(width) is not int or not 256 <= width <= (1 << 30) or width % 256):
        raise ValueError("fused CUDA matrix dimensions must be positive and quant-block aligned")
    if not isinstance(packed, torch.Tensor) or not isinstance(x, torch.Tensor):
        raise ValueError("fused CUDA inputs must be torch tensors")
    if packed.dtype != torch.uint8 or not packed.is_contiguous():
        raise ValueError("packed weights must be a contiguous uint8 tensor")
    if packed.numel() != rows * (width // 256) * _BLOCK_BYTES[ggml_type]:
        raise ValueError("packed tensor byte count does not match matrix dimensions")
    if x.dtype != torch.float32 or x.ndim != 1 or x.numel() != width:
        raise ValueError("fused CUDA activation must be a width-matched FP32 vector")
    if x.requires_grad:
        raise ValueError("fused CUDA matvec is an inference-only primitive")
    if packed.device.type != "cuda" or x.device != packed.device:
        raise ValueError("packed weights and activations must share one CUDA device")


def _validate_batch_layout(packed, inputs, ggml_type, rows, width):
    import torch

    if not isinstance(inputs, torch.Tensor) or inputs.layout != torch.strided:
        raise ValueError("fused CUDA batch inputs must be strided torch tensors")
    if (inputs.dtype != torch.float32 or inputs.ndim != 2
            or not 1 <= inputs.shape[0] <= _MAX_BATCH or inputs.shape[1] != width):
        raise ValueError("fused CUDA batch requires 1..16 width-matched FP32 vectors")
    if inputs.requires_grad:
        raise ValueError("fused CUDA batch matvec is an inference-only primitive")
    _validate_layout(packed, inputs[0], ggml_type, rows, width)


class _NVRTCBackend:
    name = "qin_nvrtc_packed_q4k_q6k_fp32"

    def __init__(self, device, *, kernel_variant="legacy"):
        import torch
        if kernel_variant not in _KERNEL_VARIANTS:
            raise ValueError("unknown packed CUDA kernel variant")
        self.kernel_variant = kernel_variant
        if kernel_variant != "legacy":
            self.name = type(self).name + "_" + kernel_variant
        suffix = b"" if kernel_variant == "legacy" else b"_streamlined"
        self.device = device
        self.compiler = NVRTCCompiler()
        major, minor = torch.cuda.get_device_capability(device)
        ptx, self.compile_info = _cached_ptx(self.compiler, major * 10 + minor,
                                          kernel_variant=kernel_variant)
        self.driver = _Driver()
        self.driver.check(self.driver.init(0), "initialize CUDA driver")
        with torch.cuda.device(device):
            # Establish PyTorch's primary context; no inference kernel is run.
            sentinel = torch.empty(1, dtype=torch.uint8, device=device)
            self.context = ctypes.c_void_p()
            self.driver.check(self.driver.context(ctypes.byref(self.context)), "read PyTorch CUDA context")
            if not self.context.value:
                raise CUDAKernelError("PyTorch has no current CUDA context")
            self.module = ctypes.c_void_p()
            buffer = ctypes.create_string_buffer(ptx)
            self.driver.check(self.driver.module_load(ctypes.byref(self.module), buffer), "load QIN PTX module")
            self.functions = {}
            for kind, symbol in ((12, b"qin_q4k_matvec" + suffix), (14, b"qin_q6k_matvec" + suffix)):
                function = ctypes.c_void_p()
                self.driver.check(self.driver.function(ctypes.byref(function), self.module, symbol),
                                  "resolve QIN CUDA function")
                self.functions[kind] = function
            self.batch_functions = {}
            for kind, symbol in ((12, b"qin_q4k_matvec_batch" + suffix), (14, b"qin_q6k_matvec_batch" + suffix)):
                function = ctypes.c_void_p()
                self.driver.check(self.driver.function(ctypes.byref(function), self.module, symbol),
                                  "resolve QIN CUDA batch function")
                self.batch_functions[kind] = function
            del sentinel
        # Modules intentionally live in the process-wide backend cache. Do not
        # unload while PyTorch-stream launches may still be in flight.

    def matvec(self, packed, x, ggml_type, rows, width):
        import torch
        _validate_layout(packed, x, ggml_type, rows, width)
        if packed.device != self.device:
            raise ValueError("fused backend belongs to a different CUDA device")
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            vector = x.contiguous()
            output = torch.empty(rows, dtype=torch.float32, device=self.device)
            current = ctypes.c_void_p()
            self.driver.check(self.driver.context(ctypes.byref(current)), "check CUDA context")
            if current.value != self.context.value:
                raise CUDAKernelError("current CUDA context differs from the QIN module context")
            values = (ctypes.c_void_p(packed.data_ptr()), ctypes.c_void_p(vector.data_ptr()),
                      ctypes.c_void_p(output.data_ptr()), ctypes.c_int(width), ctypes.c_int(rows))
            parameters = (ctypes.c_void_p * len(values))(
                *(ctypes.cast(ctypes.byref(value), ctypes.c_void_p) for value in values))
            # Register external asynchronous use before submitting the kernel.
            packed.record_stream(stream)
            vector.record_stream(stream)
            output.record_stream(stream)
            self.driver.check(self.driver.launch(self.functions[ggml_type], rows, 1, 1,
                _THREADS, 1, 1, 0, ctypes.c_void_p(stream.cuda_stream), parameters, None),
                "launch fused QIN packed matvec")
            # Stream ordering follows ordinary PyTorch custom-op semantics.
            return output


    def matvec_batch(self, packed, inputs, ggml_type, rows, width):
        """Use one (output rows, input vectors) grid with the original reduction."""
        import torch

        _validate_batch_layout(packed, inputs, ggml_type, rows, width)
        if packed.device != self.device:
            raise ValueError("fused backend belongs to a different CUDA device")
        batch = inputs.shape[0]
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            vectors = inputs.contiguous()
            output = torch.empty((batch, rows), dtype=torch.float32, device=self.device)
            current = ctypes.c_void_p()
            self.driver.check(self.driver.context(ctypes.byref(current)), "check CUDA context")
            if current.value != self.context.value:
                raise CUDAKernelError("current CUDA context differs from the QIN module context")
            values = (ctypes.c_void_p(packed.data_ptr()), ctypes.c_void_p(vectors.data_ptr()),
                      ctypes.c_void_p(output.data_ptr()), ctypes.c_int(width),
                      ctypes.c_int(rows), ctypes.c_int(batch))
            parameters = (ctypes.c_void_p * len(values))(
                *(ctypes.cast(ctypes.byref(value), ctypes.c_void_p) for value in values))
            packed.record_stream(stream)
            vectors.record_stream(stream)
            output.record_stream(stream)
            self.driver.check(self.driver.launch(self.batch_functions[ggml_type], rows, batch, 1,
                _THREADS, 1, 1, 0, ctypes.c_void_p(stream.cuda_stream), parameters, None),
                "launch fused QIN packed batch matvec")
            return output


def get_fused_backend(device="cuda", *, kernel_variant="legacy"):
    """Return a process-cached optional backend; never mutate torch fallback."""
    if kernel_variant not in _KERNEL_VARIANTS:
        raise ValueError("unknown packed CUDA kernel variant")
    try:
        import torch
    except ImportError as exc:
        raise CUDABackendUnavailable("PyTorch is unavailable") from exc
    target = torch.device(device)
    if target.type != "cuda":
        raise CUDABackendUnavailable("packed CUDA backend requires a CUDA device")
    if not torch.cuda.is_available():
        raise CUDABackendUnavailable("CUDA is unavailable in this PyTorch environment")
    index = target.index if target.index is not None else torch.cuda.current_device()
    if not 0 <= index < torch.cuda.device_count():
        raise CUDABackendUnavailable("requested CUDA device does not exist")
    target = torch.device("cuda", index)
    key = index if kernel_variant == "legacy" else (index, kernel_variant)
    with _BACKEND_LOCK:
        if key not in _BACKENDS:
            _BACKENDS[key] = _NVRTCBackend(target, kernel_variant=kernel_variant)
        return _BACKENDS[key]


def fused_matvec(packed, x, width, rowcount, ggml_type):
    """Return FP32 output directly from packed CUDA bytes on torch's stream."""
    _validate_layout(packed, x, ggml_type, rowcount, width)
    return get_fused_backend(packed.device).matvec(packed, x, ggml_type, rowcount, width)


def fused_matvec_batch(packed, inputs, width, rowcount, ggml_type):
    """Return [1..16, rowcount] FP32 values from one shared packed weight window."""
    _validate_batch_layout(packed, inputs, ggml_type, rowcount, width)
    return get_fused_backend(packed.device).matvec_batch(packed, inputs, ggml_type, rowcount, width)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Compile QIN packed kernels without using a GPU")
    parser.add_argument("--compile-only", action="store_true", required=True)
    parser.add_argument("--architecture", type=int, default=89)
    parser.add_argument("--kernel-variant", choices=_KERNEL_VARIANTS, default="legacy")
    args = parser.parse_args()
    compiler = NVRTCCompiler()
    ptx, details = _cached_ptx(compiler, args.architecture, kernel_variant=args.kernel_variant)
    print(json.dumps({**details, "ptx_bytes": len(ptx), "ptx_sha256": hashlib.sha256(ptx).hexdigest(),
                      "kernel_variant": args.kernel_variant,
                      "gpu_context_created": False, "gpu_kernel_launched": False}, indent=2))
