"""Read-only global framebuffer accounting without a subprocess or pynvml.

NVML's device-wide free bytes complement CUDA's context/OS allocation view
on Windows WDDM. Values are observations, not reservations against other
processes. Importing this module performs no driver call.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import threading
import time
import uuid


class DeviceMemoryUnavailable(RuntimeError):
    """The requested GPU's global memory observation is unavailable."""


class _MemoryV1(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]


class _CudaUuid(ctypes.Structure):
    _fields_ = [("bytes", ctypes.c_ubyte * 16)]


def cuda_device_uuid(device_index, *, library=None):
    """Resolve the CUDA ordinal via the driver, without allocating a tensor."""
    if type(device_index) is not int or device_index < 0:
        raise DeviceMemoryUnavailable("invalid CUDA device index")
    if library is None:
        try:
            library = (ctypes.WinDLL("nvcuda.dll", winmode=0x800) if os.name == "nt"
                       else ctypes.CDLL("libcuda.so.1"))
        except OSError as exc:
            raise DeviceMemoryUnavailable("installed CUDA driver unavailable") from exc
    try:
        initialize = _bind(library, "cuInit", ctypes.c_int, [ctypes.c_uint])
        device_get = _bind(library, "cuDeviceGet", ctypes.c_int,
                           [ctypes.POINTER(ctypes.c_int), ctypes.c_int])
        symbol = "cuDeviceGetUuid_v2" if hasattr(library, "cuDeviceGetUuid_v2") else "cuDeviceGetUuid"
        uuid_get = _bind(library, symbol, ctypes.c_int,
                         [ctypes.POINTER(_CudaUuid), ctypes.c_int])
        status = initialize(0)
        if status:
            raise DeviceMemoryUnavailable("CUDA driver initialization failed: " + str(status))
        device, value = ctypes.c_int(), _CudaUuid()
        status = device_get(ctypes.byref(device), device_index)
        if status:
            raise DeviceMemoryUnavailable("CUDA device lookup failed: " + str(status))
        status = uuid_get(ctypes.byref(value), device)
        if status:
            raise DeviceMemoryUnavailable("CUDA UUID query failed: " + str(status))
    except AttributeError as exc:
        raise DeviceMemoryUnavailable("CUDA driver lacks UUID query") from exc
    return "GPU-" + str(uuid.UUID(bytes=bytes(value.bytes)))


def _bind(library, name, restype, argtypes):
    function = getattr(library, name)
    function.restype = restype
    function.argtypes = argtypes
    return function


def _load_nvml():
    if os.name == "nt":
        roots = [
            Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32",
            Path(os.environ.get("ProgramW6432", r"C:\Program Files")) / "NVIDIA Corporation" / "NVSMI",
        ]
        errors = []
        for directory in roots:
            candidate = directory / "nvml.dll"
            if not candidate.is_file():
                continue
            try:
                # Dependency lookup is limited to this installed DLL's folder
                # and System32. Never search the current project directory.
                return ctypes.CDLL(str(candidate), winmode=0x100 | 0x800)
            except OSError as exc:
                errors.append(str(exc))
        raise DeviceMemoryUnavailable("NVML is unavailable in documented driver locations"
                                      + (": " + errors[-1] if errors else ""))
    try:
        return ctypes.CDLL("libnvidia-ml.so.1")
    except OSError as exc:
        raise DeviceMemoryUnavailable("installed NVML library is unavailable") from exc


class NvmlDeviceMemory:
    """A cached NVML handle for one explicitly identified physical GPU.

    Use the CUDA device's UUID, not its ordinal: NVML and CUDA enumeration
    need not match. The optional library argument supports deterministic
    tests of the FFI/error contract without any driver or GPU allocation.
    """
    def __init__(self, gpu_uuid, *, library=None):
        if not isinstance(gpu_uuid, str) or not re.fullmatch(
                r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", gpu_uuid):
            raise DeviceMemoryUnavailable("an explicit full physical GPU UUID is required")
        self.uuid = "GPU-" + gpu_uuid[4:].lower()
        self._lock = threading.Lock()
        self._closed = True
        self.library = _load_nvml() if library is None else library
        try:
            self._error = _bind(self.library, "nvmlErrorString",
                                ctypes.c_char_p, [ctypes.c_int])
            self._init = _bind(self.library, "nvmlInit_v2", ctypes.c_int, [])
            self._shutdown = _bind(self.library, "nvmlShutdown", ctypes.c_int, [])
            self._get_handle = _bind(
                self.library, "nvmlDeviceGetHandleByUUID", ctypes.c_int,
                [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)])
            self._memory = _bind(
                self.library, "nvmlDeviceGetMemoryInfo", ctypes.c_int,
                [ctypes.c_void_p, ctypes.POINTER(_MemoryV1)])
            self._get_uuid = _bind(
                self.library, "nvmlDeviceGetUUID", ctypes.c_int,
                [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint])
        except AttributeError as exc:
            raise DeviceMemoryUnavailable("NVML lacks a required read-only query") from exc
        self._check(self._init(), "initialize NVML")
        self._closed = False
        try:
            self.handle = ctypes.c_void_p()
            self._check(self._get_handle(gpu_uuid.encode("ascii"), ctypes.byref(self.handle)),
                        "find UUID-matched NVML device")
            actual_uuid = ctypes.create_string_buffer(80)
            self._check(self._get_uuid(self.handle, actual_uuid, len(actual_uuid)),
                        "verify NVML UUID")
            if actual_uuid.value.decode("ascii").lower() != self.uuid.lower():
                raise DeviceMemoryUnavailable("NVML returned a different GPU UUID")
            self.driver_model = None
            if os.name == "nt" and hasattr(self.library, "nvmlDeviceGetDriverModel"):
                query = _bind(self.library, "nvmlDeviceGetDriverModel", ctypes.c_int,
                              [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint),
                               ctypes.POINTER(ctypes.c_uint)])
                current, pending = ctypes.c_uint(), ctypes.c_uint()
                if query(self.handle, ctypes.byref(current), ctypes.byref(pending)) == 0:
                    self.driver_model = {0: "WDDM", 1: "TCC"}.get(current.value, str(current.value))
        except BaseException:
            self.close()
            raise

    def _check(self, code, operation):
        if code:
            raw = self._error(code)
            message = raw.decode("utf-8", "replace") if raw else str(code)
            raise DeviceMemoryUnavailable(operation + ": " + message)

    def read(self):
        with self._lock:
            if self._closed:
                raise DeviceMemoryUnavailable("NVML memory monitor is closed")
            started = time.perf_counter()
            data = _MemoryV1()
            self._check(self._memory(self.handle, ctypes.byref(data)), "read global GPU memory")
            total, free, used = int(data.total), int(data.free), int(data.used)
            if total <= 0 or free > total or used > total or free + used > total:
                raise DeviceMemoryUnavailable("NVML returned inconsistent memory totals")
            return {"source": "nvml_device_global", "gpu_uuid": self.uuid,
                    "total_bytes": total, "free_bytes": free, "used_bytes": used,
                    "driver_model": self.driver_model,
                    "query_seconds": time.perf_counter() - started,
                    "is_reservation": False}

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._check(self._shutdown(), "release NVML monitor")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def conservative_available_bytes(cuda_free, own_reusable, nvml_free):
    """Do not count potentially paged-out allocator reserves as physical free."""
    values = (cuda_free, own_reusable, nvml_free)
    if any(type(value) is not int or value < 0 for value in values):
        raise DeviceMemoryUnavailable("invalid memory-availability observation")
    return min(cuda_free + own_reusable, nvml_free)


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Read global GPU memory without allocating CUDA tensors")
    parser.add_argument("--uuid", required=True)
    args = parser.parse_args()
    with NvmlDeviceMemory(args.uuid) as monitor:
        print(json.dumps(monitor.read(), indent=2))

