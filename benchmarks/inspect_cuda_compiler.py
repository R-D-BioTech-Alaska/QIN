"""Read installed compiler capabilities without allocating CUDA tensors."""
from __future__ import annotations

import ctypes
import importlib.util
import json
import os
from pathlib import Path
import shutil


def main():
    result = {"schema": "qin.cuda_compiler_capabilities.v1", "cuda_tensors_allocated": False,
              "model_files_opened": False, "packages": {}, "executables": {}, "torch_libraries": {}}
    for name in ("torch", "cupy", "numba", "triton", "cuda", "nvidia"):
        try:
            spec = importlib.util.find_spec(name)
            result["packages"][name] = {"available": spec is not None,
                                         "origin": spec.origin if spec is not None else None}
        except (ModuleNotFoundError, ValueError) as exc:
            result["packages"][name] = {"available": False, "error": str(exc)}
    for executable in ("nvcc", "cl", "ninja", "cmake"):
        result["executables"][executable] = shutil.which(executable)
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        result["cuda_path"] = cuda_path
        result["cuda_path_nvcc_present"] = (Path(cuda_path) / "bin" / "nvcc.exe").is_file()
    origin = result["packages"].get("torch", {}).get("origin")
    if origin:
        directory = Path(origin).parent / "lib"
        for pattern in ("*nvrtc*.dll", "*cudart*.dll", "*nvJitLink*.dll", "*torch_cuda*.dll"):
            result["torch_libraries"][pattern] = [str(path) for path in directory.glob(pattern)]
        nvrtc = sorted(path for path in directory.glob("nvrtc64*.dll") if "builtins" not in path.name.lower())
        if nvrtc:
            try:
                with os.add_dll_directory(str(directory)):
                    library = ctypes.CDLL(str(nvrtc[0]))
                    major, minor = ctypes.c_int(), ctypes.c_int()
                    function = library.nvrtcVersion
                    function.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
                    function.restype = ctypes.c_int
                    status = function(ctypes.byref(major), ctypes.byref(minor))
                    result["nvrtc"] = {"path": str(nvrtc[0]), "version_status": status,
                                       "version": [major.value, minor.value]}
                    count = ctypes.c_int()
                    get_count = library.nvrtcGetNumSupportedArchs
                    get_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
                    get_count.restype = ctypes.c_int
                    count_status = get_count(ctypes.byref(count))
                    if count_status == 0 and 0 < count.value < 100:
                        values = (ctypes.c_int * count.value)()
                        get_archs = library.nvrtcGetSupportedArchs
                        get_archs.argtypes = [ctypes.POINTER(ctypes.c_int)]
                        get_archs.restype = ctypes.c_int
                        arch_status = get_archs(values)
                        result["nvrtc"]["supported_arch_status"] = arch_status
                        result["nvrtc"]["supported_archs"] = list(values) if arch_status == 0 else None
            except (OSError, AttributeError) as exc:
                result["nvrtc"] = {"error": str(exc)}
    if os.name == "nt":
        try:
            driver = ctypes.WinDLL("nvcuda.dll")
            version = ctypes.c_int()
            function = driver.cuDriverGetVersion
            function.argtypes = [ctypes.POINTER(ctypes.c_int)]
            function.restype = ctypes.c_int
            result["cuda_driver"] = {"version_status": function(ctypes.byref(version)),
                                      "version": version.value}
        except OSError as exc:
            result["cuda_driver"] = {"error": str(exc)}
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
