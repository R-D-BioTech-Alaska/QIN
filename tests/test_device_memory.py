"""FFI contract tests; these do not load NVML or allocate GPU memory."""
import ctypes
import importlib.util
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / "qin" / "device_memory.py"
spec = importlib.util.spec_from_file_location("qin_device_memory_candidate", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

GPU_UUID = "GPU-1b70f6a8-a9c7-bfab-84aa-316640513d45"


class Function:
    def __init__(self, callback):
        self.callback = callback

    def __call__(self, *args):
        return self.callback(*args)


class FakeNvml:
    def __init__(self):
        self.initialized = self.shutdowns = self.reads = 0
        self.total = 16376 << 20
        self.used = 8453 << 20
        self.free = self.total - self.used
        self.memory_status = 0
        self.actual_uuid = GPU_UUID
        self.nvmlErrorString = Function(lambda status: b"controlled NVML error")
        self.nvmlInit_v2 = Function(self.init)
        self.nvmlShutdown = Function(self.shutdown)
        self.nvmlDeviceGetHandleByUUID = Function(self.handle)
        self.nvmlDeviceGetUUID = Function(self.uuid)
        self.nvmlDeviceGetMemoryInfo = Function(self.memory)

    def init(self):
        self.initialized += 1
        return 0

    def shutdown(self):
        self.shutdowns += 1
        return 0

    def handle(self, requested, output):
        if requested.decode("ascii").lower() != GPU_UUID.lower():
            return 6
        ctypes.cast(output, ctypes.POINTER(ctypes.c_void_p)).contents.value = 123
        return 0

    def uuid(self, handle, output, size):
        ctypes.memmove(output, self.actual_uuid.encode() + b"\0", len(self.actual_uuid) + 1)
        return 0

    def memory(self, handle, output):
        self.reads += 1
        if self.memory_status:
            return self.memory_status
        data = ctypes.cast(output, ctypes.POINTER(module._MemoryV1)).contents
        data.total, data.free, data.used = self.total, self.free, self.used
        return 0


class DeviceMemoryContract(unittest.TestCase):
    def test_cuda_ordinal_is_resolved_to_uuid_before_nvml_lookup(self):
        class FakeCuda:
            def __init__(self):
                self.ordinals = []
                self.cuInit = Function(lambda flags: 0)
                self.cuDeviceGet = Function(self.device)
                self.cuDeviceGetUuid_v2 = Function(self.uuid)

            def device(self, output, ordinal):
                self.ordinals.append(ordinal)
                ctypes.cast(output, ctypes.POINTER(ctypes.c_int)).contents.value = 7
                return 0

            def uuid(self, output, device):
                if device.value != 7:
                    return 1
                data = module.uuid.UUID(GPU_UUID[4:]).bytes
                ctypes.memmove(output, data, 16)
                return 0

        fake = FakeCuda()
        self.assertEqual(module.cuda_device_uuid(0, library=fake), GPU_UUID)
        self.assertEqual(fake.ordinals, [0])
        fake.cuDeviceGetUuid = fake.cuDeviceGetUuid_v2
        del fake.cuDeviceGetUuid_v2
        self.assertEqual(module.cuda_device_uuid(0, library=fake), GPU_UUID)

    def test_exact_uuid_and_global_memory_layout(self):
        fake = FakeNvml()
        with module.NvmlDeviceMemory(GPU_UUID, library=fake) as monitor:
            result = monitor.read()
            self.assertEqual(result["gpu_uuid"], GPU_UUID)
            self.assertEqual(result["total_bytes"], fake.total)
            self.assertEqual(result["free_bytes"], fake.free)
            self.assertEqual(result["used_bytes"], fake.used)
            self.assertFalse(result["is_reservation"])
        self.assertEqual(fake.initialized, 1)
        self.assertEqual(fake.shutdowns, 1)
        self.assertEqual(ctypes.sizeof(module._MemoryV1), 24)
        with self.assertRaises(module.DeviceMemoryUnavailable):
            monitor.read()

    def test_uuid_mismatch_releases_initialized_library(self):
        fake = FakeNvml()
        fake.actual_uuid = "GPU-00000000-0000-0000-0000-000000000000"
        with self.assertRaisesRegex(module.DeviceMemoryUnavailable, "different GPU UUID"):
            module.NvmlDeviceMemory(GPU_UUID, library=fake)
        self.assertEqual(fake.shutdowns, 1)

    def test_unknown_memory_must_not_be_treated_as_free(self):
        fake = FakeNvml()
        with module.NvmlDeviceMemory(GPU_UUID, library=fake) as monitor:
            fake.memory_status = 3
            with self.assertRaises(module.DeviceMemoryUnavailable):
                monitor.read()
            fake.memory_status = 0
            fake.free = fake.total + 1
            with self.assertRaises(module.DeviceMemoryUnavailable):
                monitor.read()

    def test_device_ordinal_is_not_accepted_as_identity(self):
        fake = FakeNvml()
        for invalid in (0, "0", "cuda:0", "", None):
            with self.assertRaises(module.DeviceMemoryUnavailable):
                module.NvmlDeviceMemory(invalid, library=fake)
        self.assertEqual(fake.initialized, 0)

    def test_context_allocator_cannot_inflate_global_free(self):
        self.assertEqual(module.conservative_available_bytes(15 << 30, 2 << 30, 7 << 30), 7 << 30)
        self.assertEqual(module.conservative_available_bytes(1 << 30, 1 << 30, 7 << 30), 2 << 30)
        self.assertEqual(module.conservative_available_bytes(15 << 30, 2 << 30, 0), 0)
        for invalid in (-1, True, 1.5, None):
            with self.assertRaises(module.DeviceMemoryUnavailable):
                module.conservative_available_bytes(invalid, 0, 1)


if __name__ == "__main__":
    unittest.main()

