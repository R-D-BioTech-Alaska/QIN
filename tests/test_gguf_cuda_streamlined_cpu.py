"""CPU-only admission and reduction-order proofs; never create a CUDA context."""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("qin_streamlined_candidate", ROOT / "qin/gguf_cuda.py")
gguf_cuda = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gguf_cuda)


def legacy_tree(values):
    result = list(values)
    for step in (128, 64, 32, 16, 8, 4, 2, 1):
        previous = result.copy()
        for lane in range(step):
            result[lane] = (previous[lane], previous[lane + step])
    return result[0]


def shuffled_tree(values):
    shared = list(values)
    for step in (128, 64):
        previous = shared.copy()
        for lane in range(step):
            shared[lane] = (previous[lane], previous[lane + step])
    registers = [(shared[lane], shared[lane + 32]) for lane in range(32)]
    for step in (16, 8, 4, 2, 1):
        # A simultaneous lane shuffle reads the pre-instruction registers.
        previous = registers.copy()
        for lane in range(step):
            registers[lane] = (previous[lane], previous[lane + step])
    return registers[0]


def evaluate(tree, leaves):
    if isinstance(tree, int):
        return leaves[tree]
    return np.float32(evaluate(tree[0], leaves) + evaluate(tree[1], leaves))


class StreamlinedCPUContracts(unittest.TestCase):
    def test_qualified_legacy_source_is_byte_preserved(self):
        legacy = gguf_cuda.CUDA_SOURCE
        self.assertEqual(hashlib.sha256(legacy.encode()).hexdigest(),
                         "53f83dee2a831c29928e3066da87c55f6cb1687c899a47fd05be461287a17d81")
        original_single = legacy.split("// Bounded multi-vector entry points.", 1)[0]
        self.assertEqual(hashlib.sha256(original_single.encode()).hexdigest(),
                         "f7b2650b5121e90a866039ed45a788733d91c770191801be29b4da994782ab70")
        self.assertEqual(gguf_cuda._SOURCE_SHA256, hashlib.sha256(legacy.encode()).hexdigest())
        self.assertTrue(gguf_cuda.STREAMLINED_CUDA_SOURCE.startswith(legacy))
        self.assertNotEqual(gguf_cuda._SOURCE_SHA256, gguf_cuda._STREAMLINED_SOURCE_SHA256)

    def test_legacy_is_still_default_and_unknown_variant_is_rejected_before_import(self):
        self.assertEqual(inspect.signature(gguf_cuda.get_fused_backend)
                         .parameters["kernel_variant"].default, "legacy")
        with mock.patch.dict(sys.modules, {"torch": None}):
            for value in (None, False, "tensorcore", "", 1):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "variant"):
                    gguf_cuda.get_fused_backend(kernel_variant=value)

    def test_variant_and_device_have_distinct_cached_backends(self):
        class Device:
            def __init__(self, kind, index=None):
                if isinstance(kind, Device):
                    self.type, self.index = kind.type, kind.index
                else:
                    self.type, self.index = kind, index
        fake_torch = SimpleNamespace(device=Device, cuda=SimpleNamespace(
            is_available=lambda: True, current_device=lambda: 0, device_count=lambda: 2))
        created = []
        def factory(device, *, kernel_variant):
            value = SimpleNamespace(device=device, kernel_variant=kernel_variant)
            created.append(value)
            return value
        with mock.patch.dict(sys.modules, {"torch": fake_torch}), \
             mock.patch.object(gguf_cuda, "_BACKENDS", {}), \
             mock.patch.object(gguf_cuda, "_NVRTCBackend", factory):
            original = gguf_cuda.get_fused_backend()
            candidate = gguf_cuda.get_fused_backend(kernel_variant="streamlined")
            other_device = gguf_cuda.get_fused_backend(Device("cuda", 1))
            self.assertIs(original, gguf_cuda.get_fused_backend())
            self.assertIs(candidate, gguf_cuda.get_fused_backend(kernel_variant="streamlined"))
            self.assertIsNot(original, candidate)
            self.assertIsNot(original, other_device)
            self.assertEqual(len(created), 3)
            self.assertIs(gguf_cuda._BACKENDS[0], original)
            self.assertIs(gguf_cuda._BACKENDS[(0, "streamlined")], candidate)
            self.assertIs(gguf_cuda._BACKENDS[1], other_device)

    def test_quantization_bitfields_and_math_are_unchanged(self):
        source = gguf_cuda.STREAMLINED_CUDA_SOURCE
        for kind in (4, 6):
            signature = "__device__ __forceinline__ float qin_q%d" % kind
            old = source.split(signature + "(", 1)[1].split("\n}\n", 1)[0]
            new = source.split(signature + "_streamlined(", 1)[1].split("\n}\n", 1)[0]
            self.assertEqual(new.replace("qin_half_streamlined(", "qin_half("), old)

    def test_ptx_variants_keep_separate_verified_source_bindings(self):
        class Compiler:
            version = (12, 9)
            def __init__(self): self.calls = []
            def target_architecture(self, architecture): return architecture
            def compile_ptx(self, architecture, *, kernel_variant="legacy"):
                self.calls.append(kernel_variant)
                _, source_sha = gguf_cuda._source_variant(kernel_variant)
                return (kernel_variant.encode() + b"-ptx\0",
                        {"source_sha256": source_sha, "target_architecture": architecture})
        compiler = Compiler()
        with tempfile.TemporaryDirectory(prefix="qin-streamlined-cache-") as directory, \
             mock.patch.object(gguf_cuda, "__file__", str(Path(directory) / "qin/gguf_cuda.py")):
            original, original_info = gguf_cuda._cached_ptx(compiler, 89)
            candidate, candidate_info = gguf_cuda._cached_ptx(compiler, 89, kernel_variant="streamlined")
            self.assertEqual(gguf_cuda._cached_ptx(compiler, 89)[0], original)
            self.assertEqual(gguf_cuda._cached_ptx(compiler, 89, kernel_variant="streamlined")[0], candidate)
            self.assertNotEqual(original, candidate)
            self.assertEqual(compiler.calls, ["legacy", "streamlined"])
            self.assertEqual(original_info["source_sha256"], gguf_cuda._SOURCE_SHA256)
            self.assertEqual(candidate_info["source_sha256"], gguf_cuda._STREAMLINED_SOURCE_SHA256)
            self.assertEqual(len(list((Path(directory)/"runtime/cuda").glob("*.ptx"))), 2)

    def test_symbolic_reduction_association_is_identical_for_all_leaves(self):
        self.assertEqual(legacy_tree(range(256)), shuffled_tree(range(256)))

    def test_ieee_reduction_bits_match_adversarial_finite_patterns(self):
        rng = np.random.default_rng(112125)
        patterns = [np.zeros(256, np.float32), np.full(256, -0., np.float32),
                    np.tile(np.array([1e20, 1., -1e20, -1.], np.float32), 64),
                    np.nextafter(np.zeros(256, np.float32), np.ones(256, np.float32))]
        patterns += [np.ldexp(rng.standard_normal(256).astype(np.float32),
                             rng.integers(-110, 110, 256)).astype(np.float32) for _ in range(16)]
        a, b = legacy_tree(range(256)), shuffled_tree(range(256))
        for index, values in enumerate(patterns):
            with self.subTest(index=index):
                self.assertEqual(evaluate(a, values).view(np.uint32),
                                 evaluate(b, values).view(np.uint32))


if __name__ == "__main__":
    unittest.main()
