"""Grouped-workspace, index-plan and interruption checks without real weights."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
import ffn_grouped_contraction as grouped
from ffn_output_local_student import core_shapes, layout_record, make_student

HAS_TORCH = importlib.util.find_spec("torch") is not None


class WorkspaceAndIndexTests(unittest.TestCase):
    def test_full_target_coverage_arithmetic_and_explicit_workspace(self):
        layout = layout_record()
        expected = {4: 41_650_528, 8: 82_661_728}
        for size in (4, 8):
            records = [grouped.workspace_record(layout, batch=4, start=start, group_size=size)
                       for start in range(0, 68, size)]
            coverage = [group for record in records for group in range(record["start"], record["stop"])]
            self.assertEqual(coverage, list(range(68)))
            self.assertEqual(sum(record["contraction_macs"] for record in records), 4*190_513_152)
            self.assertEqual(records[0]["explicit_workspace_estimate_bytes"], expected[size])
            self.assertLess(expected[size], 128 << 20)
            self.assertEqual(records[0]["persistent_parameter_bytes"], 4_534_904)
            self.assertFalse(records[0]["includes_dense_weight_matrix"])
            self.assertFalse(records[0]["allocator_blas_python_autograd_overhead_reserved"])

    def test_tail_four_has_the_same_storage_as_one_complete_four_group_chunk(self):
        tail = grouped.workspace_record(layout_record(), batch=4, start=64, group_size=8)
        full = grouped.workspace_record(layout_record(), batch=4, start=0, group_size=4)
        self.assertEqual((tail["start"], tail["stop"], tail["operators_in_chunk"]), (64, 68, 8))
        for field in ("explicit_workspace_estimate_bytes", "largest_stacked_state_bytes", "contraction_macs"):
            self.assertEqual(tail[field], full[field])

    def test_invalid_modes_groups_batch_and_alignment_are_rejected(self):
        for kwargs in (dict(batch=0), dict(batch=5), dict(batch=True),
                       dict(batch=1, group_size=2), dict(batch=1, group_size=True),
                       dict(batch=1, group_size=8, start=4), dict(batch=1, start=68)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                grouped.workspace_record(layout_record(), **kwargs)
        for key, value in (("groups", 69), ("banks", 3), ("input_width", 5121),
                           ("output_width", 17409), ("rank", 17)):
            layout = layout_record(); layout[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                grouped.workspace_record(layout, batch=1)

    def test_workspace_refusal_precedes_input_checks_or_tensor_allocation(self):
        student = types.SimpleNamespace(layout=layout_record(),
            validate_inputs=mock.Mock(side_effect=AssertionError("must refuse first")))
        x, features = np.empty((4, 5120), np.float32), np.empty((4, 14), np.float32)
        with self.assertRaises(MemoryError):
            grouped._checked_workspace(student, x, features, 0, 8, 1)
        student.validate_inputs.assert_not_called()
        for limit in (0, True, (128 << 20)+1):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                grouped._checked_workspace(student, x, features, 0, 8, limit)

    def test_mixed_radix_batched_index_plan_matches_independent_coefficients(self):
        # This independently checks the planned index mapping with NumPy.
        # Actual Torch values/gradients are separate owner-run numerical tests.
        rng = np.random.default_rng(821)
        inputs, outputs, rank, groups, batch = (3, 2, 2), (2, 1, 3), 3, 7, 2
        shapes = core_shapes(inputs, outputs, rank)
        banks = [[[(rng.integers(-2, 3, shape)).astype(np.float64) for shape in shapes]
                  for _ in range(groups)] for _ in range(2)]
        x = rng.integers(-3, 4, (batch, math.prod(inputs))).astype(np.float64)
        gates = np.array([[.23, .77], [.61, .39]])
        oracle = []
        for group in range(groups):
            mixed = np.zeros((batch, math.prod(outputs)))
            for bank in range(2):
                matrix = np.empty((math.prod(outputs), math.prod(inputs)))
                for row in range(len(matrix)):
                    od = np.unravel_index(row, outputs)
                    for column in range(matrix.shape[1]):
                        ind = np.unravel_index(column, inputs)
                        coefficient = np.ones(1)
                        for core, out, inp in zip(banks[bank][group], od, ind):
                            coefficient = coefficient @ core[:, out, inp, :]
                        matrix[row, column] = coefficient[0]
                mixed += (x @ matrix.T)*gates[:, bank:bank+1]
            oracle.append(mixed)
        expected = np.concatenate(oracle, axis=1)
        for size in (4, 8):
            chunks = []
            for start in range(0, groups, size):
                count = min(size, groups-start)
                ordered = [(bank, group) for bank in range(2) for group in range(start, start+count)]
                k, remaining, prefix = len(ordered), math.prod(inputs), 1
                state = np.broadcast_to(x.reshape(1, batch, 1, 1, remaining), (k, batch, 1, 1, remaining))
                for site, (left, out, inp, right) in enumerate(shapes):
                    cores = np.stack([banks[b][g][site] for b, g in ordered])
                    remaining //= inp
                    a = state.reshape(k, batch, left, prefix, inp, remaining)
                    a = a.transpose(0, 1, 3, 5, 2, 4).reshape(k, batch*prefix*remaining, left*inp)
                    b = cores.transpose(0, 1, 3, 2, 4).reshape(k, left*inp, out*right)
                    stage = (a @ b).reshape(k, batch, prefix, remaining, out, right)
                    prefix *= out
                    state = stage.transpose(0, 1, 5, 2, 4, 3).copy().reshape(k, batch, right, prefix, remaining)
                values = state.reshape(2, count, batch, math.prod(outputs))
                mixed = values[0]*gates[None, :, 0:1] + values[1]*gates[None, :, 1:2]
                chunks.append(mixed.transpose(1, 0, 2).reshape(batch, count*math.prod(outputs)))
            np.testing.assert_allclose(np.concatenate(chunks, axis=1), expected, rtol=0, atol=1e-12)


@unittest.skipUnless(HAS_TORCH, "Torch is unavailable; owner CPU verification is required")
class GroupedRuntimeGuardTests(unittest.TestCase):
    def make(self):
        import torch
        student = make_student(71, input_modes=(2, 2), output_modes=(2, 1), rank=2, groups=7)
        return student, torch.ones(2, 4), torch.ones(2, 14)

    def test_workspace_and_parameter_ownership_refusals_happen_before_stack(self):
        import torch
        student, x, features = self.make()
        with mock.patch.object(torch, "stack", side_effect=AssertionError("unexpected allocation")):
            with self.assertRaises(MemoryError):
                grouped.chunk_forward(student, x, features, start=0, max_workspace_bytes=1)
            student.banks[0][0][0] = torch.nn.Parameter(student.banks[0][0][0].detach().clone())
            with self.assertRaisesRegex(ValueError, "unchanged original"):
                grouped.chunk_forward(student, x, features, start=0)

    def test_site_cancellation_leaves_parameters_inputs_and_rng_unchanged(self):
        import torch
        student, x, features = self.make()
        before = {name: value.detach().clone() for name, value in student.named_parameters()}
        original_x, original_features, rng = x.clone(), features.clone(), torch.random.get_rng_state()
        def cancelled(stage):
            if stage == "after grouped site":
                raise TimeoutError("synthetic site deadline")
        with self.assertRaises(TimeoutError):
            grouped.chunk_forward(student, x, features, start=0, check=cancelled)
        self.assertTrue(torch.equal(x, original_x)); self.assertTrue(torch.equal(features, original_features))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        for name, parameter in student.named_parameters():
            self.assertTrue(torch.equal(parameter, before[name]), name)
            self.assertIsNone(parameter.grad, name)

    def test_partial_backward_updates_only_gradients_and_uses_no_rng(self):
        import torch
        student, x, features = self.make()
        before = {name: value.detach().clone() for name, value in student.named_parameters()}
        rng = torch.random.get_rng_state()
        def cancelled(stage):
            if stage == "after grouped backward":
                raise TimeoutError("synthetic chunk deadline")
        with self.assertRaises(TimeoutError):
            grouped.backward_grouped_full_output(student, x, features,
                torch.ones(2, 14), 1., group_size=4, check=cancelled)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        self.assertTrue(any(value.grad is not None for value in student.parameters()))
        for name, parameter in student.named_parameters():
            self.assertTrue(torch.equal(parameter, before[name]), name)


if __name__ == "__main__":
    unittest.main()
