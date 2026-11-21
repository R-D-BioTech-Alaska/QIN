"""Independent numerical checks for bounded grouped full-target MPO execution.

No checkpoint, replay, production provider, CUDA, or installed model is used.
Torch absence is an explicit skip, never a numerical qualification.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "Torch is required for actual grouped-MPO numerical qualification")
class GroupedNumericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import ffn_grouped_contraction as grouped
        from ffn_output_local_student import make_student
        cls.torch = torch
        cls.grouped = grouped
        cls.make_student = staticmethod(make_student)
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(4)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.previous_threads)

    def make(self, *, real_shape=False):
        torch = self.torch
        options = {} if real_shape else dict(
            input_modes=(3, 2, 2), output_modes=(2, 1, 3), rank=3, groups=7)
        student = self.make_student(20261121, **options)
        # Unequal bank weights expose bank/group ordering errors and exercise
        # feature/head/bias derivatives rather than only a constant 50/50 gate.
        with torch.no_grad():
            student.head.copy_(torch.linspace(-.3, .4, 28).reshape(2, 14))
            student.biases.copy_(torch.tensor([.17, -.23]))
        return student

    def data(self, student, batch, seed=753):
        torch = self.torch
        generator = torch.Generator(device="cpu").manual_seed(seed)
        x = torch.randn(batch, student.layout["input_width"], generator=generator)
        features = torch.randn(batch, 14, generator=generator)
        target = torch.randn(batch, student.layout["output_width"], generator=generator) * .2
        return x, features, target

    def assert_parameters_unchanged(self, student, names_and_objects, before):
        current = dict(student.named_parameters())
        self.assertEqual(set(current), set(names_and_objects))
        for name, parameter in current.items():
            self.assertIs(parameter, names_and_objects[name], name)
            self.assertTrue(self.torch.equal(parameter, before[name]), name)

    def dense_reference(self, student, x, features):
        """Explicit mixed-radix coefficient enumeration, independent of matvec.

        Only the tiny 6-by-12 group layout is permitted. The FP64 construction
        retains autograd through every original FP32 Parameter.
        """
        torch = self.torch
        layout = student.layout
        self.assertLessEqual(layout["input_width"] * layout["outputs_per_group"], 128)
        inputs, outputs = tuple(layout["input_modes"]), tuple(layout["output_modes"])
        gates = torch.softmax(features.double() @ student.head.double().T + student.biases.double(), dim=-1)
        groups = []
        for group in range(layout["groups"]):
            bank_outputs = []
            for bank in range(2):
                cores = student.banks[bank][group]
                rows = []
                for row in range(layout["outputs_per_group"]):
                    out_digits = np.unravel_index(row, outputs)
                    coefficients = []
                    for column in range(layout["input_width"]):
                        in_digits = np.unravel_index(column, inputs)
                        coefficient = torch.ones(1, dtype=torch.float64)
                        for core, out_digit, in_digit in zip(cores, out_digits, in_digits):
                            coefficient = coefficient @ core[:, int(out_digit), int(in_digit), :].double()
                        coefficients.append(coefficient[0])
                    rows.append(torch.stack(coefficients))
                matrix = torch.stack(rows)
                bank_outputs.append((x.double() @ matrix.T) * gates[:, bank:bank+1])
            groups.append(bank_outputs[0] + bank_outputs[1])
        return torch.cat(groups, dim=1)

    def legacy_forward(self, student, x, features):
        """Original two-bank, one-output-group-at-a-time contraction path."""
        torch = self.torch
        groups = []
        for group in range(student.layout["groups"]):
            gates = torch.softmax(features @ student.head.T + student.biases, dim=-1)
            groups.append(sum(student.operators[bank][group].matvec(x) * gates[:, bank:bank+1]
                              for bank in range(2)))
        return torch.cat(groups, dim=1)

    def legacy_backward(self, student, x, features, targets, scale):
        torch = self.torch
        total = 0.
        width = student.layout["outputs_per_group"]
        denominator = targets.numel() * scale
        for group in range(student.layout["groups"]):
            gates = torch.softmax(features @ student.head.T + student.biases, dim=-1)
            output = sum(student.operators[bank][group].matvec(x) * gates[:, bank:bank+1]
                         for bank in range(2))
            loss = (output - targets[:, group*width:(group+1)*width]).square().sum() / denominator
            loss.backward()
            total += float(loss.detach())
        return total

    def assert_gradients_close(self, candidate, reference, *, atol=2e-7, rtol=3e-4):
        torch = self.torch
        actual, expected = dict(candidate.named_parameters()), dict(reference.named_parameters())
        self.assertEqual(set(actual), set(expected))
        error_squared = reference_squared = 0.
        for name in actual:
            a, b = actual[name].grad, expected[name].grad
            self.assertIsNotNone(a, name)
            self.assertIsNotNone(b, name)
            self.assertTrue(bool(torch.isfinite(a).all()), name)
            torch.testing.assert_close(a, b, atol=atol, rtol=rtol, msg=name)
            error_squared += float((a.double() - b.double()).square().sum())
            reference_squared += float(b.double().square().sum())
        self.assertGreater(reference_squared, 0.)
        self.assertLessEqual(math.sqrt(error_squared / reference_squared), 3e-5)

    def test_tiny_dense_values_and_tail_order_for_four_and_eight_groups(self):
        torch = self.torch
        student = self.make()
        x, features, _ = self.data(student, 3)
        objects = dict(student.named_parameters())
        before = {name: value.detach().clone() for name, value in objects.items()}
        expected = self.dense_reference(student, x, features).detach()
        for group_size in (4, 8):
            with self.subTest(group_size=group_size):
                chunks = [self.grouped.chunk_forward(student, x, features, start=start,
                                                     group_size=group_size)
                          for start in range(0, student.layout["groups"], group_size)]
                actual = torch.cat(chunks, dim=1)
                self.assertEqual(actual.shape, (3, 42))
                self.assertTrue(actual.requires_grad)
                torch.testing.assert_close(actual.double(), expected, atol=2e-7, rtol=2e-5)
                prediction = self.grouped.predict_grouped(student, x, features, group_size=group_size)
                self.assertFalse(prediction.requires_grad)
                torch.testing.assert_close(prediction, actual.detach(), atol=2e-7, rtol=2e-5)
        self.assert_parameters_unchanged(student, objects, before)

    def test_tiny_dense_full_objective_gradients_and_one_adam_step(self):
        torch = self.torch
        for group_size in (4, 8):
            with self.subTest(group_size=group_size):
                candidate, reference = self.make(), self.make()
                x, features, targets = self.data(candidate, 3, seed=826)
                cx, rx = x.clone().requires_grad_(), x.clone().requires_grad_()
                cf, rf = features.clone().requires_grad_(), features.clone().requires_grad_()
                scale = .7
                actual_loss = self.grouped.backward_grouped_full_output(
                    candidate, cx, cf, targets, scale, group_size=group_size)
                expected_loss = (self.dense_reference(reference, rx, rf)-targets.double()).square().mean()/scale
                expected_loss.backward()
                self.assertAlmostEqual(actual_loss, float(expected_loss.detach()), places=6)
                self.assert_gradients_close(candidate, reference)
                torch.testing.assert_close(cx.grad, rx.grad, atol=2e-7, rtol=3e-4)
                torch.testing.assert_close(cf.grad, rf.grad, atol=2e-7, rtol=3e-4)
                optimizers = [torch.optim.Adam(model.parameters(), lr=.01, foreach=False)
                              for model in (candidate, reference)]
                for model, optimizer in zip((candidate, reference), optimizers):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                for (name, actual), (_, expected) in zip(candidate.named_parameters(), reference.named_parameters()):
                    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5, msg=name)

    def test_default_shape_predictions_cover_all_17408_coordinates_and_tail_four(self):
        torch = self.torch
        student = self.make(real_shape=True)
        x, features, _ = self.data(student, 4, seed=64)
        self.assertEqual(student.layout["stored_scalars"], 1_133_726)
        self.assertEqual(student.layout["output_width"], 17408)
        with torch.inference_mode():
            expected = self.legacy_forward(student, x, features)
            for group_size in (4, 8):
                with self.subTest(group_size=group_size):
                    actual = self.grouped.predict_grouped(student, x, features, group_size=group_size)
                    self.assertEqual(actual.shape, (4, 17408))
                    self.assertFalse(actual.requires_grad)
                    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)
            tail = self.grouped.chunk_forward(student, x, features, start=64, group_size=8)
            self.assertEqual(tail.shape, (4, 1024))
            torch.testing.assert_close(tail, expected[:, 64*256:], atol=3e-6, rtol=3e-5)

    def test_default_shape_full_gradients_match_original_groupwise_backward(self):
        candidate, reference = self.make(real_shape=True), self.make(real_shape=True)
        x, features, targets = self.data(candidate, 1, seed=68)
        objects = dict(candidate.named_parameters())
        before = {name: value.detach().clone() for name, value in objects.items()}
        self.assertEqual(len(objects), 1498)
        actual_loss = self.grouped.backward_grouped_full_output(
            candidate, x, features, targets, .7, group_size=8)
        expected_loss = self.legacy_backward(reference, x, features, targets, .7)
        self.assertAlmostEqual(actual_loss, expected_loss, places=6)
        self.assert_gradients_close(candidate, reference)
        self.assert_parameters_unchanged(candidate, objects, before)


if __name__ == "__main__":
    unittest.main()
