"""Full coverage accounting and small independent CPU autograd references."""
import importlib.util
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
from ffn_output_local_student import (EXPECTED_SCALARS, backward_full_output,
                                     core_shapes, layout_record, make_student)

HAS_TORCH = importlib.util.find_spec("torch") is not None


class LayoutTests(unittest.TestCase):
    def test_declared_full_target_coverage_and_exact_accounting(self):
        layout = layout_record()
        self.assertEqual((layout["input_width"], layout["output_width"]), (5120, 17408))
        self.assertEqual(layout["groups"]*layout["outputs_per_group"], 17408)
        self.assertEqual(sum(math.prod(shape) for shape in core_shapes()), 8336)
        self.assertEqual(layout["stored_scalars"], EXPECTED_SCALARS)
        self.assertEqual(layout["stored_parameter_bytes"], 4_534_904)
        self.assertEqual(layout["shared_router_scalars"], 30)

    def test_unbounded_or_invalid_layout_is_rejected(self):
        for args in (([], [], 4), ([17], [2], 4), ([2], [2], 17), ([2], [2, 2], 4)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                core_shapes(*args)
        with self.assertRaises(ValueError):
            layout_record(groups=69)


@unittest.skipUnless(HAS_TORCH, "Torch is unavailable in this scratch environment")
class StudentCPUReferenceTests(unittest.TestCase):
    def make(self):
        return make_student(123, input_modes=(2, 2), output_modes=(2, 1), rank=2, groups=3)

    def test_output_groups_match_independent_dense_operators_and_shared_router(self):
        import torch
        student = self.make()
        x = torch.tensor([[1., 2., 3., 4.], [-1., .5, .7, .3]])
        features = torch.arange(28, dtype=torch.float32).reshape(2, 14)/20
        with torch.no_grad():
            student.head[0].copy_(torch.linspace(-.2, .2, 14))
            student.biases.copy_(torch.tensor([.2, -.3]))
        gates = torch.softmax(features @ student.head.T + student.biases, dim=-1)
        expected = torch.cat([sum((x @ student.operators[b][g].dense().T)*gates[:, b:b+1]
                                  for b in range(2)) for g in range(3)], dim=1)
        torch.testing.assert_close(student(x, features), expected, atol=1e-6, rtol=1e-6)

    def test_streamed_backward_matches_whole_target_gradient(self):
        import torch
        full, streamed = self.make(), self.make()
        generator = torch.Generator().manual_seed(5)
        x = torch.randn(3, 4, generator=generator)
        features = torch.randn(3, 14, generator=generator)
        targets = torch.randn(3, 6, generator=generator)
        loss = (full(x, features)-targets).square().mean()/2.
        loss.backward()
        observed = backward_full_output(streamed, x, features, targets, 2.)
        self.assertAlmostEqual(observed, float(loss), places=6)
        for (name, a), (_, b) in zip(full.named_parameters(), streamed.named_parameters()):
            self.assertIsNotNone(a.grad, name)
            self.assertIsNotNone(b.grad, name)
            torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-5)

    def test_partial_group_backward_never_updates_parameters(self):
        import torch
        student = self.make()
        before = {name: value.detach().clone() for name, value in student.named_parameters()}
        count = [0]
        def interrupted(_):
            count[0] += 1
            if count[0] == 3:
                raise TimeoutError("synthetic group deadline")
        with self.assertRaises(TimeoutError):
            backward_full_output(student, torch.ones(1, 4), torch.ones(1, 14),
                                 torch.ones(1, 6), 1., interrupted)
        for name, value in student.named_parameters():
            self.assertTrue(torch.equal(value, before[name]))


if __name__ == "__main__":
    unittest.main()
