"""Experimental full-output student, never a production projection loader."""
from __future__ import annotations

import math

INPUT_MODES = (5,) + (2,)*10
OUTPUT_MODES = (1,)*3 + (2,)*8
GROUPS, RANK, OUTPUTS_PER_GROUP = 68, 16, 256
EXPECTED_SCALARS = 1_133_726


def core_shapes(input_modes=INPUT_MODES, output_modes=OUTPUT_MODES, rank=RANK):
    if (not 1 <= len(input_modes) == len(output_modes) <= 14
            or type(rank) is not int or not 1 <= rank <= 16
            or any(type(value) is not int or not 1 <= value <= 16
                   for value in (*input_modes, *output_modes))):
        raise ValueError("invalid bounded student layout")
    return [(1 if i == 0 else rank, out, inp, 1 if i == len(input_modes)-1 else rank)
            for i, (inp, out) in enumerate(zip(input_modes, output_modes))]


def layout_record(input_modes=INPUT_MODES, output_modes=OUTPUT_MODES, rank=RANK, groups=GROUPS):
    if type(groups) is not int or not 1 <= groups <= GROUPS:
        raise ValueError("student groups exceed fixed bound")
    shapes = core_shapes(input_modes, output_modes, rank)
    scalars = 2*groups*sum(math.prod(shape) for shape in shapes)+30
    return dict(input_modes=list(input_modes), output_modes=list(output_modes), rank=rank,
        groups=groups, input_width=math.prod(input_modes),
        outputs_per_group=math.prod(output_modes), output_width=groups*math.prod(output_modes),
        banks=2, shared_router_scalars=30, stored_scalars=scalars, stored_parameter_bytes=4*scalars)


def make_student(seed, *, input_modes=INPUT_MODES, output_modes=OUTPUT_MODES,
                 rank=RANK, groups=GROUPS):
    """Alternative small layouts are for independent CPU tests, not CLI fitting."""
    import torch
    from qin.rectangular_subbit import RectangularSubBitOperator

    layout = layout_record(input_modes, output_modes, rank, groups)
    shapes = core_shapes(input_modes, output_modes, rank)

    class OutputLocalStudent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layout = layout
            generator = torch.Generator(device="cpu").manual_seed(seed)
            self.banks = torch.nn.ModuleList()
            self.operators = []
            for _bank in range(2):
                parameters, operators = torch.nn.ModuleList(), []
                for _group in range(groups):
                    cores = []
                    for index, shape in enumerate(shapes):
                        core = torch.randn(shape, generator=generator, dtype=torch.float32,
                                           device="cpu") / math.sqrt(shape[0]*shape[2])
                        if index == len(shapes)-1:
                            core *= .05
                        cores.append(torch.nn.Parameter(core.contiguous()))
                    parameters.append(torch.nn.ParameterList(cores))
                    operators.append(RectangularSubBitOperator(cores, provenance="experimental-full-ffn-distillation"))
                self.banks.append(parameters)
                self.operators.append(tuple(operators))
            self.head = torch.nn.Parameter(torch.zeros(2, 14, dtype=torch.float32, device="cpu"))
            self.biases = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32, device="cpu"))
            if sum(parameter.numel() for parameter in self.parameters()) != layout["stored_scalars"]:
                raise RuntimeError("student parameter accounting differs")

        def validate_inputs(self, x, features):
            if (x.ndim != 2 or not 1 <= len(x) <= 4 or x.shape[1] != layout["input_width"]
                    or features.shape != (len(x), 14) or x.device.type != "cpu"
                    or features.device.type != "cpu" or x.dtype != torch.float32
                    or features.dtype != torch.float32 or not bool(torch.isfinite(x).all())
                    or not bool(torch.isfinite(features).all())):
                raise ValueError("student requires bounded finite FP32 CPU activations/features")

        def group_forward(self, x, features, group):
            self.validate_inputs(x, features)
            if type(group) is not int or not 0 <= group < groups:
                raise ValueError("output group exceeds fixed coverage")
            # Recompute the tiny router graph per group so backward can release
            # that group's complete graph. Gradients accumulate before one step.
            gates = torch.softmax(features @ self.head.T + self.biases, dim=-1)
            return sum(self.operators[bank][group].matvec(x)*gates[:, bank:bank+1]
                       for bank in range(2))

        def forward(self, x, features):
            return torch.cat([self.group_forward(x, features, group)
                              for group in range(groups)], dim=1)

    return OutputLocalStudent()


def backward_full_output(student, x, features, targets, scale, check=lambda _: None):
    """One full-target objective, with only one output group's graph alive."""
    import torch
    layout = student.layout
    student.validate_inputs(x, features)
    if (targets.shape != (len(x), layout["output_width"]) or targets.device.type != "cpu"
            or targets.dtype != torch.float32 or not bool(torch.isfinite(targets).all())
            or not math.isfinite(float(scale)) or float(scale) <= 0):
        raise ValueError("invalid full-target training objective")
    denominator = targets.numel()*float(scale)
    total = 0.
    width = layout["outputs_per_group"]
    for group in range(layout["groups"]):
        check("before output group")
        prediction = student.group_forward(x, features, group)
        loss = (prediction-targets[:, group*width:(group+1)*width]).square().sum()/denominator
        if not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite full-target objective")
        loss.backward()
        total += float(loss.detach())
        del loss, prediction
        check("after output group")
    return total
