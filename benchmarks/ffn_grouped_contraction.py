"""Experimental execution schedule for the unchanged output-local FFN student.

Group four or eight output tiles and both banks into batched contractions.
No new parameters, dense weight expansion, fitting recipe, or production
provider is introduced. Stack live Parameters so gradients return to their
original names/owners. Workspace estimates cover explicit tensors, not a
reservation against allocator, BLAS, Python, or autograd bookkeeping.
"""
from __future__ import annotations

import math

from ffn_output_local_student import core_shapes

DEFAULT_WORKSPACE_BYTES = 128 << 20


def workspace_record(layout, *, batch, start=0, group_size=4):
    """Conservative explicit-storage accounting, including backward scratch."""
    if (type(batch) is not int or not 1 <= batch <= 4
            or type(group_size) is not int or group_size not in (4, 8)
            or type(start) is not int or start < 0 or start % group_size):
        raise ValueError("bounded aligned groups4/8 and batch1..4 required")
    shapes = core_shapes(layout["input_modes"], layout["output_modes"], layout["rank"])
    groups = layout["groups"]
    width, output = math.prod(layout["input_modes"]), math.prod(layout["output_modes"])
    if (type(groups) is not int or not 1 <= groups <= 68 or start >= groups
            or not 1 <= width <= 5120 or not 1 <= output <= 256
            or groups*output > 17408 or layout.get("banks") != 2
            or layout.get("input_width") != width
            or layout.get("outputs_per_group") != output
            or layout.get("output_width") != groups*output):
        raise ValueError("student layout differs from bounded full-output family")
    count = min(group_size, groups-start)
    operators = 2*count
    core_elements = sum(math.prod(shape) for shape in shapes)
    remaining, outputs = width, 1
    state = operators*batch*width
    saved = state + 2*operators*core_elements
    peak_state, peak_core, macs = state, 0, 0
    for left, out, inp, right in shapes:
        remaining //= inp
        macs += operators*batch*outputs*remaining*left*inp*out*right
        outputs *= out
        following = operators*batch*right*outputs*remaining
        saved += 2*state+2*following
        peak_state = max(peak_state, following)
        peak_core = max(peak_core, operators*left*out*inp*right)
        state = following
    # Stacked cores and their contracted-axis permutations may both copy.
    stack_and_permute = 2*operators*core_elements
    # Additional live backward gradients are bounded separately from saved
    # forward stages. Full outputs/targets and routing/loss scratch are included.
    backward_scratch = 4*peak_state+2*peak_core
    fixed = (batch*width + batch*14 + 8*batch
             + 6*batch*count*output + 2*batch*layout["output_width"])
    estimate = 4*(saved+stack_and_permute+backward_scratch+fixed)
    return dict(start=start, stop=start+count, group_size=group_size,
        groups_in_chunk=count, operators_in_chunk=operators, batch=batch,
        sites=len(shapes), contraction_macs=macs,
        largest_stacked_state_bytes=4*peak_state,
        saved_stage_estimate_bytes=4*saved,
        extra_stacking_bytes=4*stack_and_permute,
        backward_scratch_estimate_bytes=4*backward_scratch,
        fixed_and_output_estimate_bytes=4*fixed,
        explicit_workspace_estimate_bytes=estimate,
        persistent_parameter_bytes=4*(2*groups*core_elements+30),
        includes_dense_weight_matrix=False,
        allocator_blas_python_autograd_overhead_reserved=False)


def _checked_workspace(student, x, features, start, group_size, max_workspace_bytes):
    if type(max_workspace_bytes) is not int or not 1 <= max_workspace_bytes <= DEFAULT_WORKSPACE_BYTES:
        raise ValueError("explicit grouped workspace cap must be1..128MiB")
    record = workspace_record(student.layout, batch=len(x), start=start, group_size=group_size)
    if record["explicit_workspace_estimate_bytes"] > max_workspace_bytes:
        raise MemoryError("grouped explicit tensor estimate exceeds workspace cap")
    student.validate_inputs(x, features)
    return record


def chunk_forward(student, x, features, *, start, group_size=4,
                  max_workspace_bytes=DEFAULT_WORKSPACE_BYTES, check=lambda _: None):
    """Differentiable output tiles; parameter objects and bank order are fixed."""
    import torch
    record = _checked_workspace(student, x, features, start, group_size, max_workspace_bytes)
    check("before grouped chunk")
    count, batch = record["groups_in_chunk"], len(x)
    ordered = [(bank, group) for bank in range(2) for group in range(start, record["stop"])]
    shapes = core_shapes(student.layout["input_modes"], student.layout["output_modes"], student.layout["rank"])
    if (len(student.banks) != 2 or len(student.operators) != 2
            or any(len(bank) != student.layout["groups"] for bank in student.banks)
            or any(len(bank) != student.layout["groups"] for bank in student.operators)):
        raise ValueError("original student bank ownership differs")
    for bank, group in ordered:
        parameters = student.banks[bank][group]
        operator = student.operators[bank][group]
        if len(parameters) != len(shapes) or len(operator.cores) != len(shapes):
            raise ValueError("original student core coverage differs")
        for parameter, core, shape in zip(parameters, operator.cores, shapes):
            if (parameter is not core or tuple(parameter.shape) != shape
                    or parameter.device.type != "cpu" or parameter.dtype != torch.float32
                    or not parameter.is_contiguous()):
                raise ValueError("grouped execution requires unchanged original FP32 CPU cores")
    width = student.layout["input_width"]
    operator_count, remaining, outputs = len(ordered), width, 1
    state = x.reshape(1, batch, 1, 1, width).expand(operator_count, -1, -1, -1, -1)
    for site, (left, out, inp, right) in enumerate(shapes):
        check("before grouped site")
        # torch.stack retains the autograd edge to each original Parameter.
        cores = torch.stack([student.banks[bank][group][site] for bank, group in ordered])
        remaining //= inp
        matrix_x = state.reshape(operator_count, batch, left, outputs, inp, remaining)
        matrix_x = matrix_x.permute(0, 1, 3, 5, 2, 4).reshape(
            operator_count, batch*outputs*remaining, left*inp)
        matrix_w = cores.permute(0, 1, 3, 2, 4).reshape(operator_count, left*inp, out*right)
        stage = torch.bmm(matrix_x, matrix_w)
        stage = stage.reshape(operator_count, batch, outputs, remaining, out, right)
        outputs *= out
        state = stage.permute(0, 1, 5, 2, 4, 3).contiguous().reshape(
            operator_count, batch, right, outputs, remaining)
        check("after grouped site")
    values = state.reshape(2, count, batch, student.layout["outputs_per_group"])
    gates = torch.softmax(features @ student.head.T + student.biases, dim=-1)
    mixed = values[0]*gates[None, :, 0:1] + values[1]*gates[None, :, 1:2]
    result = mixed.permute(1, 0, 2).reshape(batch, count*student.layout["outputs_per_group"])
    if not bool(torch.isfinite(result).all()):
        raise ValueError("nonfinite grouped output")
    check("after grouped chunk")
    return result


def predict_grouped(student, x, features, *, group_size=4,
                    max_workspace_bytes=DEFAULT_WORKSPACE_BYTES, check=lambda _: None):
    """Full output for bounded validation/inference; never retains autograd."""
    import torch
    _checked_workspace(student, x, features, 0, group_size, max_workspace_bytes)
    with torch.inference_mode():
        return torch.cat([chunk_forward(student, x, features, start=start, group_size=group_size,
            max_workspace_bytes=max_workspace_bytes, check=check)
            for start in range(0, student.layout["groups"], group_size)], dim=1)


def backward_grouped_full_output(student, x, features, targets, scale, *, group_size=4,
                                max_workspace_bytes=DEFAULT_WORKSPACE_BYTES, check=lambda _: None):
    """Identical full-target objective; release each chunk before the next."""
    import torch
    _checked_workspace(student, x, features, 0, group_size, max_workspace_bytes)
    if (targets.shape != (len(x), student.layout["output_width"])
            or targets.device.type != "cpu" or targets.dtype != torch.float32
            or not bool(torch.isfinite(targets).all())
            or not math.isfinite(float(scale)) or float(scale) <= 0):
        raise ValueError("invalid full-output grouped objective")
    denominator = targets.numel()*float(scale)
    total, width = 0., student.layout["outputs_per_group"]
    for start in range(0, student.layout["groups"], group_size):
        prediction = chunk_forward(student, x, features, start=start, group_size=group_size,
            max_workspace_bytes=max_workspace_bytes, check=check)
        truth = targets[:, start*width:start*width+prediction.shape[1]]
        loss = (prediction-truth).square().sum()/denominator
        if not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite grouped objective")
        check("before grouped backward")
        loss.backward()
        total += float(loss.detach())
        del loss, prediction, truth
        check("after grouped backward")
    return total
