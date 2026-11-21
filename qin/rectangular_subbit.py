"""Exact-shape rectangular SubBit MPOs with bounded mixed-radix modes.

This is an optional structured operator representation, not a conversion of
the installed pretrained weights. Every physical input/output mode belongs
to the declared axes; inference neither pads nor slices an output axis.
"""
from __future__ import annotations

import math

from .subbit import SubBitError, _torch


class RectangularSubBitOperator:
    """MPO cores [left_rank, output_mode, input_mode, right_rank].

    Modes may have extent 1..16. Their products give the exact matrix shape.
    The constant-dimensional contraction retains autograd and never expands
    the logical matrix. Existing binary square SubBit operators are separate.
    """
    def __init__(self, cores, *, provenance="trained-structured", max_rank=4096):
        torch = _torch()
        if type(max_rank) is not int or not 1 <= max_rank <= 4096:
            raise SubBitError("rectangular MPO rank bound must be 1..4096")
        if not 1 <= len(cores) <= 128:
            raise SubBitError("rectangular core count must be 1..128")
        prepared = []
        left, dtype, device = 1, None, None
        for index, item in enumerate(cores):
            core = item if isinstance(item, torch.Tensor) else torch.tensor(item, dtype=torch.float64)
            if (core.ndim != 4 or not 1 <= core.shape[1] <= 16
                    or not 1 <= core.shape[2] <= 16):
                raise SubBitError("rectangular MPO needs rank4 cores with modes 1..16")
            if (core.shape[0] != left or not 1 <= core.shape[3] <= max_rank
                    or core.numel() > 8*1024*1024):
                raise SubBitError("invalid bounded rectangular MPO rank at " + str(index))
            if core.dtype not in (torch.float32, torch.float64) or not bool(torch.isfinite(core).all()):
                raise SubBitError("only finite float32/64 rectangular MPO cores")
            if dtype is not None and (core.dtype != dtype or core.device != device):
                raise SubBitError("all rectangular cores must share dtype/device")
            dtype, device, left = core.dtype, core.device, core.shape[3]
            prepared.append(core.contiguous())
        if left != 1:
            raise SubBitError("terminal rectangular MPO rank must be one")
        self.cores = tuple(prepared)
        self.provenance = provenance
        self.sites = len(self.cores)
        self.input_modes = tuple(core.shape[2] for core in self.cores)
        self.output_modes = tuple(core.shape[1] for core in self.cores)
        self.input_width = math.prod(self.input_modes)
        self.output_width = math.prod(self.output_modes)

    @classmethod
    def from_kron(cls, factors, *, provenance="generated-exact-rectangular-kron"):
        torch = _torch()
        cores = []
        for factor in factors:
            value = factor if isinstance(factor, torch.Tensor) else torch.tensor(factor, dtype=torch.float64)
            if value.ndim != 2:
                raise SubBitError("rectangular Kronecker factors must be matrices")
            cores.append(value.reshape(1, *value.shape, 1))
        return cls(cores, provenance=provenance)

    @property
    def virtual_coefficients(self):
        return self.output_width*self.input_width

    @property
    def stored_scalars(self):
        return sum(core.numel() for core in self.cores)

    @property
    def raw_core_bytes(self):
        return sum(core.numel()*core.element_size() for core in self.cores)

    def report(self):
        return dict(scheme="QIN-SUBBIT-RECTANGULAR-MPO", provenance=self.provenance,
            input_modes=list(self.input_modes), output_modes=list(self.output_modes),
            logical_shape=[str(self.output_width), str(self.input_width)],
            virtual_coefficients=str(self.virtual_coefficients),
            stored_scalars=self.stored_scalars, raw_core_bytes=self.raw_core_bytes,
            input_padding_coefficients=0, output_padding_coefficients=0,
            structurally_unreachable_mode_scalars=0,
            independent_dense_weights_preserved=False, language_quality_verified=False)

    def coefficient(self, row, column):
        if (type(row) is not int or type(column) is not int
                or not 0 <= row < self.output_width or not 0 <= column < self.input_width):
            raise IndexError("coefficient address outside rectangular axes")
        out_stride, in_stride = self.output_width, self.input_width
        state = self.cores[0].new_ones((1,))
        for core, out_mode, in_mode in zip(self.cores, self.output_modes, self.input_modes):
            out_stride //= out_mode
            in_stride //= in_mode
            out_index, row = divmod(row, out_stride)
            in_index, column = divmod(column, in_stride)
            state = state @ core[:, out_index, in_index, :]
        return state[0]

    def workspace_estimate_bytes(self, batch=1):
        """Conservative explicit tensor-storage bound, including saved stages.

        This sums all contraction-stage storage rather than just a peak live
        stage, so differentiable calls are also bounded by the same check.
        Allocator/BLAS workspace and autograd bookkeeping are not reservations.
        """
        if type(batch) is not int or batch < 1:
            raise SubBitError("rectangular batch size must be a positive integer")
        item_size = self.cores[0].element_size()
        state_elements = batch*self.input_width
        estimate = state_elements*item_size + self.raw_core_bytes
        remaining, outputs = self.input_width, 1
        for core, out_mode, in_mode in zip(self.cores, self.output_modes, self.input_modes):
            remaining //= in_mode
            outputs *= out_mode
            next_elements = batch*core.shape[3]*outputs*remaining
            estimate += (2*state_elements + 2*next_elements + core.numel())*item_size
            state_elements = next_elements
        return estimate

    def matvec(self, x, *, max_vector_bytes=512*1024*1024,
               max_workspace_bytes=512*1024*1024):
        torch = _torch()
        if (type(max_vector_bytes) is not int or max_vector_bytes < 1
                or type(max_workspace_bytes) is not int or max_workspace_bytes < 1):
            raise SubBitError("rectangular memory bounds must be positive integers")
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=self.cores[0].dtype, device=self.cores[0].device)
        if x.ndim not in (1, 2) or x.shape[-1] != self.input_width:
            raise SubBitError("activation last dimension differs from rectangular input axis")
        if x.dtype != self.cores[0].dtype or x.device != self.cores[0].device:
            raise SubBitError("activation dtype/device differ")
        batch = 1 if x.ndim == 1 else x.shape[0]
        if batch < 1 or (x.numel()+batch*self.output_width)*x.element_size() > max_vector_bytes:
            raise SubBitError("rectangular activation/output memory budget exceeded")
        if self.workspace_estimate_bytes(batch) > max_workspace_bytes:
            raise SubBitError("rectangular contraction workspace budget exceeded")
        if not bool(torch.isfinite(x).all()):
            raise SubBitError("nonfinite rectangular activation")
        # State: [batch, bond, output prefix, remaining input coordinates].
        # The input's mixed-radix order is the ordinary row-major flattening.
        state = x.reshape(batch, 1, 1, self.input_width)
        remaining, outputs = self.input_width, 1
        for core, out_mode, in_mode in zip(self.cores, self.output_modes, self.input_modes):
            remaining //= in_mode
            view = state.reshape(batch, core.shape[0], outputs, in_mode, remaining)
            stage = torch.tensordot(view, core, dims=([1, 3], [0, 2]))
            # stage: [batch, old outputs, remaining inputs, new output, bond].
            outputs *= out_mode
            state = stage.permute(0, 4, 1, 3, 2).contiguous().reshape(
                batch, core.shape[3], outputs, remaining)
        result = state.reshape(batch, self.output_width)
        return result[0] if x.ndim == 1 else result

    def dense(self, *, max_elements=65_536, max_workspace_bytes=512*1024*1024):
        """Tiny reference expansion only; the real 5120-by-48 target is barred."""
        if (type(max_elements) is not int or max_elements < 1
                or self.virtual_coefficients > min(max_elements, 65_536)):
            raise SubBitError("rectangular dense expansion prohibited")
        if type(max_workspace_bytes) is not int or max_workspace_bytes < 1:
            raise SubBitError("rectangular dense workspace bound must be positive")
        torch = _torch()
        state = self.cores[0].new_ones((1, 1, 1))
        outputs, inputs = 1, 1
        for core, out_mode, in_mode in zip(self.cores, self.output_modes, self.input_modes):
            next_elements = outputs*inputs*out_mode*in_mode*core.shape[3]
            estimate = (state.numel()+2*next_elements)*state.element_size()
            if estimate > max_workspace_bytes:
                raise SubBitError("rectangular dense staging memory cap exceeded")
            stage = torch.tensordot(state, core, dims=([2], [0]))
            outputs *= out_mode
            inputs *= in_mode
            state = stage.permute(0, 2, 1, 3, 4).contiguous().reshape(outputs, inputs, core.shape[3])
        return state[:, :, 0]
