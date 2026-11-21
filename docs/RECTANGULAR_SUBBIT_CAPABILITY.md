# Optional rectangular SubBit capability

## Scope and evidence

This change adds an exact-shape MPO representation for a later controlled
experiment. It does not retrain, convert, enable, or replace the installed
pretrained projection. The existing source-bound learned artifact remains
unchanged and unqualified for replacement.

The saved bank-fit diagnostic reproduced the original learned fit and found
that even an oracle convex mixture of the two saved banks failed the existing
activation gate. It also identified 400 stored scalars in output slices that
the square 8192-output representation never used. The present change addresses
that structural layout issue. It makes no claim that a newly fitted
rectangular bank will satisfy the quality gate.

## Operator interface

`qin.rectangular_subbit.RectangularSubBitOperator` accepts cores shaped
`[left_rank, output_mode, input_mode, right_rank]`. Mode extents are bounded
integers in 1..16. Adjacent ranks must match, endpoint ranks are one, core
values must initially be finite FP32/FP64, and all cores share dtype/device.

The exact input and output dimensions are the products of their physical
modes. `matvec` accepts one vector or a batch and contracts the cores directly.
It has explicit vector/output and contraction-storage checks. The storage
estimate includes all explicit stages conservatively; it is not an allocator
reservation or a measurement of BLAS/autograd implementation overhead. The
tiny `dense` reference method has a hard 65,536-coefficient cap, which excludes
the real 5120-by-48 workload even if a caller raises its requested cap.

The declared initial layout is:

| Quantity | Value |
|---|---|
| Input modes | `[5, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]` |
| Output modes | `[1, 1, 1, 1, 1, 1, 3, 2, 2, 2, 2]` |
| Exact input width | 5120 |
| Exact output width | 48 |
| Interior bond rank | 4 |
| Scalars in one bank | 484 |
| Scalars in two banks | 968 |
| Unchanged routing head and biases | 30 |
| Total stored scalars | 998 |
| FP32 parameter bytes | 3992 |
| Forced padding on either axis | None |

The old two-bank artifact stores 1502 scalars. These counts do not measure
independent model capacity or establish comparative fidelity. In particular,
the two layouts do not have identical parameter counts. Any later comparison
must report that difference explicitly.

## Compatibility and admission

The existing `SubBitOperator` keeps its binary square behavior. Two read-only
shape properties allow `TripairSubBitBank` to validate actual matrix shapes
for either representation. Existing square experts and recursive operators
keep their original paths.

An optional learned-candidate field, `representation: "rectangular_mpo"`,
requires explicit `input_modes` and `output_modes`. Their products must exactly
match the source tensor dimensions. A rectangular candidate cannot also
declare the legacy `bits` field. Both core shapes and the complete scalar
count are checked, and the representation/modes are bound into the existing
candidate digest.

When `representation` is absent, the artifact still uses its original `bits`
and binary square padding. Existing JSON bytes and candidate digests need no
rewrite. Routing features continue to use the original unpadded activation
under all four controls. Tripair features, head dimensions, source binding,
activation/model quality gates, thresholds, and exact fallback are unchanged.

The existing distillation and saved-bank diagnostic scripts continue to
target the existing square artifact. They have not been silently repurposed
for the new representation. A later rectangular experiment needs a declared
student/serialization path using this operator and the same split discipline.

## Verification and remaining task

The new test file covers independent tiny Kronecker and nonseparable output
references, single/batched output, mixed-radix indexing, numerical autograd
checks for cores and input, full-size structural reachability, exact stored
counts, budget rejection before contraction, invalid modes/ranks/values,
Tripair shape checks, legacy artifact loading, and the four routing controls.
All tensor fixtures are explicitly synthetic. No real model weights are
materialized by these tests.

The Windows Python 3.11 workstation executed the selected CPU suite:
**115 passed, 0 failed, 0 errors and 0 skipped** in 7.08 seconds. The selection
covered rectangular and legacy SubBit operators, learned projection,
runtime prefill, rank-one operators, memory-option validation and the server.
It includes the numerical and autograd checks above. These are synthetic CPU
tests; the run requested neither model generation nor training. Source/test
hashes and the legacy artifact were unchanged during verification.
[R2 execution receipt](../benchmarks/results/qin_rectangular_subbit_verification_20261121_r2.json)

The preceding R1 run exposed three stale CLI assertions after application
startup began passing the `prefill_chunk_size` runtime keyword. Those
expectations were corrected before R2. The 115-test
result is this selected suite, not an aggregate with the overlapping CUDA or
earlier full-suite runs.

## Integration boundary and next experiment

The representation validation/loading changes coexist with the new
`projection_batch` shadow-audit path. The separate native prompt qualification
executed the saved square candidate 12 times in shadow mode, preserved the
exact native outputs and admitted zero replacements. The optional rectangular
representation was not fitted or used in those model runs.
[Prompt-memory verification](PROMPT_MEMORY_VERIFICATION_20261121.md)

A subsequent full-teacher capacity diagnostic found that the old square
layout's ninth cut and this rectangular layout's seventh cut share the same
960-by-256 unfolding and rank-4 constraint. The single-bank global relative
Frobenius error floor was 0.956354. A constant two-bank mixture has rank at most
8 at that cut, with a 0.919305 floor; this fixed-mixture bound does not apply to
activation-dependent Tripair routing. The relaxed SVD reconstructions are not
deployable operators, and their observed activation errors are not activation
lower bounds.

The diagnostic also found limited coverage of validation inputs by the
original training span. These results do not justify a repeat of the same
shared rank-4 fit based on padding removal alone. The next learned-operator
task must address capacity and calibration coverage before fitting a declared
candidate. One output-local SubBit layout has been proposed but is not
implemented or qualified. Existing coherent/classical routing controls,
source-binding, storage, activation-fidelity and model-quality gates remain
unchanged, including both 0.02 activation-error limits.

The exact-shape implementation and passing operator tests establish an
experimental representation; they do not establish learned language quality
or acceleration. No learned replacement has been admitted.
[Executed capacity evidence](MEMORY_INFERENCE_CHECKS_20261121.md#subbittripair-measured-capacity-boundary)

