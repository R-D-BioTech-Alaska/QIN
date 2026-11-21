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

Compilation and pure-Python artifact/count/compatibility checks were run in
scratch. Torch numerical and gradient tests require execution in the QIN test
environment; no success is claimed for unexecuted tests. The next step is to
execute those tests, then declare one bounded rectangular-bank fitting
experiment with unchanged admission gates. No fitting run is included here.

## Applying the isolated change

This candidate derives from the SHA-verified 175-file published snapshot,
before the separate prompt-batching edits. Apply only its targeted diff. Do
not copy the entire learned-projection file over a newer version: that would
discard the independently added `projection_batch` audit path. The targeted
diff changes only representation validation/loading above that provider.
