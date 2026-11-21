# QIN SubBit / Brain / QSA integration evidence

## Source inspection (read-only)

QSA reference sources:
- https://github.com/R-D-BioTech-Alaska/QSA/blob/main/include/qubit/qqtt.hpp
- https://github.com/R-D-BioTech-Alaska/QSA/blob/main/include/qubit/qsemantic_tripair.hpp
- https://github.com/R-D-BioTech-Alaska/QSA/blob/main/docs/CAUSAL_RUNTIME.md

Brain's public README is historical and explicitly not the present native
runtime. Current private Brain read-only runtime references identified a
reversible physical three-byte cell, each byte using five ternary information
digits plus a parity trit, with 243 primary codewords and 13 escape codes.
Six depth slices use RY/RZ preparation and a CNOT ring to produce 84 Tripair
Pauli observables per lexical cell. That transport is not automatically a
compressed weight-storage format. The QIN modules independently implement
the documented transformations, not a copy of QSA or Brain source.

## MPO mathematical contract

For n sites and cores G[k] with axes [bond_L, out_bit, in_bit, bond_R]:

    W[row,column] = G[0][o0,i0] @ ... @ G[n-1][on-1,in-1]

where o and i are the binary digits of row and column, respectively.
Logical coefficient count 2^(2n); stored core scalars
4 * sum_k rank_left[k] * rank_right[k].

For n=20 and rank=1: 2^40 logical coefficients versus 80 stored scalars.
This relies on exact algebraic structure. Arbitrary independent pretrained
weights cannot generally be recovered from 80 scalars. The code explicitly
refuses unsupported dense expansion and validates bounded low-rank
conversion with complete numerical reconstruction checks.

Tripair controls which of these large operator *families* participates in
inference. Its amplitude count is not a ceiling on the address space of
procedural weights. The stored program and trained core degrees of freedom
remain finite for a finite deployed model.

## Engineering gates

- Real Qwen4 or other open-weight checkpoints: per-layer teacher outputs and
  numerical fidelity; train structured cores or use certified TT-SVD.
- Full native GPU structured matvec, rank-adaptive residuals and budgeted SSD.
- Source-disjoint language benchmarks and perplexity against baseline.
- Full/phase-ablation/separable and classical parameter-matched routing tests.
- End-to-end measured hardware costs, not just virtual parameter counts.
- Safe fallback for tensors that do not compress within declared accuracy
  and computational budgets.

QIN's current code proves the virtual-coefficient and small-matvec plumbing,
not a trained multi-trillion-parameter language capability.


## Recursive unbounded logical address layer

QIN recursive SubBit allows a finite procedural rule to define weight values
at every nonnegative integer coordinate pair. Its zero-padding identity
condition ensures each finite binary truncation yields exactly the same
coefficient at any shared address. QIN checks this against its MPO engine
up to the tested finite windows. A three-qubit Tripair state can control
which unbounded generator is active.

Example: querying row=column=2^4096 requires only a small number of stored
factors plus finite computation over a 4097-bit index, rather than a
2^4096-dimensional matrix. This is a meaningful form of unlimited logical
addressability, not infinite independent finite-precision model information.
These generated coefficients still require training and validation before
being promoted as meaningful language-model parameters.
