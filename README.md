# QIN — Quantum Inference Network

An original R&D BioTech Alaska inference project exploring extremely large
structured models using SubBit tensorized operators and coherent Tripair
control. QIN is the sole writable repository for this initiative. QSA and Brain
are read-only architectural references.

## Current verified research target

One 20-site binary matrix-product operator addresses 2^40 =
1,099,511,627,776 logical coefficients. Its rank-one Kronecker-chain test has
80 stored float64 scalars (640 raw core bytes), not a trillion independent
stored scalars. A Tripair-selected bank with two such operators addresses
2,199,023,255,552 virtual coefficients using 160 scalars / 1,280 raw bytes.
QIN computes selected weights and structured matrix-vector products without
constructing the dense logical weight matrix.

This is a working synthetic demonstration of conditional *representational*
scale, not a claim of a trained trillion-parameter language model, unlimited
classical information, or exponential speed on arbitrary tasks.

## Implemented

- Bounded, differentiable rank-one and rank>1 QTT/MPO-style virtual weights
- Exact coefficient queries and structured dense-vector matvec
- TT-SVD compression of small dense matrices with full reconstruction gate
- Three-qubit coherent Tripair with 14 QSA-compatible Pauli observables,
  phase-ablation and classical-separable reference modes
- Neutral-by-default Tripair gating to multiple huge operator banks
- Brain six-trit per byte parity codebook and three-byte lexical cells,
  including six coherent Tripair slices per cell
- Qwen-shaped structured MoE gate/up/down kernels, opt-in only
- Automated dense numerical, autograd, codebook and routing tests

## Run

Python 3.10 or newer:

    python -m pip install -e '.[native,test]'
    python -m pytest -q
    python -m qin status
    python -m qin subbit-demo --bits 20 --banks 2

This repository's initial integration focuses on the QSA/Brain structural
kernel. Earlier QIN Qwen4 gateway work exists as a separate candidate
package; that API path is not represented here as locally verified
Qwen4 language generation. Do not overwrite a working Qwen4 deployment with
this experimental branch without explicit model-parity tests.

## Engineering requirements for a real multi-trillion-scale model

1. Train/distill structured expert operators using actual matched weights and
   task-relevant objectives. Generic random dense weights fail low-rank gates.
2. Preserve structure through matvec and, where possible, activations;
   otherwise activation transfer and bandwidth can dominate.
3. Implement native CUDA kernels, SSD streaming, rank-adaptive residuals, and
   source-identified, bounded cache admission.
4. Train Tripair control and compare phase ablation, a separable control, and
   parameter-matched classical routing on held-out tasks.
5. Complete Qwen4-Exp's full local decoder and compare real checkpoint
   token outputs before claiming language inference.
6. Measure quality, bytes, VRAM, RAM, cold/warm tokens/sec and SSD I/O on
   target hardware. Report virtual coefficient count separately from stored
   independent trainable scalars.

Read docs/ARCHITECTURE.md for sources and the exact acceptance boundaries.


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


## Measured capability and safe compression

See [QIN Capability Gate 2026-11-20](docs/QIN_CAPABILITY_GATE_20261120.md)
for local RTX 4080 trillion-coefficient contraction, structured training
with held-out vectors, Tripair ablation, and actual Qwen3-MoE pretrained
router-weight compression results. The result is **conditional structured
representation**, not a currently functional trillion-trained-parameter
language model.

\`qin/admission.py\` preserves dense weights unless the bounded MPO
reconstruction error and stored-scalar savings **both** pass.
