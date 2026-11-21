# QIN — Quantum Inference Network

An original R&D BioTech Alaska inference project exploring extremely large
structured models using SubBit tensorized operators and coherent Tripair
control. QIN is the sole writable repository for this initiative. QSA and Brain
are read-only architectural references.

## Current selected model — existing Qwen3.8 abliterated 27B

The **actual owner-selected model** is already installed on the workstation
under Ollama ID `huihui_ai/Qwen3.8-abliterated:27b` (27,320,697,856
parameters, Q4_K_M, GGUF `qwen35`). It is a **dense hybrid**
64-main-layer model (48 Gated DeltaNet + 16 full-attention) with one
auxiliary MTP block, 5,120 hidden width and 17,408 FFN width.

Do **not** confuse it with the older **Qwen3-Coder 30B-A3B MoE** experiment
later in this README. That older checkpoint is **not** the selected target.

QIN has recorded **five real reference prompts with five correct answers**
from this installed Qwen3.8 model. **Ollama performed those reference
generations; QIN does not yet perform native Qwen3.8 text generation.**
The model's weights are stored on `I:` outside BrainBridge's currently
approved project roots. The checkpoint was not downloaded, moved or
modified.

```powershell
cd N:\QIN
py -3 -m qin qwen38-model-info
py -3 -m qin qwen38-reference --prompt "What is 17 multiplied by 19? Answer with the integer only."
py -3 .\benchmarks\qwen38_reference_suite.py
py -3 -m pytest -q
```

Read
[the corrected Qwen3.8 capability gate](docs/QWEN38_ABLITERATED_ACTUAL_MODEL_GATE_20261120.md)
for exact metadata, benchmark results, limitations, and native next steps.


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

`qin/admission.py` preserves dense weights unless the bounded MPO
reconstruction error and stored-scalar savings **both** pass.


## Legacy component experiment: abliterated Qwen3-Coder (not selected Qwen3.8)

**Earlier, separate test model: not the currently selected Qwen3.8 checkpoint**,
not Qwen3.8-Flash-Next or a remotely served Qwen4 model.

- Ollama ID: `huihui_ai/qwen3-coder-abliterated:30b-a3b-instruct-q4_K_M`
- Architecture: `qwen3moe`, **30,532,122,624** GGUF logical parameters
- 48 MoE blocks, 128 routed experts/block, 8 selected experts per token
- File: `N:/Ollama/Models/blobs/sha256-9fddd9b57b678ca9f9f7b07b02c6f7107bc0f8b307e2383a68cf7a513e6ae0f5`
- GGUF bytes: 18,556,688,736. **No model files or pretrained weights in GitHub.**

QIN now indexes the local GGUF file, checks the Ollama manifest link,
decodes Q4_K/Q6_K **selected** pretrained expert matrices, loads FP32
router weights, and executes the native 8-expert MoE weighted sum on
CPU and RTX 4080 without Ollama inference.

Read-only commands from `N:\QIN`:

```powershell
py -3 -m pip install -e ".[native,test]"
py -3 -m pytest -q
py -3 -m qin model-preflight
py -3 -m qin abliterated-expert --layer 0 --expert 0 --device cuda
py -3 .\benchmarks\verify_qwen3_routed_layer.py
```

Current **acceptance scope** is real weight decoding and *one MoE layer*
using a seeded synthetic 2,048-dimensional activation. Full
autoregressive text generation requires the embedding/tokenizer,
full 48-layer attention/normalization stack, KV cache and sampling.
Do not claim language-model parity, quality or tokens/sec from this
single-layer test. See
`docs/LOCAL_ABLITERATED_QWEN3_NATIVE_GATE_20261120.md`.


### Copy exactly two selected Qwen3.8 blobs, not the whole Ollama store

Do **not** copy `I:\AI\Q3_K-GGUF`: it contains unrelated models and may be hundreds of gigabytes. The approved transfer script selects **only the two SHA-256-named files** in Ollama's verified `Qwen3.8-abliterated:27b` Modelfile and preserves the original installation. Its target is `B:\QELM-Training\Brain\QIN_MODEL_STAGING\Qwen38Abliterated`, with about 84 GB of verified free space on `B:`.

Run exactly:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "N:\QIN\scripts\COPY_QWEN38_TO_QIN_STAGING.ps1"
```

See [the exact two-blob staging handoff](docs/QWEN38_MODEL_STAGING_HANDOFF.md) for integrity gates and QIN's follow-up native matrix-row test. This does not establish a complete native qwen35 decoder or SubBit language-quality improvement.


## QIN v0.6 — Native staged Qwen3.8 research decoder

The owner has **successfully staged and SHA-256 verified both exact files**
from their existing abliterated Qwen3.8 27B checkpoint on approved
`B:\QELM-Training\Brain\QIN_MODEL_STAGING\Qwen38Abliterated`.

QIN's new code directly reads the model's real Q4_K/Q6_K tensors and
executes its pretrained components without Ollama inference:
- Complete 5,120→17,408→5,120 SwiGLU feedforward sublayer
- Real 48-head Gated DeltaNet recurrence with convolution and state
- Real gated 24-query/4-KV head full attention with 64-d partial RoPE
- Input token-embedding lookup and multi-block decoder integration
- Bounded direct real-weight SubBit fidelity/admission experiments
- Optional **one-layer** FP16 CUDA cache, warm 1.84 ms measured
- GGUF token-ID labels, including actual special-token numbering

Both layer types passed CPU/CUDA numerical checks on the actual staged
weights; the first four consecutive pretrained layers ran on the RTX 4080.
The verified component results and the **failed post-hoc SubBit
compression** tests are documented in
[the native real-model engineering report](docs/QWEN38_NATIVE_REAL_EXECUTION_20261121.md).

**First complete native Qwen3.8 next-token prediction verified:** QIN
executed 64 genuine pretrained main layers plus the 248,320-logit
head with no Ollama inference. An initial wrong output was traced to
incorrect Gated DeltaNet query/key-head indexing, fixed to match
`head_index % 16` in the independent llama.cpp CUDA implementation.
QIN's corrected native next-token ID **30350**, decoded `ال`,
matches the independent local Ollama prediction `ال` for the exact
one-token input ID151644. The corrected cold pass took **503.7 seconds**.

This is precisely **one-token output parity**, not full logits parity,
sustained text generation, held-out language-quality equivalence, or
a trained SubBit/Tripair improvement. See
[the explicit failed-before/passed-after parity record](docs/QWEN38_NATIVE_TOKEN_PARITY_DIAGNOSIS_20261121.md)
and [the machine-readable evidence](benchmarks/results/qwen38_native_one_token_verified_compact_20261120.json).
The existing synthetic trillion-coefficient claims are separate and
do not establish independently trained language capacity.

Run with the existing staged model:

```powershell
cd N:\QIN
py -3 -m pytest -q
py -3 .\benchmarks\run_qwen35_delta_block.py
py -3 .\benchmarks\run_qwen35_attention_block.py
py -3 .\benchmarks\qwen38_four_block_probe.py
```

Only QIN source and result receipts are written. The original Ollama
store, Brain, QSA, and staged GGUF checkpoints remain untouched.
