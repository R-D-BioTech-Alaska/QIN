# QIN project goal and operating contract

QIN is the owner's original memory-inference engine. Its practical purpose
is to execute local models with explicitly managed SSD, RAM, and VRAM,
retain useful weights between tokens, and provide usable local chat and an
OpenAI-compatible API. The original request described functionality in the
direction of WiCi Infer, implemented as editable original QIN code.

## Selected model and scope

- Use the installed `huihui_ai/Qwen3.8-abliterated:27b` checkpoint. Its GGUF
  architecture is `qwen35`: 64 main layers, 48 Gated DeltaNet and 16 attention.
- Its pretrained dense/hybrid execution requires layer streaming and cache
  scheduling. Do not apply the older Qwen3-Coder MoE expert topology to it.
- The original staged checkpoint is read-only. Cache its packed weights in
  memory; do not rewrite or upload pretrained model weights.
- Only QIN is writable. Brain and QSA are architectural references.

## Definition of working memory inference

1. Actual native model generation uses one persistent, source-bound memory
   provider shared by all decoder projections, norms, convolution kernels,
   and sparse embedding reads.
2. RAM/VRAM admission obeys explicit budgets and current available memory.
   Nonresident weights execute through bounded staging and decode workspace.
3. Successive tokens reuse cached weights and carry recurrent/KV state.
   An unrelated request resets sequence state without discarding weight memory.
4. The checkpoint's exact tokenizer and chat template produce usable raw
   completions and chat through the same runtime.
5. Real output comparisons, cold/warm timing, transfer/source counters, and
   actual memory peaks establish the result. A synthetic component test or
   one isolated next-token match does not establish this complete goal.

## SubBit and Tripair remain part of the research direction

The structured operators, recursive addressing, lexical encoding and Tripair
control are retained. Their future admission into learned model computation
requires evidence for the particular representation and task. A failed
low-rank TT-SVD approximation is not a test of every QSA/Brain mechanism.
Conversely, virtual coefficient counts do not establish independently
trained language capacity. Do not silently replace real weights with
untrained structured operators or describe ordinary cache acceleration as
a SubBit/Tripair quality result.

## Continuation discipline

Extend the existing runtime and its weight-provider interface. Keep the
original streamed projection as a numerical reference. Advance the usable
memory-inference path; do not restart a competing decoder or repeatedly
substitute research receipts for a functioning local application.
