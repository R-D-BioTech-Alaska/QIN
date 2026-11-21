# QIN Capability Gate — 2026-11-20 (Alaska local date)

**Scope:** empirical operator execution, GPU/CPU scaling, TT-SVD compression,
gradient learning, Tripair ablation and recursive addressing. Hardware:
RTX 4080 16 GiB-class, PyTorch 2.6.0 CUDA 12.4, four CPU threads.
This report is not a Qwen4 language quality or pretrained-model parity result.

## Exactly what was established

1. **Actual computation on a logically enormous structured operator.**
   An MPO with 20 binary sites per axis represents a 1,048,576 × 1,048,576
   numerical operator, corresponding to 1,099,511,627,776 logical
   coefficients. The measured rank-one operator holds 80 FP32 core
   scalars (320 raw bytes). The input vector requires 4 MiB and CUDA's peak
   tensor allocation was about 34 MB. The dense matrix was **never** created;
   hypothetical dense FP32 storage would require 4 TiB.

2. **RTX 4080 execution of that operator.**
   Median warm timing of QIN's original general contraction was 7.6398 ms
   (six samples) and 105.8718 ms on the CPU (four samples). After a
   dedicated rank-one contraction dispatch, the same input and factors
   took 4.2500 ms (GPU) and 18.0166 ms (CPU). The GPU result equals a
   separately ordered factor-by-factor contraction to the precision tested;
   max absolute disagreement with the original generic computation in a
   matched kernel A/B was approximately 7.15e-7. Gradient equivalence was
   verified in double precision. The independent factorized GPU reference
   was 3.2055 ms in the optimized run, so further optimization remains.
   Timing is sensitive to warmup, thread scheduling, GPU load and run order.

3. **Highly structured matrices can compress nearly losslessly; random
   ones generally cannot.** A 32 × 32 exact Kronecker teacher with 1,024
   coefficients was compressed to 20 scalar MPO cores: **51.2× fewer
   stored scalars** with numerical relative error below report precision.
   A seeded Gaussian 32 × 32 matrix under the same rank-one limit had
   97.905% relative Frobenius reconstruction error. Rank-eight compression
   still had 64.563% error and only a 1.88× scalar reduction. Rank sixteen
   achieved accurate reconstruction but used 1.53× **more** scalar storage
   than the original matrix. Never extrapolate the Kronecker compression
   ratio to arbitrary pretrained language weights.

4. **A compact operator can train and generalize.** On an independent
   32-dimensional synthetic structured teacher, a 20-scalar MPO trained
   for 220 Adam steps on 256 input vectors reduced relative error on
   **128 held-out vectors** from 0.1892568 to 0.0000010 with the optimized
   kernel. Against an independently seeded random dense teacher, the
   same learner retained 0.9879152 held-out relative error. These are
   linear operator tasks, **not language training**.

5. **Tripair did not outperform every control.** On 240 held-out examples
   of a deliberately constructed classical phase-sign XOR task, a linear
   readout from full-phase Tripair's 14 Pauli observables scored 50.00%;
   phase ablation scored 91.25%, separable Tripair 48.75%, and a simple
   raw-angle linear baseline 51.67%. A hand-engineered classical feature
   directly matching the target relation achieved 100%. This test
   **does not** show a coherent routing advantage. In this setup the
   full-phase representation/readout is ineffective; the experiment must
   be redesigned/trained for the intended useful routing objective before
   production admission.

6. **Recursive SubBit computes coefficients at very large addresses**
   using a finite periodic procedural rule. An address whose bit index
   was 16,384 was evaluated in about 21.5 ms (single sample) without
   materializing an intervening array. Infinite-domain *addressability*
   does not supply infinite independently learned information or free
   access to every weight.

## Verification and reproducing results

Run within this repository:

    python -m pip install -e '.[native,test]'
    python -m pytest -q
    python benchmarks/capability_probe.py --steps 220 \
      --output benchmarks/results/capability_probe_recheck.json
    python benchmarks/rank_one_kernel_probe.py

The source of the original and optimized measurements is checked in:
- benchmarks/results/capability_probe_20261120.json
- benchmarks/results/capability_probe_optimized_20261120.json

The local RTX 4080 validated the optimized code, with 14/14 pytest tests
passing (including the new batched, gradient and CUDA rank-one regressions).
All result numbers were collected on the local Windows PC with the PyTorch
environment described above. The CI workflow additionally checks CPU code
at every GitHub push.

## Outstanding gates blocking a genuine multi-trillion-scale LLM

- **Real pretrained weight fidelity.** Test actual language-model expert
  matrices at multiple layers/tensor types; report reconstruction error,
  activation error and real perplexity before accepting compression.
  A read-only experimental Brain checkpoint could be enumerated, but
  the connector blocked QIN's cross-drive execution request. No real
  checkpoint compression result was obtained, and no private Brain
  weights were copied or uploaded.
- **A real tokenizer/decoder.** The current repository does not perform
  complete standalone Qwen4 model generation; public open-weight
  Qwen4-Max weights are unavailable as of the test date.
- **Native MoE expert training and sparse dispatch.** Establish held-out
  inference gains, active-expert working set, SSD load latency and
  end-to-end tokens/sec. The trillion coefficient benchmark uses a
  million-wide synthetic linear operator, not a practical transformer
  layer inferred from its advertised parameter count.
- **A trained controller.** Train Tripair on meaningful routing tasks and
  compare phase/separable/parameter-matched classical controls across
  independent seeds; fail closed when controls are better.
- **Stable throughput and resource limits.** Include GPU/CPU occupancy,
  RAM/VRAM peaks, dispatch cold/warm and sustained multi-token throughput.
  Do not multiply structural compression ratios and runtime speedups
  across unrelated workloads.

## Design conclusion

**SubBit/QTT-like representation is valuable where weight structure can be
certified, learned or distilled**. Tripair can control a very large generated
operator bank but the tested coherent head has not demonstrated a useful
task-level advantage. The next scientific gate is to preserve *real model
quality* while compressing *real learned weights*, not to increase the
virtual-coefficient counter alone.

Only the R-D-BioTech-Alaska/QIN repository is writable in this initiative.
QSA and Brain were consulted read-only.


## 2026-11-20: real pretrained Qwen3-MoE router matrix samples

A separate experiment opened the **existing local Qwen3-Coder 30B-A3B
fine-tuned GGUF** in read-only mode. The file's F32 router tensors were
decoded directly from their GGUF catalog offsets; the quantized expert
tensors and the original model file were not changed. The experiment
examined 12 deterministic 32x32 patches taken from distinct
\`blk.N.ffn_gate_inp.weight\` tensors across layers 0 through 44.
These are actual pretrained router-weight **patches**, not Qwen4 weights.

| Rank cap | Stored-scalar reduction | Median weight relative error | Median activation output relative error |
|---|---:|---:|---:|
| 1 | 51.20x | 0.779617 | 0.779256 |
| 4 | 4.571x | 0.564020 | 0.564738 |
| 8 | 1.882x | 0.387871 | 0.383320 |
| 16 | 0.653x (larger than original) | approximately 0 | approximately 0 |

All 12 patches failed the <10% weight-error threshold at ranks
1, 4 and 8. Rank 16 reproduces the patches but requires 1.53x as many
stored scalars as the original 32x32 matrices. **This directly rules out
promoting these particular real pretrained router patches to current
low-rank QIN without large numerical error.** No model-level language
metric or full model weight reconstruction was tested.

The machine-readable layer-by-layer summaries are stored at
\`benchmarks/results/qwen_router_compression_summary_20261120.json\`.
The complete 48-run diagnostics remain locally at
\`N:\QIN\benchmarks\results\qwen_router_weight_compression_20261120.json\`.
Source weight tensors were **not** checked into GitHub.

### Fail-closed gate

\`qin/admission.py\` adds \`admit_subbit_tensor()\`. It evaluates
whole-matrix reconstruction relative error *and* stored-scalar savings
over an ordered rank ladder. If no candidate meets **both** thresholds,
it returns \`selected="dense"\` and preserves the original representation.
This gate passed dedicated tests for an exactly structured teacher,
an unstructured matrix, and invalid admission settings.

The next meaningful experiment is training or distilling QIN-native
structured MoE expert weights using real language losses, with independent
held-out perplexity and tokens/sec controls. Arbitrary pretrained matrix
patches should not be silently replaced by low-rank approximations.


## GPU bond-rank scaling across the trillion-coefficient operator

The rank-scaling benchmark exercised synthetic (not pretrained) full-rank
bond-2/bond-4/bond-8 MPO cores at the same 20-site, 2^40 logical coefficient
shape. The following RTX 4080 measurements are warm medians of five independent
matvec timings at each rank:

| MPO bond rank | Stored FP32 core values | GPU median | CPU median | CUDA peak allocated |
|---:|---:|---:|---:|---:|
| 1 | 80 | 4.0751 ms | 31.0337 ms | 29.8 MB |
| 2 | 304 | 5.3699 ms | 273.1106 ms | 54.7 MB |
| 4 | 1,184 | 5.4235 ms | 363.4672 ms | 88.2 MB |
| 8 | 4,672 | 6.1556 ms | 677.5261 ms | 155.3 MB |

All measured CPU/CUDA outputs passed a relative numerical parity gate of
5e-4 or better. Peak allocated bytes are PyTorch process-level measurements,
not model-wide resident-memory claims. These numbers support the RTX 4080
execution potential of higher-bond structured operators, but do not
establish model quality, SSD streaming efficiency, or tokens/sec.

The complete method and 16 CPU/GPU combinations are in:
- `benchmarks/rank_scaling_probe.py`
- `benchmarks/results/rank_scaling_20261120.json`

The overall admission conclusion is unchanged: there is a real performance
benefit **when mathematical structure exists**, but arbitrary pretrained
router patches in the measured Qwen3-MoE checkpoint did not meet fidelity
and storage gates. The most valuable next gate is quality-preserving
native structured training or real-activation distillation with
source-disjoint language evaluation.
