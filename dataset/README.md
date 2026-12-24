# TPU kernel bench dataset (v0, 2026-11-26)

Kernel problems for TPU v7x taken from public models, organized in levels like KernelBench (L1 to
L3) and fastkernels (L4 = multi-layer), with model-derived shapes and a per-problem workload list like
SOL-ExecBench and FlashInfer-Bench. An agent gets the problem's README (the contract) and writes a JAX
or Pallas `run(**inputs)`; `tkb.harness` checks it against a float64 NumPy reference on every workload
and times it against the plain-JAX baseline.

## Contents

60 problems (43 generated here, 17 curated from `../tasks/`), 235 workloads, 150 of them timed.

| Level | Generated | Curated | Examples |
|---|---:|---:|---|
| L1 primitive | 20 | 3 | FP8 block-scaled and MXFP4 linear, RMSNorm (3 variants + VJP), RoPE (Llama-3 scaling, partial, YaRN interleaved, YaRN), routers (softmax top-k, DeepSeek grouped sigmoid, gpt-oss top-k softmax), SiLU/GELU/clamped SwiGLU, causal conv1d, scaled embedding, bf16 GEMM at projection shapes |
| L2 fusion | 15 | 10 | GQA prefill and decode attention, sliding-window and sink attention, absorbed MLA decode, QKV + q/k norm + RoPE, SwiGLU MLP and its VJP, MoE experts (Qwen3, DeepSeek EP shard), gpt-oss MoE block, Gated DeltaNet prefill, LM head greedy argmax |
| L3 layer | 8 | 0 | full decoder layers: Llama-3.1-8B decode and prefill, Qwen3-4B, Qwen3-30B-A3B, Qwen3.5-27B GDN, DeepSeek-V3 dense MLA, Gemma-3 sliding prefill, gpt-oss |
| L4 stack | 0 | 4 | dense, verify, MoE and hybrid multi-layer decode (megakernels) |

Phases among the generated problems: 41 serving (9 decode, 7 prefill, 25 both) and 2 training (VJP);
the curated set adds 4 training problems.

Models (configs and transformers source pinned at `8e094f8970a60ca83052e2c199783b247b8fc13e`):
Llama-3.1-8B, Qwen3-4B, Qwen3-30B-A3B, Qwen3.5-27B, DeepSeek-V3, Gemma-3-27B, gpt-oss-20b. The
curated tasks add Kimi-K3, DeepSeek-V3.2, Llama-3.2-1B and Qwen3.5-2B shapes.

## How it was built

1. **Model math** (pi agents, one per model): the HF config and modeling source, digested into a card
   of constants, layer composition and per-operator formulas with line references.
2. **Catalog** (Claude): one problem per distinct contract. A model whose constants differ (eps, RoPE
   scaling, window, scale) gets its own problem; models that share a contract share a problem with one
   workload each. Phases: prefill, decode, and training for the ops RL on TPU needs.
3. **Drafts** (pi agents, 9 batches) following `CONVENTIONS.md` and two hand-written gold problems.
4. **Checks**: `tests/test_dataset.py` (NumPy only) requires that the reference passes its own check,
   that a zero output fails, and that every mutant (a plausible wrong implementation listed in
   `mutants.py`) fails on at least one correctness workload. `validation/check_dataset.sh` runs each JAX
   baseline against the reference on every workload on CPU. An independent pi audit compared every
   reference with the HF source; Claude checked each finding and fixed the confirmed ones.

## Files

- `problems/L<level>/<name>/`: one problem in the task format of `../tasks/` (see `CONVENTIONS.md`).
- `tkb-v0.jsonl`: one self-contained row per problem (generated and curated), written by
  `build_manifest.py`; load with `datasets.load_dataset("json", data_files="tkb-v0.jsonl")` (requires `pip install datasets`).

## Validation (CPU devbox, 2026-11-26)

Covers the first 41 generated problems (the two quantized L1 problems came later; see
"Quantized weights and real inputs" below).

- `tests/test_dataset.py`: 41 of 41 problems pass; every mutant is rejected.
- `validation/check_dataset.sh`: 41 of 41 JAX baselines match the reference on every workload, at
  production sizes, four input sets each.
- What the checks caught and fixed: 3 L3 layers whose RoPE did not repeat the 64 frequencies over the
  128 dims, a sink attention that indexed `[b, h, t]` as `[b, t, h]`, two baselines with call or
  broadcast errors, a workload with 63 sequence lengths for batch 64, bf16-computed SiLU/GELU in
  baselines (torch computes them in float32), L1 bounds too tight for 1 to 2 bf16 steps, and (from
  the HF audit) router logits, routing weights, GDN beta and gpt-oss sinks that must be bf16 values,
  plus tie rules too narrow for a solution that rounds a router logit to the neighbouring bf16 value.

## TPU validation (v7x 2x2x1, JAX 0.12.1, 2026-11-26)

Covers the first 41 generated problems plus the three newer megakernel stacks (the two quantized L1
problems came later; see "Quantized weights and real inputs" below). Records:
`../results/validation-dataset-2026-11-26/` (removed in the paper repo cleanup; originally per problem: `error-calibration.json`, two fresh
timing processes `baseline1/2.json`; `timing-summary.json`). Float64 references were computed once per
input set on the pod's CPU and cached (`TKB_REF_CACHE`, `validation/precompute_references.py`) while a
keepalive held the TPU; `validation/run_dataset_tpu.sh` then ran calibration and timing.

- **Correctness:** every plain-JAX baseline of the first 41 generated problems (and the megakernel stacks
  `dense_decoder_stack_verify`, `hybrid_gdn_stack_decode`, `moe_decoder_stack_decode`) passes on every
  workload and input set; all 106 timed workloads had every timed output checked. Tolerances are now
  `"calibrated": true` with the measured worst error in each `coverage`.
- **What the TPU run changed** (CPU checks had passed all of these):
  - `moe_decoder_stack_decode`: the baseline's expert-weighted sum had no `Precision.HIGHEST`; TPU runs
    a float32 einsum as one bf16 pass, so routing flipped on 1 to 2 tokens per 32. Fixed in the baseline;
    hidden error went from 60x to 0.0025x of the bound.
  - `swiglu_mlp_bwd`: a float32 x bf16 weight-gradient matmul runs at bf16 on TPU (as bf16 training
    does), 1 to 2% of the gradient's scale; `dw` bounds are `atol=1.5` and the correctness workload has
    257 tokens so the mutants still fail.
  - Attention outputs land 1 to 2 bf16 steps from HF: GQA decode/prefill `atol` 0.005 to 0.02; Gemma
    sliding attention `atol` 0.001 to 0.02, with a new `window_edge_uniform` workload (uniform attention
    over spikes) that catches a window one key too wide.
  - gpt-oss router ids flipped where two logits were one bf16 step apart: ties are now gaps under two
    bf16 steps of the logit. `moe_layer_gptoss` and `gemma3_27b_layer_prefill_sliding` allow 1% of
    elements outside (measured 0.5% and 0.24%, at most 4.2x); DeepSeek RoPE allows 0.1% (TPU cos/sin
    near position 160k).
- **Timing floor:** median plain-JAX time per timed workload is 0.26 ms (L1), 1.8 ms (L2), 1.6 ms (L3),
  3.2 ms (stacks). The two fresh processes differ by 1.3% at the median. 24 workloads (L1 and L2, all
  under 0.25 ms) are dispatch-bound, with spreads up to 30%: they check correctness but say little
  about kernel speed until enlarged or timed in a loop; every other workload is within 14%.
- Not run: no solution or shipped kernel was timed against these baselines yet (no rungs).

## Lean cross-check (2026-11-27)

[HJSang/tpu-kernel-lean](https://github.com/HJSang/tpu-kernel-lean) (commit `5de6b08`) proves sglang-torchtpu
Pallas kernels against exact formulas: RMSNorm (plain, Gemma, with residual, gated), matmul, per-head
norm + NeoX RoPE given a cos/sin table, and the attention row (online softmax); its PR 1 (commit
`22d1a53`) adds the sigmoid + bias router top-k. `lean_coverage.json`
labels every one of the 60 tasks:

| Status | Tasks | Meaning |
|---|---:|---|
| checked | 20 | the Lean formula, transcribed in `tests/lean_formulas.py`, passes the task's own check against its reference on the correctness workloads |
| partial | 19 | some pieces are proved (norms, matmuls, RoPE, attention), others are not (activations, routers, recurrences, sinks); not cross-checked |
| none | 21 | no theorem covers the operator |

`tests/test_lean_crosscheck.py` runs the check and a negative control: with the Lean prediction as the
reference, every mutant that the task reference rejects on the covered outputs is rejected too. All 20
agree, with two contract differences inside tolerance:
- `add_rmsnorm`: the proved residual kernel normalizes the unrounded fp32 sum; HF (and this task)
  normalizes the bf16-rounded sum.
- RoPE tasks: Lean covers the rotation given a table; how the table is built (theta, Llama-3 scaling,
  YaRN) has no theorem, so the cross-check takes the frequencies from the task reference.

One shipped kernel is proved: `moe_router_topk_decode` vendors sglang-torchtpu's `router_topk.py` at
`9836f74c7a`, and tpu-kernel-lean `RouterTopk` (commit `22d1a53`, HJSang/tpu-kernel-lean PR 1, not merged
yet) proves that file's `pallas_call` on all three code paths, bit for bit over opaque float ops, with ties
going to the lowest expert id. The other shipped kernels are not proved: the remaining Lean proofs are of
other sglang-torchtpu kernels, the flash attention proof is algorithm-level, and the manual-DMA,
SparseCore and multi-device kernels (Tokamax, ragged paged attention, ragged gather-reduce, EP MoE) are
outside the Lean model. The Tunix log-softmax is a plain `pallas_call` that could be proved next.

## Quantized weights and real inputs (2026-11-27)

- `fp8_block_linear_deepseek`: DeepSeek-V3 W8A8 (e4m3 weights with 128 x 128 float32 block scales, run-time
  per-token-group activation quantization). Activation scales are powers of two (UE8M0): with float scales,
  XLA's `x * (1/s)` rewrite of `x / s` flipped e4m3 rounding ties and changed outputs by up to 7%, so no
  two correct implementations agreed. Lean-checked against the block-scaled matmul theorem.
  **Open on TPU:** the baseline matches the reference on CPU, but on TPU v7x the 50x-outlier token's row
  is about 2.3% off (26x the bound on 0.3% of elements); the activation scales, the quantized activations
  and the fp8 to bf16 weights all matched NumPy on the TPU, and four dot formulations gave the same error
  (`../results/validation-2026-11-28/debug_fp8*.py`, removed in the paper repo cleanup). Not yet explained; do not score this problem on TPU.
- `mxfp4_linear_gptoss`: gpt-oss expert weights in MXFP4 (two e2m1 values per byte, low nibble first,
  one e8m0 exponent per 32 inputs). Passes on TPU v7x.
- Real activations: `fixtures/qwen3_4b.npz` holds Qwen3-4B activations on real text (prose and code),
  captured by `../validation/capture_activations.py`: the residual stream entering layers 2, 18 and 34
  (channel 4 reaches 4192 at a row rms of 5.5, max/rms 767; random normals give about 4.5), per-head
  queries entering q_norm, the layer-18 gate/up projections, and the matching norm weights.
  `rmsnorm_eps1e-6` and `silu_and_mul` have correctness workloads that replay them; they pass on TPU v7x.

## Status and limits

- Tolerances are calibrated on one TPU v7x node and the plain-JAX baseline only; a Pallas kernel may
  land elsewhere inside them. Production input distributions are not covered.
- No problem has a shipped TPU kernel yet except some curated tasks; the floor is the plain-JAX
  baseline.
- Weights are random; shapes are real. Routing, positions and cache lengths are synthetic.
- Only the L2/L3 gpt-oss and DeepSeek problems use dequantized bf16 weights; the two L1 quantized
  problems (`mxfp4_linear_gptoss` and `fp8_block_linear_deepseek`) model the MXFP4 and FP8 formats.
