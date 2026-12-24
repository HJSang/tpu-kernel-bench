# Validation and development history

Dated validation logs and status entries moved from `README.md`.
Historical artifact directories cited below (`docs/rubrics-review/`, `results/tpu-v7x-2026-11-20/`, and `results/validation-*/`) were removed during the paper repository cleanup.

## 2026-11-19

Status: v0 skeleton, 2026-11-19. Design rules are in `docs/rubrics.md`; the research behind the tasks is in `docs/survey.md` (Parts 1-7).

## 2026-11-20

Verified on a TPU v7x (one `tpuq` 2x2x1 node, JAX 0.11.2), 2026-11-20. Raw results are in
`results/tpu-v7x-2026-11-20/`.

- The CPU self-check (23 tests) passes on a CPU devbox as of 2026-11-21, after two fixes: the KDA
  reference's gate-bias gradient summed over channels, and the MoE inputs were scaled so small that an
  all-zero output passed the tolerance (inputs now use fan-in scaling).
- All four tasks pass correctness for both the plain-JAX baseline and the upstream kernel, on every
  workload, with every timed output checked against the float64 reference.
- First timings (median ms, two fresh processes per side, 30 timed calls each):

| Task | Workloads timed | Upstream kernel vs XLA baseline | Process-to-process noise |
|---|---:|---|---:|
| `flash_attention_fwd` | 4 | 1.5x to 3.7x slower (default block sizes) | 13% |
| `flash_attention_bwd` | 3 | 4.4x to 6.7x slower (default block sizes) | 13% |
| `grouped_matmul_fwd` | 4 | 2.5x to 3.8x faster | 2% |
| `ragged_paged_attention` | 3 | 2.4x to 19x faster | 3% |

Read these as a smoke test, not as findings: one node, one session, placeholder shapes, several
workloads under 1 ms where dispatch overhead and noise are large, and the XLA baselines of the last two
tasks are naive (the 19x is against a slow gather-based baseline).

Three of the four tasks (`flash_attention_bwd`, `grouped_matmul_fwd`, `ragged_paged_attention`) were
drafted by a pi (Kimi) agent from the upstream kernel source; each has a `NOTES.md`. The upstream kernel
passing against each reference is the independent check of those drafts.

Tolerances: `flash_attention_fwd` and `flash_attention_bwd` are calibrated from measured error on the
TPU (see `task.json`); the backward task needs a matched-fraction rule because bf16 gradients put a few
elements per million outside any useful max-error bound. `grouped_matmul_fwd` and
`ragged_paged_attention` still have placeholder tolerances. Fused-loss tolerances have an initial
public-workload calibration; its scalar-loss tolerance overrides the task-level value. Lightning
Indexer indices require exact equality after sorting. SparseMLA uses a public-smoke-calibrated
`atol=0.005`, `rtol=0.01` bound with every element required to pass.

Three additional drafts have passed TPU correctness on all their public workloads, but are not part of
the original verified results above and have not cleared benchmark admission:

- `linear_softmax_cross_entropy_fwd_bwd`: sum-reduced loss plus activation and weight gradients, using
  Tokamax Pallas and public Tokamax smoke/benchmark shapes.
- `lightning_indexer_fwd`: paged FP8 Lightning Indexer retrieval over decode and mixed prefill batches,
  using Tokamax Pallas on TPU v7 or later.
- `sparse_mla_fwd`: the packed-cache SparseMLA consumer of the Lightning Indexer, including FP8/E8M0
  NoPE dequantization, BF16 RoPE, paged top-k gathers, attention sinks, fully padded retrieval, and
  SWA-state merging, with an independent float64 oracle and sensitivity checks.

The three validated drafts used JAX 0.12.1, libtpu 0.0.53.1, and Tokamax 0.0.18 at commit `9f1e8fb`.
Raw results and failure notes are in `results/validation-2026-11-20/` and
`results/validation-sparse-mla-2026-11-20/`; full-run JSON is under each task's
`results/<task>/20261120-*` directory. Two fresh processes ran 30 timed calls per workload:

| Draft task | Shipped Pallas vs strongest correct baseline | Noise threshold | Rung |
|---|---:|---:|---:|
| Fused loss, small / medium | 1.001x / 1.003x | 6.77% | R2 |
| Lightning Indexer, decode / mixed | 1.056x / 1.065x | 6.48% | R2 |
| SparseMLA, decode / mixed | 1.416x / 2.488x | 14.10% | R3 |

Materialized XLA is the fused-loss and SparseMLA floor; the indexer floor is plain XLA. These
sub-millisecond public smoke results establish correctness and evaluation plumbing, **not production
coverage or composed R4**. The first two show no standalone headroom; SparseMLA shows standalone R3
headroom against its current XLA baseline only. Production profiles, hidden independently optimized
controls, compile accounting, and unchanged composed call sites remain required.

## 2026-11-23

Four more drafts were added on 2026-11-23 from the second research round (survey Part 5). They pass
the CPU self-check (43 tests), and on TPU v7x (JAX 0.12.1, Tokamax 0.0.18, 2026-11-23) both the
plain-JAX baseline and the shipped kernel pass every workload, with tolerances calibrated from measured
error (records in `results/validation-new-tasks-2026-11-23-r2/`):

- `moe_router_topk_decode`: Kimi-K3 sigmoid + bias top-16 of 896 at decode batch sizes; shipped is a
  pinned copy of sglang-torchtpu's `router_topk_jax` (commit 9836f74c7a, under `tasks/moe_router_topk_decode/vendor/`).
- `ragged_gather_reduce`: MoE combine on SparseCore (TPU v7 only); shipped is Tokamax's low-level
  kernel, called directly to skip its small-input XLA fallback.
- `gdn_decode_conv_state`: Qwen3.5 serving decode, fused causal conv + Gated DeltaNet with state
  slots (TPU v6+); shipped is Tokamax `causal_conv1d_gated_delta_rule` in GDN mode.
- `token_logprob_fwd_bwd`: RL token log-probs from `[M, V]` logits with the VJP; shipped is a pinned
  copy of Tunix's `token_logprobs` (commit 06f9f30, under `tasks/token_logprob_fwd_bwd/vendor/`).

The CPU checks caught three bugs in the drafts, all fixed: an off-by-one in the router inputs, a
JAX `argsort(kind=)` call newer JAX rejects, and a GDN tolerance larger than its outputs.
The TPU run moved one more: the router weight bound went from 1e-6 to 0.5%, because XLA's sigmoid
rounds some scores to the neighbouring BF16 value.

Shipped kernel versus the fastest correct baseline, two fresh processes per side, 30 timed calls:

| Task | Speedup per timed workload | Noise threshold | Rung |
|---|---|---:|---:|
| `ragged_gather_reduce` | 1.40x, 1.18x, 1.31x | 1.9% | R3 |
| `gdn_decode_conv_state` | 1.35x, 4.9x, 23.9x | 11.5% | R3 |
| `moe_router_topk_decode` | 0.96x, 1.00x, 1.20x | 18.7% | R3 (noise) |
| `token_logprob_fwd_bwd` | 0.61x, 0.48x, 0.56x | 10.8% | R1 |

Read with care. Only the SparseCore combine shows a clean win with low noise. The GDN speedups are
against a naive per-token `lax.scan` baseline and need a stronger (chunked) XLA baseline before they
mean anything. Every router call takes about 0.23 ms for a few microseconds of work, so its timing is
dispatch, and its R3 is a single workload 1% past an 18.7% noise threshold. The Tunix log-prob kernel
is built for bitwise reproducibility, not speed, and is about twice as slow as XLA.

## 2026-11-24

A megakernel task was added on 2026-11-24 after the megakernel investigation (survey Part 6):
`dense_decoder_stack_decode`, one decode token through a 16-layer Llama-3.2-1B-shaped stack with random
weights, where a solution wins by streaming the next layer's weights while the current one computes. It
passes the CPU self-check (48 tests), and its unrolled plain-JAX baseline matches the float64 reference
on all five workloads on CPU JAX. It has no shipped kernel. On TPU v7x (2026-11-25) the unrolled XLA baseline
passes every workload (tolerance calibrated to 3%) at 1.40 to 1.93 ms per step, reading weights and cache
at 1.17 to 1.43 TB/s, while the same device sustained 2.83 TB/s in a copy: about 2x to 2.4x of room for a
kernel that streams at copy speed. No such kernel exists yet; records are in
`results/validation-dense-decoder-2026-11-25-r2/`.

## 2026-11-25

Three more megakernel tasks were added on 2026-11-25 (survey Part 7), each extending the dense task
along one axis it does not cover. None has a shipped kernel (all three later passed on TPU v7x and had
their tolerances calibrated on 2026-11-26; see below).

- `moe_decoder_stack_decode`: 8 Qwen3-30B-A3B-shaped MoE layers (128 experts, top-8); only the
  selected experts' weights need to stream. Activations are float32 so routing is well defined, and
  tokens whose router choice is within 2e-4 of a tie are marked NaN in the reference and not compared.
- `dense_decoder_stack_verify`: 4 or 8 speculative verify rows through the Llama-1B stack, causal within
  the block, plus the 128,256-token LM head and greedy argmax (near-tied argmaxes not compared).
- `hybrid_gdn_stack_decode`: the 24-layer Qwen3.5-2B text stack, 18 Gated DeltaNet layers and 6 gated
  full-attention layers; each request also streams 18 MB of float32 recurrent state in and out.

All three pass the CPU self-check (60 tests in total), and on CPU JAX (devbox, 2026-11-26) each
unrolled baseline matches its float64 reference on every workload, four input sets each:

- `moe_decoder_stack_decode`: worst element at 0.5x of the bound; the near-tie rule left 1 of 32
  tokens (b8) and 3 of 128 (b32) uncompared over the four input sets.
- `dense_decoder_stack_verify`: worst 0.52x (the bf16 rounding of new K/V rows); every greedy token
  matched and no row was near a tie.
- `hybrid_gdn_stack_decode`: tight at full depth. At 24 layers the worst elements reach 1.06x of the
  bound for hidden and K/V and 4.9x for the recurrent state, on at most 5e-5 of elements (the rule
  allows 1e-3 and 10x). TPU error will differ; calibrate there before trusting the bound.

## 2026-11-26

`dataset/` (2026-11-26) holds 43 more problems built from seven public models (Llama-3.1-8B, Qwen3-4B,
Qwen3-30B-A3B, Qwen3.5-27B, DeepSeek-V3, Gemma-3-27B, gpt-oss-20b) in levels L1 (primitive) to L3
(one decoder layer), and `dataset/tkb-v0.jsonl` exports them with the 17 tasks above (L4 = the
megakernel stacks): 60 problems, 235 workloads. See `dataset/README.md` and `dataset/CONVENTIONS.md`.

On TPU v7x (2026-11-26, `results/validation-dataset-2026-11-26/`) the first 41 dataset baselines and the
three newer megakernel stacks pass every workload, and their tolerances are now calibrated (details in
`dataset/README.md`).

## 2026-11-27

The curated drafts `kda_fwd_bwd` and `fused_expert_parallel_moe_fwd` failed their
first TPU run and were fixed on 2026-11-27; both now pass on TPU v7x (`results/validation-2026-11-28/`):
the KDA baseline indexed its per-batch segment ids `[B]` as `[B, 1]` (now a trailing axis), and the EP MoE
baseline's `lax.all_gather` stacked a device axis (`tiled=False` by default; now `tiled=True`).

Lean: `dataset/lean_coverage.json` maps all 60 tasks to the theorems of HJSang/tpu-kernel-lean (20 checked by
`tests/test_lean_crosscheck.py`, 19 partial, 21 none); see `dataset/README.md`. The vendored router of
`moe_router_topk_decode` is the one shipped kernel with a Lean proof.
