# Facts sheet for the TKB paper (single source of truth for numbers)

Every number in the paper must appear here with its source. Paths are relative to the repo root.
Writers: do not introduce a number that is not on this sheet; mark it [NEEDS SOURCE] instead.

## F1. Dataset (source: dataset/tkb-v0.jsonl, computed 2026-12-12; dataset/README.md)
- 60 problems: 43 generated (dataset/problems/) + 17 curated (tasks/). 235 workloads, 150 timed.
- Levels: L1 primitive 23 (20 gen + 3 cur), L2 fusion 25 (15 gen + 10 cur), L3 full decoder layer 8 (8 gen),
  L4 multi-layer stack ("megakernel") 4 (4 cur).
- Phase: prefill+decode 29, decode 15, prefill 10, train 6.
- Direction: forward 54, forward_and_vjp 3, forward+backward 2, backward 1 (6 problems include a backward pass).
- Source models (generated, HF configs pinned at transformers 8e094f8970a6): Llama-3.1-8B, Qwen3-4B, Qwen3-30B-A3B,
  Qwen3.5-27B, DeepSeek-V3, Gemma-3-27B, gpt-oss-20b. Curated tasks add Kimi-K3, DeepSeek-V3.2, Llama-3.2-1B, Qwen3.5-2B.
  Problem counts per model tag: llama31_8b 11, qwen3_4b 9, deepseek_v3 8, gpt_oss_20b 7, gemma3_27b 7, qwen35_27b 5,
  qwen3_30b_a3b 5, kimi_k3 2, deepseek_v32 2, llama32_1b 2, qwen35_2b 1, qwen35 1.
- Mechanism tags (raw, top): operator_fusion 37, mxu_alignment 23, vmem_tiling 21, weight_streaming 18, memory_bound 17,
  static_shape_buckets 10, vector_reduction 10, routing 8, recurrent_state 6, kv_cache 5, int32_indexing 3,
  in_place_state 2, paged_memory 2, sparsecore 1, collectives 1, fp8/fp4/block_scaling present.
- 13 curated tasks ship an upstream kernel (shipped.py): grouped_matmul_fwd, moe_router_topk_decode, ragged_gather_reduce,
  flash_attention_fwd, flash_attention_bwd, fused_expert_parallel_moe_fwd, gdn_decode_conv_state, kda_fwd_bwd,
  lightning_indexer_fwd, linear_softmax_cross_entropy_fwd_bwd, ragged_paged_attention, sparse_mla_fwd, token_logprob_fwd_bwd.
  Sources: Tokamax 0.0.18 (commit 9f1e8fb), JAX Pallas ops, sglang-torchtpu (router, commit 9836f74c7a), Tunix (commit 06f9f30).
- Tolerances calibrated from measured TPU error for 54 of 60 problems (52 flagged calibrated=true, plus flash_attention_fwd/bwd whose flag holds a TPU calibration note). Not calibrated (6): fp8_block_linear_deepseek, mxfp4_linear_gptoss, grouped_matmul_fwd, fused_expert_parallel_moe_fwd, kda_fwd_bwd, ragged_paged_attention.
- fp8_block_linear_deepseek: baseline off by ~2.3% on the 50x-outlier row on TPU (worst element 26x the bound on
  q_b_proj_prefill_2048, 0.005% outside there; largest share outside 0.33% on odd_tokens, worst 8.7x);
  unexplained; excluded from TPU scoring (dataset/README.md).

## F2. Construction pipeline (dataset/README.md "How it was built")
1. Model math cards (one pi agent per model) from HF config + modeling source with line refs.
2. Catalog (Claude): one problem per distinct contract.
3. Drafts by pi agents in 9 batches following CONVENTIONS.md and two hand-written gold problems.
4. Checks: reference passes own check, zero output fails, every mutant fails on >=1 correctness workload
   (tests/test_dataset.py); JAX baselines match the float64 reference on CPU at production sizes, four input sets each;
   independent pi audit vs HF source, findings confirmed by Claude.
- Bugs caught by checks (CPU): 3 L3 layers with wrong RoPE frequency repetition, sink attention index order, 2 baseline
  call/broadcast errors, a workload with 63 seq lengths for batch 64, bf16 SiLU/GELU in baselines, L1 bounds too tight,
  router/GDN/sink values that must be bf16.
- Bugs caught only on TPU (dataset/README.md): moe_decoder_stack_decode float32 einsum ran as one bf16 pass, routing flipped
  on 1-2 of 32 tokens (60x -> 0.0025x of bound after Precision.HIGHEST); swiglu_mlp_bwd dw at bf16 (1-2% of scale);
  attention 1-2 bf16 steps off HF; gpt-oss router id flips at one-bf16-step logit gaps.
- Curated drafts: flash_attention_bwd, grouped_matmul_fwd, ragged_paged_attention drafted by a pi (Kimi) agent from the
  upstream kernel source (docs/history.md 2026-11-20). CPU checks caught 3 bugs in the 2026-11-23 drafts; TPU moved the
  router weight bound from 1e-6 to 0.5% (XLA sigmoid rounds to neighbouring bf16).
- Real activations: dataset/fixtures/qwen3_4b.npz, Qwen3-4B residual stream at layers 2, 18, 34 on real text; channel 4
  reaches 4192 at rms 5.5 over the whole captured tensor (max/rms 767; random normals ~4.5). Not a per-row ratio:
  validation/capture_activations.py takes the rms over all elements, and a 2560-wide row caps max/rms at ~50.6.

## F3. Lean cross-check (dataset/README.md, dataset/lean_coverage.json)
- 60 tasks labelled: 20 checked, 19 partial, 21 none. Checked = Lean formula transcribed in tests/lean_formulas.py passes
  the task's own check; negative control: every mutant rejected by the reference is rejected by the Lean prediction.
- Two contract differences within tolerance: add_rmsnorm (Lean normalizes unrounded fp32 sum; HF the bf16-rounded sum),
  RoPE table construction not covered.
- One shipped kernel proved: moe_router_topk_decode's vendored sglang-torchtpu router, bit for bit over opaque float ops,
  all three code paths, ties to lowest expert id (HJSang/tpu-kernel-lean PR 1, commit 22d1a53, not merged).

## F4. Harness and scoring (README.md, tkb/harness.py, tkb/score.py, docs/rubrics.md)
- Solution = JAX or Pallas `run(**inputs)`, jax.jit-compiled, one TPU v7x TensorCore (one device), JAX 0.12.1, libtpu 0.0.53.1.
- Correctness: every workload, four input sets each (seeded), every timed output checked, float64 NumPy reference,
  per-output atol/rtol with optional fraction-of-elements rule; references cached per input set.
- Timing (pilots, validation sweeps): two fresh processes per side, 30 host-timed calls each, median ms. Since 2026-12-14
  (commit 0a58af6): per solution four fresh processes baseline, solution, solution, baseline; each process also makes 30
  profiled calls and records device_samples_ms (TPU 0 "XLA Modules" events, kept only if exactly one per call); tkb.score
  uses device times only when every process of every group has them, else host, and records "clock".
- Noise threshold (current tkb/score.py): per timed workload, tau_w = max(spread of the fastest baseline group, 1.02);
  R3 needs speedup > max(tau_w, solution spread). Spread = slowest/fastest per-process median. Earlier rule (pilot 1, pilot-2 first scoring, the shipped-kernel
  validation table): one threshold per task = largest baseline-group spread over the task's workloads, no floor.
- Rungs: R1 correct on every workload; R2 no slower than fastest baseline within noise on every timed workload;
  R3 faster beyond noise on >=1 timed workload; R4 faster on all + composed check (not built, never awarded).
- tkb/lower_check.py lowers a solution for abstract TPU7x on a CPU at every workload's shapes (added after the pilot).
- validation/scan_solution.py: AST scan before TPU execution; the first (non-AST) scan wrongly refused 8 pilot solutions
  (JAX .compile() and one os.environ read), rescored.
- CPU test suite: 142 tests pass (devbox, JAX 0.12.1, 2026-12-12).

## F5. Baseline timing floor (dataset/README.md TPU validation 2026-11-26)
- Median plain-JAX time per timed workload: L1 0.26 ms, L2 1.8 ms, L3 1.6 ms, stacks 3.2 ms.
- Two fresh processes differ by 1.3% at the median. 24 workloads (L1/L2, all < 0.25 ms) are dispatch-bound, spreads up to 30%;
  every other workload within 14%.
- Below ~0.25 ms a call is host dispatch on v7x; back-to-back calls and a 2-5 call device loop did not fix it
  (spreads 17% and 26-69%) (README.md).
- dense_decoder_stack_decode baseline: 1.40-1.93 ms per step, reads weights+cache at 1.17-1.43 TB/s; device sustained
  2.83 TB/s in a copy -> ~2x-2.4x headroom (docs/history.md 2026-11-24/25).

## F6. Shipped kernels vs XLA baseline (docs/history.md)
Smoke test 2026-11-20 (JAX 0.11.2, placeholder shapes):
- flash_attention_fwd: upstream 1.5x-3.7x SLOWER than XLA (default block sizes), noise 13%.
- flash_attention_bwd: 4.4x-6.7x SLOWER, noise 13%.
- grouped_matmul_fwd: 2.5x-3.8x faster, noise 2%.
- ragged_paged_attention: 2.4x-19x faster (vs naive gather baseline), noise 3%.
Drafts 2026-11-20 (JAX 0.12.1, Tokamax 0.0.18):
- linear_softmax_cross_entropy small/medium 1.001x/1.003x, noise 6.77%, R2.
- lightning_indexer decode/mixed 1.056x/1.065x, noise 6.48%, R2.
- sparse_mla decode/mixed 1.416x/2.488x, noise 14.10%, R3.
2026-11-23:
- ragged_gather_reduce (SparseCore) 1.40x, 1.18x, 1.31x, noise 1.9%, R3.
- gdn_decode_conv_state 1.35x, 4.9x, 23.9x, noise 11.5%, R3 (vs naive per-token lax.scan baseline).
- moe_router_topk_decode 0.96x, 1.00x, 1.20x, noise 18.7%, R3 (noise; ~0.23 ms dispatch-bound).
- token_logprob_fwd_bwd 0.61x, 0.48x, 0.56x, noise 10.8%, R1 (Tunix kernel built for bitwise reproducibility).

## F7. Agent pilot (earlier pilot snapshot removed in repo cleanup)
Setup: 6 tasks x 8 agents = 48 cells, one run each, 45-minute budget, one CPU sandbox per cell (internal E2B-compatible
service, template tkb-agent-v2: JAX 0.12.1 CPU, Claude Code 2.1.319, Codex 0.161.0, pi 1.6.0). Agents could run the CPU
correctness check in TPU interpret mode on small workloads; lower_check did NOT exist yet. Scored on one TPU v7x, two fresh
processes per side, 30 timed calls, through the AST scan. Timing used a back-to-back-call harness since reverted; baseline
and solutions timed identically.
Agents (harness / model id from meta.json): Claude Code + Fable 5.2 (claude-fable-5-2), Claude Code + Opus 5.5
(claude-opus-5-5), Codex + Kimi K3.1, pi + DeepSeek V4.1 Flash (deepseek-v4.1-flash-1017), pi + Fable 5.2, pi + GLM 5.3 Flash
(glm-5.3-flash), pi + Kimi K3.1, pi + Opus 5.5. Thinking/effort high.
Tasks: attention_decode_gqa (L2), dense_decoder_stack_decode (L4), qwen3_4b_layer_decode (L3), rmsnorm_eps1e-6 (L1),
router_softmax_topk_renorm (L1), swiglu_mlp (L2).

Per cell: rung, geomean speedup over fastest baseline (per-workload speedups), noise threshold
- attention_decode_gqa (noise 1.0153; baseline 3.134 ms b8/ctx8192, 18.53 ms b64/ctx4096):
  CC-Fable R3 19.01 (17.48, 20.67); CC-Opus R3 26.80 (22.16, 32.40); pi-Fable R3 28.02 (23.23, 33.79); pi-Opus R3 6.49 (5.13, 8.20);
  Codex-Kimi (8,128) block lowering error; pi-DeepSeek (8,128) lowering error; pi-GLM Mosaic E2003 unproven alignment;
  pi-Kimi Mosaic tile-offset alignment.
- dense_decoder_stack_decode (noise 1.0226; baseline 1.43/1.95/1.61 ms):
  CC-Opus R3 1.240 (1.419, 1.097, 1.226); pi-Fable R1 1.040 (1.198, 0.907, 1.034); pi-Opus R1 1.002 (1.253, 0.826, 0.974);
  CC-Fable R1 0.747; Codex-Kimi R1 0.167; pi-Kimi scatter unsupported in Pallas TPU lowering; pi-DeepSeek, pi-GLM no file.
- qwen3_4b_layer_decode (noise 1.0118; baseline 0.538/1.682 ms):
  CC-Fable R3 1.971 (1.949, 1.993); pi-Opus R3 1.830 (1.740, 1.924); pi-Fable R1 0.683; CC-Opus R1 0.591;
  Codex-Kimi Mosaic tile alignment; pi-GLM (8,128) lowering; pi-Kimi Mosaic i1 reshape unsupported; pi-DeepSeek no file.
- rmsnorm_eps1e-6 (noise 1.4575; baselines 0.093-1.51 ms):
  R2: CC-Fable 0.992, CC-Opus 0.961, pi-Fable 1.006, pi-GLM 0.880, pi-Kimi 0.888, pi-Opus 0.946; R1: pi-DeepSeek 0.826;
  Codex-Kimi (8,128) lowering.
- router_softmax_topk_renorm (noise 1.0261; baseline 0.108/0.190 ms):
  R3: CC-Fable 1.225 (1.02, 1.47), CC-Opus 1.251 (1.00, 1.56), pi-Fable 1.382 (1.17, 1.63), pi-Opus 1.365 (1.08, 1.73);
  R1: Codex-Kimi 0.823; pi-Kimi (8,128) lowering; pi-DeepSeek, pi-GLM no file.
- swiglu_mlp (noise 1.1036; baseline 0.168/0.207/3.10/2.78 ms):
  R2: pi-Fable 1.015, pi-Opus 1.020; R1: CC-Fable 0.905, CC-Opus 0.929, Codex-Kimi 0.309 (decode 0.08x, 0.094x);
  VMEM OOM (CompileTimeScopedVmemOom): pi-DeepSeek, pi-GLM, pi-Kimi.
Aggregates (derived from the cells above):
- Outcomes over 48 cells: 30 correct on TPU (R3 11, R2 8, R1 11); 13 compile/lower failures on TPU; 5 wrote no solution.
- TPU failure classes (13): (8,128) block-shape lowering 5, Mosaic compile 4, VMEM OOM 3, unsupported scatter 1.
- All 43 submitted solutions passed the agent-visible CPU interpret-mode check (check.json, every workload error null);
  13 of those 43 (30%) then failed to compile on TPU. No submitted solution failed TPU correctness numerically.
- Same six agents as pilot 2 (CC-Fable, CC-Opus, pi-Fable, pi-Opus, Codex-Kimi, pi-Kimi): 8 of their 36 pilot-1 cells failed to
  compile on TPU (22%), all from the two Kimi agents; the two dropped agents (pi-GLM, pi-DeepSeek) submitted 7, of which 5 failed.
- Frontier agents (Opus 5.5, Fable 5.2 under Claude Code or pi; 4 agents): 24/24 cells correct; R3 on 3, 3, 2, 3 tasks
  (CC-Fable, CC-Opus, pi-Fable, pi-Opus). Open-weight agents (4): 6/24 cells correct (Codex-Kimi 3: dense R1, router R1, swiglu R1; pi-DeepSeek 1: rmsnorm R1; pi-GLM 1: rmsnorm R2; pi-Kimi 1: rmsnorm R2); none reached R3.
- Same model, different harness can differ a lot: Opus on qwen3 layer R1 0.59x (CC) vs R3 1.83x (pi); Fable on qwen3 R3 1.97x
  (CC) vs R1 0.68x (pi); attention Opus 26.8x (CC) vs 6.5x (pi).
- Pilot-1 rmsnorm pi-deepseek (R1, counted correct) rounds rsqrt to bf16 before multiplying x, against the task's rounding
  contract; it passes the float64 check. Pilot-1 swiglu pi-fable is the baseline graph in plain JAX (R2 1.01x).
- Largest single-workload agent speedup: 33.79x (pilot-1 attention_decode_gqa pi-fable, b64_capacity4096); task geomean 28.02x.
- Harness result files list all 8 devices of the node (e.g. pilot-1 swiglu pi-fable solution1.json); placement is JAX default.
- Two pilot-1 solutions time candidate kernels on the TPU at trace time and keep the fastest (time.perf_counter in
  attention_decode_gqa/pi-fable and swiglu_mlp/claude-fable solution.py); none of the 108 pilot-2 solutions uses perf_counter.
- Wall-clock used: 1.6-22.7 minutes per cell (no cell hit the 45-minute budget); "no file" agents exited after 2.7-6.1 min.
- rmsnorm noise threshold 1.4575, set by deepseek_v3_kv_a_norm_prefill_4096 (baseline process medians 0.405 and
  0.591 ms; decode_b64 spread is only ~1.03) -> R2 for anything within 46%.

## F8. Hardware facts we measured or assume (agents/prompt.md)
- One TPU v7x TensorCore = one JAX device; ~2.8 TB/s HBM measured by copy (2.83 TB/s, history 2026-11-25); 64 MiB VMEM;
  (8,128) vector tiles; bf16 MXU with fp32 accumulation.

## F9. Added 2026-12-12 after review (sources noted)
- Back-to-back timing (tkb/harness.py comment, 2026-11-28): raised the median spread of the sub-0.25 ms workloads from 7% to 17%;
  a device loop of 2-5 calls left 26-69% spreads. (Dataset README's "spreads up to 30%" is the max process-to-process spread.)
- Dataset TPU timing sweep (dataset/README.md) covered the first 41 generated problems + 3 newer stacks: 106 timed workloads.
  dense_decoder_stack_decode was timed separately (2026-11-25). The two quantized L1 problems came later.
- Curated first-TPU-run failures (docs/history.md 2026-11-27): kda_fwd_bwd baseline indexed segment ids [B] as [B,1];
  fused_expert_parallel_moe_fwd baseline's lax.all_gather stacked a device axis (tiled=False). Both fixed.
- Mutants exist only for the 43 generated problems (no tasks/*/mutants.py). Real activations replayed in 2 problems
  (rmsnorm_eps1e-6, silu_and_mul).
- 8 curated tasks have no model tag (library/smoke shapes): grouped_matmul_fwd, ragged_gather_reduce, flash_attention_fwd,
  flash_attention_bwd, fused_expert_parallel_moe_fwd, linear_softmax_cross_entropy_fwd_bwd, ragged_paged_attention, token_logprob_fwd_bwd.
- Alternative XLA baselines: tasks/kda_fwd_bwd/chunked_xla.py, tasks/linear_softmax_cross_entropy_fwd_bwd/chunked_xla.py,
  tasks/dense_decoder_stack_decode/scan_xla.py.
- Pilot Pallas use (grep pallas_call in the 43 solution.py): 42 contain a pallas_call; pi + Fable 5.2 on swiglu_mlp is plain JAX (R2 1.01).
- Pilot prompt (agents/prompt.md): "the headline is the geometric-mean speedup"; rungs not described.
- CC-Opus swiglu per workload: decode_b1 1.031, decode_b64 0.692, prefill_4096 1.030, qwen3 prefill_8192 1.012.
- Retroactive lower_check on the 43 submitted pilot solutions (devbox CPU, JAX 0.12.1, 2026-12-12): flags 6 (the 5 (8,128)
  block-shape failures + the scatter failure); passes all 30 TPU-correct solutions (no false positives); misses the 4 Mosaic
  and 3 VMEM failures. So it would have caught 6 of 13.

## F10. Second pilot (2026-12-12/13; earlier pilot snapshot removed in repo cleanup)
- 6 agents (Claude Code + Opus 5.5 / Fable 5.2, pi + Opus 5.5 / Fable 5.2, Codex + Kimi K3.1, pi + Kimi K3.1) x 6 tasks x 3 rounds
  = 108 cells, 45-min budget, sandbox template tkb-agent-v2. Rounds started 2026-12-12 19:09, 19:54, 20:26 UTC.
- Prompt: pilot-2 `prompt.md` = committed agents/prompt.md (with lower_check paragraph) with the
  score paragraph replaced by the rung rule (task-wide T wording, "usually 1.01 to 1.10; about 1.46 ..."). No Imports rule and
  no secret-seed wording (both added 2026-12-13 02:43, after all rounds started).
- Scored on TPU v7x with the pilot-2 code; rescored on CPU with
  per-workload tau_w = max(fastest-baseline spread, 1.02) for R2; R3 needs speedup > max(tau_w, solution spread)
  (score_r2fix.json, 2026-12-13; the earlier score_new.json also widened R2 by the solution spread, which let a noisy,
  slower solution reach R2: r2 rmsnorm CC-Opus and pi-Fable were R2 there and are R1 now).
- 108 solutions written; 107 scored; r2 swiglu_mlp codex-kimi not scored (libtpu SLICE_FAILURE_SW_INJECT_ERROR at start-up in
  both scoring processes, before the solution ran; lease ended before a rescore). 90 correct (48 R3, 4 R2, 38 R1), 17 R0.
- Secret-seed recheck of all 90 correct solutions (TPU, 2026-12-13 05:09-06:18 UTC): 90/90 correct on every workload, scans clean.
- Frontier agents (4): correct in 69/72, R3 in 45. Kimi agents (2): correct in 21/35 scored (codex 10/17, pi 11/18), R3 in 3
  (codex attn r2 and pi router r3 Pallas; pi dense r3 plain JAX).
- Cells whose three runs differ in rung: 17 of 36 (codex swiglu has two scored runs, both R1).
- 103/108 solutions contain pallas_call (no pallas: r1 dense pi-fable, r3 dense codex-kimi, r3 dense pi-kimi, r3 qwen pi-kimi,
  r3 router pi-fable).
- 17 TPU failures: 13 Mosaic compile errors (mostly tiled-offset/slice alignment), 4 VMEM; 14 from Kimi agents, 3 Claude Code +
  Fable on dense stack (VMEM, all 3 rounds). lower_check (devbox CPU) passes all 108. Failure rate 16% vs 30% (13/43) in pilot 1.
- Task-wide tau vs per-workload tau: 14 of 107 rungs differ (11 swiglu_mlp, 3 rmsnorm); 4 R3->R2 and 10 R1->R2 under task-wide
  tau. Task-wide swiglu tau 1.09-1.20 (set by a decode workload) absorbed 5-16% prefill slowdowns whose own spread is <2%.
- Cell minutes 1.2-45.1 (median 6.9); median per family: Opus 3.1, Fable 9.5, Kimi 6.8; one run hit the budget.
- Persistent harness effects across both pilots: Opus on qwen3 layer R1 under Claude Code in 4/4 runs, R3 under pi in 3/4.
  Pilot-1 decode-attention 26.8x vs 6.5x (CC vs pi Opus) was run-to-run variation: 5.8-6.5x under both in pilot 2.
- API cost, TPU hours and sandbox hours not tracked.
- All 108 pilot-2 solutions passed the agent-visible CPU interpret-mode check (check.json, every workload error null);
  17 of the 107 scored (15.9%) then failed to compile on the TPU.
- Task-wide thresholds of the pilot-2 scorer (35c32d5 tkb/score.py: largest baseline-group spread over the task's
  workloads, baselines timed once per task per round): swiglu_mlp 1.195 (r1), 1.138 (r2), 1.088 (r3).
- AST scan (validation/scan_solution.py after the 2026-12-13 review fixes) passes all 151 solutions (43 pilot 1 + 108 pilot 2).
- Pilot-2 rmsnorm baseline medians 0.15-0.24 ms on all five timed workloads (below the 0.25 ms dispatch floor); all six
  rmsnorm R3 results rest on them. Baselines are timed once per task per round and shared by the six agents: pi-Opus
  rmsnorm r2 vs r3 solution times nearly equal, r3 baseline 2-10% slower -> R2 to R3.
- Pilot-1 kv_a_norm 0.41/0.59 ms came from the back-to-back harness; pilot 2 times it at 0.15-0.17 ms.
- CC-Fable dense-stack VMEM failures (r1-r3): 35.48, 34.41, 42.70 MiB against the 32 MiB default scoped limit; 11 of the
  18 pilot-2 dense-stack solutions set vmem_limit_bytes (44-64 MiB). Neither pilot prompt mentioned it; agents/prompt.md does now.
- dense_decoder_stack_decode and qwen3_4b_layer_decode baselines concatenate onto a copy of the KV cache per layer;
  swiglu_mlp and qwen3_4b_layer_decode baselines apply jax.nn.silu to bf16 values.
- rmsnorm_eps1e-6 odd_rows: rows 37, hidden 384 (a multiple of 128).
- Timed workloads: 150 over 60 problems; the dispatch sweep covered 106.
- Harness check: outputs must be finite everywhere, including uncompared (tie-masked) elements (2026-12-13).
- Earlier pilot-2 artifacts (`results/agents-pilot2-2026-12-12`) were removed in the paper repo cleanup.
- Per run, from pilot-2 `score_r2fix.json` (rung, geomean speedup over the
  fastest baseline; table cells in the paper are the median of the correct runs):
  attention_decode_gqa: CC-Fable R3 6.15 / R3 17.40 / R3 6.58; CC-Opus R3 6.54 / R3 5.76 / R3 5.95;
    Codex-Kimi R0 / R3 11.22 / R0; pi-Fable R3 5.81 / R3 5.86 / R3 18.64; pi-Kimi R0 / R0 / R0; pi-Opus R3 6.29 / R3 6.05 / R3 6.45
  dense_decoder_stack_decode: CC-Fable R0 / R0 / R0; CC-Opus R3 1.51 / R3 1.36 / R3 1.39; Codex-Kimi R0 / R0 / R2 1.00;
    pi-Fable R1 0.90 / R3 1.21 / R3 1.33; pi-Kimi R0 / R0 / R3 1.06; pi-Opus R3 1.36 / R3 1.27 / R3 1.47
  qwen3_4b_layer_decode: CC-Fable R1 0.73 / R1 0.71 / R1 0.76; CC-Opus R1 0.73 / R1 0.75 / R1 0.66; Codex-Kimi R0 / R0 / R0;
    pi-Fable R1 1.08 / R3 1.80 / R1 0.76; pi-Kimi R0 / R0 / R1 1.14; pi-Opus R1 0.69 / R3 1.29 / R3 1.33
  rmsnorm_eps1e-6: CC-Fable R2 1.01 / R3 1.11 / R3 1.13; CC-Opus R3 1.01 / R1 0.96 / R3 1.12; Codex-Kimi R1 0.92 / R1 0.96 / R1 0.89;
    pi-Fable R1 1.01 / R1 0.99 / R3 1.15; pi-Kimi R1 0.68 / R1 0.56 / R1 0.48; pi-Opus R1 0.98 / R2 1.03 / R3 1.09
  router_softmax_topk_renorm: CC-Fable R3 1.31 / R1 0.90 / R3 1.40; CC-Opus R3 1.17 / R2 0.94 / R3 1.24;
    Codex-Kimi R1 0.43 / R1 0.82 / R1 0.63; pi-Fable R3 1.18 / R3 1.19 / R3 1.25; pi-Kimi R1 0.81 / R1 0.95 / R3 1.11;
    pi-Opus R3 1.16 / R3 1.15 / R3 1.25
  swiglu_mlp: CC-Fable R3 1.06 / R1 0.96 / R3 1.06; CC-Opus R3 1.07 / R1 1.00 / R3 1.07; Codex-Kimi R1 0.60 / X / R1 0.84;
    pi-Fable R3 1.04 / R1 0.98 / R3 1.00; pi-Kimi R1 0.90 / R1 0.91 / R1 0.70; pi-Opus R1 0.99 / R1 0.94 / R1 0.98

## F-clock. Device clock and A/A check (2026-12-14, TPU v7x; smoke-run snapshot removed in repo cleanup)
- Old protocol (host clock, baselines timed first, current threshold rule), smoke-1214-scores: rmsnorm A/A = R3, speedups
  1.071-1.103 on all five workloads.
- New protocol (device clock, ABBA), smoke-1214-abba-scores: A/A R2 on 6/6 pilot tasks, clock "device" on all;
  A/A speedups 0.997-1.008 over 18 timed workloads.
- Spreads over the four baseline processes of each A/A block: device max 1.0166 (rmsnorm kv_a_norm); host up to 1.2435.
  Shortest workloads (rmsnorm decode b64, kv_a_norm, router decode b64): host 0.149-0.225 ms, spread 1.12-1.24;
  device 3-6 us, spread 1.008-1.017. Workloads with device time >= 1 ms: host exceeds device by 5.7-22.4% (figures/numbers.json clock.host_over_device_at_1ms).
- Same A/A processes scored per clock (make_figures.py fig_clock -> figures/clock.pdf, replaces tab:clock; make_figures.py is not in this repository): host RMSNorm R1
  (0.85-0.95x), host Qwen3-4B layer R3 (decode b64 1.077 vs bar 1.033; b8 1.028 vs 1.02), other four R2; device R2 on 6/6.
- Throughput: 10 ABBA blocks in about 46 min (about 4.6 min per block).
- RMSNorm smoke solutions on the device clock: pi-deepseek R3 (1.034x on qk_norm_prefill_2048), codex-astra R1
  (0.637x prefill_8192), codex-kimi R1 (0.390x kv_a_norm), pi-kimi R1 (0.080x prefill_8192); all four R1 on the old protocol.
- Pilot-2 baseline vs itself across rounds (36 task-round pairs): 4 false R3, 6 false R1 (merged plan, verified 2026-12-14).

## F11. Main agent study (2026-12-15/16; results/agents-study-2026-12-15, TPU v7x)
- Scale: 5 agents x 58 single-device tasks x 3 rounds = 870 attempts; 787 produced a solution file; all 787 scored.
  Primary population 52 tasks (the 6 pilot tasks are the development set), so 156 primary attempts per agent.
- Agents (harness + model, not separated): claude-opus = Claude Code + claude-opus-5-5; claude-fable = Claude Code +
  claude-fable-5-2; codex-astra = Codex + gpt-6.3-astra (ChatGPT login); pi-kimi = pi + kimi/kimi-k3.1 (deployment suffix redacted);
  pi-deepseek = pi + deepseek/deepseek-v4.1-flash (deployment suffix redacted). Two internal endpoints returned 401 and were dropped
  before the study; the roster was planned as 5 named + 2 internal.
- Conditions: AgentENV CPU sandboxes (template tkb-agent-v3, JAX 0.12.1, no TPU), 45-minute budget, high reasoning effort,
  24 sandboxes in parallel, rounds started 2 minutes apart. Agent rounds 2026-12-15 23:34 - 2026-12-16 01:28 UTC.
- Scoring: one tpuq 2x2x2 v7x slice, 8 scoring processes (one chip each, two visible JAX devices, TPU_VISIBLE_CHIPS). ABBA
  (baseline, solution, solution, baseline) in fresh processes; a second block (4 processes per side) for any task with a
  device sample < 10 us in the first plain-JAX process. Secret seed per out_dir; comparators frozen by sha256 (comparators.json). Harness on the pod is
  byte-identical to the Mac working tree (sha256-of-sha256s fdb22c09...bde492). A/A blocks 21:56-23:33 UTC 12-15;
  solution scoring 23:56 12-15 - 18:06 12-16 UTC.
- Primary results, task-macro P(>=R1) / P(R3): codex-astra 0.981 / 0.917; claude-fable 0.955 / 0.686; claude-opus
  0.942 / 0.583; pi-kimi 0.647 / 0.276; pi-deepseek 0.468 / 0.173.
- R3@3 (R3 within three attempts): 1.00 / 0.846 / 0.769 / 0.538 / 0.385. correct@3: 1.00 / 0.981 / 0.981.
- Failure causes (primary attempts): opus VMEM 7, wrong output 2; fable Mosaic 1, wrong output 6; codex wrong output 3;
  kimi Mosaic 23, VMEM 25, runtime 4, wrong output 3; deepseek no solution 74, VMEM 6, Mosaic 2, wrong output 1.
  Of 83 missing pi-DeepSeek files, 82 have a final `agent_end` response recording 16,384 output tokens (only `thinking` content, `stopReason=length`). The exception lacks an `agent_end` event. See F13.
- Median wall clock per attempt: 6.1 (codex) / 10.4 (fable) / 3.8 (opus) / 3.5 (kimi) / 3.6 (deepseek) min.
  Claude Code reported $103.5 for Opus and $465.1 for Fable. All five have token medians. Dollar totals are absent for pi and Codex.
- Pairwise (paired hierarchical bootstrap B=2000, Holm): correctness resolves 6 of 10 pairs; R3 on commonly solved tasks
  resolves 5, including Codex vs Opus (diff 0.297 on 46 common tasks, SE 0.068, MDD80 0.191, p_holm < 0.01) and Codex vs
  Fable (0.222 on 48, SE 0.064, p_holm < 0.01). Together 8 of 10; unresolved: Opus vs Fable, DeepSeek vs Kimi.
- Rank stability: Kendall tau_b = 1.0 between all three round pairs. Random task subsets: mean tau_b 0.79 at 5 tasks,
  0.88 at 10, 0.93 at 15, 0.96 at 20, 0.99 at 26.
- Original exploratory sensitivity results (see F12 for matched replays): task-wide threshold 23/780 rungs change, tau_b 1.0; host clock 136
  change, tau_b 0.8 (codex 0.917 -> 0.737, 2nd and 3rd swap); drop the 11 large-headroom tasks, tau_b 1.0; plain geometric
  -mean speedup, tau_b 1.0 with 50 attempts "faster by gmean but R1".
- Per task: median R3 share 0.53, 1 saturated task, 0 impossible.
- A/A over all 58 tasks, device clock: 57 R2, 1 R3 (add_rmsnorm; its decode workload is 3.2 us and about 1 process in 7 runs
  0.17 us slow). The error occurred serially and in parallel. Idle scoring was insufficient. This is why
  the < 10 us two-block rule exists; it was in place before any solution of this study was scored.
- Mid-study fix: qwen3_30b_a3b_layer_decode's tie rule used an absolute 0.01 logit gap, smaller than one bf16 step above 2,
  and failed its own A/A; it became "under two bf16 steps of the logit", mutants still fail, task rescored. All scores in
  the bundle are under the fixed rule.
- Comparator skip: the Tokamax KDA backward kernel is outside tolerance under this study's seed (37 of 16384 gradient
  elements), so it is not used as a comparator for kda_fwd_bwd; the skip is logged.
- Raw data: results/agents-study-2026-12-15 (solutions, NOTES, meta, check, timing processes, score.json, A/A blocks,
  analysis.json, prompt, baselines, comparators; standalone `seed` files, embedded JSON `"seed"` keys, and raw `transcripts/` removed in the cleaned snapshot).
- Second measurement session (same seed and reference cache, fresh processes, 2026-12-16): A/A pass 2 is 58 of 58 R2,
  add_rmsnorm included, now that tasks with a sub-10 us workload are scored with four processes per side; the 40-solution
  remeasurement panel agrees on the rung 40 of 40 times (6 R0, 15 R1, 19 R3). With no flips in 40, a 4% per-attempt flip
  rate would have shown up with 80% probability, 7% with 95%. Data: results/agents-study-2026-12-15/{aa2,remeasure}.

## F12. Matched replays and paired example

December 20, 2026. All numbers below reuse the December 15–16 study files in `results/agents-study-2026-12-15/`.
Run `python -m paper.figures.replay_study results/agents-study-2026-12-15` from the repository root.
The original `analysis.json` and score files are unchanged.

- The primary split has 780 attempts and 706 scores. The remaining 74 produced no submission. Replaying the scorer reproduces every recorded primary grade, eligible baseline time, speedup and threshold. Among 623 correct submissions, 596 used the device clock and 27 the host fallback.
- Across 458 correct attempts with geometric mean above one, 39 earned R1, eight R2 and 411 R3. This uses the stored workload ratios. The earlier count of 50 compares with plain JAX using only two processes per side.
- With the complete comparator sets and process counts, switching to host time changes 145 grades. Using a common maximum baseline threshold per task changes two grades. The exploratory variants in F11 also changed process or comparator handling.
- R3 counts in order Astra, Fable, Opus, Kimi, DeepSeek are 143, 107, 91, 43, 27 as recorded, 110, 87, 91, 38, 26 under host timing, and 143, 107, 91, 42, 27 under the pooled threshold. Each denominator is 156.
- On 46 common tasks Astra and Opus earn 128 and 87 optimizations in 138 attempts each (41 apart). On 48 tasks Astra and Fable earn 134 and 102 in 144. On 44 tasks Fable and Opus earn 100 and 83 in 132. The former bootstrap used 2,000 draws and one family of 20 tests. F13 replaces its intervals and decisions.
- The round-two example uses `r2/qkv_proj_qknorm_rope/{claude-opus,codex-astra}/score.json` and the adjacent submissions. At 8,192 prefill tokens and decode batch 64, Opus achieves 2.3084× and 0.8283× (20.16625 to 24.3475 microseconds on decode). Astra achieves 1.8888× and 1.0013×. Both thresholds are 1.02. The means are 1.38274× and 1.37519×. All six submissions passed in rounds 1–3, with three Astra R3 and three Opus R1.
- The published table groups Mosaic and VMEM diagnostics together because a type annotation can mention VMEM without exhaustion. Compiler totals are 0, 1, 7, 48, 8 in the order above. Other failure counts, correct@3, R3@3, minutes and the stricter speed thresholds are from `analysis.json` under `agents`. All 787 first baseline files show two visible devices. See `validation/score_parallel.py` and `tkb/harness.py` for placement and timing.
- The 85 correctness-only workloads are the difference between 235 total and 150 timed. The 18 pilot timings and repeat results come from F-clock and F11. The serial control that produced two false regressions in four runs is in `results/agents-study-2026-12-15/aa-process-check/README.md`.
- External comparisons use MaxKernel v3 Table 1 (50 tasks, 34 and 31 wins), DuoDiscover Appendix C.5 (17 kernels, 13 shapes), and AscendArena §3.3 (aggregate above 1.05× and case minimum at least 0.95×). These results remain separate from the TKB study.

## F13. Workload coverage and uncertainty

December 20, 2026. See [the replay commands](README.md). The underlying experiment and archive are unchanged.

- `paired_study.py` checks all 780 trial records. Across 623 passing attempts there are 477 with any gain, 411 R3, 135 selective R3 and 276 wins on every workload. The 66 removed by the regression check differ from the 39 geometric-mean regressions in F12.
- Pair order below is Any / R3 / selective / every. Astra–Opus on 46 tasks gives 130–117 / 128–87 / 52–7 / 76–80. Astra–Fable on 48 gives 136–107 / 134–102 / 58–47 / 76–55. Fable–Opus on 44 gives 102–111 / 100–83 / 46–7 / 54–76.
- Exact two-sided swaps use all three rounds as one task unit. The manuscript uses `unified.py` for one Holm correction across 150 tests. Six correctness, two R3, zero any, two selective and zero every-workload main contrasts pass. Pointwise 95% intervals use 10,000 joint task resamples on the fixed set. Astra leads Opus by 29.7 points (17.4 to 42.0) and Fable by 22.2 (10.4 to 34.0) on R3.
- `robustness.py` groups 52 tasks into 12 families. For grouped R3 swaps on the shared tasks, adjusted p is 1.00 for Astra–Opus and .598 for Astra–Fable. The 150 tests comprise five main outcomes, eight R3 checks and two family-level coverage checks per pair.
- `phases.py` identifies 15 tasks with one labeled workload per phase. On the 13 shared by Astra and Opus, prefill-only / decode-only / both R3 counts are 21 / 2 / 14 and 1 / 0 / 19. Opus gains prefill but regresses on decode 11 times. `margins.py` gives a 12.2% median worst latency increase for its 30 rejected gains on 46 tasks.
- `medians.py` reconstructs all four grading rules from per-process medians for 623 passing files. Plain JAX alone changes 19 grades and adds 18 net R3s. `sensitivity.py` reproduces the 44 / 7 / 1 split by winning comparator, the 27 host fallbacks, and selection checks. The repeat policy tests any device sample below 10 µs in baseline1.json.
- `source_audit.py` finds Python conditionals in 132 of 135 selective files and complete plain-JAX function bodies in 41. These flags do not establish execution. See also the sparse MLA example in `r1/sparse_mla_fwd/codex-astra` and the rounding exception in `r3/rope_llama3/claude-opus`.
- In the study transcripts (omitted from this snapshot), 73 of 74 missing primary files have a terminal pi response containing 16,384 reasoning tokens. The exception is round two on scaled_embedding_gemma3. Token and minute medians and Claude costs use the primary rows of `analysis.json`. The archive has no scored Gemini arm.

- `clustered.py` checks both kinds of R3 wins with family swaps (20 of the 150 exploratory tests). Astra and Opus have 49 and four selective wins on the 40 shared tasks where plain JAX was fastest. `effects.py` reports 1,475 baseline thresholds and 1,431 gain thresholds at 1.02 in 1,519 comparisons, plus Appendix I quartiles.
- All 706 primary submissions reached timing without a recorded scan refusal. Of these, 679 have a CPU check file. In 68 primary Codex transcripts a successful command printed CompiledMemoryStats with numeric temporary bytes, including 60 with TPU7x in that output. The marker does not capture all possible offline compilation.

- `paired_effects.py` gives the medians, quartiles and two speedup thresholds in Appendix J. A hypothetical caller keeps the baseline if R2 fails. The median task-level difference for Astra minus Opus is 0.115 overall and 0.071 when plain JAX was fastest.
- No other primary configuration printed the same compiler report marker. For missing CPU reports, the archive shows 25 killed checks, one timeout and one retrieval failure. Router mask rates are calibration values from the removed `validation-dataset-2026-11-26/<task>/error-calibration.json` records, counted separately for ids and weights.

- `subsets.py` reproduces Appendix K from the trial grid and process medians. Hidden regressions are 29/356 after the nine exclusions, 31/392 where plain JAX is fastest, 21/319 under both restrictions and 38/435 after excluding standalone routers. In 359 device workload comparisons with four processes for plain JAX as the fastest comparator, 15 spread ratios exceed 1.02 after one block and 44 after two. The control launches used the same two-host worker configuration without recording exact per-task overlap.

## F14. Replacement decisions and layer measurements

The evidence below is in [results/retiming-2026-12-20](../results/retiming-2026-12-20/). The internal plan was frozen on December 20 after inspecting historical trials. Decisions, file digests and historical inputs are bound by `plan.html`, `choices.json` and `selection.json`. The plan applies to the six original policies and first projection experiment. It makes no confirmatory significance claim.

- `historical.json` and `report.json` give the six policy rows before and after retiming. Across 260 decisions, mean chooses 195 replacements and floor 188. Of 206 selected files, 196 are gradable on device time, 182 R3, 3 R2 and 11 R1. There are 63 ties among 66 baseline controls, with three invalid. The fastest baseline identity stays fixed on 482 comparisons.
- `paired-report.json`, `sensitivity-report.json`, `margins-retest.json` and `policy-sweep.json` cover the 10 versus 0 large slowdowns in 250 pairs. Seven fallbacks and three substitutes change decisions on six tasks in six families. The ten invalid decisions are shared, giving a fixed count contrast of ten. Mean and floor count 172 and 174 R3, 10 and 1 R1. Among changed decisions the largest relative losses cost 0.375 to 109.485 microseconds with median 4.105. Four cost less than one. Top 188 retains eight large losses.
- `calls.json`, `call-summary.json` and `noise.json` give 1,442 processes and 3,482 series of 30 samples per clock. Each half and each balanced 12-call end window gives 10 versus 0. Symmetric thresholds leave the main policy grades unchanged and tie both amended ragged self-comparisons. `cpu-coverage.json` localizes all 27 missing historical CPU records to four tasks. Dropping all four leaves 10 versus 0 in 230 pairs.
- `influence-report.json` and `phase-cost.json` give descriptive family ranges, sign checks and synthetic calls. Geometric mean speedup goes from 1.850 to 1.837 overall and from 1.230 to 1.032 for the ten changed. The 15 paired-phase tasks yield 75 choices, four changed, with relative normalized costs 1.502 and 0.879 on these four at 16 and 1,024 decode calls. `dispatch.json` maps 19 selected source paths to line numbers. `policy-cost.json` is the partial sweep before the 14 follow-up trials in `sweep-data.json`. Use `policy-sweep.json` for all floors. At 0.99 and 1.00 the paired R3 counts are 173 and 159.
- `hidden-masks.json` and `router-audit.json` document the two plain failures. All 2,048 entries of one stack output are masked. All 679 unmasked discrepancies on another task trace to one token at a two-step routing gap, and disappear when using the selected expert membership from the TPU.
- `stress-report.json`, `rope-calibration.json`, `rounding-report.json`, `followup-report.json` and `results/retiming-2026-12-20/cpu/` distinguish amendments and follow-ups. Across 30 paired R3s, 22 remain R3, 2 are R1, one runs out of vector memory and five lack a valid baseline. Explicit rounding exposes two failures among those five. An extra diagnostic file is excluded. Self-comparisons of the amended ragged comparator show 5.88% and 4.83% apparent losses.
- `layer-report.json`, `layer-repeat.json` and `followup-report.json` give all five Qwen3-4B projection results and the added isolated example. Two rejections cut prefill latency by 6.95–9.07% with absolute decode changes below 0.13%. The private review supplement preserves each process's 30 call samples and can be used to compare the extreme process medians. ZIP timestamp rounding can change the metadata flag for tied times.
- `extension-report.json` and `packing-report.json` document three additional substitutions. Qwen SiLU adds 346 microseconds in prefill on both hosts. Splitting the inputs saves 238 microseconds, still 1.19% and 1.15% above plain. Both Gemma prefill losses at 4,096 exceed 2%. `operator-data.json`, `operator-report.json` and `hlo-excerpts.json` give the additional 18 traces, 540 calls and per-process ranges. The fused padding and maximum event takes 236.7–237.6 microseconds.
- `drift.json` pairs 482 speedups. Absolute relative change has median 0.168% and 95th percentile 4.78%. Only 2 of 452 device pairs change by more than 5%, versus 21 of 30 switching from host to device timing. Eight programs and four controls have first-block spreads above 1.02, all already repeated. `restricted-tasks.json` retains 41 tasks and all ten events among 205 evaluable pairs.
- `dispatch-replay-report.json` uses the historical mean winner only where its original speedup exceeds one. Of 39 mixed decisions, 38 are gradable. Among the same 250 pairs, replay yields zero large losses, 182 R3 and geometric mean speedup 1.854. All ten changed pairs meet R3 with geometric mean 1.297. An unrestricted per-workload lookup selects 95 files outside the initial retest. Only 167 decisions have complete coverage, giving 1.895 vs 1.892 on that subset. This diagnostic omits routing costs and compilation.
- `oneshot.json` treats the 780 attempts separately on their original timings. Mean and floor select 458 and 427 submissions. Both retain 411 R3s. Of 31 disagreements, ten were independently retested and 21 were not. In the three-attempt study, removing the 35 groups with a missing file leaves 217 valid pairs with ten versus zero losses above 5%. Removing pi/DeepSeek leaves 200 with nine versus zero.
- `route-manifest.json`, `route-data.json`, `route-report.json` and `validation/route_overlay/` cover ten post hoc same-chip pairs on a third reservation. JAX chooses the path at trace time. Of 25 timed cases, 15 run the original submission and ten run its baseline. All 13 extra correctness cases take the baseline. The ten original R1s become ten R3s with a maximum latency increase of 0.78%. Their geometric mean speedup changes from 1.232 to 1.297. Compiled and replayed per-file speedups differ by less than 0.35%. All seven baseline controls tie. The other 28 evaluable mixed choices have no compiled test.
- `decision-audit.json` accounts for the 31 single-attempt losses above 5% among the 458 winners by mean. They occur in 21 groups. Sixteen lose to a candidate without such a loss and five lose to another with one. The remaining ten win. Across all 250 valid decisions the largest positive latency increase exceeds one microsecond in eight mean vs two floor choices, and ten microseconds in four vs one. Among the 28 other evaluable mixed decisions, all timed shapes permit static path selection. Arithmetic replay uses 29 baseline paths among 76 timed cases, with speedup 1.266 vs 1.265 and unchanged grades. The per-decision speedup rises in 13 cases and falls in 15, with relative changes below 1% in every case (compare `dispatch.gm / mean.gm` in `uncompiled_rows`). Each original in the ten compiled pairs passes all its untimed checks, totaling 13 program-workload pairs across 30 processes (38 repeated checks before multiplying by four input sets).
- Additional `decision-audit.json` checks show no switches across parity on the 25 timed cases of the ten compiled pairs between selection and retest. On the 28 other mixed decisions, five of 47 chosen paths fall below parity and 16 of 29 skipped paths rise above it. Trial 632 has a maximum process spread ratio of 1.03086. Withholding a pair if either selection exceeds 1.02 leaves 235 evaluable pairs with nine vs zero losses above 5% and 159 vs 160 R3 outcomes. Symmetric thresholds leave these grades unchanged.
