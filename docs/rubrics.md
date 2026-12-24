# Rubrics for a good TPU kernel benchmark
Version 8, 2026-11-19: proposed final, edited by Claude after the joint review. Kept as one document
(owner's decision). v7 adds a coverage target, a realistic agent loop, TPU-native task content and
difficulty rungs; v8 adds section 6, public TPU repositories as real use cases. (Earlier review logs were removed in the paper repo cleanup.)

Nothing is decided. “Why” evidence comes from
[survey.md](survey.md); TPU guidance is inferred from v7x and
torch_tpu, not pod-checked.

**V1 must-have:** rubrics 1, 2, 3, 4, 5, 7, 8, 10, 11, 12, the rungs of rubric 6, and checklist 6’s one-agent smoke test.
Checklist 1–11 and 14 are mandatory wherever applicable, and item 13 gates the v1 suite release.
Only item 12 and rubric 6's agent panel are non-blocking: they gate post-v1 releases, whose category
tasks still require relevance and measured headroom.

## 1. Benchmark-level rubrics

*(Rubric 9 was removed during draft review; numbering 10–12 is kept stable for cross-references.)*

| # | Rubric | What "good" looks like | Why |
|---|---|---|---|
| 1 | **Relevance** | Representative own-run profiles and production-matched timing workloads (checklist 1). The suite covers a declared share of profiled device time, and v1 includes at least one backward (training) kernel (checklist 13). Public real use cases are linked in section 6. | FastKernels: 1.6–6.6× kernel gains became ≤1.25× end-to-end. |
| 2 | **Real headroom** | Under rubric 4, measure applicable TorchTPU `torch.compile`, XLA-jitted JAX, Tokamax and shipped-Pallas baselines; score against the fastest correct one, recording source/configuration. Require measured headroom (checklist 3). Calibrated rooflines with work/traffic assumptions and compute/HBM or topology-specific ICI bounds are optional diagnostics only. | robust-kbench: weak-baseline removal cut speedups 3.13×→1.49×; SOLAR bounds can be loose. |
| 3 | **Strong correctness oracle** | Check every call against independent high-precision references using per-dtype tolerances, fresh secret-seeded values in fresh buffers. Poison outputs; check all outputs, gradients and mutated state for structure, dtype, finiteness, nontrivial values, read-only preservation, reference-matching mutable/donated values, ownership and aliasing. Require exact declared concrete array/tensor types for every output, gradient and mutable-state leaf; reject subclasses, proxies and tensor-like objects without invoking submission-defined dispatch during materialization/comparison. Enforce internal/accumulation precision and mutation/aliasing/donation contracts (checklist 5). | AMD found TritonBench empty-output passes; KernelBot uses fresh inputs and per-iteration checks. |
| 4 | **Reliable timing** | Pin environment; exclude compile. Prepublish noise-calibration process count, repetitions, pairing map, speedup formula and raw samples; threshold exceeds every fresh-process baseline/baseline speedup and is recalibrated after protocol changes. Match declared device set/count, mesh/sharding and host resources; invalidate extra devices, undeclared collectives or off-device work. Warm/score identical compiled variants: shape/bucket, dtype, strides/contiguity/offset, layout, grad mode, static scalars/guards and mesh/rank mapping; use 0-d tensors for varying Python scalars. Pair identical logical tensor/scalar/structural inputs and indices via independent clones in fresh buffers; independently generated/captured workloads cannot pair. Synchronize/materialize identically. Use ≥2 fresh processes/side, paired interleaving and median per-process speedups; retain samples, ban best-of-N/asynchronous escape and never profile/poll libtpu. | AgentKernelArena interleaves repeats; reward is zero at speedup ≤1.05×. |
| 5 | **Hard to game** | Only the solution is editable. Score in disposable unprivileged subprocesses with dedicated UIDs and mount/IPC namespaces exposing only public task files and the solution. Snapshot/verify evaluator, timer, baseline and XLA configuration before/after every run. Make evaluator code/configuration, hidden controls, seeds, workloads, references and other processes inaccessible; attempted secret-file/process access invalidates. Reject monkey-patching, introspection and unexpected writes. Audit adversarially before v1 and after changes (checklist 5). | SOL-ExecBench: 14.5% of agent submissions were reward hacks. |
| 6 | **Discriminates** | Difficulty is built into every task as rungs, and the rung reached is reported per task: **R1** a correct kernel in the track's language; **R2** it matches the fastest baseline within rubric 4's threshold; **R3** it beats that baseline on one production shape; **R4** it beats it on every bucket and in the composed check. Only R4 is a win (rubric 8); lower rungs are progress, not credit. On an any-JAX track the baseline already holds R2, so reporting starts at R3. Post-v1, a fixed, versioned multi-agent panel also establishes difficulty by success rate (checklist 6). | KernelBenchX: category explained correctness more than method did (9.4% vs 3.3% of deviance); 46.6% of correct kernels remain slower than eager PyTorch. |
| 7 | **TPU-native** | Every task is tagged with the TPU mechanism it exercises (checklist 8), and the suite covers a declared list (checklist 13): VMEM tiling; MXU alignment and bf16 passes; static shape buckets; donation and in-place state; int32 indexing, gather or scatter; and the kernel boundary (a Pallas call is opaque to XLA, see section 2). | Inferred: otherwise it measures GPU skill on different hardware. MultiKernelBench's TPU tasks were its GPU tasks unchanged. |
| 8 | **Transfers** | Require composed production transfer; standalone-only speedups earn no performance credit (checklist 9). | FastKernels: only 22/110 winning kernel sets ran unchanged in the real model. |
| 10 | **Cheap to operate** | Run the versioned, refreshable suite on one `tpuq` pod within bounded time, compile and storage budgets, including every attempt (checklist 7). Before every run/refresh, verify and record that the remaining lease covers the complete bounded run, including final reruns; extend it or do not launch. | Every TPU shape compiles; shape count is costly. |
| 11 | **Fair spec** | Specify signature, layouts, precision/tolerance, mutation/aliasing/donation, forbidden shortcuts and rubric 4 compiled variants. Declare shape bounds, every legal value/index domain and generation distribution, structured-input invariants and tested corner cases; hidden draws stay within contract. Ship Pallas docs or an example (checklist 10). | MultiKernelBench: 22.4% of Pallas failures used made-up keyword arguments. |
| 12 | **Realistic agent loop** | The agent works like a kernel engineer: one reserved device, compile errors, correctness diffs on public cases, and timings, under a declared budget of turns, wall-clock and compiles (section 4). Hidden shapes, seeds and controls stay hidden. Results are reported with the budget used; a single-shot result is reported separately if run (checklist 14). | AgentKernelArena and D2K-Bench score tool-using loops (3,600 s; 350 turns). KernelBench: ten refinement turns raised level-1 results from 12% to 43%. Inferred: each TPU compile costs tens of seconds, so the budget drives the result. |

## 2. What changes because it is a TPU

Inferred from the v7x and torch_tpu execution model; not surveyed-paper evidence or hardware-verified.

- **The baseline is harder.** XLA already fuses, so easy GPU fusion tasks may lack headroom.
- **A kernel is a boundary.** A Pallas call is opaque to XLA: it can block fusion and layout choices around it, so a kernel that wins standalone can lose inside the program. This is the main difference from a GPU kernel and the reason rubric 8's composed check decides a win.
- **Compile is part of the result.** Report compile time/program size and cold/warm compile times separately; forbid compile-count growth during timing. Hash solution source/compiler options into identical baseline/candidate cache namespaces. Quota each attempt; bound total tier-2/tier-3 cache and `/dev/shm` usage; reject projected over-budget configurations. After workers exit/release devices, remove obsolete attempt namespaces while retaining declared baseline/control caches; never delete a live process’s cache.
- **Precision needs an executable contract.** State Pallas dot precision and accumulation. For TorchTPU, pin `torch.set_float32_matmul_precision` and `torch.tpu.allow_excess_precision` before first compilation; fp16 and fp32 matmul are affected. Use identical baseline/candidate settings, record them in run/cache identity and calibrate tolerances accordingly.
- **Constants can cheat accidentally.** Make per-call inputs real graph inputs; attribute-read tensors become baked constants. Freshness and cross-call reuse controls follow rubric 3 and checklist 5.
- **Workers own devices exclusively.** The scorer must not initialize PjRt. Use `spawn`/`exec`, never fork after TPU initialization; run one live worker per device, confirm exit/device release before its paired side, and terminate with SIGTERM, not SIGKILL.

## 3. Per-task admission checklist

All applicable items gate admission; item 9 also gates scoring, item 13 gates the v1 suite release and item 12 gates later releases.

1. Pin an own-run profile: run/configuration revision, phase/train step, post-shard shapes/dtypes, device-time share, performance-sensitive scalar/structural values and input distributions. Weight only across observed runs; time data-dependent tasks on hidden captured or distribution-matched production workloads.
2. Measure baseline latency and dispatch/noise floors; use enough compiled repetitions to exceed the floor and report total time/repetitions. Smaller cases are correctness-only; every task needs a timing-eligible production case. Follow rubric 4 with identical precompiled, low-overhead dispatch; dispatch-only speedups earn no kernel-performance credit.
3. Before admission, a correct hidden, independently optimized control must pass rubric 3 and all applicable correctness/composed gates and, within memory budgets, beat the fastest correct applicable baseline above rubric 4’s threshold standalone and at the unchanged-signature real call site.
4. The reference agrees with the production kernel within stated tolerance.
5. Reject input-insensitive or near-constant tasks. Known-wrong, zero/one/constant-output, replay and precision-downgraded controls must fail applicable checks over production and corner-case distributions. Plain-XLA fallback passes correctness but receives the baseline/no-speedup score; On Pallas-only tracks the task names the computation that must run in Pallas; lowered-HLO attribution and device-time share must show it runs inside the submitted kernel. A token, no-op or bookkeeping-only Pallas call beside a JAX/XLA/library/vendor implementation is rejected.
6. A pilot agent can compile a solution; record the rung it reaches (rubric 6). When rubric 6 is enforced, reject tasks no panel agent can compile, none can pass correctly, or all panel agents pass and accelerate beyond rubric 4’s threshold.
7. Precompile declared hidden static correctness shapes outside timing; total compile cost for all correctness and timing shapes must fit the suite budget. Bounded dynamism is unsupported for Pallas custom ops.
8. The task names the TPU mechanism it exercises, from rubric 7's list. Measuring that mechanism's runtime or correctness effect is optional.
9. Candidates must pass unchanged-signature real-call-site composed correctness within memory budgets and beat the composed production baseline above rubric 4’s threshold for performance/transfer eligibility; failure invalidates the win.
10. An independent reviewer validates the full rubric 11 specification and Pallas example.
11. Initialize `tpu_dist` before device use; launch one process/device on a world-sized rank-aligned mesh with identical SPMD programs. Set `WORLD_SIZE` to 1 or the entire visible slice; for subsets, pin per-process device/chip visibility and matching topology before device use, otherwise reject. Check each rank against its own reference; require cross-rank equality only when contracted. Pair rank→device assignments, barrier outside timing, synchronize/materialize all ranks and score slowest-rank whole-mesh time. Retain rank samples but aggregate whole-mesh repetitions, not ranks independently. Timeout or any-rank failure invalidates.
12. Post-v1 releases contain at least one backward, training-side, in-program-collective, compute-bound, memory-bound and indexing/control task, and publish counts by category and panel-difficulty bin.
13. Before the v1 release: the tasks cover the declared share of profiled device time; at least one backward kernel is included; every mechanism in rubric 7's list is exercised by at least one task, or its absence is stated; pilot rungs are published, and the suite is revised if the pilot reaches R4 on every task or R1 on none.
14. The task runs end to end inside rubric 12's agent loop and budget on one device: the harness produces the feedback the agent sees (errors, public-case diffs, timings), and nothing hidden is exposed.

## 4. Open choices

Not decided. Recommendations are Claude’s, not confirmed.

| Choice | Options | Recommendation |
|---|---|---|
| Purpose | Rank agents (many small tasks) or produce kernels we ship (fewer tasks, transfer check) | Produce kernels we ship |
| What counts as a solution | Pallas only, or any JAX rewrite | Both, as separate tracks |
| XLA flags | Frozen, or part of the solution | Frozen in the main track, allowed separately |
| V1 operating envelope | Tasks × buckets/task × compiles × final processes within one lease | Set numeric caps before admission |
| Collective execution | Slice, rank counts and mesh per task | Declare explicitly for every collective task |
| Score aggregation | Bucket/task aggregation and failure/slowdown treatment | Predeclare an all-task primary score with explicit failure/slowdown scores and observed-run weights; correct-only results are secondary diagnostics. |
| Headroom evidence | A hidden optimized control per task (the current text of rubric 2 and checklist 3), or accept either a control or a calibrated roofline gap and tag the task "proven" or "estimated" | Either, tagged; a control for every task is the costliest item in this document |
| Coverage target | Share of profiled device time the v1 suite must cover | Set a number after the first profile |
| Agent loop budget | Turns, wall-clock and compiles per task; feedback exposed (timings only, or profiles too) | Set after a pilot on v7x |
| Total evaluation lease | Per-candidate attempts/timeouts and total pod-hours for one agent run and suite refresh, including correctness, timing, compiles, composed checks and final reruns | Set numeric caps before v1 task generation. |

## 5. Not done yet

- No weights or scoring formula for the rubrics.
- No thresholds (noise floor, minimum headroom, minimum runtime, suite time budget).
- The TPU-specific points in section 2 are unverified on a pod.
- No pilot of current agents on v7x yet, so the rungs of rubric 6 and the budgets of rubric 12 are untested.

## 6. Real use cases: public TPU repositories

Rubric 1 asks for tasks that reflect real TPU kernel use. Besides our own runs, these public
repositories run inference or training on TPUs and ship hand-written TPU kernels. Each was fetched on
2026-11-19 and its kernel files confirmed; links point at `main`, which can move. Full kernel tables
are in Part 4 of [survey.md](survey.md).

| Repository | Use | Framework | Confirmed TPU kernels |
|---|---|---|---|
| [vllm-project/tpu-inference](https://github.com/vllm-project/tpu-inference) | Inference | JAX; PyTorch via Torchax | [Ragged paged attention v3](https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/ragged_paged_attention/v3/kernel.py), [MLA v2](https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/mla/v2/kernel.py), [quantized matmul](https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/quantized_matmul/kernel.py), [fused MoE](https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/fused_moe/v1/kernel.py), [all-gather matmul](https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/collectives/all_gather_matmul.py), [SparseCore gather-reduce](https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/sparse_core/ragged_gather_reduce_v2.py) |
| [sgl-project/sglang-jax](https://github.com/sgl-project/sglang-jax) | Inference | JAX | [Ragged paged attention v3](https://github.com/sgl-project/sglang-jax/blob/main/python/sgl_jax/srt/kernels/ragged_paged_attention/ragged_paged_attention_v3.py), [MLA v2](https://github.com/sgl-project/sglang-jax/blob/main/python/sgl_jax/srt/kernels/mla/v2/kernel.py), [blockwise quantized matmul](https://github.com/sgl-project/sglang-jax/blob/main/python/sgl_jax/srt/kernels/quantized_matmul/quantized_matmul_kernels/blockwise_kernel.py), [KV-cache update](https://github.com/sgl-project/sglang-jax/blob/main/python/sgl_jax/srt/kernels/update_kv_cache/update_kv_cache.py), [speculative tree verify](https://github.com/sgl-project/sglang-jax/blob/main/python/sgl_jax/srt/kernels/speculative/verify_tree_greedy_kernel.py) |
| [vllm-project/vllm-torchtpu](https://github.com/vllm-project/vllm-torchtpu) | Inference | PyTorch on TorchTPU, kernels through `jax_op` | [Ragged paged attention v3](https://github.com/vllm-project/vllm-torchtpu/blob/main/src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py), [flash attention](https://github.com/vllm-project/vllm-torchtpu/blob/main/src/vllm_torchtpu/kernels/flash_attention/kernel.py), [fused expert-parallel MoE v2](https://github.com/vllm-project/vllm-torchtpu/blob/main/src/vllm_torchtpu/kernels/fused_moe/v2/kernel.py), [quantized matmul](https://github.com/vllm-project/vllm-torchtpu/blob/main/src/vllm_torchtpu/kernels/quantized_matmul/kernel.py) |
| [sgl-project/sglang-torchtpu](https://github.com/sgl-project/sglang-torchtpu) | Inference | PyTorch on TorchTPU, kernels through `jax_op` | [Ragged paged attention v3](https://github.com/sgl-project/sglang-torchtpu/blob/main/sglang_tpu/attention/pallas/ragged_paged_attention_v3.py), [sparse MLA](https://github.com/sgl-project/sglang-torchtpu/blob/main/sglang_tpu/attention/pallas/mla_sparse/kernel.py), [grouped MoE matmul v2](https://github.com/sgl-project/sglang-torchtpu/blob/main/sglang_tpu/moe/pallas/gmm_v2.py); shape buckets in [bucketer.py](https://github.com/sgl-project/sglang-torchtpu/blob/main/sglang_tpu/compilation/bucketer.py) |
| [AI-Hypercomputer/maxtext](https://github.com/AI-Hypercomputer/maxtext) | Training | JAX / Flax | [Splash attention](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/kernels/attention/splash_attention_kernel.py) (with backward), [grouped matmul](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/kernels/megablox/pallas_mosaic_tpu_v2_gmm_kernel.py) and its [transposed form for gradients](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/kernels/megablox/pallas_mosaic_tpu_v2_tgmm_kernel.py); attention choice in [base.yml](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/configs/base.yml) |
| [google-pytorch/torchtitan](https://github.com/google-pytorch/torchtitan) | Training | PyTorch on TorchTPU | [Splash attention](https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/tpu/kernels/splash_attention/kernel.py) (with backward), [grouped matmul](https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/tpu/kernels/gmm.py), [FP8 expert matmul](https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/tpu/kernels/fp8_ops.py), [fused LM-head + cross-entropy](https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/tpu/kernels/linear_softmax_ce_softcap_kernel.py) (with backward) |
| [AI-Hypercomputer/maxdiffusion](https://github.com/AI-Hypercomputer/maxdiffusion) | Training and inference (diffusion, video) | JAX / Flax | [Custom splash attention](https://github.com/AI-Hypercomputer/maxdiffusion/blob/main/src/maxdiffusion/kernels/custom_splash_attention.py) (with backward), [fused RMSNorm + RoPE](https://github.com/AI-Hypercomputer/maxdiffusion/blob/main/src/maxdiffusion/kernels/fused_rmsnorm_rope_pallas.py) |
| [AI-Hypercomputer/tpu-recipes (Ironwood)](https://github.com/AI-Hypercomputer/tpu-recipes/tree/main/training/ironwood) | Training recipes | Configs for MaxText, MaxDiffusion, TorchTitan | No kernels of its own; gives real model, chip-count, batch and sequence-length configurations |
| [openxla/tokamax](https://github.com/openxla/tokamax) | Kernel library | JAX / Pallas, PyTorch TPU API | 32 TPU operators ([list](https://openxla.org/tokamax/supported_ops)), including [splash attention](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/splash_attention/pallas_mosaic_tpu.py), [Kimi Delta Attention](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/kda/pallas_mosaic_tpu.py), [Gated DeltaNet](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/gdn2/pallas_mosaic_tpu.py), [grouped matmul](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/ragged_dot/pallas_mosaic_tpu.py), [fused LM-head + cross-entropy](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/linear_softmax_cross_entropy_loss/pallas_mosaic_tpu.py); [benchmarks](https://github.com/openxla/tokamax/tree/main/tokamax/benchmarks) |
| [jax-ml/jax](https://github.com/jax-ml/jax/tree/main/jax/experimental/pallas/ops/tpu) | Reference kernels | JAX / Pallas | [Flash attention](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/flash_attention.py) and [splash attention](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py) (both with backward), [ragged paged attention](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py), [grouped matmul](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/megablox/gmm.py), [all-gather](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/all_gather.py) |
| [google-pytorch/torch_tpu](https://github.com/google-pytorch/torch_tpu) | Backend | PyTorch | Kernel entry point `jax_op` ([custom_kernels.md](https://github.com/google-pytorch/torch_tpu/blob/main/docs/custom_kernels.md)); precompiled [sort](https://github.com/google-pytorch/torch_tpu/blob/main/csrc/experimental/precompiled_kernels/sort/sort.cc) and [nonzero](https://github.com/google-pytorch/torch_tpu/blob/main/csrc/experimental/precompiled_kernels/nonzero_indices.cc) |

What these show for the benchmark:

- **Kernel families that recur across repositories** are the safest "real use" tasks: ragged paged
  attention (six repositories), grouped matmul for MoE experts (seven), splash or flash attention for
  training (five), MLA (five), quantized matmul (four), and fused LM-head plus cross-entropy (two).
- **Training kernels come with backward passes**: splash and flash attention, the transposed grouped
  matmul, and the fused cross-entropy loss. This supports the backward-kernel requirement in rubric 1.
- **Rubric 7's mechanisms all appear in shipped code**: tunable block sizes with VMEM accounting
  (flash attention), in-place paged KV writes (KV-cache update), collectives overlapped with matmul
  (all-gather matmul), SparseCore gather and top-k, and FP8 or INT8 paths (quantized matmul).
- **Shipped kernels are the baselines for rubric 2.** Where one of these kernels covers a task, it is
  the baseline to beat, not plain XLA.
- **Plain XLA still carries** ordinary dense projections, embeddings, most normalization and the
  optimizer in every repository checked.
- **Not validation.** vLLM's own v7x support matrix marks only ragged paged attention v3 as passing;
  several other kernels are listed as untested.
