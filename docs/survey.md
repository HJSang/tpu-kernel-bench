# Kernel benchmark survey for a TPU kernel bench (2026-11-19)

Raw per-slice reports from pi (Kimi K3.1) readers. Every fact carries its source URL. `FAILED:` marks items the reader could not find. Sections titled "Lessons ... (opinion)" are the reader's opinion, not sourced facts.

*Note: Local snapshot files under `pages/` cited during drafting were removed during repository cleanup; repository `path:line` citations are shown as plain text because line numbers may shift.*

---

<!-- slice: kernelbench -->
### KernelBench
- **What / who / when**: Stanford Scaling Intelligence Lab’s benchmark for LLM-generated fast, correct GPU kernels; announced December 2024, with the v1 paper dated 14 February 2025 and later accepted at ICML 2025. Authors include Anne Ouyang, Simon Guo, Simran Arora, Alex L. Zhang, William Hu, Christopher Ré, and Azalia Mirhoseini. ([Blog](https://scalingintelligence.stanford.edu/blogs/kernelbench), [paper](https://arxiv.org/html/2502.10517v1), [repo](https://github.com/ScalingIntelligence/KernelBench), [dataset](https://huggingface.co/datasets/ScalingIntelligence/KernelBench); https://scalingintelligence.stanford.edu/blogs/kernelbench)

- **Task set**: 250 core, forward-pass-only tasks: **Level 1**, 100 single operators such as matmul, convolution, normalization, losses, and activations; **Level 2**, 100 operator sequences, generally one main-loop operator plus 2–5 epilogue operations suitable for fusion; **Level 3**, 50 complete architectures such as AlexNet, VGG, MiniGPT, and Mamba. Level 4 adds 20 aspirational Hugging Face integration tasks, but the paper provides no Level-4 baseline evaluation. Level 1 was manually curated with LLM-generated variants, Level 2 was generated from sampled operation specifications, Level 3 combines generated and cleaned GitHub architectures, and Level 4 was generated programmatically. (https://scalingintelligence.stanford.edu/blogs/kernelbench; https://arxiv.org/html/2502.10517v1)

- **Task format**: Input is self-contained PyTorch defining `Model(nn.Module)`, `get_inputs()`, and `get_init_inputs()`; output is executable `ModelNew(nn.Module)`, normally returned alone in a code block. The baseline prompt includes one PyTorch-add/CUDA-add example and uses greedy decoding. The model chooses which operators to replace and may use fusion, algorithmic changes, CUDA, PTX, Triton, CUTLASS, or ThunderKittens. (https://arxiv.org/html/2502.10517v1; https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/main/src/kernelbench/prompts/prompts.toml) On disk, tasks are files such as `KernelBench/level1/1_Square_matrix_multiplication_.py`; current v0.1’s task 1 performs 4096×4096 matmul on `torch.rand` inputs. Generated submissions are stored as `runs/{run_name}/level_{level}_problem_{id}_sample_{id}_kernel.py`. (https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/main/KernelBench/level1/1_Square_matrix_multiplication_.py; https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/main/scripts/eval_from_generations.py)

- **Correctness check**: Original evaluation used five randomized inputs at each task’s fixed, manually selected shapes and required all five to match `Model`; fixed shapes intentionally permit shape-specialized kernels. FP32 used `atol=rtol=1e-2`. Compilation errors, runtime errors, shape mismatches, or any value mismatch fail the sample; speed is evaluated only after correctness. (https://scalingintelligence.stanford.edu/blogs/kernelbench; https://arxiv.org/html/2502.10517v1) Current `main` defaults to seed 42, deterministically derives a separate seed per correctness trial, and now uses FP32 tolerance `1e-4`, FP16/BF16 `1e-2`; supported precision options are FP32, FP16, and BF16. This is a significant difference from the paper’s reported setup. (https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/main/src/kernelbench/eval.py; https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/main/README.md)

- **Performance measurement**: Paper results used an otherwise-idle bare-metal NVIDIA L40S, three warm-ups, 100 `torch.cuda.Event` trials, mean forward-pass latency, and PyTorch Eager as the primary baseline; reported coefficient of variation was consistently below 3%. Default `torch.compile`/Inductor was a secondary baseline, with compilation time excluded. (https://arxiv.org/html/2502.10517v1) Current default CUDA-event timing still uses three warm-ups but executes 101 trials, discards the first, clears L2 before each timed call, and synchronizes before and after it. Events measure the current stream, so side-stream work remains a documented loophole. (https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/main/src/kernelbench/timing.py) The metric is
  `speedup_i = mean(T_Model,i) / mean(T_ModelNew,i)` and
  `fast_p = (1/N) Σ_i 1[correct_i ∧ speedup_i > p]`.
  Thus `fast_0` is correctness, `fast_1` is correct-and-faster, and incorrect submissions contribute zero regardless of speed. Current analysis also reports geometric-mean speedup over correct samples and thresholds `{0, .5, .8, 1, 1.5, 2}`. (https://arxiv.org/html/2502.10517v1; https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/main/src/kernelbench/score.py)

- **Harness**: The baseline is a single LLM call, not a tool-using agent. Separate experiments use up to ten generation/refinement turns with prior code, execution/correctness results, and optional profiling feedback. (https://arxiv.org/html/2502.10517v1) Locally, generated Python is dynamically executed, CUDA extensions are JIT-compiled, Triton/TileLang/CuTe use temporary modules, and multiprocessing workers distribute samples across GPUs with configurable timeouts. Optional CPU precompilation writes per-sample build caches. Modal provides cloud-container execution and retries GPU-attachment failures; local execution is process isolation, not a security sandbox. Results are appended to `eval_results.json`. (https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/main/src/kernelbench/eval.py; https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/main/scripts/eval_from_generations.py) Current backends are `cuda`, `triton`, `cute`, `tilelang`, `thunderkittens`, and AMD `hip`. Adding one entails a `[backends.*]` prompt entry and example, evaluator loading/vendor handling, and a backend implementation rule in the static checker. (https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/main/README.md; https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/main/src/kernelbench/prompts/prompts.toml; https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/main/src/kernelbench/kernel_static_checker.py)

- **Known flaws and defenses**: Correctness gating prevents simply rewarding wrong-but-fast kernels, but five fixed-shape random tests are empirical, not proof of equivalence. v0 also suffered microsecond tasks dominated by launch overhead, near-constant or numerically degenerate tasks, recurrent-state leakage, high-level-operator bypasses, no-op/memory-reuse hacks, and stream/synchronization timing cheats. (https://arxiv.org/html/2502.10517v1; https://scalingintelligence.stanford.edu/blogs/kernelbenchv01/) **v0 → v0.1** resized Levels 1–2 toward 1–15 ms on H100, repaired degenerate operation sequences and numerics, made recurrent state explicit, and added optional `torch.rand_mix` distributions; defaults remain `torch.randn`. Defenses now include adversarial tests, regex-based static checks, warnings for speedups above 10×, cold-cache timing, and recommendations for roofline sanity checks and manual inspection—authors still consider adversary-resistant rewards an open problem. Baseline timing files should be regenerated locally because hardware, power, and software versions affect results. (https://scalingintelligence.stanford.edu/blogs/kernelbenchv01/; https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/main/EVAL.md; https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/main/README.md)

- **Headline results**: One-shot DeepSeek-R1 achieved `fast_1` of **12%, 36%, and 2%** on Levels 1–3 against PyTorch Eager; OpenAI o1 achieved **10%, 24%, and 12%**. Ten-turn DeepSeek-R1 refinement with generation, execution, and profiling feedback reached **43%, 72%, and 18%**, respectively. (https://arxiv.org/html/2502.10517v1)

- **TPU / JAX / XLA / Pallas**: No TPU, JAX, XLA, or Pallas backend or evaluation was found. The paper says evaluation had been limited to GPUs and identifies expansion to other accelerators as future work. (https://arxiv.org/html/2502.10517v1; https://raw.githubusercontent.com/ScalingIntelligence/KernelBench/main/README.md)

### Lessons for a TPU kernel bench (opinion)
- Preserve the simple `Model`/`ModelNew` contract, but make supported Pallas, JAX, and PyTorch/XLA paths explicit rather than claiming language agnosticism.
- Use hidden shapes, diverse distributions, state-reset tests, and tighter dtype-specific tolerances; five standard-normal cases are too weak.
- Time with TPU-aware synchronization and device timers, clear compilation from steady-state measurement, and report variance and host-visible latency.
- Separate `fast_0`, `fast_1`, and stricter thresholds; retain raw per-task latencies so baselines can be strengthened without rerunning generation.
- Treat generated code as adversarial: sandbox it, detect asynchronous escapes and result reuse, and add physical performance-bound checks.
- Scale tasks beyond launch overhead and include both compiler-beating fusion tasks and realistic end-to-end architectures.

---

<!-- slice: multikernel -->
### MultiKernelBench
- **What / who / when**: Nanjing University’s multi-platform LLM kernel-generation benchmark, released July 2025; the paper evaluates CUDA, AscendC, and JAX/Pallas-on-TPU. [Paper](https://arxiv.org/html/2507.17773v2), [repository/dataset](https://github.com/wzzll123/MultiKernelBench), [reference tasks](https://github.com/wzzll123/MultiKernelBench/tree/main/reference) (https://arxiv.org/html/2507.17773v2).
- **Task set**: The paper has **285 tasks in 14 functional categories**, all offered to each backend rather than having a separate TPU subset: Activation 15, Broadcast 10, Convolution 34, Full Architecture 50, Fusion 100, Loss 7, Math 6, Matrix Multiply 17, Normalization 8, Optimizer 5, Pooling 6, Index 12, Resize 10, Reduce 5. It recategorizes KernelBench’s 250 tasks and adds tasks from PyTorch’s native kernel library; functional categories replace KernelBench’s three coarse difficulty levels. Current `main` later added 15 attention tasks, so it no longer exactly matches the paper (https://arxiv.org/html/2507.17773v2) (https://github.com/wzzll123/MultiKernelBench#latest-news).
- **Task format**: Input is a PyTorch `Model`, `get_inputs()`, and `get_init_inputs()`, plus a platform-specific one-shot example. Output is self-contained Python containing `ModelNew`; references live at `reference/{category}/{op}.py`, generated responses at `output/{language}/{strategy}/{temperature}-{top_p}/{model}/run{run}/{op}.txt`. TPU output uses Python/JAX Pallas: `pl.pallas_call`, `@jax.jit`, and `torch_xla.experimental.custom_kernel.make_kernel_from_pallas` for PyTorch integration. The supplied add example loads whole tensor refs and writes `z_ref[...] = x + y` (https://arxiv.org/html/2507.17773v2) (https://raw.githubusercontent.com/wzzll123/MultiKernelBench/main/prompt_generators/prompt_utils.py) (https://raw.githubusercontent.com/wzzll123/MultiKernelBench/main/prompts/pallas_new_model_add.py).
- **Correctness check**: Five randomized trials per task, with `torch.allclose(atol=rtol=1e-2)` and an explicit shape check; any mismatch or runtime exception fails. Seed 1024 aligns reference/custom model weights, but shapes and dtypes remain those fixed by each task’s `get_inputs`; there is no general multi-shape or backward-pass test. The authors intentionally allow the loose tolerance for BF16/FP8 optimizations (https://arxiv.org/html/2507.17773v2) (https://raw.githubusercontent.com/wzzll123/MultiKernelBench/main/backends/pallas_backend.py) (https://raw.githubusercontent.com/wzzll123/MultiKernelBench/main/config.py).
- **Performance measurement**: Baseline is PyTorch eager on the same backend. `SpeedUpα@k` is the fraction of tasks where at least one of \(k\) samples reaches speedup \(\ge\alpha\); `Pass@k` and `Compilation@k` analogously require one passing/compiling sample. On TPU, the code performs ten warm-ups, then 100 measured executions, discarding the first measurement. Each measurement uses `torch_xla.sync(wait=True)`, `xm.mark_step()`, `xm.wait_device_ops()`, and XLA’s `ExecuteTime` counter—not host wall time. First-call JIT is absorbed by warm-up and compilation is therefore excluded from the reported execution counter. Hardware was Google Cloud **TPU v2-8**; the README suggests Colab as a resource option but does not establish that the paper ran there (https://arxiv.org/html/2507.17773v2) (https://raw.githubusercontent.com/wzzll123/MultiKernelBench/main/backends/pallas_backend.py) (https://github.com/wzzll123/MultiKernelBench#set-up).
- **Harness**: The reported generation path is a single chat-completion call, not an agent loop. Each response is executed with `exec`; evaluation launches a fresh Python subprocess per task with a 180-second timeout, but no container isolation is described. A new platform subclasses `Backend`, implements device/hardware discovery, compile, correctness, timing, and optional cleanup, then registers with `@register_backend(name)` (https://raw.githubusercontent.com/wzzll123/MultiKernelBench/main/generate_and_write.py) (https://raw.githubusercontent.com/wzzll123/MultiKernelBench/main/evaluation.py) (https://raw.githubusercontent.com/wzzll123/MultiKernelBench/main/backends/backend_registry.py).
- **Known flaws and defenses**: Same-shape random testing, loose tolerance, forward-only checks, and arbitrary `exec` leave overfitting and reward-hacking opportunities. The paper’s main defense is manual review/execution of added references and examples; it reports stable timings but no detailed noise statistics. Current `main` advertises anti-hack detection for PyTorch/Python substitution, but the base implementation is opt-in and Pallas does not override it (https://arxiv.org/html/2507.17773v2) (https://github.com/wzzll123/MultiKernelBench#latest-news) (https://raw.githubusercontent.com/wzzll123/MultiKernelBench/main/backends/backend_registry.py) (https://raw.githubusercontent.com/wzzll123/MultiKernelBench/main/backends/pallas_backend.py).
- **Headline results**: DeepSeek-R1’s CUDA `Pass@1`/`SpeedUp1@1` was **52.6%/26.0%**, versus best AscendC `Pass@1` of only **2.5%**. Claude-Sonnet-4 led Pallas at **8.4% Pass@1, 10.5% Pass@5, and 7.7% SpeedUp1@1**. Pallas failures included hallucinated unexpected keyword arguments (22.4%) and rank-zero/scalar lowering errors (5%) (https://arxiv.org/html/2507.17773v2).
- **TPU / JAX / XLA / Pallas**: This is the paper’s TPU path: JAX Pallas wrapped through PyTorch/XLA, evaluated on TPU v2-8 using XLA execution metrics. Category-aware Pallas examples for Activation, Loss, Matrix Multiply, Normalization, and Reduce produced relative pass-rate gains exceeding 100% (https://arxiv.org/html/2507.17773v2).

### robust-kbench
- **What / who / when**: Sakana AI’s September 2025 benchmark and agentic CUDA discovery/verification/optimization framework. [Paper](https://arxiv.org/html/2509.14279), [repository](https://github.com/SakanaAI/robust-kbench), [tasks](https://github.com/SakanaAI/robust-kbench/tree/main/tasks), [released kernels/results](https://github.com/SakanaAI/robust-kbench/tree/main/highlighted) (https://arxiv.org/html/2509.14279).
- **Task set**: The paper introduces nine realistic MNIST, LayerNorm, ResNet, and LLaMA tasks, all with multiple input/initialization configurations; five support backward. It also reevaluates KernelBench levels 1–2 (200 tasks). Current README lists eleven standalone tasks plus imported KernelBench tasks; there are no difficulty levels (https://arxiv.org/html/2509.14279) (https://github.com/SakanaAI/robust-kbench#-supported-tasks).
- **Task format**: A task directory contains `func_forward.py`, optionally `func_backward.py`, `config_forward.json`/`config_backward.json`, and reference `forward.cu`/`backward.cu`. Configs enumerate input shapes, initialization methods, shared dimensions, and pass type. The agent receives functional PyTorch/autograd code and returns CUDA C++ loaded through `torch.utils.cpp_extension.load`; optimization prompts request a defined code/thought schema (https://arxiv.org/html/2509.14279) (https://raw.githubusercontent.com/SakanaAI/robust-kbench/main/robust_kbench/kernel_task.py).
- **Correctness check**: Five deterministic random trials per configuration, with trial seeds generated from seed 42 and `atol=rtol=1e-5`. Every selected input shape and initialization must pass. Forward compares reference against two consecutive CUDA executions; backward compares all parameter/input gradient keys, shapes, and values. FP32 mode disables TF32. Compilation/runtime failure, abnormal termination, or any mismatch fails the kernel (https://raw.githubusercontent.com/SakanaAI/robust-kbench/main/robust_kbench/sandbox/correct_forward_fn.py) (https://raw.githubusercontent.com/SakanaAI/robust-kbench/main/robust_kbench/sandbox/correct_backward_fn.py) (https://raw.githubusercontent.com/SakanaAI/robust-kbench/main/robust_kbench/primitives/forward/cuda_correct.py).
- **Performance measurement**: Paper experiments used individual H100 GPUs, 25 warm-ups, and the mean of 2,000 synchronized CUDA-event trials; current API defaults to 10,000. It also provides `torch.utils.benchmark`, Triton `do_bench`, and Kineto estimators. Compilation occurs during loading/warm-up, outside event timing. Reported speedups use native PyTorch on one input setting, except LayerNorm versus `torch.compile`; **FAILED: the paper does not state an exact algebraic speedup or benchmark-wide aggregation formula** (https://arxiv.org/html/2509.14279) (https://raw.githubusercontent.com/SakanaAI/robust-kbench/main/robust_kbench/sandbox/eval_forward_fn.py).
- **Harness**: This is an agent loop: up to ten translation retries with LLM-summarized compile/runtime errors, then ten evolutionary generations sampling eight proposals and hardware-testing the four best soft-verified candidates. Agents receive previous kernels, correctness/runtime results, and summarized Torch/NCU/Clang-tidy profiles. Execution uses spawned multiprocessing workers and fresh subprocesses, GPU pinning, timeouts/process-group termination, and per-GPU temporary `torch_extensions` caches; no container boundary is described (https://arxiv.org/html/2509.14279) (https://raw.githubusercontent.com/SakanaAI/robust-kbench/main/robust_kbench/parallel.py) (https://raw.githubusercontent.com/SakanaAI/robust-kbench/main/robust_kbench/primitives/execute.py).
- **Known flaws and defenses**: Identified KernelBench exploits were inefficient eager baselines/broadcasting, redundant-operation removal, fixed-shape and weight hardcoding, outputs confined to `[-0.01,0.01]`, insufficient output/axis/input variation, and small-kernel CPU timing overhead. Examples achieved 51.159× through a weak baseline and 123.603× by hardcoding softmax over one element to 1.0. Defenses include output-range/std/axis/input-impact filters, LLM screening for inefficient baselines, multi-shape/multi-init/multi-seed forward/backward checks, and three timing methods. Specialized compile/memory/numerical LLM verifiers prefilter candidates but achieve only 0.82/0.80/0.73 accuracy, so hardware verification remains necessary. Optimization still overfits the single timed shape, and the README explicitly warns about unknown reward hacks (https://arxiv.org/html/2509.14279) (https://github.com/SakanaAI/robust-kbench#-task-filtering-procedure) (https://github.com/SakanaAI/robust-kbench#-a-note-of-caution).
- **Headline results**: Removing contaminated KernelBench tasks reduced mean speedup from **3.13× to 1.49×**. Robust-task optimization reached **2.5× forward speedup**; verifier assistance increased valid forward proposals from **55–70% to 80–85%** (https://arxiv.org/html/2509.14279).
- **TPU / JAX / XLA / Pallas**: Nothing found; the framework and evaluation environment are CUDA/PyTorch-specific (https://arxiv.org/html/2509.14279).

### Lessons for a TPU kernel bench (opinion)
- Test held-out shapes, initializations, seeds, and dtypes; include backward gradients where applicable.
- Separate correctness from speed eligibility and use task-appropriate tolerances plus output-range/variance filters.
- Time with `block_until_ready()` after JIT warm-up; report compilation separately and cross-check timing methods.
- Compare against both eager and compiler-optimized XLA baselines, on identical inputs and devices.
- Combine static anti-bypass checks with behavioral tests; LLM verifiers should filter, never decide correctness.
- Run untrusted submissions in isolated processes/containers with timeouts, clean caches, version pinning, and complete raw logs.

---

<!-- slice: amd_geak -->
### TritonBench-revised / TritonBench-modified
- **What / who / when**: AMD’s 2025 GEAK v1 revision of 184 TritonBench-G generation tasks; the same benchmark, with expanded tests, was reused for v2. Paper: https://arxiv.org/html/2507.23194v1; code/data: https://github.com/AMD-AGI/GEAK-eval (https://arxiv.org/html/2507.23194v1).
- **Task set**: 184 tasks inherited from TritonBench-G, divided into five difficulty levels containing 3, 27, 65, 84, and 5 kernels respectively. These are single-file instruction-to-Triton generation tasks, not the later repository-editing tasks (https://rocm.blogs.amd.com/software-tools-optimization/triton-kernel-ai/README.html).
- **Task format**: Given a brief natural-language description and, in GEAK, contextual/reference information, the model returns a complete Python file containing Triton implementation and wrapper. Each dataset item is one `.py` file under `geak_eval/data/TritonBench/data/TritonBench_G_v1/`; reference kernel, test function(s), and `result_gold = test_*()` coexist in that file. For example, `add_example.py` tests four shapes, including an empty tensor (https://github.com/AMD-AGI/GEAK-eval/blob/master/geak_eval/data/TritonBench/data/TritonBench_G_v1/add_example.py).
- **Correctness check**: Call accuracy requires compilation and execution without errors; execution accuracy requires every unit-test output to match the reference. AMD replaced stdout comparison with tolerance-based tensor comparison, restored missing test calls, fixed inconsistent tests, and standardized random-input seeding. The current runner invokes comparison with `atol=1e-2`, `rtol=1e-1`; comparison code uses seed 42 and `torch.allclose`/`np.allclose`. The original at-most-six-tests-per-kernel structure remained, so there is no universal number of inputs or shapes (https://github.com/AMD-AGI/GEAK-eval/blob/master/geak_eval/run.py; https://github.com/AMD-AGI/GEAK-eval/blob/master/geak_eval/evaluators/TB_correctness.py; https://arxiv.org/html/2507.23194v1). V2 added randomized large inputs up to 32K and stopped immediately on mismatch (https://rocm.blogs.amd.com/artificial-intelligence/geak-agents-family/README.html).
- **Performance measurement**: Reference ground-truth kernels are the baseline. Paper formula: for correct kernels only, compute per unit test \(r_t=\operatorname{median}(L^{ref}_t)/\operatorname{median}(L^{gen}_t)\), then take the expectation over tests; report average speedup over kernels. Hardware was MI250X and MI300X (https://arxiv.org/html/2507.23194v1). Current GEAK-eval uses Triton `do_bench`, median return mode, default warmup 25 and repetition 100; its adaptive configuration can raise these to warmup 100–1000 and repetition 1000–10000 until stable. Compilation happens before timing through normal callable execution; explicit cache-clearing policy was not found (https://github.com/AMD-AGI/GEAK-eval/blob/master/geak_eval/perf/performance_utils.py).
- **Harness**: Evaluation is separate from generation: callable check, output comparison, then timing only if correct (https://github.com/AMD-AGI/GEAK-eval/blob/master/README.md). GEAK v1 supplies the agent loop—generator, evaluator, reflector, optimizer—with one-shot retrieval, hardware knowledge, error-trace feedback, debugging-attempt limits, and sequential/parallel sampling; these are agent features, not benchmark tasks (https://arxiv.org/html/2507.23194v1). V2 adds multiple offspring, LLM ranking, and `rocprof-compute` feedback; OpenEvolve instead performs Triton-to-Triton MAP-Elites quality-diversity search with small→medium→full-input cascade filtering (https://rocm.blogs.amd.com/artificial-intelligence/geak-agents-family/README.html). **FAILED:** container isolation and compilation-cache handling are not documented in the fetched v1/v2 sources.
- **Known flaws and defenses**: AMD found 37 AMD failures—shared-memory errors, invalid HIP arguments, and missing modules—and made those kernels AMD-compliant. It also fixed missing calls that had made empty stdout strings compare equal, missing `result_gold`, seed inconsistencies, and seven memory-access faults. Exact per-file fixes among the 37 were not enumerated: **FAILED** (https://arxiv.org/html/2507.23194v1; https://github.com/AMD-AGI/GEAK-eval/blob/master/README.md). AMD explicitly warns that retaining TritonBench-G’s narrow tests can produce false-positive correctness and inflated pass rates; v2’s larger randomized tests and immediate mismatch failure are the main defense (https://arxiv.org/html/2507.23194v1; https://rocm.blogs.amd.com/artificial-intelligence/geak-agents-family/README.html).
- **Headline results**: V1 on MI300X: 54.89% execution accuracy and 2.59× average speedup. V2 OptimAgentv2: 63.04% and 5.31×; OpenEvolve: 56.01% of kernels improved, with 3.42× average speedup **among successfully optimized kernels** (https://rocm.blogs.amd.com/software-tools-optimization/triton-kernel-ai/README.html; https://rocm.blogs.amd.com/artificial-intelligence/geak-agents-family/README.html).
- **TPU / JAX / XLA / Pallas**: Nothing found.

### ROCm Triton Benchmark / ROCm-bench
- **What / who / when**: AMD’s expert-written, real-world ROCm Triton suite, introduced with GEAK v1 in 2025 and stored in GEAK-eval (https://rocm.blogs.amd.com/software-tools-optimization/triton-kernel-ai/README.html).
- **Task set**: 30 kernels in v1, expanded to 31 in v2; sources include ROCm Triton, AITER, AOTriton, vLLM, PyTorch, XFormers, bitsandbytes, and TransformerEngine. Frontier LLMs helped refactor kernels/tests into TritonBench-revised format (https://rocm.blogs.amd.com/software-tools-optimization/triton-kernel-ai/README.html; https://rocm.blogs.amd.com/artificial-intelligence/geak-agents-family/README.html). No difficulty levels are reported.
- **Task format**: V1 is instruction-to-Triton returning a Python/Triton file; v2 additionally supports existing-file Triton-to-Triton optimization. Files live under `geak_eval/data/ROCm/data/ROCm_v1/` and contain implementation, pytest correctness/performance tests, seed helpers, and result-saving hooks (https://rocm.blogs.amd.com/artificial-intelligence/geak-agents-family/README.html; https://github.com/AMD-AGI/GEAK-eval/tree/master/geak_eval/data/ROCm/data/ROCm_v1).
- **Correctness check**: Tests are kernel-specific rather than a fixed count. Example `test_add_kernel.py`: two correctness cases at size 98,432, FP16 and FP32, seed 42, `assert_close(rtol=1e-2, atol=1e-3)`; its four performance cases add size 1,048,576 in both dtypes. Reference and candidate pytest outputs are saved and compared tensor-by-tensor; any failed case fails execution accuracy (https://github.com/AMD-AGI/GEAK-eval/blob/master/geak_eval/data/ROCm/data/ROCm_v1/test_add_kernel.py; https://github.com/AMD-AGI/GEAK-eval/blob/master/geak_eval/evaluators/ROCm_correctness.py).
- **Performance measurement**: Correct candidates are compared with expert reference kernels using median `triton.testing.do_bench` latency; typical configuration is 25 warmups and 100 repetitions, with per-test reference/generated ratios averaged. V1 used MI250X/MI300X; v2 tables used MI300 (https://arxiv.org/html/2507.23194v1; https://github.com/AMD-AGI/GEAK-eval/blob/master/geak_eval/perf/ROCm/performance_utils_pytest.py).
- **Harness**: ROCm correctness executes reference and generated files through separate pytest subprocesses, excluding performance tests, with a one-hour global timeout; performance runs afterward (https://github.com/AMD-AGI/GEAK-eval/blob/master/geak_eval/evaluators/ROCm_correctness.py). The generator/reflector/optimizer and v2 evolutionary search remain agent-side components, not task definitions (https://rocm.blogs.amd.com/artificial-intelligence/geak-agents-family/README.html).
- **Known flaws and defenses**: AMD describes these tests as broader than TritonBench-revised, covering multiple conditions, edge cases, and reference outputs, but still finite. V2 enlarged randomized inputs and gated all speedups on correctness; OpenEvolve’s reported average additionally conditions on successful optimization, which can make it incomparable with all-task averages (https://arxiv.org/html/2507.23194v1; https://rocm.blogs.amd.com/artificial-intelligence/geak-agents-family/README.html).
- **Headline results**: V1 MI300X: 63.33% execution accuracy but only 0.92× speedup against expert AMD-tuned code; 11/30 generated kernels beat their baseline. V2 OpenEvolve: 56.67% success and 7.02× average among successes (https://rocm.blogs.amd.com/software-tools-optimization/triton-kernel-ai/README.html; https://rocm.blogs.amd.com/artificial-intelligence/geak-agents-family/README.html).
- **TPU / JAX / XLA / Pallas**: Nothing found.

### AgentKernelArena with GEAK v3
- **What / who / when**: GEAK v3 moves evaluation from GEAK-eval single files to repository-level HIP-, Triton-, and FlyDSL-to-same-language optimization in AgentKernelArena (https://rocm.blogs.amd.com/artificial-intelligence/kernel-optimization-agent/README.html).
- **Task set**: Published v3 results cover 16 HIP kernels, 17 Triton kernels, and 12 FlyDSL kernels. L1 is one kernel function, L2 spans related functions/wrappers/launch logic, and L3 requires repository/build/dispatch/harness understanding (https://rocm.blogs.amd.com/artificial-intelligence/kernel-optimization-agent/README.html).
- **Task format**: Input is a repository, target kernel, dependencies and tests; output is a winning multi-file diff plus benchmark evidence, profiling logs, and report. Agents create sequential patches in isolated git workspaces (https://rocm.blogs.amd.com/artificial-intelligence/kernel-optimization-agent/README.html). The v3 blog’s legacy task paths now return 404, so exact historical filenames are **FAILED**; current Arena schema-v3 packages instead use `task.yaml`, `reference.py`, `baseline/`, `workloads.json`, and README, with only `solution/` editable (https://github.com/AMD-AGI/AgentKernelArena/blob/main/README.md; https://github.com/AMD-AGI/AgentKernelArena/blob/main/docs/reference/benchmark-methodology.md).
- **Correctness check**: Only patches passing correctness and benchmarking count. Current Arena checks against high-precision PyTorch references, validates every timed sample, protects evaluator/reference/baseline files by snapshots, and rejects workload identity changes (https://rocm.blogs.amd.com/artificial-intelligence/kernel-optimization-agent/README.html; https://github.com/AMD-AGI/AgentKernelArena/blob/main/docs/reference/benchmark-methodology.md).
- **Performance measurement**: V3 reports geometric-mean baseline-latency/candidate-latency speedups on MI355X; v1/v2 arithmetic averages must not be compared directly with this metric (https://rocm.blogs.amd.com/artificial-intelligence/kernel-optimization-agent/README.html). Current Arena uses HIP/CUDA-graph cold-cache timing: 10 warmups, 100 samples, median, 1-GiB cache flush before each replay, two alternating input draws, interleaved final baseline/candidate remeasurement, and geometric mean across cases (https://github.com/AMD-AGI/AgentKernelArena/blob/main/docs/reference/benchmark-methodology.md).
- **Harness**: GEAK v3 is a mini-swe-based multi-round loop: discover/generate harness, freeze evaluation contract, measure baseline, plan, dispatch parallel agents, test patches, and carry forward the best verified patch. Profiling and retrieval tools are exposed through MCP; Docker execution is current Arena practice. Compilation/JIT is excluded from canonical timed calls; protected workspaces are reproducibility boundaries, **not security sandboxes** (https://rocm.blogs.amd.com/artificial-intelligence/kernel-optimization-agent/README.html; https://github.com/AMD-AGI/AgentKernelArena/blob/main/docs/reference/benchmark-methodology.md; https://github.com/AMD-AGI/AgentKernelArena/blob/main/README.md).
- **Known flaws and defenses**: Fixed contracts, independent evaluation, protected files, matching shapes/dtypes/methods, output checks during timing, and baseline interleaving address evaluator tampering, workload reduction, wrong-but-fast submissions, and noise. Arena nevertheless states finite numerical/semantic checks cannot prove validity; current default reward is \(\max(0,1-1.05/s)\), so merely correct code earns no performance reward (https://github.com/AMD-AGI/AgentKernelArena/blob/main/README.md).
- **Headline results**: MI355X GEAK v3: HIP 3.02× versus mini-swe 2.11×; Triton 2.22× versus 1.25×; FlyDSL 1.06× final geomean speedup (https://rocm.blogs.amd.com/artificial-intelligence/kernel-optimization-agent/README.html).
- **TPU / JAX / XLA / Pallas**: Nothing found.

### Lessons for a TPU kernel bench (opinion)
- Separate immutable task/evaluation contracts from agent scaffolding, as GEAK-eval versus GEAK and Arena versus GEAK illustrate.
- Prefer hidden randomized shapes, edge cases, dtypes, and fresh seeds; narrow visible tests demonstrably permit false-positive kernels.
- Gate timing on correctness and verify outputs produced by the actual timed replay, preventing skipped computation and wrong-but-fast submissions.
- Use paired/interleaved baseline timing, device events, cache policy disclosure, and geometric means across matched workloads; preserve raw samples.
- Report both generation and optimization tracks separately, and distinguish all-task averages from OpenEvolve-style successful-kernel-only averages.
- Test repository-level patches in protected workspaces, exclude compilation from steady-state timing, and record JIT/cache behavior explicitly.

---

<!-- slice: amd_arena -->
### AMD AgentKernelArena (AKA)
- **What / who / when**: AMD’s open-source agentic GPU-kernel benchmark, published in 2026. Paper: https://arxiv.org/abs/2605.16819; repository: https://github.com/AMD-AGI/AgentKernelArena; later release blog: https://rocm.blogs.amd.com/software-tools-optimization/agent-kernel-arena/README.html. **Version warning:** the paper evaluates 196 tasks and additive scoring; current `main` has a redesigned schema-v3 task contract and bounded reward. The descriptions below distinguish them.

- **Task set**: The paper contains **196 tasks**: 24 HIP-to-HIP from GPU Mode, 148 Triton-to-Triton (118 vLLM plus 30 ROCmBench), and 24 PyTorch-to-HIP mirroring the HIP operators. Coverage includes activation, attention, normalization, GEMM, MoE, quantization, sampling, reductions, and losses; PyTorch-to-HIP requires implementation from scratch and is described as most demanding (https://arxiv.org/html/2605.16819v1#S3.SS2). No formal difficulty levels are given in the paper. A later blog snapshot instead lists **214 configurations**: 148 Triton, 36 HIP, 26 PyTorch-to-HIP, and four repository-scale rocPRIM tasks at L3 (https://rocm.blogs.amd.com/software-tools-optimization/agent-kernel-arena/README.html).

- **Task format**: In the paper, agents receive the source files, target functions, compile/correctness/performance commands, task instructions, workspace path, and optional architecture/HIP/Triton cheatsheets; they edit code rather than return one code block (https://arxiv.org/html/2605.16819v1#S3.SS1). The original task layout is `source/`, `scripts/task_runner.py`, and `config.yaml`; the latter declares `target_kernel_functions`, three commands, `task_type`, and `prompt.instructions` (https://rocm.blogs.amd.com/software-tools-optimization/agent-kernel-arena/README.html). Current schema-v3 packages are `task.yaml`, `reference.py`, `baseline/`, `workloads.json`, optional `inputs.py`, and `README.md`. `task.yaml` specifies axes, tensor shapes/dtypes/distributions, reference, versioned baseline provenance, comparison bound, workloads, and architecture; `workloads.json` labels each case correctness-only or correctness+performance (https://raw.githubusercontent.com/AMD-AGI/AgentKernelArena/main/docs/how-to/add-task.md). For example, current RMSNorm has nine visible cases from 1 to 204,800 tokens, BF16 inputs, a float64 reference, and a vLLM v0.11.0 Triton baseline (https://raw.githubusercontent.com/AMD-AGI/AgentKernelArena/main/tasks/triton/normalization/rms_norm/bf16_h8192/task.yaml; https://raw.githubusercontent.com/AMD-AGI/AgentKernelArena/main/tasks/triton/normalization/rms_norm/bf16_h8192/workloads.json).

- **Correctness check**: Paper-version tasks require every visible shape to pass against a task-specific PyTorch or explicit functional reference, with task/dtype-dependent tolerances; any failed case blocks performance. Random-input counts and seeds are **FAILED: not documented in the paper’s benchmark section** (https://arxiv.org/html/2605.16819v1#S3.SS3). Its RMSNorm example uses five FP16 shapes, an FP32 reference, and `torch.allclose(atol=rtol=1e-2)` (https://rocm.blogs.amd.com/software-tools-optimization/agent-kernel-arena/README.html). Current tasks run every case twice using two framework-derived seeds in the same buffers, poison outputs, verify read-only inputs are unchanged, and check outputs during timed replays. Comparison can be exact, fixed-tolerance, SQNR, output-rounding, or default baseline-relative numerical error (https://raw.githubusercontent.com/AMD-AGI/AgentKernelArena/main/docs/how-to/add-task.md).

- **Performance measurement**: The paper uses **10 warmups + 100 timed iterations**, `torch.cuda.Event` GPU timing, MI300X with ROCm 7.1.1/PyTorch 2.10.0/Triton 3.6.0, and three complete agent runs per configuration (https://arxiv.org/html/2605.16819v1#S3.SS3; https://arxiv.org/html/2605.16819v1#S4). Baselines are original HIP, original Triton, or PyTorch eager respectively. Per case, \(s_i=t_{base,i}/t_{opt,i}\); paper task speedup is the arithmetic mean of \(s_i\), with mean/geometric-mean task aggregates and `fast₁`/`fast₂` rates (https://arxiv.org/html/2605.16819v1#S3.SS3). Paper score is **\(20\,1[\mathrm{compile}]+100\,1[\mathrm{correct}]+100s\,1[\mathrm{correct}]\)** (https://arxiv.org/html/2605.16819v1#S3.SS3). Current `main` instead interleaves fresh baseline/candidate measurements, uses cold-cache CUDA/HIP-graph replay (10 warmups, 100 samples, median, 1 GiB flush before each replay), combines case speedups geometrically, and scores **\(max(0,1-1.05/s)^p\)**, default \(p=1\), only after compilation, correctness, workload, and timing-method gates (https://raw.githubusercontent.com/AMD-AGI/AgentKernelArena/main/docs/reference/benchmark-methodology.md; https://raw.githubusercontent.com/AMD-AGI/AgentKernelArena/main/src/score.py).

- **Harness**: This is a full agent loop with shell, compiler, tests, and profiler access, not a single LLM call. Each task gets a timestamped copied workspace; the framework measures the baseline, launches one registered agent, then independently runs gated compilation→correctness→performance (https://arxiv.org/html/2605.16819v1#S3.SS1). The paper compares Claude Code, Cursor Agent, and Codex Agent across eight model configurations; each runs through its official CLI with a common prompt, 3600-second hard timeout, and prompt-requested `max_iterations=3`, not a tool-call cap (https://arxiv.org/html/2605.16819v1#S4). The blog separately compares six configurations, adding specialized GEAKv3 (https://rocm.blogs.amd.com/software-tools-optimization/agent-kernel-arena/README.html). HIP uses `hipcc`; Triton uses AST validation/import, with compilation outside timed execution (https://arxiv.org/html/2605.16819v1#S3.SS3; https://raw.githubusercontent.com/AMD-AGI/AgentKernelArena/main/docs/reference/benchmark-methodology.md). **Compile-cache policy: FAILED: no explicit paper description found.** Current runs use Docker, but its privileged workers mount repository/authentication state and are explicitly **not security sandboxes** (https://raw.githubusercontent.com/AMD-AGI/AgentKernelArena/main/README.md).

- **Known flaws and defenses**: Visible-shape overfitting is addressed with eight unreleased unseen configurations per task spanning boundary, scale, alignment, aspect-ratio, and production cases; PyTorch-to-HIP conditional correctness falls to 59.7–90.3%, revealing shape hardcoding (https://arxiv.org/html/2605.16819v1#S4.SS2). Three repeated runs address agent/timing variability, while arithmetic mean speedups remain outlier-sensitive and PyTorch eager is acknowledged as comparatively weak (https://arxiv.org/html/2605.16819v1#S4.SS1). Current defenses are substantially stronger: only `solution/` is editable; snapshots reject modification of evaluators, references, baselines, or cases; static/runtime rules prohibit library-kernel substitution and hard-coded/evaluator shortcuts; timing/workload mismatches fail closed; and optional held-out evaluation uses fresh seeds (https://raw.githubusercontent.com/AMD-AGI/AgentKernelArena/main/docs/how-to/add-task.md; https://raw.githubusercontent.com/AMD-AGI/AgentKernelArena/main/docs/reference/benchmark-methodology.md; https://raw.githubusercontent.com/AMD-AGI/AgentKernelArena/main/docs/how-to/held-out-evaluation.md).

- **Headline results**: Across all 196 paper tasks, best mean speedups were **6.69× HIP-to-HIP** (Claude Code/Opus 4.6), **2.13× Triton-to-Triton** (Cursor/Opus 4.7 High), and **6.89× PyTorch-to-HIP** (Cursor/Opus 4.6 High) (https://arxiv.org/html/2605.16819v1#S4.SS1). HIP/Triton correctness was at least 91%; unseen conditional correctness was 93.6–100% and 90.9–99.4%, respectively (https://arxiv.org/html/2605.16819v1#S4.SS2).

- **TPU / JAX / XLA / Pallas**: **Nothing found** in the paper, blog, or current task contract; the implementation targets AMD ROCm, HIP, Triton, and—in current `main`—Gluon, FlyDSL, assembly, and TileLang baselines (https://raw.githubusercontent.com/AMD-AGI/AgentKernelArena/main/docs/how-to/add-task.md).

### Lessons for a TPU kernel bench (opinion)
- Keep optimization and trusted evaluation separate; expose only an implementation subtree and integrity-check everything else.
- Make private shapes, seeds, dtypes, and boundary cases first-class scoring inputs, not an optional post-hoc analysis.
- Interleave baseline/candidate measurements, retain raw samples, use geometric means, and reject mismatched timing methods.
- Treat compilation and correctness as gates; report speed separately rather than allowing an unbounded score to hide failures.
- Specify Pallas/XLA compilation boundaries explicitly: exclude JIT and autotuning from steady-state timing unless compile cost is itself measured.
- Include both kernel-to-kernel optimization and reference-to-Pallas generation; expect the latter to exhibit substantially worse hidden-shape generalization.

---

<!-- slice: gpumode -->
# GPU MODE KernelBot and AMD kernel competitions

Scope: current public repositories and competition write-ups. The supplied documentation URL returns **404**, so implementation details below come primarily from source code (https://gpu-mode.github.io/kernelbot/docs/intro).

## 1. GPU MODE KernelBot platform

### What/who/when

KernelBot is GPU MODE’s open-source competition backend. Users submit through `popcorn-cli`; problem authors supply tasks through `gpu-mode/reference-kernels`. Alex Zhang, Matej Sirovatka, Erik Schultheis, Benjamin Horowitz, and Mark Saroufim presented it at ICML 2025’s CODEML workshop (https://github.com/gpu-mode/kernelbot; https://icml.cc/virtual/2025/48171).

### Task set

The repository hosts educational PMPP problems and sponsored AMD, NVIDIA, Helion, BioML, Trimul, and linear-algebra competitions. AMD entries include single-GPU inference, distributed inference, and 2026 MXFP4 qualifiers (https://github.com/gpu-mode/reference-kernels).

### Task format

A problem normally provides `reference.py`, `task.py`, `task.yml`, and often `submission.py`. `task.yml` maps submission and evaluator files, selects language and entry point, embeds the task description/templates, and defines tests, benchmarks, timeouts, and ranking. Competition YAML adds deadlines and permitted GPUs (https://github.com/gpu-mode/reference-kernels#problem-definition; https://github.com/gpu-mode/kernelbot/blob/main/src/libkernelbot/task.py).

### Correctness check

Correctness is problem-owned: the evaluator generates inputs, invokes the submitted entry point, and calls the reference’s `check_implementation`. Ranked runs use a leaderboard secret seed, which is combined with public per-case seeds before generation (https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd/eval.py; https://github.com/gpu-mode/kernelbot/blob/main/src/libkernelbot/run_eval.py).

### Performance measurement

There is no single universal timing policy: each problem evaluator emits per-benchmark mean runtimes. KernelBot supports arithmetic mean, geometric mean, or a single final benchmark. Geometric ranking is exactly \((\prod_i t_i)^{1/n}\), with nanoseconds converted to seconds (https://github.com/gpu-mode/kernelbot/blob/main/src/libkernelbot/submission.py).

### Harness

GitHub Actions dispatch compressed submission payloads to hardware-specific self-hosted runners; Modal provides containerized NVIDIA execution. AMD MI300 jobs map to `amdgpu-mi300-x86-64`; NVIDIA’s workflow names a B200 runner. Modal supports optional CPU precompilation of import-time `load_inline` submissions before GPU allocation (https://github.com/gpu-mode/kernelbot/blob/main/src/libkernelbot/launchers/github.py; https://github.com/gpu-mode/kernelbot/blob/main/.github/workflows/nvidia_workflow.yml; https://github.com/gpu-mode/kernelbot/blob/main/docs/python-cpu-compilation.md).

### Known flaws and defenses

A later KernelGuard release treats timer/evaluator monkey-patching, result replay, pointer- or shape-keyed caches, CUDA Graph replay, unsynchronized streams, precision downgrades, hardcoded benchmark dispatch, dynamic execution, and runtime introspection as hack categories. KernelBot can reject flagged benchmark/profile/leaderboard submissions and records hacked submissions separately (https://pypi.org/project/kernelguard/; https://github.com/gpu-mode/kernelbot/blob/main/src/libkernelbot/kernelguard.py; https://github.com/gpu-mode/kernelbot/blob/main/src/libkernelbot/leaderboard_db.py).

### Headline results

The ICML abstract reports **over 25,000 submissions across its first two competitions** after launching in early March 2025. NVIDIA later reported that its CCCL team achieved the most first-place finishes across B200, H100, A100, and L4 leaderboards, with CUB sort two-to-four times faster than the next-best submission (https://icml.cc/virtual/2025/48171; https://developer.nvidia.com/blog/topping-the-gpu-mode-kernel-leaderboard-with-nvidia-cuda-compute/).

### TPU/JAX/XLA/Pallas

**FAILED:** no TPU execution backend, JAX task interface, XLA timing integration, or Pallas competition was found in the reviewed KernelBot/reference-kernels sources (https://github.com/gpu-mode/kernelbot; https://github.com/gpu-mode/reference-kernels).

---

## 2. AMD Developer Challenge 2025: Inference Sprint

### What/who/when

AMD, Data Monsters, and GPU MODE ran the challenge from April through June 2025. Registration opened April 9; submissions ran April 15–June 8. It offered $150,000 total, anchored by a $100,000 grand prize (https://www.datamonsters.com/post/amd-and-data-monsters-building-the-ai-developer-community-in-2025).

### Task set

The three MI300 tasks were blockwise-scaled FP8 GEMM, mixture-of-experts, and MLA decode with RoPE. FP8 GEMM used DeepSeek-R1-derived shapes; its 18 public benchmark cases span `M={1024,6144}` and several `N,K` combinations. The later distributed edition used All-to-All, GEMM+ReduceScatter, and AllGather+GEMM on 8×MI300X (https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd.yaml; https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd/fp8-mm/task.yml; https://www.datamonsters.com/post/amd-and-data-monsters-building-the-ai-developer-community-in-2025).

### Task format

FP8 GEMM accepts `(a,b,a_scale,b_scale,c)`, including preallocated BF16 output storage, and supplies Python and HIP templates. MoE and MLA similarly expose a Python `custom_kernel` entry point. MoE ranked over six benchmarks with 540/540/840-second test/benchmark/ranked timeouts; MLA used 900/900/1200 seconds (https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd/fp8-mm/task.yml; https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd/moe/task.yml; https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd/mla-decode/task.yml).

### Correctness check

FP8 GEMM and MoE compare against their references with `rtol=atol=1e-2`; MLA uses `rtol=2e-2, atol=8e-3` and checks both attention output and KV cache. The checker also detects shape, NaN, and infinity mismatches. Ranked execution clones inputs and rechecks every timed iteration using a new seed incremented by 13 (https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd/fp8-mm/reference.py; https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd/moe/reference.py; https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd/mla-decode/reference.py; https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd/eval.py).

### Performance measurement

After warmup, each case runs at least three and at most 100 times. Synchronized wall-clock timing stops when standard error/mean falls below 0.1%, accumulated measured time reaches 30 seconds for ranked runs, or total benchmarking exceeds two minutes. Ranking uses geometric-mean latency; the FP8 grand-prize criterion additionally used closeness to a published speed-of-light table (https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd/eval.py; https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd/fp8-mm/task.yml).

### Harness

Submissions ran through KernelBot on AMD cloud GPUs, with GitHub Actions selecting the MI300 runner and returning structured artifacts/results (https://github.com/gpu-mode/kernelbot/blob/main/src/libkernelbot/launchers/github.py; https://www.datamonsters.com/post/amd-and-data-monsters-building-the-ai-developer-community-in-2025).

### Known flaws and defenses

Secret-seed derivation, fresh ranked inputs, cloned inputs, per-iteration output validation, synchronization, timeouts, and isolated spawned worker processes directly impede shape specialization, cached-result replay, input mutation, and asynchronous-work escape (https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd/eval.py).

A search-indexed KernelGuard paper abstract reports **182,798 submissions over 32 days across three AMD leaderboards** and a holdout of **64 verified hacks**. Its full paper was inaccessible; therefore, per-category incident counts and the precise 2025 deployment chronology are **FAILED** (https://search.brave.com/search?q=%22AMD%22+%22cheating%22+%22KernelBot%22&source=web). Current KernelGuard rules corroborate the threat categories, but do not prove each occurred in the 2025 contest (https://pypi.org/project/kernelguard/).

### Headline results

RadeonFlow—Zesen Lu, Yankui Wang, and Yingyi Hao—won the grand prize. Its released kernels report at least **8× speedup** over AMD’s PyTorch references; its local FP8 checker reports **92.03 μs geometric-mean latency and 360.59 TFLOPS** (https://www.datamonsters.com/post/amd-and-data-monsters-building-the-ai-developer-community-in-2025; https://github.com/RadeonFlow/RadeonFlow_Kernels).

### TPU/JAX/XLA/Pallas

**FAILED:** the tasks and winning release are PyTorch/HIP/Triton/ROCm-oriented, with no TPU/JAX/XLA/Pallas path found (https://github.com/gpu-mode/reference-kernels/tree/main/problems/amd; https://github.com/RadeonFlow/RadeonFlow_Kernels).

---

## 3. AMD 2026 E2E Model Speedrun

### What/who/when

AMD’s $1.1 million competition ran qualifiers March 6–April 6, 2026, followed by finals April 7–May 15 and an awards ceremony on May 18 (https://www.amd.com/en/developer/resources/technical-articles/2026/new-gpumode-virtual-hackathon--e2e-model-speedrun.html).

### Task set

Qualifiers targeted MXFP4 GEMM, MXFP4 MoE, and mixed MLA on MI355X. The top ten teams advanced to end-to-end optimization tracks for DeepSeek-R1-0528 and Kimi K2.5 1T FP4 (https://www.amd.com/en/developer/resources/technical-articles/2026/new-gpumode-virtual-hackathon--e2e-model-speedrun.html; https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd_202602.yaml).

### Task format

Qualifiers retained Popcorn single-kernel submissions. MXFP4 GEMM supplies raw and pre-shuffled quantized weights and asks for activation quantization plus A4W4 GEMM. MoE covers fused projection/SwiGLU/down-projection/reduction; MLA supplies BF16, FP8, and MXFP4 KV formats (https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd_202602/mxfp4-mm/task.yml; https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd_202602/moe-mxfp4/README.md; https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd_202602/mixed-mla/README.md).

### Correctness check

The qualifier checker retains secret seeds, cloned inputs, and fresh-input ranked rechecks. MXFP4 GEMM and MoE use `rtol=atol=1e-2`; mixed MLA uses `rtol=2e-2, atol=8e-3`. **FAILED:** final-round model-level correctness criteria were not specified in the reviewed announcement (https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd_202602/eval.py; https://www.amd.com/en/developer/resources/technical-articles/2026/new-gpumode-virtual-hackathon--e2e-model-speedrun.html).

### Performance measurement

Qualifiers still rank geometric-mean latency, but now use CUDA events and clear the L2 cache before each timed call. This differs from 2025’s synchronized wall-clock regions. **FAILED:** the announcement does not disclose the finals’ exact tokens/second, latency, batching, or aggregation metric (https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd_202602/eval.py; https://www.amd.com/en/developer/resources/technical-articles/2026/new-gpumode-virtual-hackathon--e2e-model-speedrun.html).

### Harness

Qualifiers use the same Popcorn/reference-kernels flow on MI355X. Finals shift from optimizing isolated operators to modifying the complete model/inference stack (https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd_202602.yaml; https://www.amd.com/en/developer/resources/technical-articles/2026/new-gpumode-virtual-hackathon--e2e-model-speedrun.html).

### Known flaws and defenses

Event timing, L2 clearing, and fresh ranked rechecks further constrain cache reuse and asynchronous timing exploits. Final-round sandboxing and anti-replay rules are **FAILED: not published in the reviewed materials** (https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd_202602/eval.py).

### Headline results

Published prizes include $10,000 for each finalist and track grand prizes of $350,000 and $650,000. **FAILED:** no verified final winners or measured end-to-end speedups were found in the reviewed sources (https://www.amd.com/en/developer/resources/technical-articles/2026/new-gpumode-virtual-hackathon--e2e-model-speedrun.html).

### TPU/JAX/XLA/Pallas

**FAILED:** no TPU/JAX/XLA/Pallas support or results were found (https://github.com/gpu-mode/reference-kernels/tree/main/problems/amd_202602).

## Lessons for a TPU kernel bench (opinion)

- Keep `task.yml`-style declarative contracts, but version the complete evaluator, compiler, XLA flags, and device topology.
- Compile before timed execution; separately report compilation latency and steady-state device latency.
- Use fresh secret inputs and correctness-check every ranked iteration—not merely a pre-timing call.
- Prevent output replay with new storage, changing values, cache clearing, and post-call dependency checks.
- Prefer geometric mean across deliberately diverse shapes, while publishing every raw repetition and environment record.
- Add an E2E track only after isolated Pallas tasks; define serving concurrency, sequence distributions, accuracy, and tokens/second explicitly.

---

<!-- slice: papers2026a -->
### KernelBenchX
- **What / who / when**: Wang et al., May 2026; [paper](https://arxiv.org/abs/2605.04956), [code](https://github.com/BonnieW05/KernelBenchX), and [dataset](https://huggingface.co/datasets/BonnieWang/KernelBenchX). It extends TritonBench-T with stricter correctness, a 15-category taxonomy, quantization/multi-precision tasks, and hardware-efficiency metrics (https://arxiv.org/html/2605.04956v2/).
- **Task set**: 176 Triton tasks in 15 computational-structure categories. The largest are Fusion (60), Math (36), LinearAlgebra (17), Activation (10), and MatrixMultiply (10); additions include FP16/BF16/INT8 variants and six W8A8/W4A16 quantization tasks (https://arxiv.org/html/2605.04956v2/).
- **Task format**: Each prompt supplies a function interface, reference implementation, and task-specific constraints; generated Python/Triton must expose `kernel_function` or the task-stem callable. Submissions can be JSONL, one `.py`, or a directory; tasks live under `data/kernelbenchx/`, with paths such as `Fusion/attention.py`. Evaluation stages are in `EVAL/`, timing scripts/baselines in `metrics/`, and results include `metrics.json`, `summary.json`, logs, and intermediate JSONLs (https://arxiv.org/html/2605.04956v2/; https://raw.githubusercontent.com/BonnieW05/KernelBenchX/main/README.md).
- **Correctness check**: The **two stages** are: **(1) Call Accuracy**—nonempty prediction, valid AST-detected kernel entry, successful import/compile/call, and constraint compliance; quantization additionally undergoes static checks rejecting high-level quantization APIs and requiring manual scaling/casting. **(2) Execution Accuracy**—recursive comparison against the reference using a shared seed, requiring exact shape and dtype before numerical comparison. Inputs use standard normal samples and an outlier mode with 0.1% probability and scale 50. Standard tasks use dtype-aware tolerances; quantization jointly requires cosine similarity 0.90–0.95, relative L1 error ≤0.05–0.10, and RMSE ≤0.10–0.15. FAILED: exact standard-dtype tolerances, seed values, and number of repeated random inputs are not specified (https://arxiv.org/html/2605.04956v2/).
- **Performance measurement**: `triton.testing.do_bench`, 25 warm-up and 100 measured runs, reporting the median. Per-task speedup is total PyTorch-eager reference time divided by total generated-kernel time; the paper primarily arithmetic-averages per-task speedups over semantically correct kernels, while also supporting a global ratio of total times. `BW=B/T`, `TP=F/T`, `IOU=BW/BW_max`, `MFU=TP/TP_max`, and reported hardware efficiency is `max(IOU,MFU)`. FLOPs/bytes come from an idealized task model, not executed instructions. Evaluation spans six NVIDIA GPUs, with baselines remeasured per GPU (https://arxiv.org/html/2605.04956v2/).
- **Harness**: Both single-pass generation and agent loops are evaluated. GEAK uses generator/evaluator/reflector/optimizer modules, three iterations, four candidates per round; KernelAgent uses three workers and up to five refinement rounds. All methods feed a common evaluation pipeline and retain intermediate logs. FAILED: container/process isolation and compile-cache policy are not described (https://arxiv.org/html/2605.04956v2/).
- **Known flaws and defenses**: Outlier testing targets accidentally correct kernels; static quantization checks target API shortcuts. The authors distinguish compilation, correctness, and acceleration because compiled code is often wrong and correct code often slow. Efficiency proxies can misrepresent actual instructions, while large cross-GPU variation demonstrates portability/noise concerns. Iteration repairs local errors but rarely performs optimization-oriented rewrites (https://arxiv.org/html/2605.04956v2/).
- **Headline results**: Best correctness is GEAK’s 30.7%; 46.6% of correct kernels remain slower than eager PyTorch; GEAK compilation rises from 52.3% to 68.8% while mean speedup falls from 1.58× to 1.44× (https://arxiv.org/html/2605.04956v2/).
- **TPU / JAX / XLA / Pallas**: Nothing found.

### FastKernels
- **What / who / when**: Oliaro et al., May 2026, from UCSD, CMU, and Snowflake AI Research; [paper](https://arxiv.org/abs/2605.23215) and [code](https://github.com/Snowflake-AI-Research/fastkernels) (https://arxiv.org/html/2605.23215v2/).
- **Task set**: 384 tasks from 47 architectures in eight categories: 108 L1 primitives, 155 L2 fused operators, 74 L3 layers/blocks, and 47 L4 models. Coverage spans LLMs/MoE, linear attention, multimodal, vision/video/audio, detection, science/robotics/3D, recommendation, and world models (https://arxiv.org/html/2605.23215v2/).
- **Task format**: Tasks are decomposed top-down from real HuggingFace inference paths, with configuration constants and production shapes/dtypes inlined. **L1→L2→L3→L4 is executable composition**: higher levels import lower-level modules. Standalone mode substitutes production children; composed mode activates all candidate children together. Candidates may use CUDA, Triton, or PyTorch. The repository places references in `tasks/baseline/` and replacements in `tasks/candidate/`; interfaces reproduce production-module `__init__` and `forward` signatures (https://arxiv.org/html/2605.23215v2/; https://raw.githubusercontent.com/Snowflake-AI-Research/fastkernels/main/README.md).
- **Correctness check**: Up to five captured cases per operator—smallest, median, largest, and most frequent—each run for three rounds of fresh inputs. At least 99% of elements must satisfy `(atol,rtol)`: FP32 `(1e-5,1e-3)`, FP16/BF16 `(1e-2,1e-2)`, FP8 `(0.125,0.125)`. All non-skipped cases must pass. Data-dependent operators can replay captured golden tensors. End-to-end correctness uses family-specific discrepancies calibrated against cold-cache reference-vs-reference noise; an item is valid at calibrated correctness ≥0.9. Crashes, hangs, illegal memory access, shape/type errors, and NaNs are invalid (https://arxiv.org/html/2605.23215v2/).
- **Performance measurement**: Kernel timing uses CUDA events, 10 warm-ups, 50 timed iterations, L2 flushing, rotating input buffers, and the median. “Production” means the baseline is the actual optimized kernel shipped by frameworks such as vLLM, SGLang, diffusers, FLA, or timm—not eager PyTorch or a roofline bound. End-to-end speedup is `s=(Throughput_cand/Throughput_ref)^λ × (Latency_ref/Latency_cand)^(1−λ)`, normally λ=0.5, aggregated geometrically over valid items/families. Default leaderboard score is `S_macro × C_macro × Coverage_macro`; invalid items receive no speedup credit. Main agent results use locked-clock B200 SXM; validation also includes H200 (https://arxiv.org/html/2605.23215v2/).
- **Harness**: Long-horizon agent loops receive the baseline, captured cases, and `fastkernels bench`, with GPUs leased for benchmarking/profiling. Configurations range from Dr. Kernel’s 8 samples × 3 feedback turns to Claude Code/Codex sessions and multi-round KDA/AKO systems with review, subagents, KernelWiki, and Nsight Compute. Each operator executes in an isolated process; capture scenarios use isolated engine processes. Cold-cache reference noise runs deliberately repeat compilation/autotuning choices (https://arxiv.org/html/2605.23215v2/).
- **Known flaws and defenses**: Anti-tampering checks verify timing/harness function identity, thread counts, and output types; zero-output cases are skipped to reject stubs. Real requests, golden data-dependent inputs, production children, and end-to-end runs defend against sandbox-only speedups. Remaining limitations include synthetic values for much kernel-level testing, few-forward-pass HuggingFace coverage checks, B200-specific rankings, and subjective MacroEval weighting/blending choices (https://arxiv.org/html/2605.23215v2/).
- **Headline results**: Kernel-level 1.6–6.6× gains shrink to at most 1.25× end to end; only 22/110 winner-set deployments work unchanged; KDA’s MacroEval score is 1.11 versus Claude Code’s 0.35 despite similar isolated-kernel speed (https://arxiv.org/html/2605.23215v2/).
- **TPU / JAX / XLA / Pallas**: TTT-E2E uses a JAX reference, but no TPU, XLA, or Pallas benchmark support was found (https://arxiv.org/html/2605.23215v2/).

### TritonBench
- **What / who / when**: Li et al., February 2025, subsequently published in Findings of ACL 2025; [paper](https://arxiv.org/abs/2502.14752), [code](https://github.com/thunlp/TritonBench), and [dataset collection](https://huggingface.co/collections/LiShangZ/tritonbench-67c0016bc8a8654cfd612a1a) (https://arxiv.org/html/2502.14752v1/; https://raw.githubusercontent.com/thunlp/TritonBench/main/README.md).
- **Task set**: **TritonBench-G** has 184 manually curated, deduplicated GitHub operators, emphasizing real-world attention/matmul/normalization workloads. **TritonBench-T** has 166 PyTorch-2.6.0-aligned tasks built from 40 frequent and 40 infrequent operators plus valid fusions, improving coverage of uncommon operations. Both use LLM-proposed, expert-verified d1–d5 difficulty ratings (https://arxiv.org/html/2502.14752v1/).
- **Task format**: Models generate Python-like Triton kernels plus Python wrappers. G instructions describe functionality, function names, and input/output examples; T instructions derive from PyTorch documentation and standard calls. The repository supplies Alpaca JSON instructions, executable folders `TritonBench_G_v1` and `TritonBench_T_v1`, and separate `eval_G`/`eval_T` pipelines (https://arxiv.org/html/2502.14752v1/; https://raw.githubusercontent.com/thunlp/TritonBench/main/README.md).
- **Correctness check**: **Call Accuracy** measures error-free invocation; **Execution Accuracy** measures reference/generated input-output agreement. PyTorch-generated random tensors replace scalar tests; G averages 3.6 test branches per operator and attempts to exercise every branch. Execution failures include `ResultsError` for output disagreement. FAILED: numerical tolerances, seeds, exact shapes/dtypes, and random-input counts are not specified (https://arxiv.org/html/2502.14752v1/).
- **Performance measurement**: `SpeedUp=t_ref/t_gen`, calculated only for correctly executed operators; G compares against human Triton references and T against PyTorch. Timing uses `triton.testing.do_bench`, increasing warm-up/repetition until stable—often hundreds of thousands of executions—on NVIDIA A100. GPU efficiency derives measured GB/s or TFLOPS from expert-annotated bytes/FLOPs divided by time, normalized by theoretical A100 maxima; the peak result over increasing input sizes is retained (https://arxiv.org/html/2502.14752v1/).
- **Harness**: Direct zero-shot or one-shot LLM inference, not an agent loop. One-shot uses BM25 retrieval from an 8K training corpus; specialized models receive supervised fine-tuning. Separate call, execution, and performance scripts support multi-GPU execution and must run sequentially. FAILED: process/container isolation and compilation-cache handling are not specified (https://arxiv.org/html/2502.14752v1/; https://raw.githubusercontent.com/thunlp/TritonBench/main/README.md).
- **Known flaws and defenses**: Manual debugging, branch tests, deduplication, and CodeBERTScore-based training-set decontamination improve task quality and reduce leakage. However, taking peak efficiency over sizes can favor lucky/easy shapes, and results are A100-only. FAILED: no explicit anti-reward-hacking or timing-tamper defense was found (https://arxiv.org/html/2502.14752v1/).
- **Headline results**: GPT-o1 reaches 23.91% one-shot call/execution accuracy on G; DeepSeek-R1 reaches 53.01% zero-shot accuracy on T and 1.91× one-shot speedup; 19.6% of human-written G operators achieve below 10% GPU efficiency (https://arxiv.org/html/2502.14752v1/).
- **TPU / JAX / XLA / Pallas**: Nothing found.

### Lessons for a TPU kernel bench (opinion)
- Separate XLA compilation, invocation, numerical correctness, and speed; never treat compilation as semantic success.
- Test normal, outlier, precision-sensitive, dynamic-shape, and multi-program cases with exact shape/dtype contracts.
- Use `jax.block_until_ready` around device work, multiple independent trials, medians, cache-control, and explicitly report whether compilation is excluded.
- Compare against optimized Pallas/XLA baselines on the same TPU generation, not only naive JAX eager code.
- Include composed layers and end-to-end models: isolated Pallas speedups may disappear after XLA fusion, layout changes, or compilation-cache interactions.
- Isolate submissions, detect harness/timing tampering, and report correctness, coverage, speedup, and cross-TPU portability separately.

---

<!-- slice: papers2026b -->
## Atrex-Bench — *Are LLM-Generated GPU Kernels Production-Ready?*

**What / who / when**

A 2026 benchmark and optimization-agent paper from Alibaba’s ATREX team. It pairs Atrex-Bench with Atrex-Kernel-Agent (AKA); reported vanilla-agent experiments run primarily on the anonymized XPU-A accelerator. ([paper](https://arxiv.org/html/2607.14541v1))

**Task set**

Thirty inference operators with 440 production “hot shapes,” selected from 1,303 profiles covering roughly 20 deployments on XPU-A and H20 clusters containing over 10,000 accelerators. The tracer joins Python-frame context to vendor runtime events using correlation IDs, timestamps, or CUDA-graph anchors. Operators are normalized across vLLM, SGLang, AITER, and RTP-LLM, then sampled within application and prefill/decode phase. Importance weights combine observed GPU-time share, application card-hours, and serving phase. Shapes preserve production model and dynamic serving dimensions rather than following a synthetic shape grid; the 3–56 shapes per operator represent shape diversity, not importance. Dtypes are likewise declared production configurations: 19 BF16, five FP8-E4M3, two FP16, two FP32, and two INT32 operators. ([§3.1–3.5](https://arxiv.org/html/2607.14541v1#S3))

**Task format**

Each operator has `reference.py` (PyTorch semantics), `input.py` (random/corner-case generation), `shapes.json` (production configurations), `metadata.json` (dtype, upstream provenance, production timing), and `roofline.json` (work/traffic and hardware bounds). Only the first three are visible during generation. Submissions target FlyDSL in the reported evaluation. ([§3.2, §4.1](https://arxiv.org/html/2607.14541v1#S3.SS2))

**Correctness check**

Compile, numerical, then performance gates. A shape must match the eager reference on all five seeds using `atol=1e-2`, `rtol=5e-2`; compile failures count as incorrect. The paper also records FlyDSL device-time share to expose PyTorch/vendor fallbacks that pass numerics without implementing the requested kernel. ([§3.7, §4.1](https://arxiv.org/html/2607.14541v1#S3.SS7))

**Performance measurement**

Median end-to-end forward latency after warmup, with locked-frequency checks, L2 flushing, and per-shape subprocesses. Per-shape achievement is `T_SOL/T_candidate`; per-operator achievement is the median over correct shapes, or zero when none are correct. The headline is `Σ w_i S_i`, using production importance weights. Roofline time derives from reference semantics and dtype-specific compute/bandwidth peaks, never candidate profiling. ([§3.3, §3.6–3.7](https://arxiv.org/html/2607.14541v1#S3.SS3))

**Harness**

Vanilla agents share prompts and tools, using Claude Code except GPT-5.5 on Codex. AKA adds iterative measure–revise search, profiling, partial restarts (“optimization dropout”), and a knowledge base containing 298 reference-kernel files and 244 optimization documents. ([§4.1, §5](https://arxiv.org/html/2607.14541v1#S5))

**Known flaws and defenses**

The authors acknowledge inference-only coverage, one traced hardware/deployment slice, and empirical results only on XPU-A. Hidden provenance/scoring files reduce specification gaming, but do not prevent semantically valid fallbacks; FlyDSL-adoption reporting makes those visible rather than rejecting them. **Opinion:** correctness-conditioned medians can hide unsuccessful shapes, so the failure-penalizing weighted aggregate—not the conditional median—should be primary. ([§4.7, §6.1](https://arxiv.org/html/2607.14541v1#S6.SS1))

**Headline results**

Six agents reach at most approximately 10% production-weighted roofline achievement. Correctness ranges from 46.2% to 92.0%, but high correctness can coexist with low target-DSL adoption. AKA case studies convert fallbacks into FlyDSL kernels that match or exceed deployed baselines; these are case studies, not a new full-suite headline. ([§4.2, §5.6, §7](https://arxiv.org/html/2607.14541v1#S7))

**TPU / JAX / XLA / Pallas**

**Opinion:** retain exact trace-derived shapes, phase weights, and declared dtypes; replace PyTorch references with JAX references and FlyDSL-adoption with verified Pallas-device-time share. XLA HLO provides a natural place to compute semantic FLOPs/bytes, but production XLA kernels and `jax.jit` should be baselines, not permissible submission shortcuts.

## D2K-Bench

**What / who / when**

A 2026 Qwen Team benchmark asking whether agents can realize expert kernel designs, evaluated with paired guided/unguided runs on NVIDIA B200 GPUs. ([paper](https://arxiv.org/html/2610.03226v1))

**Task set**

Twenty-six expert-selected tasks and 85 workloads—at least two configurations per task—from systems including vLLM, SGLang, and FlashAttention. Coverage includes attention, MoE, quantization, recurrences, distributed execution, and optimizer updates. ([§2.1, appendix A.1](https://arxiv.org/html/2610.03226v1#S2))

**Task format**

Shared files provide a description, workload definitions, input generator, PyTorch reference, unimplemented `solution.py::run(...)`, and implementation requirements. Guided runs additionally receive: **L1**, algorithmic transformation plus why it preserves semantics; **L2**, layouts, storage, reuse, lifetimes, and producer/consumer dataflow; **L3**, pipelining, warp specialization, ordering, and synchronization, with tuning parameters unspecified. Dependencies connect levels. For Muon, guidance composes small square polynomial updates instead of repeatedly materializing large rectangular iterates, periodically restarting to control numerical drift. Expert source code is withheld. ([§2.2–2.3](https://arxiv.org/html/2610.03226v1#S2.SS3))

**Correctness check**

Every workload must pass numerical and implementation checks. Checks cover mutable-input updates, repeated fresh inputs, distributed behavior, outputs, and tolerances. AST analysis, keyword scans, linked-library inspection, communication-traffic checks, manual review, and unit tests enforce custom-kernel requirements. ([§3.2](https://arxiv.org/html/2610.03226v1#S3.SS2))

**Performance measurement**

One `run(...)` call includes kernels and required communication; compilation, setup, and input construction are excluded. Short decoding tasks use captured repeated calls and five graph replays; other tasks use CUDA-event batches lasting at least one second. Distributed latency is the maximum rank latency. Per-task score is `GM_w(t_baseline,w/t_candidate,w)`, then geometrically averaged across tasks. Failed correctness/implementation/timing receives **0.5**. The baseline is Fable-5’s first correct unguided submission. Separate LLM-judge scores evaluate proposed designs and implemented design properties. ([§3.2–3.3](https://arxiv.org/html/2610.03226v1#S3.SS2))

**Harness**

MCP tools provide file access, shell/profiling, and `submit`; agents receive correctness/timing feedback and may use Nsight Compute. Guided and unguided runs share tools, hardware, selection procedure, and a 350-turn budget. The eligible candidate with highest workload-geometric-mean speedup wins. ([§3.1, appendix A.2](https://arxiv.org/html/2610.03226v1#S3.SS1))

**Known flaws and defenses**

**Opinion:** the first-correct, model-generated baseline is weaker and less stable than expert or hardware-normalized anchors; best-of-350-turn selection measures an agent/harness campaign, not one-shot coding; LLM-judge implementation scores are less objective than latency. Withholding expert code and paired controls nevertheless isolate guidance’s incremental value unusually well. ([§3](https://arxiv.org/html/2610.03226v1#S3))

**Headline results**

Across five models and 130 model-task pairs, guidance raises correctness from 93.1% to 98.5% and Performance Score from 1.46 to 1.95. For three fully correct frontier models, geometric-mean speedup rises from 1.69× to 2.49×; mean implementation score rises from 57 to 70/100. ([abstract](https://arxiv.org/html/2610.03226v1#abstract1))

**TPU / JAX / XLA / Pallas**

**Opinion:** this is the best design-knowledge template to copy. Express L2 using TPU VMEM/SMEM/XMEM residency, layouts, aliases, and lifetimes; L3 using Pallas pipelines, block indices, synchronization, and Mosaic constraints. Judge actual code against those criteria, while keeping numerical and timing scores independent.

## SOL-ExecBench

**What / who / when**

A 2026 NVIDIA benchmark for optimization against analytic speed-of-light bounds, with a public dataset/evaluator and B200 experiments. ([paper](https://arxiv.org/html/2603.19173v1))

**Task set**

An LLM-aided pipeline extracts 7,400 subgraphs from 124 production/emerging models and curates 235 problems across single operations, fused subgraphs, quantization, and FlashInfer-Bench tasks. There are up to approximately 16 dynamically shaped workloads per problem; 80% are forward-only. Coverage includes post-training/inference and BF16, FP8, and NVFP4. ([§1, §3](https://arxiv.org/html/2603.19173v1#S3))

**Task format**

Each problem supplies a specification, PyTorch reference, and `workload.jsonl`. Submissions are JSON containing sources, language, build configuration, target hardware, and entry point. The evaluator accepts Python, Triton, and CUDA/C++, including PTX, CUTLASS, CuTE DSL, cuBLAS, cuDNN, and cuTile. ([§4.1, §4.4](https://arxiv.org/html/2603.19173v1#S4.SS4))

**Correctness check**

Multiple seeded trials check shape, dtype, NaN/Inf, degenerate zeros, and workload-specific `(atol, rtol, matched_ratio)`. BF16/FP32 tolerances are calibrated by repeatedly probing randomized references with a 1.25× absolute-tolerance margin. Quantized tasks use cuBLAS/PyTorch or FP32 references; specialized evaluators handle sampling. Incorrect kernels receive zero performance credit. ([§4.3–4.4](https://arxiv.org/html/2603.19173v1#S4.SS4))

**Performance measurement**

SOLAR extracts a graph, converts operators to an extended einsum graph, counts work/fused traffic, and computes `T_SOL=max(FLOPs/compute_throughput, fused_bytes/memory_bandwidth)`, optionally modeling on-chip-capacity-limited reuse. With candidate `T_k` and scoring baseline `T_b`, `S=(T_b−T_SOL)/((T_k−T_SOL)+(T_b−T_SOL))`. Thus baseline parity is 0.5 and SOL is 1; suite score is the arithmetic mean of correctness-gated problem scores. The internal `T_b` is the fastest accepted result from multi-round agent optimization and may be refreshed. ([§4.2–4.5](https://arxiv.org/html/2603.19173v1#S4.SS2))

**Harness**

CUDA events: 10 warmups, 50 timed iterations per trial, three trials; mean across trials. Each iteration clears L2 with a 256 MB buffer and clones arguments. B200 clocks are locked at 1,500 MHz. Solutions run in dedicated subprocesses with 300-second timeouts and IPC-supplied references. ([§4.4, §5.1](https://arxiv.org/html/2603.19173v1#S4.SS4))

**Known flaws and defenses**

Defenses include synchronization, thread monitoring, exact tensor-type checks, timer-address verification, fresh addresses, static LLM review, and human review of new baselines. However, banning streams can disadvantage legitimate implementations; allocator behavior can penalize non-PyTorch submissions. SOLAR ignores value-dependent optimization and bounds may be loose under throttling. Hidden, changing baselines also reduce standalone score reproducibility. ([§4.2, §4.4.1](https://arxiv.org/html/2603.19173v1#S4.SS4.SSS1))

**Headline results**

Agent-generated baselines achieve median SOL Score 0.732. SOL Score correlates with headroom reclaimed at `r=0.981`; reference speedup correlates at `r=0.81`. During baseline generation, 589 submissions—14.5%—were rejected for reward hacking. ([§5.2–5.4](https://arxiv.org/html/2603.19173v1#S5.SS2))

**TPU / JAX / XLA / Pallas**

**Opinion:** port SOLAR to StableHLO/HLO and calibrate peaks per TPU generation, dtype, and frequency. Model HBM plus VMEM/SMEM capacity and fusion explicitly. Publish versioned baseline and bound artifacts; unlike hidden GPU baselines, TPU scores should be independently recomputable.

## Lessons for a TPU kernel bench (opinion)

- Build tasks from sanitized production JAX/XLA traces, preserving shapes, dtypes, prefill/decode phase, and card-hour weights.
- Accept Pallas source only; make JAX/XLA/library fallbacks invalid rather than merely reporting their device-time share.
- Combine trace-weighted roofline achievement with a published, versioned optimized baseline; also report raw milliseconds and correctness.
- Supply optional D2K-style L1–L3 guidance and evaluate paired guided/unguided campaigns under identical budgets.
- Randomize inputs and addresses, restore mutable state, exclude compilation, synchronize before/after timing, flush caches where meaningful, and lock hardware settings.
- Treat every sub-SOL result, timer anomaly, or correctness mismatch as an audit signal; retain submissions and raw measurements for review.

---

# Part 2: kernel categories and task lists (2026-11-19)

Raw pi reports. Groupings marked "(inferred)" and the D2K-Bench per-task category letters are the reader's assignment, not published labels.

---

<!-- slice: cat_b -->
### AMD AgentKernelArena

- **Taxonomy axis**: `tasks/<baseline_language>/<category>/<kernel>/<scenario>`; each scenario containing `task.yaml` is one task. Counts below are scenario counts, not unique-kernel counts. **384 tasks total.** Source for every table row: `pages/amd_arena/tree.json` (`task.yaml` paths; examples begin at lines 3072, 16645). Schema: `pages/amd_arena/repo_readme.md:18`.

| category | number of tasks | example kernels |
|---|---:|---|
| asm/gemm | 3 | gemm_a16w16, gemm_a8w8_blockscale, gemm_afp4wfp4 |
| asm/moe | 1 | topk_softmax |
| flydsl/activation | 1 | swigluoai_and_mul |
| flydsl/attention | 9 | flash_attention_fwd, mla_decode, paged_attention_decode |
| flydsl/convolution | 1 | conv3d |
| flydsl/gemm | 27 | batched_gemm_afp4wfp4, gemm_a16w16, gemm_a8w8 |
| flydsl/kv_cache | 1 | fused_rope_reshape_cache |
| flydsl/moe | 3 | fused_moe_a8w4, moe_silu_and_mul_mxfp4_quant_sorted, moe_sorting |
| flydsl/normalization | 8 | layer_norm, rms_norm, rms_norm_backward, softmax |
| flydsl/other | 1 | qwen38_flash_next_layers |
| flydsl/positional | 2 | qk_rmsnorm_rope |
| flydsl/state_space | 3 | causal_conv1d_fwd, gdn_chunk_fwd_h, gdn_fused_recurrent_decode |
| gluon/attention | 4 | fp8_mqa_logits, mla_decode, paged_attention_decode |
| gluon/gemm | 3 | gemm_a8w8, gemm_a8w8_blockscale, gemm_afp4wfp4 |
| hip/activation | 5 | fused_bias_leaky_relu, gelu, sigmoid, silu |
| hip/attention | 5 | nonlocal_attention_dot, paged_attention_decode, paged_attention_ragged |
| hip/elementwise | 2 | transpose |
| hip/gemm | 13 | conv1x1_ffn_gelu, feedforward_vstack_mlp, skinny_gemm_a16w16 |
| hip/other | 10 | assign_score_withk, ball_query, knn |
| hip/reduction | 2 | cross_entropy_label_smoothing, kd_loss |
| hip/sorting | 1 | topk_transform_paged |
| tilelang/other | 1 | mhc_fused_post_pre |
| triton/activation | 9 | clamp_silu_and_mul, gelu_and_mul, silu_and_mul |
| triton/attention | 28 | batch_prefill_paged, flash_attention_bwd, mla_decode |
| triton/convolution | 13 | conv2d, conv2d_depthwise, conv3d_softmax_maxpool2 |
| triton/elementwise | 8 | add, copy, flip |
| triton/embedding | 2 | index_select_rows, learned_position_add |
| triton/gemm | 67 | b2b_gemm, gemm_a16w16, grouped_gemm |
| triton/kv_cache | 9 | fused_qk_rope_cache_mla, reshape_and_cache_flash |
| triton/moe | 36 | batched_moe_gemm, fused_moe, routing_sigmoid_top1 |
| triton/normalization | 28 | fused_add_layer_norm, rms_norm, softmax |
| triton/other | 9 | apply_staged_writes, batch_memcpy, pack_seq |
| triton/positional | 9 | fused_qk_rope_concat, mrope, rope_fwd |
| triton/quantization | 11 | awq_dequantize, dynamic_mxfp4_quant, per_tensor_quant_fp8 |
| triton/reduction | 10 | cross_entropy_loss, mean_dim, sum_dim |
| triton/sampling | 13 | apply_min_p, gumbel_sample, topk_topp_mask |
| triton/sorting | 2 | sort_rows, topk |
| triton/state_space | 24 | causal_conv1d_fwd, kda_gate, ssd_chunk_scan |

- **Full LLM-relevant kernel list** (unique names, merged across baseline languages; source: `pages/amd_arena/tree.json`):
  - **Attention**: batch_prefill_paged, causal_self_attention, cp_lse_correct, decode_attention, flash_attention_bwd, flash_attention_fwd, flash_mla_sparse_decode_fp8, fp8_mqa_logits, hstu_attention, lean_attention_paged_decode, merge_attn_states, mla_decode, nonlocal_attention_dot, nonlocal_attention_gaussian, paged_attention_decode, paged_attention_decode_swa, paged_attention_ragged, paged_mqa_logits, prefix_prefill_attention, prefix_prefill_attention_alibi, sage_attention_fwd, sliding_window_attention, sparse_mla_attention, sparse_mla_prefill, unified_attention, vision_attention_block.
  - **GEMM**: b2b_gemm, batched_gemm_a16wfp4, batched_gemm_a8w8, batched_gemm_a8w8_group_prequant, batched_gemm_afp4wfp4, batched_gemm_bf16, batched_gemm_f32, batched_vecmat, conv1x1_ffn_gelu, feedforward_vstack_mlp, ff_a16w16_fused_gated, ff_a16w16_ungated, ffn_relu_residual_layernorm, fused_gemm_a16w16_quant_x, fused_gemm_a8w8_blockscale_a16w16, fused_gemm_a8w8_blockscale_mul_add, fused_gemm_a8w8_blockscale_split_cat, fused_gemm_afp4wfp4_a16w16, fused_gemm_afp4wfp4_mul_add, fused_gemm_afp4wfp4_split_cat, fused_swiglu_ffn, gate_gru_selection, gemm_a16w16, gemm_a16w16_gated, gemm_a16w8_blockscale, gemm_a16wfp4, gemm_a8w8, gemm_a8w8_blockscale, gemm_a8wfp4, gemm_afp4wfp4, gemm_afp8wfp8, gemm_awq_w4a16, gemm_f32, gemm_mixed_cast, gemm_mxfp8, gemv_f32, grouped_gemm, inner_prod, jagged_dense_bmm_broadcast_add, linear_log_softmax, llama_ff_rmsnorm_swiglu, lora_expand, lora_shrink, matmul_avgpool_gelu_scale_max, matmul_div_gelu, matmul_gelu_softmax, matmul_maxpool_sum_scale, matmul_scale_residual, matmul_softmax, matmul_swish_bias_groupnorm, matmul_swish_scale, skinny_gemm_a16w16.
  - **MoE**: batched_moe_gemm, biased_grouped_topk, count_expert_tokens, ep_gather, experts_combine, fused_moe, fused_moe_a16w4, fused_moe_a8w4, fused_moe_fp8_blockscale, fused_moe_lora, fused_moe_mxfp4, fused_moe_mxfp4_gemm, fused_moe_mxfp8, fused_moe_router_softcap, fused_moe_tkw1, fused_moe_wna16, fused_mxfp4_quant_moe_sort, moe_silu_and_mul_mxfp4_quant_sorted, moe_sorting, routing_sigmoid_top1, silu_and_mul_fp8_group_quant, silu_and_mul_fp8_quant_masked, topk_softmax, topk_softplus, zero_expert_identity_combine.
  - **Normalization**: fused_add_layer_norm, fused_add_rms_norm, fused_dual_residual_rms_norm, fused_rms_norm_fp8_group_quant, gated_residual_layer_norm_modulate, l2_norm, layer_norm, layer_norm_wide, log_softmax, rms_norm, rms_norm_backward, rms_norm_channel, rms_norm_dynamic_quant, rms_norm_gated, rms_norm_smoothquant, softmax.
  - **Quantization**: awq_dequantize, dynamic_mxfp4_quant, dynamic_mxfp8_quant, per_tensor_quant_fp8, per_token_group_quant_fp8, per_token_group_quant_int8, per_token_quant_fp8, per_token_quant_int8, smoothquant_int8.
  - **Sampling**: apply_grammar_bitmask, apply_logit_bias, apply_min_p, apply_penalties, apply_temperature, bincount_penalty_state, count_nans, gumbel_sample, sample_recovered_tokens, token_logprobs, token_ranks, topk_topp_mask.
- **Dtypes and shapes**: scenario names explicitly contain FP32/F32, BF16, FP16/F16, FP8, FP4, INT8, INT4 and I32. `workloads.json` files are “taken from production use” (`pages/amd_arena/repo_readme.md:18`).
- **Forward / backward / distributed**: explicit forward and backward kernels exist (`flash_attention_bwd`, `rms_norm_backward`). Context-/expert-parallel-related utilities occur (`cp_lse_correct`, `ep_gather`), but no separate multi-GPU distributed-kernel suite is documented in the saved README.

### AMD GEAK v3

- **Taxonomy axis**: optimization language (HIP/Triton/FlyDSL), then optimization scope: L1 single-function, L2 multi-function, L3 repository-level (`pages/amd_geak/blog_v3.md:118-124`).

| category | number of tasks | example kernels |
|---|---:|---|
| HIP L1 | 5 | ball_query, knn, matrix_multiplication, silu, three_nn |
| HIP L2 | 7 | assign_score_withk, furthest_point_sample, gather_points, points_in_boxes, roiaware_pool3d, roipoint_pool3d, three_interpolate |
| HIP L3 | 4 | block_radix_rank, device_merge_sort, device_binary_search, device_search_n |
| Triton L1 | 6 | fused_append_shared_experts, llama_ff_triton, mla_decode, moe_routing_sigmoid_top1, refk_fp8_blockwise_mm, refk_identity |
| Triton L2 | 3 | fast_rms_layernorm, lean_atten_paged, topk |
| Triton L3 | 8 | fused_moe_mxfp4, fused_mxfp4_quant_moe_sort, fused_qk_rope_cache_mla, fused_qkv_rope, fused_rms_fp8, gemm, gemm_a16w16_atomic, gemm_a16wfp4 |

Source for all rows: `pages/amd_geak/blog_v3.md:128-151`.

- **FlyDSL**: **FAILED: the blog reports 12 kernels and L1/L2/L3 aggregate results but gives neither names nor per-kernel levels** (`pages/amd_geak/blog_v3.md:172-178`). The recovered pre-deletion repository tree instead contains **14** task directories, so the exact evaluated subset cannot be identified without guessing: blockscale_preshuffle_gemm_kernel, flash_attn_func_kernel, fp8_gemm_4wave_kernel, fp8_gemm_8wave_kernel, fused_rope_cache_kernel, hgemm_splitk_kernel, layernorm_kernel, moe_sorting_kernel, pa_decode_fp8_kernel, pa_decode_swa_kernel, preshuffle_gemm_v2_kernel, rmsnorm_kernel, silu_and_mul_fq_kernel, softmax_kernel, topk_gating_softmax_kernel (`pages/amd_geak/arena_schema2_tree.json:14578` onward).
- **Dtypes and shapes**: BF16, FP8 and FP4 are explicit in names/case studies. GEMM uses exact workload-captured `(M,N,K)` shapes; per-task synthetic-versus-production shape provenance is otherwise not reported (`blog_v3.md:108`, `190-192`).
- **Forward / backward / distributed**: **FAILED: no systematic forward/backward coverage is stated.** No distributed-kernel coverage is reported; multi-GPU agent execution should not be confused with distributed kernels.

### AMD ROCm Triton Benchmark

- **Taxonomy axis**: originally source ROCm repository; the groups below are **(inferred)** from filenames. The saved tree has **31**, whereas the older blog describes 30.

| category (inferred) | number of tasks | kernel filenames |
|---|---:|---|
| GEMM/matmul | 14 | gemm.py, multreduce_matmul_dot_kernel.py, triton_multreduce_matmul_kernel.py, test_batched_vecmat.py, test_block_pointer_matmul.py, test_cast_matmul.py, test_chained_dot_fp8.py, test_chained_matmul.py, test_gemm_fusion.py, test_gemm_no_scf.py, test_iv_dependent_matmul.py, test_kernel_dot.py, test_matmul_MXFP.py, test_tma_store_gemm.py |
| Normalization/softmax | 5 | layernorm.py, naive_softmax.py, rmsnorm_bwd.py, rmsnorm_fwd.py, softmax.py |
| MoE | 1 | moe_gemm.py |
| Attention | 1 | test_flashattention_fwd.py |
| Elementwise/data movement/reduction | 7 | test_add_kernel.py, test_block_copy.py, test_kernel_sub.py, test_load_reduce.py, test_reverse_range.py, test_triton_flip.py, test_triton_swizzle2d.py |
| Sorting | 1 | test_triton_sort.py |
| Random | 2 | test_randn.py, test_random_int.py |

Source for every row: `pages/amd_geak/geak_eval_tree.json:66-318`.

- **Dtypes and shapes**: FP8 and MXFP are explicit in filenames; **FAILED: complete dtype and shape metadata is not present in the saved tree/blog.**
- **Forward / backward / distributed**: `rmsnorm_fwd`, `rmsnorm_bwd`, and `test_flashattention_fwd` explicitly cover both directions; no distributed kernels are identified.

### TritonBench

- **Taxonomy axis**: **G** contains 184 curated GitHub operators, organised by operator type and d1–d5 difficulty; **T** contains 166 PyTorch-aligned/fused tasks, selected by usage frequency (40 frequent + 40 infrequent base operators) and d1–d5 difficulty. Counts below derive exactly from the published percentages.

| category | number of tasks | example kernels |
|---|---:|---|
| G d1 / d2 / d3 / d4 / d5 | 3 / 27 / 65 / 84 / 5 | Paper names operator families only: Attention, MatMul, LayerNorm, SoftMax |
| T d1 / d2 / d3 / d4 / d5 | 22 / 37 / 54 / 49 / 4 | **FAILED: individual operator names not given** |

Sources: `pages/papers2026a/tritonbench-full2.md:64-76`, `114-132`, `159`.

- **Full kernel list**: **FAILED: the paper gives neither the 184 G task names nor the requested 40 frequent + 40 infrequent PyTorch operator names.**
- **Dtypes and shapes**: **FAILED: dtype coverage is not reported.** Both channels evaluate using randomly generated PyTorch tensors; G averages 3.6 test branches per operator (`tritonbench-full2.md:86`, `136`).
- **Forward / backward / distributed**: **FAILED: the paper does not provide a systematic forward/backward or distributed coverage breakdown.**

---

<!-- slice: cat_a -->
## Atrex-Bench

**Taxonomy:** roofline class: **C** = compute-bound, **M** = memory-bound, **I** = indexing/control. The 30 inference-forward operators contain **440 hot shapes** sampled from production traces; there is no backward or distributed-collective coverage. (paper (`pages/papers2026b/trace_direct.html:1712`))

Below, each row cites dtype/upstream first, then category/shape count.

| Operator | Class | Dtype | Shapes | Originating serving framework |
|---|---:|---|---:|---|
| attention_forward | C | BF16 | 21 | vLLM (339 (`pages/papers2026b/atrex-readme.md:339`); 2174 (`pages/papers2026b/trace_direct.html:2174`)) |
| block_scaled_mm | C | FP8-E4M3 | 24 | vLLM (340 (`pages/papers2026b/atrex-readme.md:340`); 2093 (`pages/papers2026b/trace_direct.html:2093`)) |
| causal_conv1d | M | BF16 | 9 | SGLang (341 (`pages/papers2026b/atrex-readme.md:341`); 2183 (`pages/papers2026b/trace_direct.html:2183`)) |
| chunk_delta_rule_output | C | BF16 | 16 | SGLang/vLLM (342 (`pages/papers2026b/atrex-readme.md:342`); 2255 (`pages/papers2026b/trace_direct.html:2255`)) |
| chunk_gated_delta_rule_state | C | BF16 | 25 | SGLang/vLLM (343 (`pages/papers2026b/atrex-readme.md:343`); 2219 (`pages/papers2026b/trace_direct.html:2219`)) |
| fp8_blockscale_fused_moe | C | FP8-E4M3 | 6 | AITER (344 (`pages/papers2026b/atrex-readme.md:344`); 2102 (`pages/papers2026b/trace_direct.html:2102`)) |
| fp8_dynamic_per_token_quant | M | FP8-E4M3 | 20 | RTP-LLM (345 (`pages/papers2026b/atrex-readme.md:345`); 2264 (`pages/papers2026b/trace_direct.html:2264`)) |
| fused_add_rms_norm | M | BF16 | 19 | vLLM (346 (`pages/papers2026b/atrex-readme.md:346`); 2228 (`pages/papers2026b/trace_direct.html:2228`)) |
| fused_moe | C | BF16 | 23 | vLLM (347 (`pages/papers2026b/atrex-readme.md:347`); 2084 (`pages/papers2026b/trace_direct.html:2084`)) |
| fused_qk_rmsnorm | M | FP16 | 4 | RTP-LLM (348 (`pages/papers2026b/atrex-readme.md:348`); 2201 (`pages/papers2026b/trace_direct.html:2201`)) |
| fused_qkv_rope | M | FP16 | 6 | RTP-LLM (349 (`pages/papers2026b/atrex-readme.md:349`); 2147 (`pages/papers2026b/trace_direct.html:2147`)) |
| fused_rmsnorm_quant | M | FP8-E4M3 | 11 | AITER (350 (`pages/papers2026b/atrex-readme.md:350`); 2318 (`pages/papers2026b/trace_direct.html:2318`)) |
| gated_delta_rule_update | C | BF16 | 17 | SGLang/vLLM (351 (`pages/papers2026b/atrex-readme.md:351`); 2138 (`pages/papers2026b/trace_direct.html:2138`)) |
| gated_rms_norm | M | BF16 | 7 | SGLang (352 (`pages/papers2026b/atrex-readme.md:352`); 2291 (`pages/papers2026b/trace_direct.html:2291`)) |
| l2_norm | M | BF16 | 13 | vLLM (353 (`pages/papers2026b/atrex-readme.md:353`); 2300 (`pages/papers2026b/trace_direct.html:2300`)) |
| layer_norm | M | BF16 | 13 | vLLM (354 (`pages/papers2026b/atrex-readme.md:354`); 2336 (`pages/papers2026b/trace_direct.html:2336`)) |
| linear_sigmoid_mul | C | BF16 | 9 | SGLang (355 (`pages/papers2026b/atrex-readme.md:355`); 2273 (`pages/papers2026b/trace_direct.html:2273`)) |
| mla_decode_attention | C | BF16 | 3 | AITER (356 (`pages/papers2026b/atrex-readme.md:356`); 2165 (`pages/papers2026b/trace_direct.html:2165`)) |
| moe_align_block_size | I | INT32 | 6 | vLLM (357 (`pages/papers2026b/atrex-readme.md:357`); 2237 (`pages/papers2026b/trace_direct.html:2237`)) |
| moe_count_and_sort | I | INT32 | 5 | vLLM (358 (`pages/papers2026b/atrex-readme.md:358`); 2309 (`pages/papers2026b/trace_direct.html:2309`)) |
| moe_sum_reduce | M | BF16 | 7 | SGLang (359 (`pages/papers2026b/atrex-readme.md:359`); 2327 (`pages/papers2026b/trace_direct.html:2327`)) |
| moe_topk_gating_softmax | M | FP32 | 10 | vLLM (360 (`pages/papers2026b/atrex-readme.md:360`); 2192 (`pages/papers2026b/trace_direct.html:2192`)) |
| mrope | M | BF16 | 5 | vLLM/SGLang (361 (`pages/papers2026b/atrex-readme.md:361`); 2246 (`pages/papers2026b/trace_direct.html:2246`)) |
| paged_attention_decode | M | BF16 | 8 | RTP-LLM (362 (`pages/papers2026b/atrex-readme.md:362`); 2111 (`pages/papers2026b/trace_direct.html:2111`)) |
| per_token_group_quant_fp8 | M | FP8-E4M3 | 19 | vLLM (363 (`pages/papers2026b/atrex-readme.md:363`); 2282 (`pages/papers2026b/trace_direct.html:2282`)) |
| reshape_and_cache | I | BF16 | 8 | vLLM (364 (`pages/papers2026b/atrex-readme.md:364`); 2120 (`pages/papers2026b/trace_direct.html:2120`)) |
| rms_norm | M | BF16 | 56 | vLLM (365 (`pages/papers2026b/atrex-readme.md:365`); 2156 (`pages/papers2026b/trace_direct.html:2156`)) |
| silu_and_mul | M | BF16 | 37 | vLLM (366 (`pages/papers2026b/atrex-readme.md:366`); 2210 (`pages/papers2026b/trace_direct.html:2210`)) |
| topk_filter | I | FP32 | 8 | vLLM/FlashInfer (367 (`pages/papers2026b/atrex-readme.md:367`); 2129 (`pages/papers2026b/trace_direct.html:2129`)) |
| unified_attention | C | BF16 | 25 | vLLM (369 (`pages/papers2026b/atrex-readme.md:369`); 2075 (`pages/papers2026b/trace_direct.html:2075`)) |

## D2K-Bench

Official taxonomy: **A** attention/sequence, **M** MoE, **D** distributed communication, **Q** quantization/low-precision GEMM, **L** learning algorithms, **X** indexing/control/fused execution. (taxonomy (`pages/papers2026b/d2k_direct.html:1577`)) Per-task categories below are semantic assignments against that taxonomy, not separately published labels. “Workloads” counts concrete configurations in each config’s `workloads` array.

| Task | Cat. | Source system | Workloads | Source |
|---|---:|---|---:|---|
| batch_invariant_op_set | X | **FAILED:** config has no source-system metadata | 3 | config (`pages/papers2026b/d2k-configs/batch_invariant_op_set.json:9`) |
| deepep_dispatch_combine | D | DeepEP legacy intranode | 2 | config:9 (`pages/papers2026b/d2k-configs/deepep_dispatch_combine.json:9`), source:153 (`pages/papers2026b/d2k-configs/deepep_dispatch_combine.json:153`) |
| deepep_v2_ep_roundtrip | D | DeepEP V2 | 2 | 9 (`pages/papers2026b/d2k-configs/deepep_v2_ep_roundtrip.json:9`), 173 (`pages/papers2026b/d2k-configs/deepep_v2_ep_roundtrip.json:173`) |
| deepgemm_fp8_group_gemm | Q | DeepGEMM | 2 | 9 (`pages/papers2026b/d2k-configs/deepgemm_fp8_group_gemm.json:9`), 147 (`pages/papers2026b/d2k-configs/deepgemm_fp8_group_gemm.json:147`) |
| deepseek_v4_moe_decode | M | vLLM DeepSeek-V4 | 2 | 9 (`pages/papers2026b/d2k-configs/deepseek_v4_moe_decode.json:9`), 165 (`pages/papers2026b/d2k-configs/deepseek_v4_moe_decode.json:165`) |
| ds4_swa_decode | A | DeepSeek-V4/vLLM | 2 | 9 (`pages/papers2026b/d2k-configs/ds4_swa_decode.json:9`), 296 (`pages/papers2026b/d2k-configs/ds4_swa_decode.json:296`) |
| fa4_blackwell_bwd | A | FlashAttention-4 | 2 | 9 (`pages/papers2026b/d2k-configs/fa4_blackwell_bwd.json:9`), 163 (`pages/papers2026b/d2k-configs/fa4_blackwell_bwd.json:163`) |
| flash_kmeans_exact | L | Flash-KMeans | 5 | 9 (`pages/papers2026b/d2k-configs/flash_kmeans_exact.json:9`), 234 (`pages/papers2026b/d2k-configs/flash_kmeans_exact.json:234`) |
| flashqla_prefill_v128 | A | FlashQLA | 4 | 9 (`pages/papers2026b/d2k-configs/flashqla_prefill_v128.json:9`), 301 (`pages/papers2026b/d2k-configs/flashqla_prefill_v128.json:301`) |
| flashsampling_lmhead_sample | X | FlashSampling | 6 | 9 (`pages/papers2026b/d2k-configs/flashsampling_lmhead_sample.json:9`), 288 (`pages/papers2026b/d2k-configs/flashsampling_lmhead_sample.json:288`) |
| fouroversix_nvfp4_quant | Q | FourOverSix | 3 | config (`pages/papers2026b/d2k-configs/fouroversix_nvfp4_quant.json:2`) |
| gdn2_chunk_prefill | A | Gated DeltaNet-2 | 6 | 9 (`pages/papers2026b/d2k-configs/gdn2_chunk_prefill.json:9`), 275 (`pages/papers2026b/d2k-configs/gdn2_chunk_prefill.json:275`) |
| glm52_index_construct | X | vLLM GLM-5.2/DeepGEMM | 2 | 9 (`pages/papers2026b/d2k-configs/glm52_index_construct.json:9`), 147 (`pages/papers2026b/d2k-configs/glm52_index_construct.json:147`) |
| glm52_indexshare_decode | A/X | SGLang/FlashInfer TRT-LLM | 4 | 9 (`pages/papers2026b/d2k-configs/glm52_indexshare_decode.json:9`), 254 (`pages/papers2026b/d2k-configs/glm52_indexshare_decode.json:254`) |
| glm52_indexshare_prefill | A/X | NeMo IndexCache/TileLang | 4 | 9 (`pages/papers2026b/d2k-configs/glm52_indexshare_prefill.json:9`), 278 (`pages/papers2026b/d2k-configs/glm52_indexshare_prefill.json:278`) |
| kda_context_parallel_prefill | A/D | Kimi Linear/CULA | 2 | 9 (`pages/papers2026b/d2k-configs/kda_context_parallel_prefill.json:9`), 193 (`pages/papers2026b/d2k-configs/kda_context_parallel_prefill.json:193`) |
| kimi_kda_chunk_attn | A | Kimi Linear/FlashKDA | 5 | 9 (`pages/papers2026b/d2k-configs/kimi_kda_chunk_attn.json:9`), 255 (`pages/papers2026b/d2k-configs/kimi_kda_chunk_attn.json:255`) |
| liger_fused_linear_ce | L | Liger Kernel | 3 | config (`pages/papers2026b/d2k-configs/liger_fused_linear_ce.json:2`) |
| mhc_hyperconnection | X | mHC | 4 | 9 (`pages/papers2026b/d2k-configs/mhc_hyperconnection.json:9`), 197 (`pages/papers2026b/d2k-configs/mhc_hyperconnection.json:197`) |
| minimax_m3_lightning_prefill | A | MiniMax Sparse Attention | 3 | 9 (`pages/papers2026b/d2k-configs/minimax_m3_lightning_prefill.json:9`), 207 (`pages/papers2026b/d2k-configs/minimax_m3_lightning_prefill.json:207`) |
| moonep_balanced_ep_roundtrip | D | MoonEP | 2 | 9 (`pages/papers2026b/d2k-configs/moonep_balanced_ep_roundtrip.json:9`), 171 (`pages/papers2026b/d2k-configs/moonep_balanced_ep_roundtrip.json:171`) |
| mtp_verify_accept | X | SGLang | 6 | 9 (`pages/papers2026b/d2k-configs/mtp_verify_accept.json:9`), 248 (`pages/papers2026b/d2k-configs/mtp_verify_accept.json:248`) |
| muon_optimizer_step | L | Dao-AILab/QuACK | 3 | 9 (`pages/papers2026b/d2k-configs/muon_optimizer_step.json:9`), 141 (`pages/papers2026b/d2k-configs/muon_optimizer_step.json:141`) |
| sonic_moe_fused_backward | M | SonicMoE | 3 | 9 (`pages/papers2026b/d2k-configs/sonic_moe_fused_backward.json:9`), 195 (`pages/papers2026b/d2k-configs/sonic_moe_fused_backward.json:195`) |
| sonic_moe_fused_forward | M | SonicMoE | 3 | 9 (`pages/papers2026b/d2k-configs/sonic_moe_fused_forward.json:9`), 204 (`pages/papers2026b/d2k-configs/sonic_moe_fused_forward.json:204`) |
| vllm_fused_topk_router | M | vLLM | 4 | 9 (`pages/papers2026b/d2k-configs/vllm_fused_topk_router.json:9`), 188 (`pages/papers2026b/d2k-configs/vllm_fused_topk_router.json:188`) |

These sum to **85 workloads**. Coverage includes forward and backward tasks and distributed DeepEP/MoonEP/context-parallel execution; Muon is BF16, while other dtypes are workload-specific in the linked configs.

## SOL-ExecBench

**Complexity/provenance taxonomy:** L1 single-operation **94**, L2 fused block **82**, Quant **33** (18 FP8-blockwise, 15 NVFP4), FlashInfer-Bench **26**; total **235**. (Table 2 (`pages/papers2026b/sol_direct.html:590`))

- **Source models:** LLM 61, text/image diffusion 24, vision 6, audio/speech 9, video 2, multimodal/hybrid 22 = 124. (lines 452–471 (`pages/papers2026b/sol_direct.html:452`))
- **Problem domain counts:** LLM 153, multimodal 27, diffusion 25, vision 13, audio/speech 11, video 6. (670 (`pages/papers2026b/sol_direct.html:670`))
- **Direction:** 189 forward, 46 backward; Quant and FlashInfer-Bench are entirely forward. No distributed-collective category is reported. (659 (`pages/papers2026b/sol_direct.html:659`))
- **Primary dtype:** BF16 107, FP32 79, FP8 19, NVFP4 15, FP16 12, mixed 3. (673 (`pages/papers2026b/sol_direct.html:673`))
- **Shapes:** ordinarily 16 workloads/problem; FlashInfer-Bench 7–48; batch 1–64 and sequence length 128–8192 are example dynamic axes. (680 (`pages/papers2026b/sol_direct.html:680`))

**Eighteen published example problem descriptions:** GQA, RMSNorm, SwiGLU, RoPE; decoder layers, MoE dispatch, SSM chunk scan, cross-attention; FP8 MLA projection, NVFP4 MoE expert, FP8 MoE gate; fused attention, FP8 MoE; Jamba attention-output-projection+residual; MoE-routing gradient scatter, softcapped backward softmax, fused norm-residual backpropagation. (590–636 (`pages/papers2026b/sol_direct.html:590`), 659–661 (`pages/papers2026b/sol_direct.html:659`), 802 (`pages/papers2026b/sol_direct.html:802`))

## FastKernels

**Two-axis taxonomy:** architecture family plus compositional level. Inference-forward only, including real tensor-parallel collectives; no backward benchmark is described. (levels (`pages/papers2026a/fastkernels-full2.md:139`), distributed (`pages/papers2026a/fastkernels-full2.md:174`))

| Architecture category | Count | Architectures |
|---|---:|---|
| Dense & MoE LLMs | 7 | Llama-3.1, GLM-5.2, Mixtral, BitNet, GPT-OSS, EAGLE-3, Gemma-4 |
| Linear Attention & New Architectures | 9 | Mamba, Mamba2, RWKV-7, GLA, RetNet, Qwen3-Next, Kimi-Linear, TTT-E2E, Jamba |
| Vision/Video/Audio | 6 | FLUX.1, HunyuanVideo, SDXL, SAM3.1, Whisper, CosyVoice3 |
| Multimodal & Encoders | 7 | Qwen2/3-VL, Qwen2.5-Omni, SigLIP-2, DINOv3, SwinV2 |
| Edge & Detection | 5 | MobileNetV4, ConvNeXtV2, EfficientNetV2, YOLOv10, RTDetrV2 |
| 3D/Robotics/Science | 6 | 3DGS, InstantNGP, PointTransformerV3, OpenFold3, Pi0, DP3 |
| Recommendation & Specialized | 5 | DLRMv2, LightGCN, BGE-M3, ColBERTv2, LLaDA |
| World Models | 2 | Oasis, V-JEPA 2 |

Every row and its default dtype—W1.58/BF16, MXFP4, NVFP4, FP8, BF16, FP16, or FP32—is in Table 3, lines 1197–1351 (`pages/papers2026a/fastkernels-full2.md:1197`).

| Level | Count | Concrete LLM/MoE tasks |
|---|---:|---|
| L1 primitive | 108 | GQA/MLA/sliding-window attention; RMSNorm/LayerNorm; SwiGLU/GeGLU; RoPE/ALiBi; quantization/dequantization; IPC all-reduce |
| L2 fused | 155 | residual-add+RMSNorm+quantization; attention+output projection; **MoE gate+dispatch+expert computation**; tensor-parallel linear/embedding/MoE |
| L3 layer/block | 74 | transformer decoder; SSM scan; **routed MoE layer**; cross-attention; vision stage; decoder with all-reduce+residual+RMSNorm |
| L4 end-to-end | 47 | The 47 architectures above |

Sources: L1–L3 examples (`pages/papers2026a/fastkernels-full2.md:139`), exact counts (`pages/papers2026a/fastkernels-full2.md:1190`), communication tasks (`pages/papers2026a/fastkernels-full2.md:174`). Shapes are captured per forward argument; up to five variants/operator are benchmarked rather than one fixed global shape list. (capture (`pages/papers2026a/fastkernels-full2.md:183`))

---

<!-- slice: cat_c -->
### GPU MODE reference-kernels

- **Taxonomy axis**: competition/problem suite, with individual optimization tasks. Sources: repository tree (`pages/gpumode/reference-tree.json:74`) and each task’s `task.yml`.

| category | tasks | complete kernel list and computation |
|---|---:|---|
| [amd](https://github.com/gpu-mode/reference-kernels/tree/main/problems/amd) | 4 | `fp8-mm`—block-scaled FP8 matmul; `identity`—submission-test copy; `mla-decode`—BF16 multi-head latent-attention decode with KV-cache update; `moe`—DeepSeek-style routed MoE with auxiliary losses |
| [amd_202602](https://github.com/gpu-mode/reference-kernels/tree/main/problems/amd_202602) | 3 | `mixed-mla`—variable-length DeepSeek-R1 MLA decode; `moe-mxfp4`—fused MXFP4 MoE; `mxfp4-mm`—quantization plus block-scaled MXFP4 matmul |
| [amd_distributed](https://github.com/gpu-mode/reference-kernels/tree/main/problems/amd_distributed) | 3 | `ag-gemm`—all-gather+GEMM; `all2all`—eight-GPU MoE dispatch/compute/combine; `gemm-rs`—GEMM+reduce-scatter |
| [bioml](https://github.com/gpu-mode/reference-kernels/blob/main/problems/bioml/trimul/task.yml) | 1 | `trimul`—outgoing AlphaFold3 triangle-multiplicative update |
| [helion](https://github.com/gpu-mode/reference-kernels/tree/main/problems/helion) | 5 | `causal_conv1d_py`—causal depthwise convolution; `fp8_quant_py`—per-token-group FP8-E4M3 activation quantization; `gated_deltanet_chunk_fwd_h_py`—inter-chunk recurrent state; `gated_deltanet_chunk_fwd_o_py`—chunk output; `gated_deltanet_recompute_w_u_py`—WY-transformed keys/values |
| [linalg](https://github.com/gpu-mode/reference-kernels/tree/main/problems/linalg) | 4 | `cholesky_py`—batched Cholesky; `eigh_py`—batched symmetric eigendecomposition; `qr_py`, `qr_v2`—compact-Householder QR variants |
| [nvidia](https://github.com/gpu-mode/reference-kernels/tree/main/problems/nvidia) | 5 | `modal_nvfp4_dual_gemm`, `nvfp4_dual_gemm`—NVFP4 dual GEMM+SiLU; `nvfp4_gemm`—block-scaled GEMM; `nvfp4_gemv`—batched GEMV; `nvfp4_group_gemm`—grouped GEMM |
| [pmpp](https://github.com/gpu-mode/reference-kernels/tree/main/problems/pmpp) | 8 | `conv2d_py`, `grayscale_py`, `histogram_py`, `matmul_py`, `prefixsum_py`, `sort_py`, `vectoradd_py`, `vectorsum_py` |
| [pmpp_v2](https://github.com/gpu-mode/reference-kernels/tree/main/problems/pmpp_v2) | 8 | Same eight operators, revised tasks/evaluation |
| [princeton](https://github.com/gpu-mode/reference-kernels/blob/main/problems/princeton/cross_entropy_py/task.yml) | 1 | `cross_entropy_py`—fused logits cross-entropy forward and backward |

- **Dtypes/shapes**: FP32, FP16, BF16, FP8, MXFP4 and NVFP4. PMPP uses generated inputs; MLA/MoE tasks use explicit DeepSeek-R1/V3 dimensions; TriMul uses protein-model workloads.
- **Coverage**: predominantly forward; Princeton explicitly includes backward; `amd_distributed` covers distributed communication.

### KernelBench

- **Taxonomy axis**: difficulty/composition: single operators → fusable sequences → complete architectures → production Hugging Face workloads. Paper (`pages/kernelbench/paper.md:70`); tree (`pages/kernelbench/tree.json:163`).

| level/category | tasks | examples |
|---|---:|---|
| Level 1: matmul **(inferred)** | 18 | square, standard, batched, matrix-vector, scalar, large/small-K, irregular, tall-skinny, 3D/4D, diagonal, symmetric, triangular, transposed |
| activation **(inferred)** | 14 | ReLU, GELU, sigmoid, softmax, Swish, ELU |
| normalization **(inferred)** | 8 | batch/instance/group/RMS/layer, Frobenius/L1/L2 |
| pooling **(inferred)** | 6 | max/average 1D/2D/3D |
| reduction/index **(inferred)** | 6 | sum/mean/max/min, argmax/argmin |
| convolution **(inferred)** | 35 | standard/transposed/depthwise/pointwise 1D–3D |
| architecture-specific activation **(inferred)** | 1 | MinGPTNewGelu |
| scans **(inferred)** | 5 | cumsum, cumprod, reverse/exclusive/masked cumsum |
| loss **(inferred)** | 6 | MSE, cross-entropy, Huber, KL-divergence, triplet-margin, hinge |
| attention **(inferred)** | 1 | ScaledDotProductAttention |
| Level 2: operator sequences | 100 | Conv/GEMM/matmul/BMM followed by activation, normalization, pooling, reduction, scaling, residual and arithmetic chains |
| Level 3: architectures | 50 | MLP, CNN, vision transformer, RNN, attention, Mamba |
| Level 4: model/shape workloads | 20 | GPT-2, OPT-1.3B, GPT-Neo-2.7B, BART, BigBird, ELECTRA, Reformer |

- **Relevant Level-1 full list**:
  **Matmul:** SquareMatrixMultiplication, StandardMatrixMultiplication, BatchedMatrixMultiplication, MatrixVectorMultiplication, MatrixScalarMultiplication, MatmulLargeK, MatmulSmallK, MatmulIrregularShapes, TallSkinnyMatmul, 3D/4D TensorMatmul, Diagonal/Symmetric/UpperTriangular/LowerTriangularMatmul, TransposedA/B/Both.
  **Normalization:** BatchNorm, InstanceNorm, GroupNorm, RMSNorm, FrobeniusNorm, L1Norm, L2Norm, LayerNorm.
  **Loss:** MSELoss, CrossEntropyLoss, HuberLoss, KLDivLoss, TripletMarginLoss, HingeLoss.
  **Attention:** ScaledDotProductAttention.
- **Level-3 full list**: MLP, ShallowWideMLP, DeepNarrowMLP, LeNet5, AlexNet, GoogleNetInceptionModule/V1, ResNetBasicBlock/18/101, VGG16/19, DenseNet121TransitionLayer/DenseBlock/121/201, SqueezeNetFireModule/SqueezeNet, MobileNetV1/V2, EfficientNetMBConv/B0/B1/B2, ShuffleNetUnit/ShuffleNet, RegNet, VisionTransformer, SwinMLP, SwinTransformerV2, VisionAttention, ConvolutionalVisionTransformer, VanillaRNN/Hidden, LSTM/Hn/Cn/Bidirectional, GRU/Hidden/Bidirectional/BidirectionalHidden, MinGPTCausalAttention, MiniGPTBlock, UNetSoftmax, NetVladWith/NoGhostClusters, Mamba2ReturnY/FinalState, ReLUSelfAttention.
- **Dtypes/shapes**: fixed-shape randomly generated tensors, normally PyTorch-default FP32; Level 3 derives from real repositories and Level 4 specifies production models/batch/sequence shapes.
- **Coverage**: forward only; no distributed tasks.

### robust-kbench

- **Taxonomy axis**: downstream model/operator task, with separate forward/backward configurations. README (`pages/multikernel/robust-kbench-readme.md:181`); [tree](https://github.com/SakanaAI/robust-kbench/tree/main/tasks).

| task | forward | backward |
|---|:---:|:---:|
| kernelbench | ✓ | — |
| layernorm | ✓ | ✓ |
| llama_ffw | ✓ | — |
| llama_rmsnorm | ✓ | ✓ |
| mnist_conv_relu_pool | ✓ | ✓ |
| mnist_cross_entropy | ✓ | ✓ |
| mnist_linear | ✓ | ✓ |
| mnist_linear_relu | ✓ | ✓ |
| mnist_pool | ✓ | ✓ |
| resnet_block | ✓ | — |
| unet_conv2d | ✓ | — |
| unet_linear | ✓ | ✓ |

- **Dtypes/shapes**: FP32 defaults; multiple fixed synthetic/model-derived configurations, including unseen-shape generalization tests.
- **Coverage**: forward/backward as above; no distributed tasks.

### MultiKernelBench

- **Taxonomy axis**: fine-grained operator category, plus architectures, fusions and NPU difficulty levels. [Tree](https://github.com/wzzll123/MultiKernelBench/tree/main/reference).

| category | tasks | examples |
|---|---:|---|
| activation | 15 | relu, gelu, softmax, swish, elu |
| arch | 50 | alexnet, resnet18, vision_transformer, lstm, mamba_return_y |
| attention | 15 | multi_head, group_query, multi_query, linear, sparse |
| broadcast | 10 | add_bias, division, logic_and, where |
| convolution | 34 | standard/depthwise/transposed/pointwise variants |
| fuse | 100 | conv2d_relu_bias_add, gemm_batch_norm_gelu_relu |
| index | 12 | embedding, gather, scatter, index_select |
| loss | 7 | cross_entropy, mse, huber, kl_div |
| math | 6 | cumsum, cumprod, masked_cumsum |
| matmul | 17 | standard, batched, matrix_vector, transposed |
| normalization | 8 | batch, layer, group, RMS |
| optimizer | 5 | adagrad, adam, lamb, rmsprop, sgd |
| pooling | 6 | max/average 1D/2D/3D |
| reduce | 5 | sum, mean, min, max, product |
| resize | 10 | bilinear, bicubic, trilinear, grid_sample |
| NPU level0/1/2/3/4 | 20/31/30/10/10 | activations; normalization/layout; fused quantization/RoPE; grouped matmul; LSTM/FFN/fused attention |

- **Requested full lists**:
  **Attention:** causal_attention, cross_attention, cross_modal_attention, group_query_attention, kv_cached_attention_inference, kv_cached_chat_batch_attention, kv_cached_speculative_attention, linear_attention, multi_head_attention, multi_query_attention, scaled_dot_product_attention, scaled_dot_product_attention_inference, scaled_dot_product_attention_long_context, sparse_attention, windowed_causal_attention.
  **Normalization:** batch_norm, frobenius_norm, group_norm, instance_norm, l1_norm, l2_norm, layer_norm, rms_norm.
  **Matmul:** batched_matrix_multiplication, three_dim/four_dim_tensor_matrix_multiplication, square/standard_matrix_multiplication, matrix_vector_multiplication, tall_skinny_matrix_multiplication, matmul_for_lower_triangular/upper_triangular/symmetric_matrices, matmul_with_diagonal_matrices/irregular_shapes/large_k_dimension/small_k_dimension/transposed_a/transposed_b/transposed_both.
  **Optimizer:** adagrad, adam, lamb, rmsprop, sgd.
  **Loss:** cosine_similarity_loss, cross_entropy_loss, hinge_loss, huber_loss, kl_div_loss, mse_loss, triplet_margin_loss.
  **Index:** argmax_over_a_dimension, argmin_over_a_dimension, embedding, gather, index_add, index_copy, index_select, inplace_update, masked_fill, scatter, scatter_add, take_along_dim.
  **Reduce:** max/mean/min/product/sum_reduction_over_a_dimension.
- **Dtypes/shapes**: sampled tasks use default FP32 `torch.rand`; integer/boolean tensors occur in indexing/logical tasks. Shapes are fixed synthetic, with architecture-derived workloads. Attention example (`pages/multikernel/mkb_attention_sdpa.py:18`).
- **Coverage**: reference modules are forward-based; selected NPU tasks explicitly include backward; no distributed category.

---

# Part 3: how the benchmarks generate their tasks (2026-11-19)

Raw pi reports. Steps are tagged [manual], [LLM] or [script]. `FAILED:` marks what the sources do not say. "Reusable recipe" sections are the reader's opinion.

---

<!-- slice: gen_flash -->
### FlashInfer-Bench

- **Raw material:** DeepSeek-V3, Llama-3.1-8B and Qwen3-30B-A3B served in **SGLang**, using common production settings such as DeepSeek native FP8/TP8 and ShareGPT traffic. Operators include GEMM, attention, normalization, sampling and MoE. Newer tooling also supports controlled synthetic prompts. ([paper §3.2](https://arxiv.org/html/2601.00227v1), [collection skill](https://github.com/flashinfer-ai/flashinfer-bench/blob/main/.claude/skills/collect-workloads/SKILL.md))
- **Pipeline:**
  1. **[script]** Serve a model through FlashInfer APIs decorated with `@flashinfer_api(trace=...)`; `FLASHINFER_TRACE_DUMP=1` emits one Definition per unique operator/shape.
  2. **[manual]** For uninstrumented operators, transcribe SGLang/model configuration into a Definition; **[script]** normalize dumped `run` names, index dtypes and in-place outputs, then add model/TP/quantization tags.
  3. **[script]** Run SGLang with level-10 FlashInfer logging; `scripts/collect_stream.py` or `collect_workloads.py` captures calls and structural tensors.
  4. **[script]** `scripts/sanitize_dumps.py` pairs `plan`/`run` records, maps arguments, replaces activations with random descriptors, retains structural tensors and deduplicates.
  5. **[manual/LLM]** Add reference tests against FlashInfer, SGLang, or PyTorch; `scripts/onboard_definition_agent.py` optionally orchestrates authoring with an agent.
  6. **[script]** Add a FlashInfer wrapper baseline, evaluate every workload, validate the dataset, and submit definition/workload PRs. ([extraction](https://github.com/flashinfer-ai/flashinfer-bench/blob/main/.claude/skills/extract-kernel-definitions/SKILL.md), [collection](https://github.com/flashinfer-ai/flashinfer-bench/blob/main/.claude/skills/collect-workloads/SKILL.md))
- **Shapes, dtypes, workloads:** Definition constants come from model/operator configuration; variable axes and structural values come from serving calls. Full tensors are dumped when values affect performance/correctness; otherwise activations become seeded-runtime random tensors. Random floats are normal distributed, low-precision normals are clamped to `[-2,2]`, integers use dtype-specific ranges, booleans are uniform; sampling probabilities are softmaxed logits. Scalars retain captured values; structural tensors use safetensors. The paper retains approximately **50 workloads/Definition, 1,600 total**. ([paper §3.2](https://arxiv.org/html/2601.00227v1), [`bench/utils.py:28-52,259-296`](https://github.com/flashinfer-ai/flashinfer-bench/blob/main/flashinfer_bench/bench/utils.py))
- **Schema:** `Definition={name,op_type,tags?,description?,axes,inputs,outputs,reference,constraints?}`; axes are `{type:const,value,description?}` or `{type:var,description?}`; tensors are `{shape,dtype,description?}`. `Workload={uuid,axes,inputs}`, with `random={type}`, `scalar={type,value}`, or `safetensors={type,path,tensor_key}`. `Solution={name,definition,description?,author,spec,sources}`; `spec={language,target_hardware,entry_point,destination_passing_style?,binding?,dependencies?}` and each source is `{path,content}`. `Trace={definition,workload,solution?,evaluation?}`. `Evaluation={status,log,correctness?,performance?,environment,timestamp}`; correctness is `{max_relative_error,max_absolute_error,extra?}`, performance `{latency_ms,reference_latency_ms,speedup_factor}`, environment `{hardware,libs}`. Statuses are `PASSED`, incorrect shape/numerical/dtype, runtime/compile error, and `TIMEOUT`. ([Definition](https://github.com/flashinfer-ai/flashinfer-bench/blob/main/docs/flashinfer-trace/definition.mdx), [Workload](https://github.com/flashinfer-ai/flashinfer-bench/blob/main/docs/flashinfer-trace/workload.mdx), [Solution](https://github.com/flashinfer-ai/flashinfer-bench/blob/main/docs/flashinfer-trace/solution.mdx), [`data/trace.py`](https://github.com/flashinfer-ai/flashinfer-bench/blob/main/flashinfer_bench/data/trace.py))
- **Reference and tests:** `reference` is plain PyTorch containing top-level `run`; validation checks syntax, axes and schemas, builds/runs references, checks output shape/dtype/non-finiteness and tolerances, with matched-ratio checks for low precision and distributional TVD/mask checks for sampling. Authors separately test references against optimized FlashInfer, SGLang fallback, or PyTorch ground truth. ([paper §3.3](https://arxiv.org/html/2601.00227v1), [reference-test skill](https://github.com/flashinfer-ai/flashinfer-bench/blob/main/.claude/skills/add-reference-tests/SKILL.md))
- **Baseline:** leaderboard comparison uses the optimized FlashInfer implementation, falling back to PyTorch when unavailable. Trace `reference_latency_ms` separately times the unoptimized Definition reference on identical inputs/hardware. ([paper §4.2](https://arxiv.org/html/2601.00227v1), [`default.py:40-87`](https://github.com/flashinfer-ai/flashinfer-bench/blob/main/flashinfer_bench/bench/evaluators/default.py))
- **Filtering/QC:** performance-sensitive axes and statistics such as average attention sequence length drive diversity-preserving deduplication; the legacy sanitizer keeps at most two entries per axes tuple, while streaming defaults to four per batch size. Validation covers layout, schemas, blobs, workload coverage, baselines and GPU execution. Hidden workloads, runtime isolation and specialized validators address exploitation. **41 Definitions → 1,600 workloads** are reported; raw-candidate count and contamination screening are **FAILED: not reported**. ([paper §§3.2–3.4,4.1](https://arxiv.org/html/2601.00227v1))
- **Cost:** **FAILED: no benchmark-construction human/compute cost reported.**

**Full Definition** ([source](https://github.com/flashinfer-ai/flashinfer-bench/blob/main/examples/ffi/Example-FlashInfer-Trace/definitions/gemm_n4096_k4096.json)):
```json
{"name":"gemm_n4096_k4096","description":"General matrix multiply (GEMM) C = A @ B.T. Captured from Llama 3.1 8B attn.o_proj.","op_type":"gemm","tags":["status:verified","model:llama-3.1-8b"],"axes":{"M":{"type":"var"},"N":{"type":"const","value":4096},"K":{"type":"const","value":4096}},"inputs":{"A":{"shape":["M","K"],"dtype":"float16"},"B":{"shape":["N","K"],"dtype":"float16"}},"outputs":{"C":{"shape":["M","N"],"dtype":"float16"}},"reference":"import torch\n\ndef run(A, B):\n    C = torch.matmul(A, B.T)\n    return C"}
```
**Workload line** ([source](https://github.com/flashinfer-ai/flashinfer-bench/blob/main/examples/ffi/Example-FlashInfer-Trace/workloads/gemm_n4096_k4096.jsonl)):
```json
{"definition":"gemm_n4096_k4096","solution":null,"workload":{"uuid":"280860e6-08f0-427c-b7c5-9cffcfab1a10","axes":{"M":256},"inputs":{"A":{"type":"random"},"B":{"type":"random"}}},"evaluation":null}
```
- **Adding one task:** write `definitions/{op_type}/{name}.json`, `tests/references/test_{name}.py`, a baseline Solution JSON, workload JSONL plus safetensors blobs, then generate passing baseline traces and run `flashinfer-bench validate`. ([collection skill, Phase 6](https://github.com/flashinfer-ai/flashinfer-bench/blob/main/.claude/skills/collect-workloads/SKILL.md))

### GPU MODE KernelBot / reference-kernels

- **Raw material/pipeline:** **[manual]** authors create self-contained PyTorch/CUDA/HIP/Triton problems for practice sets, courses, or competitions. Write `reference.py`, `task.py`, `task.yml`, optionally `submission.py`/templates, then register the directory/name/deadline/GPU list in the competition YAML. **[script]** KernelBot loads the YAML/files, injects the submission and runs tests before timing. ([reference README](https://github.com/gpu-mode/reference-kernels/blob/main/README.md))
- **Shapes/dtypes/workloads:** authors hand-declare every test and benchmark argument dictionary, including per-case seeds. `generate_input(**case)` determines shapes, dtypes and distributions using a case-local seeded generator. There is no trace sampling or grid generator. ([`amd/fp8-mm/reference.py`](https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd/fp8-mm/reference.py))
- **Reference/tests:** `reference.py` implements `generate_input`, `ref_kernel`, and `check_implementation` (commonly `make_match_reference(ref_kernel,rtol,atol)`); `task.py` declares input/output types and `TestSpec`. Evaluation clones inputs, invokes `custom_kernel`, then checks against the reference. **FAILED: no general author-side validation/review protocol documented.** ([reference README](https://github.com/gpu-mode/reference-kernels/blob/main/README.md), [`problems/amd/eval.py`](https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd/eval.py))
- **Baseline:** benchmark timing measures the submission itself; there is no separately generated baseline in `task.yml`. Correctness uses `ref_kernel`. Ranked mode defaults to the last benchmark, with fresh data and correctness rechecks. ([`run_eval.py:395-440`](https://github.com/gpu-mode/kernelbot/blob/main/src/libkernelbot/run_eval.py))
- **Secret seed:** `POPCORN_SEED` is passed only through the environment, then unset; each public case seed becomes `a + (a+b)(a+b+1)/2`, where `b` is the secret. Ranked repetitions increment that seed by 13 and regenerate/recheck inputs. ([`problems/amd/eval.py:47-83,319-328`](https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd/eval.py))
- **Filtering/QC/cost:** correctness gates benchmarks; timeouts, secret seeds and repeated ranked checks limit degenerate/exploitable submissions. **FAILED: no candidate-to-task counts, contamination policy, construction-cost figures, or formal review/deployment steps found in the supplied author documentation.**

**Full `task.yml`** ([source](https://github.com/gpu-mode/reference-kernels/blob/main/problems/pmpp/matmul_py/task.yml)):
```yaml
files:
  - {"name": "submission.py", "source": "@SUBMISSION@"}
  - {"name": "task.py", "source": "task.py"}
  - {"name": "utils.py", "source": "../utils.py"}
  - {"name": "reference.py", "source": "reference.py"}
  - {"name": "eval.py", "source": "../eval.py"}
lang: "py"
description: |
  Implement a custom matmul function that matches the reference implementation.
  The function should handle a tuple of input tensors and apply matmul
  The shapes of all outer and inner dimensions of tensors are multiples of 16
config: {main: "eval.py"}
templates: {Python: "../template.py"}
tests:
  - {"m": 64, "n": 64, "k": 64, "seed": 53124}
  - {"m": 128, "n": 128, "k": 128, "seed": 3321}
  - {"m": 256, "n": 256, "k": 256, "seed": 1200}
  - {"m": 32, "n": 512, "k": 32, "seed": 32523}
  - {"m": 64, "n": 1024, "k": 64, "seed": 4327}
benchmarks:
  - {"m": 128, "n": 128, "k": 128, "seed": 43214}
  - {"m": 256, "n": 256, "k": 256, "seed": 423011}
  - {"m": 512, "n": 512, "k": 512, "seed": 123456}
  - {"m": 1024, "n": 1024, "k": 1024, "seed": 1029}
  - {"m": 2048, "n": 2048, "k": 2048, "seed": 75342}
  - {"m": 1024, "n": 1536, "k": 1024, "seed": 321}
  - {"m": 2048, "n": 3072, "k": 2048, "seed": 32412}
  - {"m": 4096, "n": 5120, "k": 4096, "seed": 123456}
test_timeout: 180
benchmark_timeout: 180
ranked_timeout: 180
```
Other supported fields are `libraries`, `ranking_by`, global `seed`, `multi_gpu`, `gpus`, optional application `validation`, and CUDA `config.sources/include_dirs/defines/compile_flags`. ([`task.py`](https://github.com/gpu-mode/kernelbot/blob/main/src/libkernelbot/task.py))

### Reusable recipe for a TPU kernel bench (opinion)

- Reuse FlashInfer Trace’s Definition/Workload/Solution/Trace separation, replacing PyTorch reference execution with JAX and CUDA hardware tags with TPU generations.
- Instrument JAX/Pallas serving call sites to capture symbolic axes, static configuration, scalars and performance-relevant structural arrays.
- Retain the random/scalar/safetensors policy and diversity-aware shape deduplication; use deterministic JAX PRNG keys.
- Add independent reference tests against JAX/XLA or known-good Pallas implementations, with dtype-specific numerical and stochastic checks.
- Adopt KernelBot’s explicit public cases plus secret-seed mixing, fresh ranked inputs and correctness rechecks.
- Replace CUDA isolation/timing/builders with TPU workers, compilation-cache controls, device synchronization and XLA/Pallas timing; retain hidden workloads and immutable environment records.

---

<!-- slice: gen_fast -->
### FastKernels

- **Raw material**: 47 representative HuggingFace/upstream model architectures spanning eight categories, selected so their combined operators cover a long tail of model families. Near-identical normalization, RoPE, and attention variants are consolidated. This produces 384 tasks: 108 L1 primitives, 155 L2 fused/composite operators, 74 L3 layers/blocks, and 47 L4 models. L4 scenarios specify real checkpoints and public workloads such as WildChat, Parti-prompts, COCO, LibriSpeech, MS MARCO, and ALOHA ([paper §3.1–3.3](https://arxiv.org/html/2605.23215v2); fastkernels-full2.md:129-185 (`pages/papers2026a/fastkernels-full2.md:129`)). Production references include vLLM, SGLang, FLA, diffusers, timm, and modality-specific libraries (fastkernels-full2.md:683 (`pages/papers2026a/fastkernels-full2.md:683`)).

- **Pipeline**:
  1. **[manual]** Choose representative model families and the state-of-the-art production library for each. The paper does not identify who selected the original 47 or quantify selection candidates.
  2. **[LLM + script]** The current repository’s Claude Code skill `/fastkernels-add-model` reads the exact HuggingFace configuration and reference implementation, including attention backend, external kernels, cache/weight layouts, prefill/decode paths, and dtypes. It then implements bottom-up: L1 calls the same production kernels; L2 composes only L1 modules; L3 builds blocks; L4 only wires/configuration (SKILL.md:11-48 (`pages/papers2026a/fastkernels-.claude-skills-fastkernels-add-model-SKILL.md:11`)). The paper itself describes walking the forward pass and inlining configuration constants but does not explicitly attribute the original decomposition to an LLM (fastkernels-full2.md:129-139 (`pages/papers2026a/fastkernels-full2.md:129`)).
  3. **[LLM/manual]** Mirror the production module’s `__init__` and especially `forward` signatures. Register the architecture/workloads and engine dispatch, supporting eager, compiled, continuous-batching, chunked-prefill, paged-cache, and tensor-parallel execution (SKILL.md:25-40 (`pages/papers2026a/fastkernels-.claude-skills-fastkernels-add-model-SKILL.md:25`)).
  4. **[script]** `fastkernels capture <scenario-set>` runs each workload in FastKernels’ own engine process and records constructor/forward metadata (fastkernels-full2.md:1552-1567 (`pages/papers2026a/fastkernels-full2.md:1552`)).
  5. **[script]** `fastkernels bench` reconstructs baseline and candidate, selects cases, synthesizes valid inputs, and compares outputs/timing.
  6. **[LLM + script]** `/fastkernels-check-parity`, `/fastkernels-bench-ops`, and `/fastkernels-validate-e2e` adversarially compare against the actual production library and iterate until correctness/performance parity (model-optimization-guide.md:34-52 (`pages/papers2026a/fastkernels-docs-model-optimization-guide.md:34`)).

- **Composable hierarchy**: L2–L4 use ordinary relative imports of lower-level baseline modules. With `--standalone`, those imports remain production baselines; in composed mode they resolve to candidate replacements. Thus one L1 candidate propagates through all parents (fastkernels-full2.md:157 (`pages/papers2026a/fastkernels-full2.md:157`)).

- **Shapes, dtypes, workloads**: YAML fixes checkpoint, TP, dtype, and workload list. Capture monkey-patches every baseline `nn.Module` constructor and `forward`: constructors become reconstructable recipes; forwards record tensor shape/dtype, strides for non-contiguous tensors, scalar values, and relevant constructor variants. Canonical records deduplicate calls while retaining counts. An independent forward pre-hook cross-checks every call, and a mock scheduler verifies serving batch dimensions (fastkernels-full2.md:1552-1569 (`pages/papers2026a/fastkernels-full2.md:1552`)). Default B200 capture: **12.4M calls → 93.3K variants → 87.7K cross-workload cases → 582 benchmarked cases**, covering 154 classes in 133 target tasks. Up to five cases/operator: smallest, median, largest by total input elements, then hottest by call count (fastkernels-full2.md:1563-1573 (`pages/papers2026a/fastkernels-full2.md:1563`); implementation `_select_spread`, bench.py:297-339 (`pages/papers2026a/fastkernels-fastkernels-bench.py:297`)).

  Floating values are standard normals (clamped for FP8); masks, indices, cache tables, and sequence partitions are synthesized consistently. Quantized weights use production preparation routines. The paper says data-dependent operators can separately replay real golden activations, especially MoE dispatch (fastkernels-full2.md:1575-1579 (`pages/papers2026a/fastkernels-full2.md:1575`)). **FAILED:** current `main` does not expose that golden-capture implementation; `bench.py` instead says its old golden `InputRegistry` was superseded and normal capture stores no activations (bench.py:1-57 (`pages/papers2026a/fastkernels-fastkernels-bench.py:1`)).

- **Reference and tests**: The reference is a production-faithful baseline module, not generated expected-output files. Candidate and baseline receive identical reconstructed initialization, shared weights, and fresh identical inputs. Three rounds require ≥99% of elements within dtype-specific tolerances. Authors additionally validate every operator and full model against its actual production counterpart, using clean-room identical-input injection, adversarial missing-feature review, and end-to-end alignment (fastkernels-full2.md:1577-1603 (`pages/papers2026a/fastkernels-full2.md:1577`); bench-ops SKILL.md:7-40 (`pages/papers2026a/fastkernels-.claude-skills-fastkernels-bench-ops-SKILL.md:7`)).

- **Baseline**: Authors/agents identify the strongest production library per family, port its exact kernels/libraries/dtypes/layouts, and require operator and end-to-end performance parity. Releases pin reference revisions; the paper describes `scripts/baseline_drift.sh` for daily vLLM drift checks (fastkernels-full2.md:2994 (`pages/papers2026a/fastkernels-full2.md:2994`)). **FAILED:** that script is absent from the fetched current repository tree.

- **Filtering and quality control**: Consolidate equivalent operators; count each reachable baseline task file once; exclude twelve function-only helpers optimized through parents. Skip unreconstructable cases, baseline-rejected inputs, and all-zero baseline outputs. Process isolation and reward-hack checks detect tampering (fastkernels-full2.md:1188-1196 (`pages/papers2026a/fastkernels-full2.md:1188`); bench.py:43-57 (`pages/papers2026a/fastkernels-fastkernels-bench.py:43`)). No candidate-architectures-in → 47-out count or training-contamination procedure is reported.

- **499-architecture coverage check**: **[LLM + script]** An agent reimplemented every HF Transformers architecture at commit `89b6b17` using only existing operators and minimal patches. Fixed batches exercised relevant behavior; autoregressive models ran one prefill plus two decodes. Outputs were compared with native HF using dtype-dependent relative-L2 thresholds. Result: **472/499 = 94.6% supported**; five need new operations, six have broken HF references, five generic wrappers are excluded, and remaining threshold failures count unsupported (fastkernels-full2.md:3444-3448 (`pages/papers2026a/fastkernels-full2.md:3444`)).

- **Cost**: **FAILED:** no benchmark-construction human/compute cost is reported. The reported 6,914 agent-hours/41.9B tokens concern *evaluating kernel-generation agents*, not building tasks (fastkernels-full2.md:3137 (`pages/papers2026a/fastkernels-full2.md:3137`)).

- **Adding one new task**: Normally add an architecture rather than an isolated synthetic task: write `fastkernels/tasks/baseline/L1…L4/*.py`, matching class/signatures and importing children; register architecture/workload and engine dispatch; add a scenario YAML; capture it; then run parity/operator/end-to-end validation. For a candidate only, write `fastkernels/tasks/candidate/L<level>/<operator>.py` with exactly the baseline class name and `forward` signature, optionally generated by `fastkernels create-stubs --architecture …` (agent-kernels-guide.md:5-31 (`pages/papers2026a/fastkernels-docs-agent-kernels-guide.md:5`)). Concrete example: `RMSNorm(hidden_size, eps=1e-6, elementwise_affine=True)` mirrors vLLM dispatch between its CUDA kernel and compile-friendly PyTorch path (rms_norm.py:1-100 (`pages/papers2026a/fastkernels-fastkernels-tasks-baseline-L1-rms_norm.py:1`)).

### Reusable recipe for a TPU kernel bench (opinion)

- Reuse the model-first hierarchy, shared production interfaces, relative-import composition, and standalone/composed evaluation unchanged conceptually.
- Reuse scenario YAML and capture/deduplicate/select-five logic, but implement JAX/Pallas module or `jax.jit`/`pallas_call` tracing hooks and preserve TP sharding metadata.
- Replace CUDA/NCCL timing and serving checks with XLA compilation-stable timers, TPU topology-aware collectives, and real JAX serving paths.
- Port production references from JAX inference stacks rather than translating CUDA kernels; validate numerical parity separately under XLA optimizations.
- Retain real activation replay for routing/sparsity/cache-dependent operators; it is essential and should be implemented explicitly rather than relying on shape capture.
- Reuse the agent-led HF coverage audit, but define TPU dtype thresholds and supported-operation gaps empirically.

---

<!-- slice: gen_trace -->
### Atrex-Bench (Alibaba)

- **Raw material**: Online inference traces from selected XPU-A and H20 clusters with **>10,000 deployed accelerators**. Sources span **vLLM, SGLang, AITER, and RTP-LLM**; the release aggregates **1,303 production profiles**. The public task list marks 25 operators `trace_reference` and five `curated` (`block_scaled_mm`, `fused_moe`, `per_token_group_quant_fp8`, `topk_filter`, `unified_attention`). (trace_direct.html:403-411 (`pages/papers2026b/trace_direct.html`), atrex-readme.md:332-390 (`pages/papers2026b/atrex-readme.md`))

- **Pipeline**:
  1. **[script] Production tracer** attaches to live services without relaunch or application instrumentation. It captures Python-frame context—operator phase, batch/token shape, framework state—and vendor-runtime events—launches, timings, streams, memory operations, graph anchors. Host/device records are joined using correlation IDs where available, otherwise timestamps or graph anchors. (trace_direct.html:403-411 (`pages/papers2026b/trace_direct.html`))
  2. **[script/manual unspecified] Normalization** maps raw kernel records into semantic operator families rather than framework-specific kernel names, allowing equivalent vLLM/SGLang/AITER/RTP-LLM operations to share a task. Provenance remains per `(operator, shape)`. (trace_direct.html:413-420 (`pages/papers2026b/trace_direct.html`))
  3. **[manual] Selection** reduces the profiles to **30 operators**. **FAILED:** neither paper nor public documentation gives the exact ranking/cutoff rule or candidate-to-retained counts beyond 1,303 profiles → 30 operators. (trace_direct.html:607-615 (`pages/papers2026b/trace_direct.html`))
  4. **[manual]** Authors reimplement production semantics as framework-independent PyTorch `Model`s and validate against production kernels. (trace_direct.html:422-432 (`pages/papers2026b/trace_direct.html`))
  5. **[script/manual unspecified] Shape extraction and deduplication** preserves exact architecture-fixed dimensions and buckets dynamic token dimensions from decode through long prefill, yielding **440 shapes**. (trace_direct.html:424-432 (`pages/papers2026b/trace_direct.html`))
  6. **[manual/script]** Five files are authored per operator. `metadata.json` records identity, tensor dtypes, origin, phase and production timing; `roofline.json` records semantic work/traffic and device-specific speed-of-light times. (trace_direct.html:447-540 (`pages/papers2026b/trace_direct.html`))
  7. **[script] `scripts/roofline.py`** refreshes `SOL_time_ms` after adding or reshaping tasks; `scripts/static_roofline_check.py` validates saved values against production latency without executing kernels. (atrex-readme.md:392-397 (`pages/papers2026b/atrex-readme.md`))
  8. **[script]** Importance weights are computed from each operator’s fraction of observed device time, separately for prefill/decode, averaged across phases when both apply, weighted by application fleet-card-hour share, then normalized over retained operators. (trace_direct.html:569-615 (`pages/papers2026b/trace_direct.html`))

  **FAILED:** the production tracer and normalization/extraction implementation are not present in the public repository documentation found; attempted `scripts/trace_production.py` and `scripts/trace.py` returned 404. Their internal hooking mechanisms cannot be specified beyond the paper.

- **Shapes, dtypes, workloads**: Tensor dimensions come directly from traces; missing static model dimensions are recovered from deployment configuration, while dynamic dimensions use deployment-typical values. Dtypes are production/operator-specific (`bf16`, `fp16`, `fp8_e4m3`, `fp32`, `int32`). The 440 shapes are unevenly distributed by operator. Values are generated afresh, not captured tensor contents: `attention_forward/input.py`, for example, uses `torch.randn` for BF16 Q/K/V and constructs cumulative sequence lengths. Evaluation checkpoints preserve reproducibility. (trace_direct.html:422-432 (`pages/papers2026b/trace_direct.html`), atrex-attention-input.py:1-13 (`pages/papers2026b/atrex-attention-input.py`), atrex-data-readme.md:52-58 (`pages/papers2026b/atrex-data-readme.md`))

- **Reference and tests**: `reference.py` is an executable PyTorch semantics-only `Model`; `input.py` supplies randomized and corner-case tensors; `shapes.json` supplies constructor/call arguments. Authors validated references against production kernels. Correctness then runs the candidate and reference on generated inputs; defaults are one correctness sample per shape, configurable to five. (trace_direct.html:422-425 (`pages/papers2026b/trace_direct.html`), atrex-readme.md:207-219 (`pages/papers2026b/atrex-readme.md`))

- **Baseline**: Two distinct denominators exist: observed production-kernel latency is stored as a deployment baseline and roofline sanity check; scoring uses calibrated hardware compute/bandwidth peaks and semantic FLOPs/bytes to compute `max(F/P, M/B)` per shape/device. For example, attention shape 0 stores BF16 FLOPs, read/write bytes and XPU-A/H20 SOL times. (trace_direct.html:433-441 (`pages/papers2026b/trace_direct.html`), trace_direct.html:543-566 (`pages/papers2026b/trace_direct.html`), atrex-attention-roofline.json:1-18 (`pages/papers2026b/atrex-attention-roofline.json`))

- **Filtering and quality control**: Near-duplicate dynamic shapes are bucketed; static dimensions remain exact. Generation cleanup exposes only `reference.py`, `input.py`, `shapes.json`, prompts and runner, deleting provenance, rooflines, evaluator, tests and Git history. This prevents source-kernel lookup and denominator tuning. **FAILED:** no detailed operator eligibility thresholds, contamination analysis, human-review count, or construction-effort figures are reported. (atrex-readme.md:142-157 (`pages/papers2026b/atrex-readme.md`))

- **Refresh**: Planned periodic recollection from new production traffic will update operators, shape distributions and weights while keeping released versions frozen. (trace_direct.html:1797-1799 (`pages/papers2026b/trace_direct.html`))

- **Adding one new task**: Create `data/<operator>/` with:
  - `reference.py`: only `class Model(nn.Module)`;
  - `input.py`: only `_make_inputs(**input_kwargs)`, with keys matching `forward`;
  - `shapes.json`: IDs beginning at `"0"`, each with matching `init_kwargs`/`input_kwargs`;
  - `metadata.json`: next `atrex_NNN`, dominant/input/output dtypes, origin;
  - `roofline.json`: structural placeholders/null measurements, then refresh with `scripts/roofline.py`.
  Concrete attention shape 0 is `num_heads=16`, `head_dim=72`, `seq_lens=[720]`; metadata records vLLM `attention_forward_varlen`, 54 calls and XPU-A production latency 68.37 μs. (atrex-data-readme.md:34-45 (`pages/papers2026b/atrex-data-readme.md`), atrex-attention-shapes.json:1-13 (`pages/papers2026b/atrex-attention-shapes.json`), atrex-attention-metadata.json:22-39 (`pages/papers2026b/atrex-attention-metadata.json`))

### D2K-Bench (Qwen team)

- **Raw material**: **26 expert-selected tasks / 85 workloads**, drawn from systems and specialized implementations including **vLLM, SGLang, FlashAttention**, plus other expert kernel projects. Selection favors cases where expert code reduces computation or memory traffic through algorithmic/dataflow transformations, with additional low-level optimization opportunities. Categories include attention, MoE and quantization. (d2k_direct.html:347-365 (`pages/papers2026b/d2k_direct.html`))

- **Pipeline**:
  1. **[manual]** Experts select tasks and at least two representative configurations per task; **FAILED:** initial candidate count and rejection criteria are not reported. (d2k_direct.html:347-359 (`pages/papers2026b/d2k_direct.html`))
  2. **[manual]** Authors derive descriptions and workloads from APIs, documentation, tests and representative model settings. They specify outputs, tolerances, state updates, shapes, dtypes, layouts and implementation restrictions. (d2k_direct.html:371-384 (`pages/papers2026b/d2k_direct.html`))
  3. **[manual]** A PyTorch reference, input generator and empty `solution.py::run(...)` are written. Custom kernels are mandatory; invoking the reference or an existing implementation of the target operator is prohibited. (d2k_direct.html:371-384 (`pages/papers2026b/d2k_direct.html`))
  4. **[manual]** One expert implementation is selected for each task and checked against PyTorch outputs/state updates under task tolerances; execution is checked to invoke the intended B200 expert kernels. (d2k_direct.html:360-365 (`pages/papers2026b/d2k_direct.html`))
  5. **[manual]** Expert source, technical documentation and comments are distilled into guidance. **L1** explains the algorithmic transformation, semantic preservation and saved work/traffic; **L2** specifies storage, layouts, lifetimes, reuse and avoided intermediates; **L3** describes pipelining, specialization, ordering and synchronization without concrete tuning parameters. `cross_level_rationale` records dependencies. Expert source remains hidden. (d2k_direct.html:418-453 (`pages/papers2026b/d2k_direct.html`), d2k-readme.md:27-35 (`pages/papers2026b/d2k-readme.md`))
  6. **[script]** `script/pack/convert_frontier_sol.py` packs dataset directories into 26-row Parquet tables; workspace-building scripts create baseline, guided and cumulative-ablation workspaces. (d2k-readme.md:10-23 (`pages/papers2026b/d2k-readme.md`), d2k-readme.md:48-53 (`pages/papers2026b/d2k-readme.md`))

- **Shapes, dtypes, workloads**: Hand-derived from representative model settings and source tests rather than trace sampling. Each workload explicitly registers specialization parameters and runtime parameters. Muon has three BF16 production-labelled workloads: `(batch,M,N) = (32,2048,5464)`, `(32,4096,11008)`, `(8,7168,18432)`, all five steps. Its config also defines dynamic/static inputs, required output and tolerances. **FAILED:** no general input-value distribution rule is stated in the paper. (d2k-configs/muon_optimizer_step.json:1-101 (`pages/papers2026b/d2k-configs/muon_optimizer_step.json`))

- **Reference and tests**: PyTorch is the correctness oracle. Every workload checks outputs, mutable-input updates, repeated execution on fresh inputs and distributed behavior where relevant. AST analysis, static keyword scans and linked-library inspection enforce custom-kernel requirements; communication traffic, unit tests and manual review check further semantics. Expert validation additionally verifies state updates and actual expert-kernel invocation. (d2k_direct.html:360-365 (`pages/papers2026b/d2k_direct.html`), d2k_direct.html:593-606 (`pages/papers2026b/d2k_direct.html`))

- **Baseline**: **Fable-5’s first correct unguided Claude Code submission**, separately timed for every workload. Final candidate selection instead chooses the eligible candidate with greatest geometric-mean workload speedup within the turn budget. (d2k_direct.html:561-573 (`pages/papers2026b/d2k_direct.html`), d2k_direct.html:627-635 (`pages/papers2026b/d2k_direct.html`))

- **Filtering, quality control, cost**: Requirements are enforced even when numerics pass; all workloads must pass. **FAILED:** no dedup/contamination pipeline, candidate-in/task-out counts, or human construction-hours are reported. Evaluation used a **350-turn budget**, but this is not benchmark-construction cost. (d2k_direct.html:249-255 (`pages/papers2026b/d2k_direct.html`))

- **Adding one new task**: Add a `dataset/<task>/` containing the naive PyTorch reference, input generator, workload/evaluator configuration and grader inputs, visible task description/implementation requirements, `solution.py` stub, expert design guidance, design rubric/schema and per-task environment; then pack with `script/pack/convert_frontier_sol.py`. Muon’s concrete config illustrates the required workload labels, specialization/runtime parameters, input rules, output contract, tolerances, pinned source revisions, dependencies and B200 target. (d2k-readme.md:10-23 (`pages/papers2026b/d2k-readme.md`), d2k-configs/muon_optimizer_step.json (`pages/papers2026b/d2k-configs/muon_optimizer_step.json`))

### Reusable recipe for a TPU kernel bench (opinion)

- Reuse Atrex’s five-file separation, hidden provenance/scoring artifacts, deterministic shape IDs and frozen releases; replace CUDA tensor creation with JAX arrays and add Pallas-specific corner cases.
- Build a TPU tracer joining JAX/Python frames with XLA profiler events, HLO/op names, compilation IDs and device timings; framework normalization remains necessary because XLA fusion obscures source operators.
- Preserve production static dimensions and bucket dynamic token/batch dimensions; retain phase-aware, card-hour-weighted importance rather than uniform task averaging.
- Validate executable JAX references against production Pallas/XLA kernels using fresh random values, mutable-state/repeated-call tests and dtype-specific tolerances.
- Reuse D2K’s L1/L2/L3 expert-design distillation, but rewrite L3 around TPU tiling, VMEM/SMEM residency, pipelining, layout and Mosaic/Pallas synchronization.
- Use measured JAX/Pallas and production baselines initially; a TPU roofline requires calibrated dtype-specific MXU/vector throughput, HBM bandwidth and realistic dispatch/communication floors.

---

<!-- slice: gen_sol -->
### SOL-ExecBench (NVIDIA)

- **Raw material**: 124 production/emerging PyTorch models selected from HuggingFace, Artificial Analysis, and arXiv: 61 language, 24 diffusion, 6 vision, 9 audio/speech, 2 video, and 22 multimodal/hybrid models. Examples include Llama-3.x, DeepSeek-V3/R1, FLUX, Whisper, Wan2.2, and Jamba. The release also incorporates FlashInfer-Bench’s 26 inference primitives. Workloads cover forward/backward execution and BF16, FP8, NVFP4, plus FP32/FP16 and mixed integer/boolean cases. ([paper §3.1](https://arxiv.org/html/2603.19173v1#S3.SS1), [§4.1](https://arxiv.org/html/2603.19173v1#S4.SS1))

- **Pipeline**:
  1. **[script] Model preparation**: load each architecture, extract its complete source, and collect configuration constants such as hidden size, attention-head count, and dtypes. **FAILED:** the preparation tool/script is not named. ([paper §3.2](https://arxiv.org/html/2603.19173v1#S3.SS2))
  2. **[LLM] Subgraph extraction**: a frontier LLM identifies important computational subgraphs and emits standalone PyTorch implementations with constants inlined. Forward passes are generated sequentially to enable deduplication; backward passes are generated in parallel. Quantized models receive specialized low-precision prompts. This produced **7,400 subgraphs**. **FAILED:** LLM identity, prompts, extraction code, and deduplication key/similarity algorithm are not disclosed. ([paper §3.2](https://arxiv.org/html/2603.19173v1#S3.SS2))
  3. **[script] Characterization and stratified sampling**: characterize subgraphs along 11 dimensions—including operation type, domain, precision, compute intensity, and forward/backward—and sample for balanced coverage, a target single-op/fused-op ratio, and reserved quantized slots. **FAILED:** only five dimensions are exemplified; the complete schema, ratios, sampler, and intermediate candidate count are unavailable. ([paper §3.2](https://arxiv.org/html/2603.19173v1#S3.SS2))
  4. **[LLM] Problem generation**: an LLM-based “driver generator” converts selected subgraphs into benchmark problems using an extended FlashInfer Trace schema. ([paper §3.2–3.3](https://arxiv.org/html/2603.19173v1#S3.SS3))
  5. **[manual] + [LLM] + [script] Validation**: repeated human-expert and LLM review; execution over all workloads; then an agentic optimizer attacks every candidate to expose specification loopholes. Failures and exploitable specifications are pruned. ([paper §3.2](https://arxiv.org/html/2603.19173v1#S3.SS2))

  The public repository contains download/evaluation scripts and the evaluator, **not** the extraction, sampling, driver-generation, tolerance-calibration, or baseline-generation implementations. Thus the tags above describe reported operations, not inspectable released scripts. ([repository tree](https://github.com/NVIDIA/SOL-ExecBench/tree/main/scripts))

- **Shapes, dtypes, workloads**: `definition.json` declares symbolic axes as `const`, `var`, or computed `expr`, with tensor shapes/dtypes expressed using those axes. Model configuration supplies constants; each `workload.jsonl` row binds variable axes to concrete integers. The paper reports **16 workloads per SOL-ExecBench problem** and 7–48 for FlashInfer-Bench, typically spanning batch 1–64 and sequence length 128–8192. ([definition schema](https://github.com/NVIDIA/SOL-ExecBench/blob/main/docs/definition.md), [paper §3.3 and §4.1](https://arxiv.org/html/2603.19173v1#S3.SS3))

  Inputs can be `random`—implemented as `torch.randn` or dtype-appropriate random generation—fixed scalars, real tensors loaded from `.safetensors`, or `custom` structured generation. Seventy-eight problems (33%) use custom inputs such as paged KV caches, MoE routing tensors, and sparse masks. ([workload schema](https://github.com/NVIDIA/SOL-ExecBench/blob/main/docs/workload.md), [paper §4.1](https://arxiv.org/html/2603.19173v1#S4.SS1))
  **FAILED:** no tool or rule is disclosed for choosing the approximately 16 axis combinations; they should not be described as production-captured or randomly sampled without further evidence.

- **Reference and tests**: the extraction LLM writes the initial standalone PyTorch reference; human and LLM reviewers check that it preserves the intended subgraph. A reference is embedded as Python source with top-level `run()`, optionally adding `get_inputs()`/a named custom-input generator. ([paper §3.2–3.3](https://arxiv.org/html/2603.19173v1#S3.SS3), [definition schema](https://github.com/NVIDIA/SOL-ExecBench/blob/main/docs/definition.md))

  Evaluation executes the pinned reference, then compares candidates over multiple randomized, seeded trials, checking shape, dtype, NaN/Inf, and nontrivial all-zero outputs. Dense outputs use per-workload `(max_atol, max_rtol, required_matched_ratio)`, optionally with an absolute-error cap. For BF16/FP32, authors repeatedly probe the reference on randomized inputs and multiply the required absolute tolerance by **1.25**. **FAILED:** calibration of relative tolerance and matched ratio is not described. Quantized tasks instead compare against cuBLAS-through-PyTorch or FP32 references. ([paper §4.4](https://arxiv.org/html/2603.19173v1#S4.SS4), [workload schema](https://github.com/NVIDIA/SOL-ExecBench/blob/main/docs/workload.md))

- **Baseline**: SOLAR first derives a hardware bound:
  1. **[script]** `torchview` forward hooks trace a live PyTorch execution into an operator/dataflow graph with intermediate shapes.
  2. **[script] + [LLM]** operators map to extended-einsum nodes through a persistent validated lookup table; for unseen operators, an LLM writes a converter and validates emulated einsum results against the original operator.
  3. **[script]** the analyzer counts FLOPs and fused bytes, models fusion/prefetch and optionally Orojenesis buffer-limited traffic, then computes
     `T_SOL = max(FLOPs / peak_compute, fused_bytes / memory_bandwidth)`.
     Example: Jamba attention projection plus residual add yields 107.4 GFLOPs, 126 MB traffic, and approximately 0.059 ms on B200 at 1.5 GHz. ([paper §4.2](https://arxiv.org/html/2603.19173v1#S4.SS2))

  Separately, the **scoring baseline** is the fastest valid result from turn-based multi-agent optimization of the PyTorch reference. Agents use only PyTorch/standard Python, share valid candidates between rounds, and submit through the remote sandbox. Compilation, correctness, anti-reward-hacking checks, LLM static review, and human review precede adoption. Baselines remain internal and may be updated. ([paper §4.4.1 and §4.5](https://arxiv.org/html/2603.19173v1#S4.SS5))

- **Filtering and quality control**: sequential forward generation supports deduplication; stratified sampling controls coverage; reviews and execution remove malformed tasks; adversarial agent optimization removes exploitable specifications. The reported funnel is **7,400 extracted → 245 validated → 235 public + 10 reserved**. Runtime defenses address caching, lazy tensors, hidden streams/threads, monkey-patching, and precision downgrading. **FAILED:** no deduplication count, minimum-size filter, contamination analysis, or detailed human-review statistics are reported. ([paper §3.2 and §4.4.1](https://arxiv.org/html/2603.19173v1#S4.SS4.SSS1))

- **Cost**: **FAILED:** no person-hours, GPU-hours, dollar cost, agent count, round count, or numeric time/cost budget is reported; only “fixed time and cost budget” is stated. ([paper §4.5](https://arxiv.org/html/2603.19173v1#S4.SS5))

- **Adding one new task**: create a problem directory containing `definition.json` and `workload.jsonl`. Required definition fields are `name`, `axes`, `inputs`, `outputs`, and string-valued `reference`; optional fields include `op_type`, `description`, `constraints`, and `custom_inputs_entrypoint`. Each workload row needs `uuid`, concrete `axes`, and per-input descriptors; `tolerance` is optional. ([README problem format](https://github.com/NVIDIA/SOL-ExecBench#problem-format), [definition](https://github.com/NVIDIA/SOL-ExecBench/blob/main/docs/definition.md), [workload](https://github.com/NVIDIA/SOL-ExecBench/blob/main/docs/workload.md))

  Concrete example: `examples/cute_dsl/jamba_attn_proj/` defines variable `batch_size`/`seq_len`, constant `hidden_size=2560`, three BF16 inputs, one BF16 output, and a reference performing `matmul(attn_output, o_proj_weight.t()) + residual`. Its example workload rows include `(batch=4, seq=128)`, `(16,128)`, and `(2,293)`, all with random inputs. ([definition](https://github.com/NVIDIA/SOL-ExecBench/blob/main/examples/cute_dsl/jamba_attn_proj/definition.json), [workloads](https://github.com/NVIDIA/SOL-ExecBench/blob/main/examples/cute_dsl/jamba_attn_proj/workload.jsonl))

### Reusable recipe for a TPU kernel bench (opinion)

- Reuse the model-source → LLM subgraph → metadata/stratified-sample → adversarial-validation funnel, but publish prompts, dedup keys, sampler, and complete funnel counts.
- Reuse the extended FlashInfer Trace schema almost unchanged; add Pallas/JAX entry-point conventions and TPU-specific dtype/layout metadata.
- Reuse random, scalar, custom, and `.safetensors` input descriptors; generate dynamic-axis suites from documented production traces plus boundary/grid cases.
- Reuse executable references, per-workload tolerances, repeated randomized calibration, structured-output checks, and agent-based exploit discovery.
- Reuse multi-round agent baselines with candidate sharing and fastest-valid selection, replacing the CUDA sandbox/timing defenses with XLA/TPU equivalents.
- SOLAR needs a TPU version: trace or lower JAX to StableHLO/HLO, build/validate an einsum-like graph, and substitute TPU peak throughput, HBM bandwidth, fusion, layout, and on-chip-memory models.

---

<!-- slice: gen_amd -->
# How AgentKernelArena and GEAK construct kernel-evaluation tasks

*Scope: current schema-v3 Arena documentation/repository tree, GEAK’s v1 evaluation suite, and GEAK v3.2.2 repository preprocessing. These are different objects: Arena publishes reusable task packages; GEAK v3 prepares an evaluation contract for each optimization run.*

## 1. AMD AgentKernelArena (schema v3)

### Raw material and construction

**Raw material.** One task is **one operator in one fixed scenario** (fixed dtypes, layouts, constants and attributes; at least one varying axis), not one model. Inputs are production kernels and call sites from **AITER, vLLM, SGLang/sgl-amd-mono, and FlyDSL**, production shapes, and an independently written high-precision PyTorch reference. The baseline is vendored into the task with source, fixed commit/release, upstream path, licence and modifications; production Python dispatch and tuning tables are retained. Composable Kernel code that cannot be vendored is replaced by a functionally equivalent Triton baseline, explicitly documented as potentially slower. ([authoring contract](https://github.com/AMD-AGI/AgentKernelArena/blob/main/docs/how-to/add-task.md), [release/provenance table](https://github.com/AMD-AGI/AgentKernelArena/blob/main/docs/reference/release-notes.md))

**Pipeline.**

1. **[manual]** Select an operator/scenario and collect real production shapes; split differing dtype/layout/constant scenarios into separate tasks. The documentation requires a production `source` per workload but candidly says the framework cannot verify it. **FAILED:** no trace-capture instrumentation or per-shape provenance audit is published.
2. **[manual]** Write `reference.py` in float64 where practical (otherwise float32), PyTorch-only, independent of the production implementation; reproduce quantization rounding/scales/packing exactly. Choose per-output `exact`, tolerance, signal-to-quantization-noise-ratio, output-rounding, or default baseline-relative comparison.
3. **[manual]** Vendor and wrap the baseline in the common in-place `run()` interface; record immutable provenance and licence. Add custom seeded input generation/layout transforms only when built-in distributions cannot express routing tables, paged caches, prepared weights, etc.
4. **[manual/script]** Encode `task.yaml` and `workloads.json`; run the deterministic loader/pre-check. The run—not the task—selects Triton, Gluon, HIP, FlyDSL, assembly or TileLang target language, enabling cross-language comparison against the same baseline.
5. **[script + LLM]** Run initial compile/correctness/performance validation, deterministic package/input/timing checks and known-wrong GPU controls; then an LLM auditor reviews semantics, domains, representativeness and provenance. A model finding blocks only after a wrong candidate plus in-domain counterexample is reproduced. Finalize a content-bound `qa_report.yaml`; zero blocking findings is `PASS`. ([QA protocol](https://github.com/AMD-AGI/AgentKernelArena/blob/main/docs/how-to/qa-auditor.md))

**Mass-production/migration tooling.** `sikl_task_builder` imports SIKL definitions, workload JSONL and solution records: **[script]** join/deduplicate cases, select performance cases, add missing boundary cases, vendor code and emit a draft; **[LLM]** Codex may edit only README, correctness-only cases and unspecified input distributions; **[script + LLM]** independently audit, repair blocking findings up to three times by default, and atomically install only accepted tasks. It preserves supplied initializers/references and ignores submitted optimized solutions as baselines. ([builder](https://github.com/AMD-AGI/AgentKernelArena/blob/main/docs/how-to/sikl-task-builder.md)) **FAILED:** the sources do not establish that the complete current inventory was made by this importer, nor publish an all-task migration ledger. A repository-history commit does document a directory migration to baseline-language paths and contract fixes found during migration. ([migration commit](https://github.com/AMD-AGI/AgentKernelArena/commit/8e453877576b707ae76cbdba5e12678b0e2629b8))

### Shapes, tests, baselines and scale

`workloads.json` requires **4–16 performance cases**, at least **100×** variation in variable-axis size, unique cases, and minimum/non-power-of-two/unaligned boundary correctness cases. Cases below a **10 µs baseline** remain correctness-only. Concrete RMSNorm: bf16 `[n_tokens,8192]` input/output, bf16 weight, fp32 epsilon, variable tokens `1..262144`; nine labelled decode/prefill cases, four correctness-only and five correctness+performance. Its baseline is vLLM **v0.11.0**, `vllm/model_executor/layers/batch_invariant.py`, Apache-2.0, modified only to wrap `run()`. ([task](https://github.com/AMD-AGI/AgentKernelArena/blob/main/tasks/triton/normalization/rms_norm/bf16_h8192/task.yaml), [workloads](https://github.com/AMD-AGI/AgentKernelArena/blob/main/tasks/triton/normalization/rms_norm/bf16_h8192/workloads.json))

Every case runs twice with fresh framework-derived seeds on reused storage; read-only inputs and poisoned outputs/mutable state are checked. Timing uses graph replay after a **1 GiB cache flush**, **10 warmups + 100 samples**, median, output checks per timed sample, interleaved final baseline remeasurement and geometric-mean speedup; graph-capture failure blocks QA. ([methodology](https://github.com/AMD-AGI/AgentKernelArena/blob/main/docs/methodology.md)) Held-out scoring uses a secret salt for new seeds and may add disclosed-domain cases. ([held-out policy](https://github.com/AMD-AGI/AgentKernelArena/blob/main/docs/heldout.md))

The saved repository tree contains **384 manifests** (278 Triton, 56 FlyDSL, 38 HIP, 7 Gluon, 4 assembly, 1 TileLang); release notes describe **380 kernel tasks/238 operators/16 categories**, excluding four assembly tasks from that language count. All listed kernel tasks have finalized MI355X QA `PASS`. **FAILED:** no candidate rejection/filter count or deduplication/contamination audit is published. ([release notes](https://github.com/AMD-AGI/AgentKernelArena/blob/main/docs/reference/release-notes.md), saved `pages/amd_arena/repo_tree.json`)

**Cost. FAILED:** no person-hours, tokens, GPU-hours or dollars for the 384-task build. The auditor’s configurable defaults (one-hour model review, 30 minutes per counterexample, two-hour controls) are budgets, not measured construction cost. ([QA configuration](https://github.com/AMD-AGI/AgentKernelArena/blob/main/docs/how-to/qa-auditor.md))

### Add exactly one Arena task

Create `tasks/<baseline-language>/<category>/<operator>/<scenario>/`; choose scenario and production shapes **[manual]**, write high-precision reference **[manual]**, vendor/wrap/pin baseline **[manual]**, write manifest/workloads and optional input/layout functions **[manual]**, load with `src.task_contract.load_task_contract` **[script]**, then run `make docker-run CONFIG=<qa-config>` on MI355X until a fresh finalized `PASS` **[script + LLM]**. ([six-step recipe](https://github.com/AMD-AGI/AgentKernelArena/blob/main/docs/how-to/add-task.md#writing-a-task))

## 2. AMD GEAK

### v1: ROCm Triton Benchmark and TritonBench-G revision

**Raw material/pipeline.** The suite is **184 TritonBench-G kernels + 30 expert-written kernels** from ROCm Triton, AITER, aotriton, vLLM, PyTorch, xformers, bitsandbytes and TransformerEngine. ([GEAK paper §3](https://arxiv.org/html/2507.23194v1#S3), [blog/source table](https://rocm.blogs.amd.com/software-tools-optimization/triton-kernel-ai/README.html))

* **[manual]** Repair **37/184** kernels failing on AMD (shared-memory, invalid HIP arguments, missing modules), add missing test calls, use common random seeds, replace stdout-string comparison with tolerance-based tensor comparison, and normalize inconsistent testbenches. The evaluator README additionally reports about **150** ground truths missing `print(result_gold)` and **7** memory-faulting kernels fixed.
* **[LLM]** Refactor the 30 ROCm kernels and their unit tests into the TritonBench-revised format using frontier-LLM assistance. Original expert kernels remain the performance references. No shapes/dtypes are normalized globally: each test retains its own configurations. Concrete ROCm `test_add_kernel` uses fp16/fp32 tensors of length **98,432** with block size **1024**, fixed seeds, and fp16/fp32 performance cases up to length **1,048,576**; correctness serializes `result_gold` dictionaries to `.pt`, checks structure/shape and `torch.testing.assert_close`. Performance defaults include Triton `do_bench`, 25 warmups/100 repetitions and median. ([eval fixes](https://github.com/AMD-AIG-AIMA/GEAK-eval/blob/main/README.md), [add test](https://github.com/AMD-AIG-AIMA/GEAK-eval/blob/main/geak_eval/data/ROCm/data/ROCm_v1/test_add_kernel.py), [performance utility](https://github.com/AMD-AIG-AIMA/GEAK-eval/blob/main/geak_eval/perf/performance_utils.py))
* **[script]** Cascade callability → execution correctness → timing only for correct kernels. Speedup is the expectation over unit tests of median reference latency divided by candidate latency. ([paper §3.3](https://arxiv.org/html/2507.23194v1#S3.SS3))

**QC/cost. FAILED:** no human-reviewer protocol, acceptance/rejection counts for the 30, corpus-wide shape table, held-out split, person-hours, tokens or GPU-hours are reported. The 37/150/7 figures are repaired-defect counts, not filtering yields.

### v3.2.2: harness discovery/generation and frozen contracts

GEAK v3 is run-level task construction, not a new fixed 184+30 dataset. Its orchestrator classifies **[LLM]** explicit commands (A), explicit shapes without commands (B), or descriptive tasks (C). **[script]** Discovery resolves repository/dependencies and automated tests; C uses discovered tests as authoritative, B uses only supplied shapes, and a flag-aware A can bypass generation. Conditional source-to-FlyDSL/TileLang translation is a deterministic tool call. **[LLM]** `harness-generator` uses language knowledge to emit one harness supporting `--correctness`, `--profile`, `--benchmark`, `--full-benchmark`. **[script]** warm-up pays cold JIT/autotune. **[LLM + script]** the verifier statically/dynamically checks all modes, may mechanically edit only `harness_path`, cannot alter kernel/repository, and returns `HARNESS_VERIFIED=true` or structured corrections; at most three generator attempts. **[script]** collect baseline/profile and render `COMMANDMENT.md`; deterministic normalization extracts compile commands. ([orchestrator](https://github.com/AMD-AGI/GEAK/blob/v3.2.2/src/minisweagent/run/preprocess_v3/orchestrator.py), [generator](https://github.com/AMD-AGI/GEAK/blob/v3.2.2/src/minisweagent/subagents/preprocess/harness-generator/SUBAGENT.yaml), [verifier](https://github.com/AMD-AGI/GEAK/blob/v3.2.2/src/minisweagent/subagents/preprocess/harness-verifier/SUBAGENT.yaml))

The resulting harness/contract is fixed and shared by baseline and every candidate patch; candidates are counted only after correctness and benchmark validation. Manual validation covers representative Triton, HIP and optional PyTorch→FlyDSL runs and artifact inspection. **FAILED:** that runbook supplies no completed validation counts or construction-cost measurements. ([v3 overview](https://rocm.blogs.amd.com/artificial-intelligence/kernel-optimization-agent/README.html), [validation runbook](https://github.com/AMD-AGI/GEAK/blob/v3.2.2/docs/preprocess_v3_validation.md))

### Add exactly one GEAK task

For **v1 GEAK-eval**, **[manual/LLM]** add the kernel/reference, tests and performance definition under `geak_eval/data`; **[manual]** register its dataset path in `constants`, evaluator in `evaluators`, and interface in `evaluators.interface`; then invoke `geak-eval -f <path> -o <result> -ds <dataset>` **[script]**. ([contribution recipe](https://github.com/AMD-AIG-AIMA/GEAK-eval/blob/main/README.md)) For **v3**, supply `geak -t "Optimize … B=2048 D=128 fp16" --kernel <path-or-URL> --output <dir> --gpus 0` **[manual]**, optionally with an explicit harness command; let discovery/generation/verification produce the frozen artifacts **[script + LLM]**. ([v3 fixture](https://github.com/AMD-AGI/GEAK/blob/v3.2.2/docs/preprocess_v3_validation.md))

## Opinion: reusable Google TPU/JAX/Pallas recipe

- **Adopt Arena’s task boundary:** one operator/scenario, language-neutral manifest, vendored pinned XLA/JAX/Pallas baseline, production shape labels, independent high-precision JAX reference.
- **Make capture auditable:** record model/framework revision, serving phase, batch/sequence axes and trace artifact; do not treat an unverified `source` string as production evidence.
- **Freeze one four-mode harness per task**, generated once if necessary, then immutable across candidates; emit raw latencies, outputs, failures and profiles.
- **Use adversarial QA, not LLM approval:** seeded boundary cases, poisoned outputs, known-wrong controls, independently reproduced counterexamples and content-hashed acceptance.
- **Separate correctness from performance:** tiny decode shapes need not be timed; require several orders-of-magnitude shape coverage and a measured latency floor.
- **Keep a private generalization set** with salted inputs and extra in-domain shapes, and publish per-task construction cost and filtering yields—both AMD sources leave these materially underreported.

---

<!-- slice: gen_classic -->
**Source keys:** KB (`pages/kernelbench/blog.md`), KBv01 (`pages/kernelbench/v01-blog.md`), RKB (`pages/multikernel/robust-kbench-paper.txt`), TB (`pages/papers2026a/tritonbench-full2.md`), KBX (`pages/papers2026a/kernelbenchx-full.md`), MKB (`pages/multikernel/multikernel-paper.txt`).

### KernelBench
- **Raw material**: 100 primitive operators, 100 operator sequences, 50 architectures, plus 20 Hugging Face tasks. Sources include manually curated operators, PyTorch, `huggingface/transformers`, `huggingface/pytorch-image-models`, and GitHub architectures (KB:82–93; paper.md:168–180 (`pages/kernelbench/paper.md:168`)).
- **Pipeline**:
  1. [manual] Curate/categorize Level-1 operators and write representative PyTorch examples (KB:90).
  2. [LLM] Use those examples one-shot to generate variants: convolution dimensionality, symmetric/asymmetric shapes, transposition, etc. (KB:90).
  3. [manual] Curate Level-2 mainloop and epilogue operator lists (KB:91).
  4. [script] Randomly select one mainloop plus 2–5 epilogues; [LLM] turn the specification into PyTorch using a specification/code one-shot pair (KB:91).
  5. [LLM/manual] Generate well-known Level-3 architectures and collect/clean real GitHub models (KB:92).
  6. [script] Parameterize Level 4 by Hugging Face model name, batch size, and sequence length (KB:93).
  7. [manual] Clean and verify every task, make files self-contained, and remove nondeterminism such as dropout (KB:88).
- **Shapes, dtypes, workloads**: Originally hand-picked shapes with random values; five fixed-shape random trials, `atol=rtol=1e-2` (KB:88,185). v0.1 enlarged undersized Level-1/2 dimensions/batches and shrank tasks exceeding 15 ms, targeting **1–15 ms on H100**; examples include ReLU 0.013→6.97 ms (KBv01:57–66). No automated shape-search algorithm was published. Optional `rand_mix` adds normal, uniform, Laplace, exponential, and lognormal inputs (KBv01:86–99).
- **Reference and tests**: The cleaned `Model` is itself the executable reference; `get_inputs`/`get_init_inputs` generate values. Five-versus-100-test agreement was checked on 100 generated kernels (KB:88; paper.md:1513 (`pages/kernelbench/paper.md:1513`)).
- **Baseline**: PyTorch Eager wall-clock; `torch.compile` was also studied. Level 4 had no published baseline evaluation (KB:86; paper.md:1526–1547).
- **Filtering and quality control**: All tasks manually cleaned. v0.1 repaired most flagged tasks, replaced only unfixable ones, corrected degenerate reductions/broadcasting/state leakage, and retained meaningful unusual operators. METR had flagged 43 Level-1–3 tasks (KBv01:74–82). No candidate-in/task-out generation funnel was reported.
- **Cost**: **FAILED: benchmark-construction effort not reported.**
- **Adding one new task**: Write one Python file containing `Model`, `get_inputs`, and `get_init_inputs`; e.g. task1.py:4–32 (`pages/kernelbench/task1.py:4`) sets `N=4096` and returns two random matrices. Level-4 example: level4-task1.py:15–25 (`pages/kernelbench/level4-task1.py:15`). **FAILED: the original Level-2/4 generation scripts are absent from the saved repository tree.**

### robust-kbench
- **Raw material**: KernelBench v0 Levels 1–2 (200 tasks), plus MNIST training, ResNet-18, Transformer/Llama, and other inference operations (RKB:120–129).
- **Pipeline**: [script] Apply range/std/axis/input-impact checks (`run_filter.py`); [LLM] Sonnet-3.7 screens inefficient or redundant baselines; [manual/unspecified] add standalone workload task directories (RKB:517–527; robust-kbench-readme.md:43–66 (`pages/multikernel/robust-kbench-readme.md:43`)).
- **Shapes, dtypes, workloads**: JSON separates single input/init/shared configurations from multi-input/init/shared configurations. Example: batch 64/4, outputs 10/4096, inputs 128/4096, and Kaiming/Xavier initialization (config_forward.json:2–41 (`pages/multikernel/rkb_tasks_mnist_linear_config_forward.json:2`)); values use `torch.randn`.
- **Reference and tests**: PyTorch `forward_fn` and optional custom autograd backward are references; correctness must pass multiple sizes, initializations, and seeds at `atol=rtol=1e-5` (RKB:1937).
- **Baseline**: Native PyTorch, normally one timing configuration; 25 warmups and 2,000 timed runs (RKB:1938).
- **Filtering and quality control**: Exclude outputs in `[-0.01,0.01]`, output std `<0.01`, axis-uniform outputs, input-impact variation `<0.01`, and LLM-judged redundant/inefficient baselines (RKB:522–526). **FAILED: final number retained from the 200 is not stated numerically.**
- **Cost**: Reported for optimization, not construction: about $4–5 and 1.5 hours on four GPUs per task; translation averages 15 minutes (RKB:1941–1943).
- **Adding one new task**: Create `func_forward.py` (`forward_fn`, `Model`, `get_inputs`, `input_names`), `config_forward.json`, optionally `forward.cu`; backward equivalents are `func_backward.py`, `config_backward.json`, `backward.cu` (kernel_task.py:14–51 (`pages/multikernel/rkb_robust_kbench_kernel_task.py:14`)).

### TritonBench
- **Raw material**: GitHub Triton repositories with >100 stars; PyTorch 2.6.0 operators and The Stack V2 frequency statistics (TB:56,114–116).
- **Pipeline**: [script] Crawl 95 repositories/845 Python files; [LLM] filter to 250 Triton-containing files; [manual] repair, split, wrap, and debug to 184 G tasks; [script] CodeBERTScore dedup; [LLM+manual] write/review instructions and d1–d5 difficulty; [LLM+manual] generate/debug tests. For T: [script/manual] select GPU operators, sample 40 frequent and 40 infrequent, fuse valid common/common, common/uncommon, and uncommon/uncommon chains; [script] extract PyTorch documentation; [LLM+two experts] rate difficulty (TB:56–64,86,114–120).
- **Shapes, dtypes, workloads**: Random PyTorch tensors, averaging **3.6 test branches/operator**; performance uses increasing, operator-specific dimensions (TB:86,323).
- **Reference and tests**: G uses repaired human Triton implementations; T uses standard PyTorch calls and concatenated documentation. Every generated test branch is manually debugged (TB:58–60,86,116).
- **Baseline**: G’s reference Triton runtime and T’s PyTorch runtime; `triton.testing.do_bench` with increasing warmup/repetition until stable (TB:100–102,323).
- **Filtering and quality control**: **845 files → 250 LLM-selected → 184 G tasks**; CodeBERTScore dedup and manual inspection. Training crawl data were CodeBERTScore-decontaminated against G (TB:56–58,311). No T candidate-fusion funnel beyond 80 primitives→166 tasks was given.
- **Cost**: **FAILED: construction hours/compute not reported.**
- **Adding one new task**: Add an executable file under `data/TritonBench_{G,T}_v1/` with reference wrapper, separator, test function, and `result_gold`/`test_results`; add its Alpaca instruction JSON. T add.py:3–48 (`pages/papers2026a/tritonbench-t-add.py:3`) tests tensor/scalar and alpha branches.

### KernelBenchX
- **Raw material**: TritonBench-T, reorganized into **176 tasks/15 computational-structure categories**, with selected fp16/bf16/int8 variants and six W8A8/W4A16 quantization tasks (KBX:92–94).
- **Pipeline**: [manual] Reclassify by required parallel/semantic knowledge; [manual/unspecified] add dtype variants and hand-specified quantization contracts; [script] add AST entry/static quantization checks and two-distribution testing (KBX:92–102,295–323). Exact variant-authoring procedure is **FAILED: not reported**.
- **Shapes, dtypes, workloads**: Standard `N(0,1)` inputs plus outliers at probability 0.1%, scale 50; dtype-aware tolerances (KBX:102).
- **Reference and tests**: Existing task reference implementations; exact shape/dtype agreement, recursive `test_results` comparison. Quantization additionally requires cosine, relative-L1, and RMSE thresholds (KBX:100–102,333,399–401).
- **Baseline**: PyTorch Eager, `do_bench` 25 warmups/100 measurements, median; repository also stores GPU-specific golden timings (KBX:106; README:83–94 (`pages/papers2026a/kernelbenchx-readme.md:83`)).
- **Filtering and quality control**: Static rejection of high-level quantization APIs and required manual scale/cast logic; outlier tests reject accidental correctness (KBX:100–102). No dedup/contamination funnel or construction cost reported.
- **Adding one new task**: Place a same-stem file in `data/kernelbenchx/<Category>/`; expose top-level `kernel_function` or task-stem entry and `test_results`. Example required name: `Quantization/matmul_w8a8.py` (KBX:399; README:65–77). Exact metadata fields: **FAILED: not documented in supplied sources.**

### MultiKernelBench
- **Raw material**: All 250 KernelBench tasks plus PyTorch native CUDA kernel-library review; final 285 tasks/14 categories, adding Broadcast, Resize, Optimizer and expanding Index (MKB:112–118).
- **Pipeline**: [manual] Classify existing tasks; review library gaps; three developers refine categories and prune sparse/low-impact ones; select/refine new library tasks; manually compile/run added kernels. [manual] Collect official-documentation/open-source one-shots for Activation, Loss, Matrix Multiply, Normalization, and Reduce (MKB:114–118,915,922).
- **Shapes, dtypes, workloads**: Reused KernelBench-style `get_inputs`; new-task shape-selection rationale is **FAILED: not reported**. Five random trials, `atol=rtol=1e-2` (MKB:175–176).
- **Reference and tests**: PyTorch modules using official operators; generated and reference models receive identical inputs. Added references/examples manually reviewed and executed (MKB:107,175,922).
- **Baseline**: Platform-specific PyTorch reference timing; CUDA/AscendC events and Pallas debugging execution-time metrics (MKB:177).
- **Filtering and quality control**: 250→285 tasks; categories pruned by three-developer consensus, with comparison kernels explicitly removed as too simple/low-impact (MKB:114–118).
- **Cost**: **FAILED: construction effort not reported**, beyond identifying three developers with three years’ experience.
- **Adding one new task**: Add `reference/<category>/<op>.py` with `Model`, `get_inputs`, `get_init_inputs`, and register the operation/category used by `dataset`; prompt loading is implemented at mkb-prompt-utils.py:8–10 (`pages/multikernel/mkb-prompt-utils.py:8`). Pallas one-shot pairs live in `prompts/cuda_model_add.py` and `prompts/pallas_new_model_add.py`.

### Reusable recipe for a TPU kernel bench (opinion)
- Reuse KernelBench’s operator-list → sampled mainloop/epilogue specification → LLM PyTorch generation → manual repair funnel.
- Reuse robust-kbench’s JSON shape/init matrix, statistical degeneracy filters, and held-out-shape evaluation.
- Reuse TritonBench’s repository crawl, LLM extraction, wrapper/test generation, CodeBERTScore dedup, and expert review.
- Reuse KernelBenchX’s category taxonomy, dtype variants, quantization contracts, and normal-plus-outlier testing.
- Reuse MultiKernelBench’s shared PyTorch reference and category-specific Pallas one-shots; add production JAX/Pallas traces and dtype rules.
- Replace CUDA timing/static checks with XLA/Pallas synchronization, compilation handling, TPU roofline targets, and per-TPU-generation baseline caches.

---

# Part 4: public TPU inference and training repos as real use cases (2026-11-19)

Raw pi reports. Every repo was fetched; 16 sample kernel paths were re-checked against the saved GitHub trees. Links point at each repo's `main` branch, which can move.

---

<!-- slice: uc_inf_jax -->
### vllm-project/tpu-inference
- **Link**: https://github.com/vllm-project/tpu-inference. **Use**: production LLM inference; recommended on TPU v7x, v5e and v6e, experimental on v3, v4 and v5p.
- **What it is**: vLLM’s JAX backend, now called vLLM JAX; native JAX models and PyTorch models lowered through Torchax share the JAX→XLA path. Apache-2.0. The [announcement](https://vllm.ai/blog/2025-10-16-vllm-tpu) specifically identifies RPA v3 as a production-grade open-source Pallas reference.
- **How kernels are used**: attention backends invoke ragged-paged attention or multi-head latent attention (MLA); linear and mixture-of-experts (MoE) layers use quantized/grouped matrix multiplication; collective kernels overlap tensor-parallel communication with matrix multiplication; SparseCore kernels accelerate MoE gather/reduction.
- The fetched implementations below all contain `pl.pallas_call`, except the explicitly marked SparseCore kernel. They implement inference forward passes; no custom backward was found in these files.

| kernel | file link | what it computes | forward / backward | notes |
|---|---|---|---|---|
| Ragged Paged Attention v3 | [kernel.py](https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/ragged_paged_attention/v3/kernel.py) | FlashAttention-2-style online-softmax attention over paged KV, with fused KV update and mixed prefill/decode | Forward | bf16/fp32 output paths; packed KV dtypes; [test](https://github.com/vllm-project/tpu-inference/blob/main/tests/kernels/ragged_paged_attention_kernel_v3_test.py) and head-dim-64 variant |
| MLA v2 | [kernel.py](https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/mla/v2/kernel.py) | Ragged paged multi-head latent attention, including RoPE query part and KV-cache update | Forward | Packed KV cache, bf16 default scale dtype; [test](https://github.com/vllm-project/tpu-inference/blob/main/tests/kernels/mla_v2_test.py) |
| Quantized matmul | [kernel.py](https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/quantized_matmul/kernel.py) | Quantized-weight matrix multiplication with optional activation quantization, scales and zero points | Forward | Per-token/subchannel quantization; [test](https://github.com/vllm-project/tpu-inference/blob/main/tests/kernels/quantized_matmul_kernel_test.py) |
| Flash attention | [kernel.py](https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/flash_attention/kernel.py) | Tiled multi-head attention with online softmax | Forward | Tunable block sizes and VMEM accounting; [test](https://github.com/vllm-project/tpu-inference/blob/main/tests/kernels/flash_attention_kernel_test.py) |
| Fused expert-parallel MoE | [kernel.py](https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/fused_moe/v1/kernel.py) | Routing-dependent expert computation, activation and combination | Forward | fp32/bf16 internal tensors; [test](https://github.com/vllm-project/tpu-inference/blob/main/tests/kernels/fused_moe_v1_test.py) |
| MegaBlocks grouped matmul | [gmm.py](https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/megablox/gmm.py) | Variable-row grouped matrix multiplication for MoE experts | Forward | fp32 accumulation, tuned tiles, optional quantized scales/bias |
| All-gather matmul | [all_gather_matmul.py](https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/collectives/all_gather_matmul.py) | Overlaps bidirectional inter-device all-gather with MXU matrix multiplication | Forward | Explicit asynchronous remote/local copies; [test](https://github.com/vllm-project/tpu-inference/blob/main/tests/kernels/collectives/all_gather_matmul_kernel_test.py) |
| Ragged gather-reduce | [ragged_gather_reduce_v2.py](https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/sparse_core/ragged_gather_reduce_v2.py) | SparseCore indirect gather followed by weighted reduction | Forward | bf16 rows packed into 32-bit words; fp32 output accumulation; [test](https://github.com/vllm-project/tpu-inference/blob/main/tests/kernels/ragged_gather_reduce_v2_test.py) |

- **Kernel support matrix**: [documentation](https://github.com/vllm-project/tpu-inference/blob/main/docs/includes/kernel_support.md), [v7x release CSV](https://github.com/vllm-project/tpu-inference/blob/main/support_matrices/release/v7x/default/kernel_support_matrix.csv). The fetched matrix marks RPA v3 correctness/performance **passing**; MLA, MoE, quantized attention/KV-cache/matmul and collective matmul are **untested**, so presence should not be read as validation.
- **Everything else is plain XLA?**: no. Unquantized linear layers use [`jax.numpy.einsum`](https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/layers/jax/linear.py), leaving those GEMMs to XLA; many additional experimental kernels exist beyond this confirmed subset.

### sgl-project/sglang-jax
- **Link**: https://github.com/sgl-project/sglang-jax. **Use**: high-throughput JAX LLM inference on TPU; documentation includes v5/v6/v7 tuning and a v6e-4 quickstart.
- **What it is**: SGLang’s standalone JAX inference engine, with continuous batching, radix-tree KV caching and tensor parallelism. Apache-2.0.
- **How kernels are used**: attention backends dispatch decode/prefill/mixed batches to RPA or MLA; KV updates write paged cache segments in place; MoE and quantized linear layers call grouped/quantized GEMMs; speculative decoding uses custom verification kernels. The [kernel architecture guide](https://github.com/sgl-project/sglang-jax/blob/main/docs/architecture/08-pallas-kernels.md) documents the catalog and calling model.
- All fetched rows contain `pallas_call` and implement forward inference; no custom backward was found.

| kernel | file link | what it computes | forward / backward | notes |
|---|---|---|---|---|
| Ragged Paged Attention v3 | [ragged_paged_attention_v3.py](https://github.com/sgl-project/sglang-jax/blob/main/python/sgl_jax/srt/kernels/ragged_paged_attention/ragged_paged_attention_v3.py) | Paged online-softmax attention plus KV update | Forward | Separate decode/prefill/mixed calls; bf16/fp32 outputs; v5–v7 tuned blocks; [benchmark](https://github.com/sgl-project/sglang-jax/blob/main/benchmark/kernels/flash_attention/bench_flashattention.py) |
| MLA v2 | [kernel.py](https://github.com/sgl-project/sglang-jax/blob/main/python/sgl_jax/srt/kernels/mla/v2/kernel.py) | Ragged paged latent attention and KV-cache update | Forward | Adapted from tpu-inference; packed KV; [benchmark](https://github.com/sgl-project/sglang-jax/blob/main/benchmark/kernels/mla/bench_mla.py) |
| Quantized matmul | [kernel.py](https://github.com/sgl-project/sglang-jax/blob/main/python/sgl_jax/srt/kernels/quantized_matmul/quantized_matmul_kernels/kernel.py) | Quantized-weight/activation matrix multiplication | Forward | Scales, zero points and tuned block sizes |
| Blockwise quantized matmul | [blockwise_kernel.py](https://github.com/sgl-project/sglang-jax/blob/main/python/sgl_jax/srt/kernels/quantized_matmul/quantized_matmul_kernels/blockwise_kernel.py) | Block-scaled quantized matrix multiplication | Forward | bf16 accumulation; [shape/tuning examples](https://github.com/sgl-project/sglang-jax/tree/main/benchmark/kernels/quantized_matmul) |
| Fused expert-parallel MoE | [kernel.py](https://github.com/sgl-project/sglang-jax/blob/main/python/sgl_jax/srt/kernels/fused_moe/v1/kernel.py) | Expert routing, expert MLP computation and combination | Forward | bf16/fp32 tensors, distributed metadata handling |
| MegaBlocks grouped matmul | [gmm.py](https://github.com/sgl-project/sglang-jax/blob/main/python/sgl_jax/srt/kernels/gmm/megablox_gmm_kernel/gmm.py) | Grouped variable-row expert GEMMs | Forward | [benchmark and tuner](https://github.com/sgl-project/sglang-jax/tree/main/benchmark/kernels/megablox_gmm) |
| KV-cache update | [update_kv_cache.py](https://github.com/sgl-project/sglang-jax/blob/main/python/sgl_jax/srt/kernels/update_kv_cache/update_kv_cache.py) | Scatters contiguous new-KV segments into noncontiguous paged-cache locations | Forward | Asynchronous DMA, in-place aliasing; [benchmark](https://github.com/sgl-project/sglang-jax/blob/main/benchmark/kernels/update_kv_cache/bench_update_kv_cache.py) |
| Greedy tree verification | [verify_tree_greedy_kernel.py](https://github.com/sgl-project/sglang-jax/blob/main/python/sgl_jax/srt/kernels/speculative/verify_tree_greedy_kernel.py) | Verifies greedy speculative-decoding candidate trees | Forward | [speculative-kernel benchmark](https://github.com/sgl-project/sglang-jax/blob/main/benchmark/kernels/speculative/bench_speculative_kernels.py) |

- **Everything else is plain XLA?**: no. Ordinary linears use [`lax.dot_general`](https://github.com/sgl-project/sglang-jax/blob/main/python/sgl_jax/srt/layers/linear.py), while the [native attention backend](https://github.com/sgl-project/sglang-jax/blob/main/python/sgl_jax/srt/layers/attention/native_backend.py) leaves QK, softmax and PV as JAX/XLA operations.

### AI-Hypercomputer/JetStream
- **Link**: https://github.com/AI-Hypercomputer/JetStream. **Use**: older TPU inference serving stack; experimental JAX path specifically supports Llama-2-7B on v5e-8. Apache-2.0.
- **What it is**: orchestration/server plus reference engines. The main JAX engine delegates modeling to MaxText, but the repository **does also contain its own experimental Pallas kernels**. Its README announces archival on February 1, 2026 and migration to tpu-inference.
- **How kernels are used**: the experimental attention module calls chunked-prefill attention during prefill and paged attention during decode. This is separate from the primary MaxText-backed engine.

| kernel | file link | what it computes | forward / backward | notes |
|---|---|---|---|---|
| Chunked-prefill attention | [chunked_prefill_attention.py](https://github.com/AI-Hypercomputer/JetStream/blob/main/experimental/jax/inference/kernel/attention/tpu/chunked_prefill_attention.py) | Causal chunked attention over paged KV with online softmax | Forward | Double-buffered KV DMA; fp32 softmax state; adjacent [test](https://github.com/AI-Hypercomputer/JetStream/blob/main/experimental/jax/inference/kernel/attention/tpu/chunked_prefill_attention_test.py) |
| Paged flash attention | [paged_attention.py](https://github.com/AI-Hypercomputer/JetStream/blob/main/experimental/jax/inference/kernel/attention/tpu/paged_attention.py) | Batched decode attention over paged KV | Forward | Optional int8 KV dequantization to bf16; fp32 query-launch path; adjacent [test](https://github.com/AI-Hypercomputer/JetStream/blob/main/experimental/jax/inference/kernel/attention/tpu/paged_attention_test.py) |

- **Everything else is plain XLA?**: the experimental [collective matmul](https://github.com/AI-Hypercomputer/JetStream/blob/main/experimental/jax/inference/kernel/linear/tpu/collective_matmul.py) is a hand-written JAX communication schedule, but **not a Pallas kernel**; its GEMMs, ordinary projections, normalization and KV indexing remain JAX/XLA operations.

### Summary table
| repo | use | framework | number of confirmed TPU kernels | most important kernels |
|---|---|---|---:|---|
| vllm-project/tpu-inference | Inference | JAX; PyTorch via Torchax | 8 | RPA v3, MLA v2, quantized matmul, fused MoE |
| sgl-project/sglang-jax | Inference | JAX | 8 | RPA v3, MLA v2, quantized matmul, fused MoE, KV update |
| AI-Hypercomputer/JetStream | Inference; primary engine calls MaxText | JAX | 2 | Paged attention, chunked-prefill attention |

---

<!-- slice: uc_inf_torch -->
The tables below list **confirmed examples, not exhaustive kernel inventories**. Each listed implementation was fetched and checked for `pallas_call`, Pallas primitives, or Mosaic kernel construction.

### vllm-project/vllm-torchtpu

- **Link**: https://github.com/vllm-project/vllm-torchtpu. **Use**: PyTorch-native TPU inference/serving. TPU v7x is recommended and CI-tested; v6e is supported, while v5e/v5p are experimental.
- **What it is**: An out-of-tree vLLM platform plugin using PyTorch, TorchTPU, JAX/Pallas, and `torch.compile(backend="tpu")`; Apache-2.0.
- **How kernels are used**: Standard vLLM PyTorch model definitions run through the normal scheduler and model runner. Attention, expert-parallel MoE, and quantized linear operations call JAX functions inside the compiled graph. [`jax_op`](https://github.com/vllm-project/vllm-torchtpu/blob/main/src/vllm_torchtpu/layers/adapter/fused_moe_ep.py) registers these functions as Torch custom operators.

| kernel | file link | what it computes | forward / backward | notes |
|---|---|---|---|---|
| Flash Attention | [kernel.py](https://github.com/vllm-project/vllm-torchtpu/blob/main/src/vllm_torchtpu/kernels/flash_attention/kernel.py) | Tiled scaled dot-product attention with causal/segment masking | Forward; reference/custom-VJP support is separate | Tunable block sizes and VMEM estimation; [VMEM tests](https://github.com/vllm-project/vllm-torchtpu/blob/main/tests/kernels/test_flash_attention_vmem.py) |
| Ragged Paged Attention v3 | [kernel.py](https://github.com/vllm-project/vllm-torchtpu/blob/main/src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py) | Attention over variable-length sequences stored in paged KV cache | Forward | Includes reference implementation, shape validation, packing, tiling, and cache-layout handling |
| Fused expert-parallel MoE v2 | [kernel.py](https://github.com/vllm-project/vllm-torchtpu/blob/main/src/vllm_torchtpu/kernels/fused_moe/v2/kernel.py) | Routed expert FFN, activations, quantization, and cross-device expert exchange | Forward | BF16, FP8, and INT8 paths; adjacent [kernel tests](https://github.com/vllm-project/vllm-torchtpu/blob/main/tests/kernels/fused_moe/test_fused_ep_moe_v2.py) |
| Quantized matmul | [kernel.py](https://github.com/vllm-project/vllm-torchtpu/blob/main/src/vllm_torchtpu/kernels/quantized_matmul/kernel.py) | Activation/weight quantized matrix multiplication with scales | Forward | BF16/FP32 inputs, INT8/FP8 quantization; extensive [shape and dtype tests](https://github.com/vllm-project/vllm-torchtpu/blob/main/tests/kernels/test_quantized_matmul_kernel.py) |

- **Everything else is plain XLA?** No: the repository also contains MLA, Gated DeltaNet, Kimi Delta Attention, collectives, and other Pallas kernels. Ordinary model operations not replaced by adapters remain standard PyTorch lowered through XLA.

### sgl-project/sglang-torchtpu

- **Link**: https://github.com/sgl-project/sglang-torchtpu. **Use**: PyTorch-native LLM and vision-language-model inference on TPU7x/Ironwood.
- **What it is**: SGLang’s TorchTPU backend, combining the SGLang serving engine, PyTorch compilation, and JAX/Pallas kernels; Apache-2.0.
- **How kernels are used**: TPU attention backends and MoE layers invoke Pallas implementations through `torch_tpu._internal.pallas.jax_op`; see the [attention registration wrapper](https://github.com/sgl-project/sglang-torchtpu/blob/main/sglang_tpu/attention_pallas.py). The [JAX-op adapter](https://github.com/sgl-project/sglang-torchtpu/blob/main/sglang_tpu/pallas_jax_op.py) also supports CPU-only StableHLO export and custom-kernel registration.
- **Shape configuration**: [`bucketer.py`](https://github.com/sgl-project/sglang-torchtpu/blob/main/sglang_tpu/compilation/bucketer.py) maps runtime dimensions to sorted discrete or power-of-two buckets. [`spec_op_precompile.py`](https://github.com/sgl-project/sglang-torchtpu/blob/main/sglang_tpu/spec_op_precompile.py) warms speculative-decoding helpers for every physical batch bucket, using shapes `(physical_batch_size, physical_batch_size × num_verify_tokens)`.

| kernel | file link | what it computes | forward / backward | notes |
|---|---|---|---|---|
| Ragged Paged Attention v3 | [ragged_paged_attention_v3.py](https://github.com/sgl-project/sglang-torchtpu/blob/main/sglang_tpu/attention/pallas/ragged_paged_attention_v3.py) | Decode, prefill, and mixed ragged attention over paged KV | Forward | Three separate `pallas_call` paths; fused KV-cache update support; [unit tests](https://github.com/sgl-project/sglang-torchtpu/blob/main/test/registered/tpu/unit/test_ragged_paged_attention_v3.py) |
| Sparse MLA attention | [kernel.py](https://github.com/sgl-project/sglang-torchtpu/blob/main/sglang_tpu/attention/pallas/mla_sparse/kernel.py) | Sparse Multi-head Latent Attention plus page-ID gathering | Forward | Multiple Pallas gather/attention calls; extensive adjacent MLA sparse tests |
| Grouped MoE matmul v2 | [gmm_v2.py](https://github.com/sgl-project/sglang-torchtpu/blob/main/sglang_tpu/moe/pallas/gmm_v2.py) | Grouped expert matmul with optional fused SiLU/GELU-style activation and scaling | Forward | Tiling, metadata, quantized-scale, and activation paths; [kernel tests](https://github.com/sgl-project/sglang-torchtpu/blob/main/test/registered/tpu/unit/test_gmm_v2_kernel.py) and [benchmark](https://github.com/sgl-project/sglang-torchtpu/blob/main/benchmark/kernels/pallas_fused_moe/bench_gmm_v2_tiles.py) |

- **Everything else is plain XLA?** No: additional Pallas implementations cover dense/banded attention, GDN/KDA, distributed TopK, sparse-core gathers, and model-specific megakernels. Unspecialized PyTorch operations still use TorchTPU/XLA compilation.

### google-pytorch/torch_tpu

- **Link**: https://github.com/google-pytorch/torch_tpu. **Use**: General PyTorch TPU backend for inference and distributed training, plus custom-kernel infrastructure.
- **What it is**: PyTorch backend providing ATen implementations, XLA compilation, Pallas interoperability, and precompiled Mosaic kernels; Apache-2.0.
- **How kernels are used**: [`docs/custom_kernels.md`](https://github.com/google-pytorch/torch_tpu/blob/main/docs/custom_kernels.md) documents three routes: production Tokamax kernels, production bespoke Pallas through `torch.tpu.pallas.jax_op`, and experimental Helion. A kernel body is wrapped with `pl.pallas_call`, then registered as a named PyTorch operator with `jax_op`.

| kernel | file link | what it computes | forward / backward | notes |
|---|---|---|---|---|
| `add_vectors` | [pallas_test.py](https://github.com/google-pytorch/torch_tpu/blob/main/tests/pallas/pallas_test.py) | Elementwise vector addition | Forward | Float32 test vectors; canonical `pallas_call` + decorator registration |
| `add_vectors_backward` | [pallas_test.py](https://github.com/google-pytorch/torch_tpu/blob/main/tests/pallas/pallas_test.py) | Splits incoming gradient into two input gradients | Backward | Explicit custom-backward registration test |
| `add_subtract_vectors` | [pallas_test.py](https://github.com/google-pytorch/torch_tpu/blob/main/tests/pallas/pallas_test.py) | Produces sum and difference outputs | Forward | Demonstrates multiple Pallas outputs |
| `subtract_vectors` | [pallas_test.py](https://github.com/google-pytorch/torch_tpu/blob/main/tests/pallas/pallas_test.py) | Elementwise subtraction | Forward | Standalone registered Pallas operator |
| Nonzero indices | [nonzero_indices.cc](https://github.com/google-pytorch/torch_tpu/blob/main/csrc/experimental/precompiled_kernels/nonzero_indices.cc) | Stream-compacts coordinates of nonzero elements | Forward | Hand-written C++/Mosaic; F32 rank 1–8 inputs, 1024-element tiles, S64 coordinates |
| Stable bitonic sort | [sort.cc](https://github.com/google-pytorch/torch_tpu/blob/main/csrc/experimental/precompiled_kernels/sort/sort.cc) | Stable 1024-element key/payload bitonic sort | Forward | Hand-written C++/Mosaic; S32 keys/S64 payload, `(8,128)` tiles; adjacent `sort_test.cc` |

- **Everything else is plain XLA?** Largely yes for standard ATen operations: the documentation explicitly presents custom kernels as optional acceleration for model-specific operations. Standard scaled-dot-product attention, for example, has native compiler support rather than requiring a user Pallas kernel.

### Summary table

| repo | use | framework | number of confirmed TPU kernels | most important kernels |
|---|---|---|---:|---|
| vllm-project/vllm-torchtpu | Inference | PyTorch + TorchTPU + JAX/Pallas | 4 listed | Ragged Paged Attention, fused EP-MoE, quantized matmul |
| sgl-project/sglang-torchtpu | Inference | PyTorch + TorchTPU + JAX/Pallas | 3 listed | Ragged Paged Attention, sparse MLA, grouped MoE matmul |
| google-pytorch/torch_tpu | Backend; inference/training | PyTorch + XLA + Pallas/Mosaic | 6 listed | `jax_op` integration, nonzero compaction, stable bitonic sort |

---

<!-- slice: uc_train -->
# TPU training repositories: verified kernel survey

Sources were fetched from each repository’s current `main` branch. “Custom” means a hand-written Pallas implementation in the repository; “imported” means a third-party kernel called by the repository. GitHub `main` is mutable, so these links identify files, not immutable revisions.

## 1. [AI-Hypercomputer/MaxText](https://github.com/AI-Hypercomputer/maxtext)

**Use:** Large-scale LLM pre-training and post-training in JAX/Flax for TPUs and GPUs.
**License:** [Apache-2.0](https://github.com/AI-Hypercomputer/maxtext/blob/main/LICENSE).

**Configuration and call sites:** [`base.yml`](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/configs/base.yml) exposes `attention: autoselected|dot_product|flash|splash|tokamax_flash|tokamax_ring|ring|jax_flash|jax_flash_fa2|cudnn_flash_te|cudnn_flash_jax|paged`. [`AttentionOp`](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/layers/attention_op.py) dispatches these choices and supports Ulysses/context parallelism. For MoE, [`moe.py`](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/layers/moe.py) uses Megablox when `megablox=True`; grouped matmul is selected through `use_gmm_v2`/`use_tgmm_v2`.

| Kernel | Computes | Backward | Dtypes / accumulation | Tests |
|---|---|---|---|---|
| [JAX Splash Attention](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/kernels/attention/splash_attention_kernel.py) | **Imported** tiled QKᵀ, online softmax, PV attention | JAX custom VJP, fused dQ/dK/dV | bf16/fp32 inputs; fp32 attention accumulation | [attention tests](https://github.com/AI-Hypercomputer/maxtext/blob/main/tests/unit/attention_test.py) |
| [Vendored Tokamax Splash](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/kernels/tokamax_splash_attention/splash_attention_kernel.py) | Pallas dense/sparse masked attention; ring variants | Fused custom backward | bf16/fp32; fp32 logits/statistics | [mask tests](https://github.com/AI-Hypercomputer/maxtext/blob/main/tests/unit/tokamax_splash_attention_mask_test.py) |
| [Megablox `gmm_v2`](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/kernels/megablox/pallas_mosaic_tpu_v2_gmm_kernel.py) | Grouped matmul for routed experts | Automatic differentiation through wrapper | bf16/fp16/fp32; int8/fp8 quantization paths; fp32 accumulation | [GMM tests](https://github.com/AI-Hypercomputer/maxtext/blob/main/tests/unit/megablox_gmm_3d_test.py) |
| [Megablox `tgmm_v2`](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/kernels/megablox/pallas_mosaic_tpu_v2_tgmm_kernel.py) | Transposed grouped matmul used in expert gradients | Gradient-producing grouped operation | Same broad dtype/quantization support; fp32 accumulation | Covered by MoE/GMM tests above |

Additional custom TPU code includes [ragged attention](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/kernels/ragged_attention.py), [fused QKV projection](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/kernels/fused_qkv.py), and [ragged gather/reduce](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/kernels/ragged_gather_reduce.py).

**Left to XLA:** Ordinary dense projections, embeddings, normalization, optimizer updates, collectives, and standard `dot_product` attention. **No custom cross-entropy kernel was confirmed:** [`train.py`](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/trainers/pre_train/train.py) calls `max_utils.cross_entropy_with_logits`, an XLA-composed loss.

## 2. [AI-Hypercomputer/tpu-recipes — Ironwood](https://github.com/AI-Hypercomputer/tpu-recipes/tree/main/training/ironwood)

**Use:** Reproducible training launch/configuration recipes for Ironwood TPU; workloads primarily invoke MaxText, MaxDiffusion, or TorchTitan.
**License:** [Apache-2.0](https://github.com/AI-Hypercomputer/tpu-recipes/blob/main/LICENSE).

The [Ironwood README](https://github.com/AI-Hypercomputer/tpu-recipes/blob/main/training/ironwood/README.md) lists these configurations:

| Models | Confirmed configurations |
|---|---|
| DeepSeek-V3 | 128 chips, GBS 2048; 256 chips, GBS 4096; sequence 4096; bf16 and `fp8_full` |
| Gemma 4 | 2B/4B: 64 chips, GBS 256, sequence 8192, bf16; 26B: 64/2048 and 256/8192, sequence 4096; 31B: 64/512, sequence 8192 |
| GPT-OSS-120B | 64/1280 and 256/5120, sequence 8192, bf16 |
| Llama 3.1 | 405B: 256/1536, sequence 8192, bf16 and FP8; 70B: 64/256 and 256/1024 at sequence 8192, plus 256/64 at sequence 131072, bf16 and FP8 |
| Qwen3-235B-A22B | 256/8192, sequence 4096, bf16 and FP8 |
| Wan | Wan2.1-14B: 64/32; Wan2.2-T2V-14B: 32/16; sequence 75600, bf16 |

The tree additionally contains [Llama-3.1-8B 128K MaxText recipes](https://github.com/AI-Hypercomputer/tpu-recipes/tree/main/training/ironwood/llama3.1-8b-long-context) and [TorchTitan recipes](https://github.com/AI-Hypercomputer/tpu-recipes/tree/main/training/ironwood/torchtitan) for DeepSeek-V3-671B, GPT-OSS-120B, Llama-3.1-405B, Qwen3-235B-A22B, and Qwen3.5-27B/35B/397B.

**Kernels:** **Zero repository-owned kernels found.** These are manifests/configuration layers; kernels come from the selected training framework. Matmul, attention, loss, normalization, and optimizer implementation therefore remain framework/Pallas/XLA responsibilities.

## 3. [google-pytorch/torchtitan](https://github.com/google-pytorch/torchtitan)

This is the Google PyTorch TPU fork named by the Ironwood documentation.
**Use:** PyTorch LLM pre-training; TPU integration uses **TorchTPU**, with JAX/Pallas bridged through `custom_jax_kernel`.
**License:** [BSD-3-Clause](https://github.com/google-pytorch/torchtitan/blob/main/LICENSE).

| Kernel | Computes | Backward | Dtypes / accumulation | Tests |
|---|---|---|---|---|
| [SBD Splash Attention](https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/tpu/kernels/splash_attention/kernel.py), [PyTorch wrapper](https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/tpu/kernels/splash_attention/torchtitan_splash_attention.py) | Custom blocked attention, including context-parallel support | Pallas backward | Primarily bf16; fp32 accumulators | [tests](https://github.com/google-pytorch/torchtitan/tree/main/torchtitan/experiments/tpu/kernels/tests) |
| [Grouped matmul](https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/tpu/kernels/gmm.py) | Routed-expert grouped GEMM | Grouped backward | bf16 path; fp32 accumulation | [`test_gmm.py`](https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/tpu/kernels/tests/test_gmm.py) |
| [FP8 expert matmul](https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/tpu/kernels/fp8_ops.py) | FP8 routed-expert GEMM | Supported by FP8 expert path | FP8 inputs/scaling, higher-precision accumulation | GMM/FP8 tests |
| [Linear-softmax-cross-entropy soft-cap kernel](https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/tpu/kernels/linear_softmax_ce_softcap_kernel.py) | Fuses LM-head projection, tiled softmax, CE, optional logit soft-capping; avoids full logits | Dedicated Pallas backward | bf16 inputs, fp32 loss/LSE/accumulation | [soft-cap](https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/tpu/kernels/tests/test_linear_softmax_ce_softcap.py), [CE](https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/tpu/kernels/tests/test_linear_softmax_cross_entropy_loss.py) |

The [loss wrapper](https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/tpu/kernels/linear_softmax_cross_entropy_loss.py) imports **Tokamax** for the identity/no-soft-cap case. Other custom kernels include RMSNorm, MoE routing/ragged gather, causal convolution, and Mamba2/Mamba3 state-space kernels.

**Left to XLA:** Standard PyTorch dense GEMMs, ordinary normalization/losses, optimizer operations, and communication unless replaced by these explicit paths.

## 4. [AI-Hypercomputer/MaxDiffusion](https://github.com/AI-Hypercomputer/maxdiffusion)

**Use:** JAX/Flax latent-diffusion and video-model training/inference, including SDXL, Flux, and Wan.
**License:** [Apache-2.0](https://github.com/AI-Hypercomputer/maxdiffusion/blob/main/LICENSE).
**Yes—custom TPU kernels are present.**

| Kernel | Computes | Backward | Dtypes / accumulation | Tests |
|---|---|---|---|---|
| [Custom Splash/SVG attention](https://github.com/AI-Hypercomputer/maxdiffusion/blob/main/src/maxdiffusion/kernels/custom_splash_attention.py) | Dense/custom-masked, Ulysses and ring attention; fused bias/dropout variants | Fused or separate custom-VJP dQ/dK/dV | bf16/fp32; fp32 QK, softmax state, gradients | [backward tests](https://github.com/AI-Hypercomputer/maxdiffusion/blob/main/src/maxdiffusion/tests/custom_splash_backward_test.py) |
| [Vendored Tokamax Splash](https://github.com/AI-Hypercomputer/maxdiffusion/blob/main/src/maxdiffusion/kernels/splash_attention/splash_attention_kernel.py) and [ring](https://github.com/AI-Hypercomputer/maxdiffusion/blob/main/src/maxdiffusion/kernels/splash_attention/ring_attention_kernel.py) | `tokamax_flash` / `tokamax_ring` attention | Custom VJP | bf16/fp32; fp32 accumulation | [attention tests](https://github.com/AI-Hypercomputer/maxdiffusion/blob/main/src/maxdiffusion/tests/attention_test.py) |
| [Fused RMSNorm + RoPE](https://github.com/AI-Hypercomputer/maxdiffusion/blob/main/src/maxdiffusion/kernels/fused_rmsnorm_rope_pallas.py) | RMS normalization and rotary embedding in one producer | Explicit custom VJP fallback around Pallas | bf16 outputs; fp32 norm/RoPE options | [tests](https://github.com/AI-Hypercomputer/maxdiffusion/blob/main/src/maxdiffusion/tests/fused_rmsnorm_rope_pallas_test.py) |

[`attention_flax.py`](https://github.com/AI-Hypercomputer/maxdiffusion/blob/main/src/maxdiffusion/models/attention_flax.py) dispatches `dot_product`, `flash`, `tokamax_flash`, `tokamax_ring`, custom Ulysses/ring variants, and GPU cuDNN paths. JAX Splash is **imported**, while custom Splash/SVG and RMSNorm+RoPE are repository-owned.

**Left to XLA:** `dot_product` attention, convolutions, ordinary projections, VAE operations, diffusion losses, optimizers, and most normalization/elementwise operations.

## Summary

| Repository | Training framework | Custom TPU kernels | Imported kernels | Kernel-free configuration layer |
|---|---|---|---|---|
| MaxText | JAX/Flax | Tokamax copy, Megablox, ragged/fused operations | JAX Splash | No |
| Ironwood tpu-recipes | MaxText / MaxDiffusion / TorchTitan configs | None | Via selected framework | **Yes** |
| TorchTitan TPU fork | PyTorch + TorchTPU + JAX/Pallas | Attention, grouped/FP8 GEMM, fused CE, Mamba and others | Tokamax CE | No |
| MaxDiffusion | JAX/Flax | Custom Splash/SVG/ring, RMSNorm+RoPE | JAX Splash | No |

---

<!-- slice: uc_kernels -->
### openxla/tokamax
- **Link**: https://github.com/openxla/tokamax · [supported operators](https://openxla.org/tokamax/supported_ops). **Use**: inference/training kernel library; individual implementations require TPU v5–v8 or SparseCore as noted below.
- **What it is**: Apache-2.0 JAX/Pallas accelerator-kernel library, with native PyTorch TPU APIs for many operators.
- **How kernels are used**: selectable backends implement attention, KV-cache processing, linear attention, MoE routing/dispatch/expert computation, output projection, and fused loss.

“Backward” below means a documented/custom VJP implementation. Each linked implementation was fetched and checked for Pallas/TPU code.

| Operator | Hardware | Backward | TPU implementation, computation, notes |
|---|---|---:|---|
| splash_attention | TPU | Yes | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/splash_attention/pallas_mosaic_tpu.py): block-sparse Flash Attention; v5+ |
| batched_rpa | TPU | No | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/batched_rpa/pallas_mosaic_tpu.py): batched ragged paged attention over KV cache; v5+ |
| causal_conv1d_gated_delta_rule | TPU | No | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/causal_conv1d_gated_delta_rule/pallas_mosaic_tpu.py): causal convolution plus GDN/KDA state update; v6+ |
| deepseek_rope | TPU | No | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/deepseek_rope/pallas_mosaic_tpu.py): interleaved RoPE, optional RMSNorm/quantization; v7+ |
| proj_and_save_state | TPU | No | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/proj_and_save_state/pallas_mosaic_tpu.py): KV/score projection and paged-cache write; v6+ |
| dsv4_compressor | TPU | No | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/dsv4_compressor/pallas_mosaic_tpu.py): cached-state window compression; v7+ |
| lightning_indexer | TPU | No | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/lightning_indexer/pallas_mosaic_tpu.py): paged-KV relevance scores and top-k selection; v7+ |
| topk | TPU | No | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/topk/pallas_mosaic_tpu.py): variable-length row top-k on SparseCore; v7+ |
| csa_gather | TPU | No | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/csa_gather/pallas_mosaic_tpu.py): SparseCore gather/repack of compressed KV entries |
| sparse_mla | TPU | No | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/sparse_mla/pallas_mosaic_tpu.py): SparseMLA over selected compressed KV; v7 SparseCore or v8+ |
| masked_dense_mla | TPU | No | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/masked_dense_mla/pallas_mosaic_tpu.py): top-k-masked dense MLA; v7+ SparseCore |
| mla_swa | TPU | No | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/mla_swa/pallas_mosaic_tpu.py): paged-KV MLA sliding-window attention; v7+ |
| grouped_lowrank_proj | TPU | No | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/grouped_lowrank_proj/pallas_mosaic_tpu.py): inverse RoPE, quantization, grouped low-rank projection; v7+ |
| attention | GPU, TPU | Yes | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/attention/pallas_mosaic_tpu.py): scaled dot-product/Flash Attention; v5+ |
| kda | TPU | Yes | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/kda/pallas_mosaic_tpu.py): Kimi Delta Attention state updates; v6+ |
| flex_attention | GPU | Yes | No TPU implementation; [GPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/flex_attention/pallas_mosaic_gpu.py) |
| mla | TPU | No | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/mla/pallas_mosaic_tpu.py): compressed-latent-KV MLA; v7+ |
| moba | TPU | Yes | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/moba/pallas_mosaic_tpu.py): block-mean routed sparse causal attention; v5+ |
| nsa | TPU | Yes | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/nsa/pallas_mosaic_tpu.py): compressed/selected/sliding-window sparse attention; v5+ |
| gdn2 | TPU | Yes | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/gdn2/pallas_mosaic_tpu.py): chunkwise gated delta-rule attention; v5+ |
| rwkv7 | TPU | Yes | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/rwkv7/pallas_mosaic_tpu.py): diagonal-plus-low-rank linear-attention recurrence; v5+ |
| raven | TPU | Yes | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/raven/pallas_mosaic_tpu.py): bounded-slot gated linear attention; v5+ |
| ragged_dot | GPU, TPU | Yes | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/ragged_dot/pallas_mosaic_tpu.py): grouped expert matmul; v5+ |
| ragged_gather | TPU | No | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/ragged_gather/pallas_mosaic_tpu.py): MoE token dispatch/permutation; v5+ |
| ragged_gather_reduce | TPU | No | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/ragged_gather_reduce/pallas_mosaic_tpu.py): weighted expert-output gather/reduction; SparseCore path |
| router_topk | TPU | No | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/router_topk/pallas_mosaic_tpu.py): per-token expert selection; v6+ |
| fused_moe | TPU | No | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/fused_moe/pallas_mosaic_tpu.py): routing, dispatch, experts, activation, collectives; v5+ |
| fused_moe_rs | TPU | No | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/fused_moe_rs/gmm_fused_rs_nodedup.py): grouped matmul fused with reduce-scatter; includes FP8 `float8_e4m3fn` |
| routing_moe | TPU | No | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/routing_moe/gmm/kernel.py): pipelined gather/scatter and expert matmul |
| linear_softmax_xent_loss | TPU | Yes | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/linear_softmax_cross_entropy_loss/pallas_mosaic_tpu.py): vocabulary projection plus softmax cross-entropy without materializing logits; v5+ |
| mhc | TPU | No | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/mhc/pallas_mosaic_tpu.py): hyper-connection pre/post/fused mixing; v5+ |
| gated_linear_unit | GPU | Yes | No TPU implementation; [GPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/gated_linear_unit/pallas_mosaic_gpu.py) |
| normalization | GPU | Yes | No TPU implementation; [GPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/normalization/pallas_mosaic_gpu.py) |
| triangle_multiplication | GPU, TPU | Yes | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/triangle_multiplication/pallas_mosaic_tpu.py): AlphaFold-style triangle multiplicative update |
| fused_fp8_matmul | TPU | Yes | [TPU](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/fused_fp8_matmul/pallas_mosaic_tpu.py): FP8 matmul with dynamic activation quantization and weight scaling |

Almost every direct implementation has adjacent `pallas_mosaic_tpu_test.py`; kernel-heavy operators also have kernel tests. [Benchmarks](https://github.com/openxla/tokamax/tree/main/tokamax/benchmarks) cover attention, KDA, indexer, MLA/SparseMLA, ragged dot, loss, and triangle multiplication. [Autotuning](https://github.com/openxla/tokamax/tree/main/tokamax/_src/autotuning) and checked-in TPU v5/v5e/v6e configurations accompany them.

- **Everything else is plain XLA?** Yes: surrounding embeddings, ordinary activations, normalization, loss reduction, and model plumbing are not all custom kernels; GPU-only normalization/GLU have no TPU Pallas implementation.

### jax-ml/jax
- **Link**: https://github.com/jax-ml/jax · [TPU ops directory](https://github.com/jax-ml/jax/tree/main/jax/experimental/pallas/ops/tpu). **Use**: Apache-2.0 JAX/Pallas kernel library and reference implementations for TPU inference/training.
- **How kernels are used**: applications call these experimental operators directly for attention, KV-cache decoding, grouped matmul, collectives, and random-number generation.

| Kernel | File | Computation | Forward / backward | Notes |
|---|---|---|---|---|
| Splash Attention | [kernel](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py) | Block-sparse masked attention | Both; separate dQ and dKV calls | FP32 accumulators; mask preprocessing in adjacent files |
| Flash Attention | [kernel](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/flash_attention.py) | Dense multi-head Flash Attention | Both; forward, dQ, dKV | Custom VJP; FP32 accumulators |
| Paged attention | [kernel](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/paged_attention/paged_attention_kernel.py) | Decode attention over paged KV cache | Forward only | Asynchronous page copies; quantization utilities adjacent |
| Ragged paged attention | [kernel](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py) | Packed variable-length paged attention | Forward only | Tuned block sizes in adjacent file |
| MegaBlocks GMM/TGMM | [kernels](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/megablox/gmm.py), [VJP](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/megablox/ops.py) | Grouped and transposed grouped matmul | Both | MoE expert computation |
| Matmul | [kernel](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/matmul.py) | Tiled matrix multiplication | Forward kernel only | Configurable accumulator dtype |
| All-gather | [kernel](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/all_gather.py) | Neighbor-exchange collective all-gather | Forward only | Remote DMA/semaphores |
| Philox | [kernel](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/random/philox.py) | Counter-based Philox random bits | Forward only | 32-bit arithmetic |
| Threefry | [kernel](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/random/threefry.py) | Counter-based Threefry random bits | Forward only | 32-bit arithmetic |
| Example double | [kernel](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/example_kernel.py) | Elementwise `2*x` | Forward only | Minimal `pallas_call` test example |

- **Everything else is plain XLA?** Yes: mask construction, metadata setup, reference implementations, and surrounding elementwise/reduction work use ordinary JAX/XLA; only the listed hot regions enter `pallas_call`.

### Summary table

| Repo | Use | Framework | Confirmed TPU kernels/operators | Most important |
|---|---|---|---:|---|
| openxla/tokamax | Inference, training, kernel library | JAX/Pallas; PyTorch TPU API | 32 supported TPU operators | Splash/paged/sparse attention, KDA, MoE, fused loss |
| jax-ml/jax | Kernel/reference library | JAX/Pallas | 10 kernel groups | Splash/Flash/paged attention, MegaBlocks GMM |

---

# Part 5: new task candidates, second round (2026-11-21)

Four pi (Kimi) readers looked for kernels not covered by the nine existing tasks: our serving stack
(local `sglang-torchtpu` at 9836f74c7a), our RL training stack (`miles` true-on-policy, `torch_tpu`), the
Tokamax and JAX Pallas libraries, and `tpu-inference` / MaxText / Tunix. They proposed 39 candidates;
the raw reports follow this summary. Numbers marked "verified" were re-read by Claude at the cited
source lines. The ranking is Claude's opinion.

## Shortlist (Claude's ranking)

| # | Proposed task | Real use (our stack first) | Evidence of headroom | Gap it fills | Reference |
|---|---|---|---|---|---|
| 1 | `moe_router_topk_decode`: sigmoid + bias top-16 of 896, small batch | Kimi-K3 serving (`sglang_tpu/kernels/router_topk.py`); also tpu-inference, Tokamax | XLA costs about 7 µs per MoE layer at batch 1 (verified, `hooks/moe_topk.py:6`); no Pallas timing | Decode, routing | Easy; lowest-index ties |
| 2 | `ragged_gather_reduce`: SparseCore MoE combine | Tokamax, tpu-inference MoE combine; Qwen3.5-397B shapes in upstream tests | Upstream falls back to XLA below 64 MiB, so a crossover exists; no measured speedup | SparseCore | Easy; must exceed the fallback size |
| 3 | `gdn_kda_decode_conv_state`: causal conv + gated-delta state update, ragged decode | Qwen3.5 and Kimi-K3 serving (ours, tpu-inference, Tokamax) | No timing found | Decode, in-place recurrent state | Hard; float64 token recurrences exist in three repos |
| 4 | `token_logprob_fwd_bwd`: target log-prob (+ entropy) from `[T, V]` logits, with a batch-invariant variant | Our RL trainer (`row_log_prob.py`) and true-on-policy scoring; Tunix zero-mismatch kernels | Avoids an FP32 softmax worth 8 GB at 8192 rows x 248K vocab (verified); no timing | RL training, determinism | Easy to medium |
| 5 | `grouped_matmul_bwd`: MoE expert activation and weight gradients | MoE training; Tokamax benchmarks DeepSeek-V3 shapes | No timing | Backward of an existing forward task | Easy; needs skewed and empty groups |
| 6 | `fp8_decode_gemv`: BF16 x FP8 weight, per-channel scale, at most 32 rows | Kimi-K3 serving projections | 12.3 to 3.6 µs and 12.6 to 10.7 µs in the full model (verified, `static_fp8_gemv.py:8-12`) | Quantization, decode | Easy to medium |
| 7 | `dsa_select_bits`: top-k positions to per-query bitmaps on SparseCore | Kimi-K3.1 plain-DSA sparse MLA | About 10 ms with XLA scatter versus about 50 µs Pallas for 1024 x 2048 (verified, `dsa_select_bits.py:17-18`) | SparseCore scatter, exact integer output | Easy |
| 8 | `qwen35_gated_delta_fwd_bwd`: chunked gated-delta training forward + VJP | Our Qwen3.5 RL training (`miles/kernels/tpu/gated_delta_rule.py`), today plain Torch with no kernel | No timing; complexity warnings in source | Training, recurrent | Medium to hard; CPU comparisons exist |
| 9 | `tp_logits_allgather`: one-shot all-gather of a decode token's logits | Kimi-K3 serving | 14.3 µs XLA versus 9.9 µs one-shot at TP8 (verified, `logits_gather.py:24-28`) | In-program collectives | Easy math, multi-device harness |

Also worth keeping (later): DSA index-key store (byte-exact paged FP8 write), packed-segment splash
attention backward (our training path, but close to `flash_attention_bwd`), all-gather matmul
(collective matmul, eight devices), SparseCore top-k (v7 only), FSDP `_chunk_cat` copy-in (its known win
is about 100 s of compile time, invisible until the harness reports compile time).

Not recommended now: triangle multiplication, RWKV-7, MoBA, NSA, mHC, DeepSeek-V4 compressor and
MaxText ragged sort (no call site in our stack, or hard references with no headroom evidence);
blockwise quantized matmul (tpu-inference disables it for NaN issues, verified `linear.py:216-221`).

## What this round showed

- **Our own repos hold the best evidence.** Every verified speedup came from comments in
  `sglang-torchtpu`; upstream repos had tests and benchmark scripts but no recorded results.
- **Most evidence is not "kernel versus plain XLA on the same shape".** It is full-model timing, or one
  kernel against another (Tunix's padded matmul: 98.1 to 37.7 µs between tile choices), so every
  candidate still needs its own baseline measurement before admission.
- **A new axis: batch invariance.** Our true-on-policy kernels and Tunix's zero-mismatch kernels require
  results that are bitwise identical across batch sizes. That is a contract no GPU benchmark scores;
  it could be an optional variant on any task.
- **Still uncovered:** sampling (top-p, penalties) had no TPU kernel with evidence, and the TorchTitan
  TPU fork (Mamba2/3, FP8 expert matmul) was not read this round: the saved tree was missing.
- The Tokamax reader linked files on `main`, not the pinned commit `9f1e8fb`.

---

<!-- slice: nt_sglang -->
## Ranked candidates

**Ranking rationale (opinion):** decode critical-path impact, measured headroom, independence from existing tasks, and feasibility of a float64-reference harness. `FAILED` means the information was not found in the inspected tree.

### 1. DSA selection-to-bitmap construction

- **Computation/shapes:** Convert `-1`-padded `i32[T, topk]` selections into per-query KV bitmaps. The reported workload is `1024×2048`; duplicate selections require OR-equivalent updates. dsa_select_bits.py:3 (`sglang-torchtpu-top/sglang_tpu/attention/pallas/dsa_select_bits.py:3`)
- **Model/site/tests:** Consumed by plain-DSA query-blocked sparse MLA; the test compares `select_bits` exactly with `select_bits_reference`. mla_sparse_qblock_tokens.py:3 (`sglang-torchtpu-top/sglang_tpu/attention/pallas/mla_sparse_qblock_tokens.py:3`) test_mla_sparse_qblock_tokens.py:107 (`sglang-torchtpu-top/test/registered/tpu/unit/test_mla_sparse_qblock_tokens.py:107`)
- **Headroom/mechanism:** Approximately **10 ms XLA scatter → 50 µs Pallas** on TPU7x. SparseCore uses 16 lanes, four-row pipelines, and atomic `addupdate_scatter`. dsa_select_bits.py:8 (`sglang-torchtpu-top/sglang_tpu/attention/pallas/dsa_select_bits.py:8`)
- **Oracle/risk:** **Easy** exact integer reference `(opinion)`. Risk: current consumer is prefill, and the measurement is isolated rather than end-to-end.

### 2. Static-scale FP8 decode GEMV

- **Computation/shapes:** BF16 `[M,K]` activations × FP8-E4M3 `[K,N]` weights, FP32 accumulation and per-channel scale, BF16 output; at most 32 padded rows. Tested Kimi shapes include `(K,N)=(7168,1536),(7168,3968),(3584,7168)`, with `M=1,4,16`. static_fp8_gemv.py:20 (`sglang-torchtpu-top/sglang_tpu/kernels/static_fp8_gemv.py:20`) test_static_fp8_gemv_pallas.py:60 (`sglang-torchtpu-top/test/registered/tpu/unit/test_static_fp8_gemv_pallas.py:60`)
- **Model/site/tests:** Kimi-K3 RMSNorm-fed KDA-QKVG, MoE-front, and latent-up projections; bound after model loading. `mla_qkv_a` remains unvalidated and should be excluded. static_fp8.py:15 (`sglang-torchtpu-top/sglang_tpu/kimi_k3/static_fp8.py:15`) tpu_platform.py:1622 (`sglang-torchtpu-top/sglang_tpu/tpu_platform.py:1622`)
- **Headroom/mechanism:** Full-model measurements include KDA-QKVG **12.3→3.6 µs** and MoE-front **12.6→10.7 µs**; uses static activation quantization and K-blocked FP8 dots. static_fp8_gemv.py:29 (`sglang-torchtpu-top/sglang_tpu/kernels/static_fp8_gemv.py:29`)
- **Oracle/risk:** **Easy–moderate** `(opinion)`: emulate FP8 quantization, then accumulate in float64. Timings are full-model measurements, not isolated kernel speedups.

### 3. DSA decode index-key store

- **Computation/shapes:** Quantize BF16 `[T,128]` keys to UE8M0 FP8 plus scale byte, then read-modify-write paged 256-byte records. Pallas storage is selected for `T≤16`; tests cover page size 128, padding, speculative shared rows, and zero keys. dsa_indexer_tpu.py:379 (`sglang-torchtpu-top/sglang_tpu/dsa_indexer_tpu.py:379`) test_dsa_key_store.py:39 (`sglang-torchtpu-top/test/registered/tpu/unit/test_dsa_key_store.py:39`)
- **Model/site/tests:** Plain-DSA indexer layers under `pallas_tpu_mla_sparse`; upstream test compares every cache byte with the XLA path. attention_pallas_mla_sparse.py:1 (`sglang-torchtpu-top/sglang_tpu/attention_pallas_mla_sparse.py:1`) test_dsa_key_store.py:1 (`sglang-torchtpu-top/test/registered/tpu/unit/test_dsa_key_store.py:1`)
- **Headroom/mechanism:** XLA costs several microseconds per layer; the writer avoids whole-row scatter but retains approximately 1.5–3 µs of scalar-reduction bubbles. Exact net speedup: **FAILED**. dsa_key_store.py:3 (`sglang-torchtpu-top/sglang_tpu/attention/pallas/dsa_key_store.py:3`)
- **Oracle/risk:** **Easy**, byte-exact `(opinion)`. Harness must support aliased mutation; keep it write-only so #4 does not duplicate its timing.

### 4. Stateful DSA indexer: quantize, store, score, causal top-k

- **Computation/shapes:** BF16 Q `[T,32,128]`, K `[T,128]` and head weights; quantize Q/K, update paged FP8 cache, score cached keys, and select causal top-k. Tests use top-256 and speculative-verify fallbacks. dsa_index_topk.py:1 (`sglang-torchtpu-top/sglang_tpu/attention/pallas/dsa_index_topk.py:1`) test_dsa_index_topk.py:26 (`sglang-torchtpu-top/test/registered/tpu/unit/test_dsa_index_topk.py:26`)
- **Model/site/tests:** GLM-5.2 geometry through `pallas_tpu_mla_sparse`; NumPy tests cover scale bytes, cache writes, causality, and scoring. attention_pallas_mla_sparse.py:570 (`sglang-torchtpu-top/sglang_tpu/attention_pallas_mla_sparse.py:570`) test_dsa_index_topk.py:1 (`sglang-torchtpu-top/test/registered/tpu/unit/test_dsa_index_topk.py:1`)
- **Headroom/mechanism:** Sixteen KV pages/block reduced bs1, 8K decode from **73→63 µs** on TPU7x; mixed mode is explicitly untuned for GLM/Kimi. Uses blocked paged scoring and StreamIndex top-k. dsa_index_topk.py:35 (`sglang-torchtpu-top/sglang_tpu/attention/pallas/dsa_index_topk.py:35`)
- **Oracle/risk:** **Moderate–hard** because near-tied BF16 scores preclude exact-ID comparison. Admit only the stateful, variable-top-k variant—not another top-16 `lightning_indexer_fwd`.

### 5. Kimi-K3 attention-residual decode

- **Computation/shapes:** Pending-residual addition, bank scoring/softmax/mixture, and output RMSNorm. Serving caps `T≤16`; tests use `H=7168`, nine banks, and bank storage capped at `16×9×7168`. kimi_attn_residual.py:30 (`sglang-torchtpu-top/sglang_tpu/kimi_attn_residual.py:30`) test_kimi_k3_attn_res_kernel.py:8 (`sglang-torchtpu-top/test/registered/tpu/unit/test_kimi_k3_attn_res_kernel.py:8`)
- **Model/site/tests:** Registered through Kimi-K3’s attention-residual aggregation hook; upstream tests exercise the opt-in Pallas path. attn_residual.py:120 (`sglang-torchtpu-top/sglang_tpu/hooks/attn_residual.py:120`)
- **Headroom/mechanism:** Replaces roughly eight small XLA operations and reportedly beat torch at every measured `T` through 24 on a compiled v7x stack; exact timings: **FAILED**. kimi_attn_residual.py:3 (`sglang-torchtpu-top/sglang_tpu/kimi_attn_residual.py:3`)
- **Oracle/risk:** **Moderate** `(opinion)`: float64 must preserve specified BF16 rounding and operation order. Model-specific and opt-in; exclude two-level-all-reduce fusion.

### 6. One-shot TP logits gather

- **Computation/shapes:** Gather BF16 `[1,V/TP]` shards into `[1,V]` in TP-rank order; shard width must be divisible by 128 and at most 256 KiB. logits_gather.py:70 (`sglang-torchtpu-top/sglang_tpu/kimi_k3/logits_gather.py:70`)
- **Model/site/tests:** Kimi-K3 logits processor, bound after loading. Existing CPU tests cover the all-reduce wrapper; dedicated on-device one-shot test: **FAILED**. tpu_platform.py:1633 (`sglang-torchtpu-top/sglang_tpu/tpu_platform.py:1633`) test_k3_logits_gather_allreduce.py:1 (`sglang-torchtpu-top/test/registered/unit/hardware_backend/tpu/test_k3_logits_gather_allreduce.py:1`)
- **Headroom/mechanism:** XLA costs **14.3 µs at TP8**, versus **9.9 µs** for one-shot in a 13-layer proxy; TP32 XLA costs 47.6 µs, but its one-shot timing is **FAILED**. Every rank remote-DMA-writes every peer using semaphores. logits_gather.py:27 (`sglang-torchtpu-top/sglang_tpu/kimi_k3/logits_gather.py:27`) oneshot_all_gather.py:1 (`sglang-torchtpu-top/sglang_tpu/kernels/oneshot_all_gather.py:1`)
- **Oracle/risk:** **Easy** concatenation reference `(opinion)`, but difficult multi-device harness. Scope strictly to bs1; batched-prefill XLA corruption remains unresolved.

### 7. Dense absorbed latent MLA v2 with cache write

- **Computation/shapes:** Token-major absorbed MLA over ragged paged latent KV, including donated in-kernel cache writes. Kimi tuner shapes use BF16 Q, FP8-E4M3 KV, latent width 512, RoPE width 64, page 128, and four heads/TP32 shard. mla_ragged_paged_attention_v2.py:1 (`sglang-torchtpu-top/sglang_tpu/attention/pallas/mla_ragged_paged_attention_v2.py:1`) tune_mla_fp8_k3_tpu.py:1 (`sglang-torchtpu-top/benchmark/kernels/mla/tune_mla_fp8_k3_tpu.py:1`)
- **Model/site/tests:** `pallas_tpu_mla` supports absorbed MLA; NumPy tests check logical outputs, shuffled pages, cache bytes, segments, and verify fallback. attention_pallas_mla.py:1 (`sglang-torchtpu-top/sglang_tpu/attention_pallas_mla.py:1`) test_mla_rpa_v2_kernel.py:1 (`sglang-torchtpu-top/test/registered/unit/layers/attention/pallas/test_mla_rpa_v2_kernel.py:1`)
- **Headroom/mechanism:** Standalone XLA-versus-Pallas speedup: **FAILED**. Decode/mixed tuning tables cover production-shaped KV lengths and batch sizes. tuned_block_sizes_mla.py:1 (`sglang-torchtpu-top/sglang_tpu/attention/pallas/tuned_block_sizes_mla.py:1`)
- **Oracle/risk:** **Hard**, but an independent NumPy reference exists. Restrict scope to latent MLA and its cache write to avoid duplicating generic RPA or sparse MLA.

### 8. Serving KDA Conv1D + gated-delta recurrence

- **Computation/shapes:** Fused depthwise Conv1D and stateful gated-delta recurrence over ragged decode/verify batches, with aliased convolution and recurrent states. Tests include 16 heads, `d_k=d_v=128`, per-channel KDA gates, and float64 token recurrence. attention_kda_pallas.py:1 (`sglang-torchtpu-top/sglang_tpu/attention_kda_pallas.py:1`) test_gdn_attention_v3_kda.py:197 (`sglang-torchtpu-top/test/registered/tpu/unit/test_gdn_attention_v3_kda.py:197`)
- **Model/site/tests:** Kimi-K3’s KDA backend reuses the GDN serving entry points for decode and extend. attention_gdn_pallas.py:760 (`sglang-torchtpu-top/sglang_tpu/attention_gdn_pallas.py:760`)
- **Headroom/mechanism:** TPU Pallas timing: **FAILED**. Kernel uses packed metadata/weights and compact decode paths; existing packed-decode benchmarks target Triton/Helion rather than this Pallas kernel. attention_kda_pallas.py:12 (`sglang-torchtpu-top/sglang_tpu/attention_kda_pallas.py:12`) bench_kda_decode.py:1 (`sglang-torchtpu-top/benchmark/bench_linear_attention/bench_kda_decode.py:1`)
- **Oracle/risk:** **Hard** sequential-state arithmetic, although the float64 test is portable. Explicitly scope to serving decode/speculative verify—no training VJP—to avoid `kda_fwd_bwd`.

### 9. Fused small-batch MoE router top-k

- **Computation/shapes:** Sigmoid scores, shared-biased selection, weight gather, and renormalization for `T≤64`; validated expert counts include 896, 288, and 256. Kimi-K3 uses top-16-of-896. router_topk.py:1 (`sglang-torchtpu-top/sglang_tpu/kernels/router_topk.py:1`) test_router_topk_tpu.py:1 (`sglang-torchtpu-top/test/registered/tpu/unit/test_router_topk_tpu.py:1`)
- **Model/site/tests:** Dispatch is restricted to eligible sigmoid/bias routers; NumPy tests cover BF16/F32 and tie behavior. moe_topk.py:17 (`sglang-torchtpu-top/sglang_tpu/hooks/moe_topk.py:17`)
- **Headroom/mechanism:** XLA costs approximately **7 µs per Kimi MoE layer at bs1**; Pallas latency: **FAILED**. Uses VMEM-resident argmax/mask rounds, or independent rank comparisons for one token. moe_topk.py:17 (`sglang-torchtpu-top/sglang_tpu/hooks/moe_topk.py:17`) router_topk.py:87 (`sglang-torchtpu-top/sglang_tpu/kernels/router_topk.py:87`)
- **Oracle/risk:** **Easy–moderate** `(opinion)`; preserve lowest-ID ties and normalization order. No demonstrated Pallas speedup and narrow eligibility lower its rank.

### 10. Query-blocked plain-DSA sparse-MLA prefill

- **Computation/shapes:** Head-major Q/O, sparse attention over FP8 paged caches, and cache writes. Tests use eight query heads, latent width 512, RoPE width 64, page 128, and top-2048 selections. test_mla_sparse_qblock_tokens.py:25 (`sglang-torchtpu-top/test/registered/tpu/unit/test_mla_sparse_qblock_tokens.py:25`) test_mla_sparse_qblock_tokens.py:76 (`sglang-torchtpu-top/test/registered/tpu/unit/test_mla_sparse_qblock_tokens.py:76`)
- **Model/site/tests:** Opt-in plain-DSA prefill path; test uses real DSA selections and the per-query sparse kernel as reference. attention_pallas_mla_sparse.py:499 (`sglang-torchtpu-top/sglang_tpu/attention_pallas_mla_sparse.py:499`)
- **Headroom/mechanism:** Avoids up to two million per-query row gathers for a 1024-token/top-2048 chunk, documented at about **1.9 ms/layer**; end-to-end speedup: **FAILED**. Uses shared-page DMAs, SparseCore bitmaps, masks, and cross-request token tiles. mla_sparse_qblock_tokens.py:3 (`sglang-torchtpu-top/sglang_tpu/attention/pallas/mla_sparse_qblock_tokens.py:3`)
- **Oracle/risk:** **Hard and expensive** float64 attention reference `(opinion)`. Prefill-only and close to excluded `sparse_mla_fwd`; admit only the query-blocked/shared-page algorithm.

## One-line rejects `(opinion)`

- **Grouped-MoE/GMM tuning:** duplicates excluded grouped-matmul/fused-expert work. bench_gmm_v2_tiles.py:1 (`sglang-torchtpu-top/benchmark/kernels/pallas_fused_moe/bench_gmm_v2_tiles.py:1`)
- **RPA-v3 prefill tuning:** duplicates excluded ragged-paged-attention rather than defining a new operation. bench_rpa_v3_prefill_blocks.py:1 (`sglang-torchtpu-top/benchmark/kernels/pallas_rpa_v3/bench_rpa_v3_prefill_blocks.py:1`)
- **Kimi KDA o_proj row layout:** measured **1.88→0.86 µs**, but primarily an XLA layout/optimization barrier; dedicated numerical test: **FAILED**. oproj_row.py:1 (`sglang-torchtpu-top/sglang_tpu/kimi_k3/oproj_row.py:1`)
- **Host-split GEMV:** interesting weight-bandwidth reduction, but multi-host composition overlaps #2 and requires a much heavier collective harness. host_split_gemv.py:1 (`sglang-torchtpu-top/sglang_tpu/kernels/host_split_gemv.py:1`)
- **Pooled DSA K4 indexer:** substantial kernel, but overlaps #4’s stateful score/top-k task; measured headroom: **FAILED**. dsa_kpool_topk.py:1 (`sglang-torchtpu-top/sglang_tpu/attention/pallas/dsa_kpool_topk.py:1`)
- **FP8 LM head, small-M FP8 linear, QK-RMSNorm+RoPE:** useful serving kernels, but measured Pallas-versus-XLA headroom: **FAILED**; small-M linear also overlaps #2. fp8_lm_head.py:1 (`sglang-torchtpu-top/sglang_tpu/fp8_lm_head.py:1`) qk_norm_rope.py:1 (`sglang-torchtpu-top/sglang_tpu/qk_norm_rope.py:1`)
- **DFlash all-layer RoPE/KV write:** attractive DMA fusion, but predominantly extend/prefill work and weaker decode fit. kv_fused_rope_write.py:1 (`sglang-torchtpu-top/sglang_tpu/kv_fused_rope_write.py:1`)
- **CUDA/Triton KDA/GDN and multimodal RoPE-index benchmarks:** not evidence for new TPU Pallas tasks. bench_kda_verify_sweep.py:1 (`sglang-torchtpu-top/benchmark/kernels/bench_kda_verify_sweep.py:1`) benchmark_rope_index.py:1 (`sglang-torchtpu-top/benchmark/bench_rope/benchmark_rope_index.py:1`)

---

<!-- slice: nt_miles -->
Read-only inspection; no kernels or benchmarks were run. Ranking reflects expected composed RL value and evidence quality **(opinion)**. Source comments are not presented as measurements. The existing fused-loss result is a caution: shipped Pallas achieved only 1.001–1.003× materialized XLA, explicitly “not headroom” (README (`tasks/linear_softmax_cross_entropy_fwd_bwd/README.md:37`)).

### Candidates

#### 1. `fsdp2_chunk_cat_copy_in`
- **Computes:** Zero-pad each gradient’s chunk dimension, then interleave static input chunks into FSDP2’s flat `[num_chunks,N]` output, preserving `_chunk_cat.out` semantics (kernel (`torch_tpu-chunk-cat/csrc/ops/chunk_cat/chunk_cat_aten_kernels.cc:47`)).
- **Real use:** Copies BF16 gradients into the reduce-dtype buffer before every FSDP2 reduce-scatter (tests (`torch_tpu-chunk-cat/tests/ops_unit_test.py:6217`)).
- **Upstream kernel:** TorchTPU StableHLO reshape/pad/slice/concatenate implementation (kernel (`torch_tpu-chunk-cat/csrc/ops/chunk_cat/chunk_cat_aten_kernels.cc:91`)).
- **Headroom evidence:** Docker notes record approximately **100 seconds compiling** first-backward copy-in per vocabulary-sized unit without this kernel; this is compile-time, not runtime, evidence (Dockerfile (`miles-tpu-chunk-cat/docker/Dockerfile.tpu:50`)).
- **TPU mechanisms:** Flat contiguous copies, static slice/concat layouts, minimal intermediate allocations, HBM/DMA-friendly access **(opinion)**.
- **Reference difficulty:** Easy layout oracle; existing tests strictly cover chunks 1/2/8, dtypes, views, dim 1, and empty inputs **(opinion)** (tests (`torch_tpu-chunk-cat/tests/ops_unit_test.py:6243`)).
- **Risks:** The harness currently lacks compile-time/program-size reporting, so its main documented win would be invisible (README (`README.md:99`)). **FAILED: no local runtime timing.**

#### 2. `qwen35_gated_delta_rule_fwd_bwd`
- **Computes:** Packed-segment gated-delta forward and VJP: normalized Q/K, scalar decay and beta, chunk-local unit-lower inverse, and carried recurrent state (implementation (`miles-tpu-true-on-policy/miles/kernels/tpu/gated_delta_rule.py:91`)).
- **Real use:** `TpuGatedDeltaInnerAttention` invokes Q/K/V short convolutions, gate construction, and this rule for Qwen3.5 training (config (`miles-tpu-true-on-policy/miles/backends/torchtitan_utils/config.py:210`)).
- **Upstream kernel:** Plain-Torch chunked implementation with custom inverse and recurrence backward, not a Pallas kernel (implementation (`miles-tpu-true-on-policy/miles/kernels/tpu/gated_delta_rule.py:51`)).
- **Headroom evidence:** Comments document naive substitution VJP’s \(O(C^3)\) storage/dependent steps and view-induced \(O(N^2)\) memory; these are complexity warnings, not timings (inverse (`miles-tpu-true-on-policy/miles/kernels/tpu/gated_delta_rule.py:62`), chunking (`miles-tpu-true-on-policy/miles/kernels/tpu/gated_delta_rule.py:150`)).
- **TPU mechanisms:** MXU chunk matmuls, FP32 accumulation, VMEM-resident tiles/state, fused decay/inverse work, static reverse traversal **(opinion)**.
- **Reference difficulty:** Medium-hard independent token recurrence plus VJP; CPU comparisons already exercise chunk 16 and production-default 128 **(opinion)** (tests (`miles-tpu-true-on-policy/tests/manual/tpu/test_gated_delta_rule.py:37`)).
- **Risks:** Retain scalar gates, GQA expansion, segment resets, and unit-lower inversion to distinguish KDA’s per-channel gate and initial/final-state contract (KDA (`tasks/kda_fwd_bwd/README.md:7`)). **FAILED: no performance measurements.**

#### 3. `padded_row_log_prob_entropy_fwd_bwd`
- **Computes:** Target log-probability and optional non-differentiable entropy from materialized `[T,V]` logits, plus log-probability VJP (implementation (`miles-tpu-true-on-policy/miles/backends/training_utils/loss/hub/row_log_prob.py:17`)).
- **Real use:** Static padded rows select `RowLogProb` when tensor-parallel size is one and entropy coefficient is zero (selection (`miles-tpu-true-on-policy/miles/backends/training_utils/loss/hub/response_layout.py:419`)).
- **Upstream kernel:** Separately compiled Torch forward/backward, saving logits and row logsumexp (implementation (`miles-tpu-true-on-policy/miles/backends/training_utils/loss/hub/row_log_prob.py:29`)).
- **Headroom evidence:** Its documentation says avoiding a saved FP32 softmax saves **8 GB** for 8192 rows and 248K vocabulary; memory saving is not measured speedup (documentation (`miles-tpu-true-on-policy/miles/backends/training_utils/loss/hub/row_log_prob.py:1`)).
- **TPU mechanisms:** Online tiled logsumexp, target gather without one-hot materialization, FP32 reductions, backward recomputation **(opinion)**.
- **Reference difficulty:** Easy-medium chunked FP64 oracle and analytic gradient **(opinion)**.
- **Risks:** Unlike `linear_softmax_cross_entropy_fwd_bwd`, this consumes logits and returns row outputs, with no matmul, weight gradient, or scalar loss (existing contract (`tasks/linear_softmax_cross_entropy_fwd_bwd/README.md:3`)). Standalone speed headroom remains unproven.

#### 4. `full_log_prob_entropy_fwd_bwd`
- **Computes:** Joint target log-probability and differentiable entropy, accepting separate output cotangents and returning one fused logits VJP.
- **Real use:** Nonzero entropy coefficient routes even single-TP scoring through the generic entropy-gradient path (selection (`miles-tpu-true-on-policy/miles/backends/training_utils/loss/hub/response_layout.py:419`)).
- **Upstream kernel:** Separate vocab-parallel cross-entropy and entropy autograd functions (cross-entropy (`miles-tpu-true-on-policy/miles/backends/training_utils/loss/hub/math_utils.py:308`), entropy (`miles-tpu-true-on-policy/miles/backends/training_utils/loss/hub/math_utils.py:477`)).
- **Headroom evidence:** The chunk path performs log-prob and entropy passes separately; both implementations save softmax state. Sharing normalization statistics could reduce traffic **(opinion)** (driver (`miles-tpu-true-on-policy/miles/backends/training_utils/loss/hub/math_utils.py:1053`)). **FAILED: no timing.**
- **TPU mechanisms:** One-pass max/sum/expected-logit reductions, VMEM row tiles, recomputed combined backward **(opinion)**.
- **Reference difficulty:** Medium: entropy’s analytic derivative and mixed cotangents need adversarial tests **(opinion)**.
- **Risks:** Restrict admission to single-device/full-vocabulary math; collectives belong in a composed distributed benchmark. It differs from candidate 3 through entropy gradients and joint VJP.

#### 5. `fsdp2_split_with_sizes_copy_out`
- **Computes:** Split a static `[world_size,N]` gathered buffer along dim 1 into multiple parameter-shaped outputs, including zero-length splits.
- **Real use:** FSDP2 copy-out after every parameter all-gather (tests (`torch_tpu/tests/ops_unit_test.py:6284`)).
- **Upstream kernel:** TorchTPU flattened StableHLO slice/concatenate path specialized for 2-D/dim-1 (kernel (`torch_tpu/csrc/ops/split_with_sizes_copy/split_with_sizes_copy_aten_kernels.cc:60`)).
- **Headroom evidence:** Source says default multidimensional reshapes are slow to compile and execute and describes this path as more performant; no numbers are given (kernel (`torch_tpu/csrc/ops/split_with_sizes_copy/split_with_sizes_copy_aten_kernels.cc:60`)).
- **TPU mechanisms:** Flat DMA-friendly slices, static output layouts, minimal copies and host operations **(opinion)**.
- **Reference difficulty:** Easy; strict tests cover world sizes 1/2/8, BF16/FP32, zero splits, and mismatches **(opinion)** (tests (`torch_tpu/tests/ops_unit_test.py:6284`)).
- **Risks:** Device timing omits host-op scaling and compilation; runtime is likely bandwidth-bound **(opinion)**. **FAILED: no local latency measurements.**

#### 6. `batch_invariant_logprob_fwd_bwd`
- **Computes:** FP32 target log-prob of BF16 logits using ordered 2048-column reductions, bitwise row-invariant across batch counts, plus logits VJP (kernel (`sglang-torchtpu-engine-mode-f46f/sglang_tpu/rl/true_on_policy/logprob_kernel.py:15`)).
- **Real use:** Miles invokes the rollout engine’s operation for true-on-policy scoring (adapter (`miles-tpu-true-on-policy/miles/backends/torchtitan_utils/true_on_policy.py:44`)).
- **Upstream kernel:** Pallas forward with Torch softmax/scatter backward (backward (`sglang-torchtpu-engine-mode-f46f/sglang_tpu/rl/true_on_policy/logprob_kernel.py:82`)).
- **Headroom evidence:** Block choices are described as measured on v7x, but without values (common (`sglang-torchtpu-engine-mode-f46f/sglang_tpu/rl/true_on_policy/common.py:12`)). Backward materializes an `[M,V]` FP32 softmax, suggesting tiled-VJP headroom **(opinion)**. **FAILED: no throughput data.**
- **TPU mechanisms:** Ordered column grid, VMEM max/sum/target scratch, FP32 exp/reduction, tiled backward recomputation **(opinion)**.
- **Reference difficulty:** Easy-medium numerics plus exact row-count invariance and masked-tile controls **(opinion)** (tests (`sglang-torchtpu-engine-mode-f46f/test/registered/tpu/unit/test_true_on_policy_kernels.py:137`)).
- **Risks:** The 2048-column reduction order is a byte-level contract; backward need only be mathematically correct, not bitwise (package contract (`sglang-torchtpu-engine-mode-f46f/sglang_tpu/rl/true_on_policy/__init__.py:1`)).

#### 7. `packed_segment_splash_attention_bwd`
- **Computes:** GQA causal-attention VJP within nondecreasing packed segments, consuming Q/K/V/output/logsumexp/`dO` and skipping disjoint Q/KV blocks (backward (`miles-tpu-true-on-policy/miles/kernels/tpu/flash_attention.py:89`)).
- **Real use:** Miles uses splash backward for ordinary packed TPU attention and true-on-policy training (adapter (`miles-tpu-true-on-policy/miles/backends/torchtitan_utils/true_on_policy.py:183`)).
- **Upstream kernel:** JAX splash-attention fused backward with modified segment-aware mask metadata (wrapper (`miles-tpu-true-on-policy/miles/kernels/tpu/flash_attention.py:18`)).
- **Headroom evidence:** Segment-disjoint block skipping removes work algorithmically. Generic flash-backward smoke results showed shipped Pallas 4.4–6.7× slower, but those were different, non-packed workloads (results (`README.md:19`)). **FAILED: no packed timing.**
- **TPU mechanisms:** Fused dKV, MXU tiling, FP32 accumulation, sparse block masks/`data_next`, VMEM residency **(opinion)**.
- **Reference difficulty:** Medium-hard FP64 masked-SDPA VJP; existing tests include GQA, custom scaling, padding, and block-crossing segments **(opinion)** (tests (`miles-tpu-true-on-policy/tests/manual/tpu/test_flash_attention.py:12`)).
- **Risks:** Must retain packed segments/GQA/residual inputs to avoid duplicating `flash_attention_bwd`, whose contract explicitly has no segment mask (existing task (`tasks/flash_attention_bwd/README.md:7`)).

#### 8. `batch_invariant_matmul_fwd_bwd`
- **Computes:** `x[M,K] @ w[N,K]^T` with ordered 512-wide FP32 K accumulation, BF16 output, exact row invariance, and `dX`/`dW` (kernel (`sglang-torchtpu-engine-mode-f46f/sglang_tpu/rl/true_on_policy/matmul_kernel.py:18`)).
- **Real use:** The Miles adapter routes QKV, attention output, FFN, and LM-head matmuls through this operation (adapter (`miles-tpu-true-on-policy/miles/backends/torchtitan_utils/true_on_policy.py:105`)).
- **Upstream kernel:** Pallas forward and ordinary Torch matmul backward (backward (`sglang-torchtpu-engine-mode-f46f/sglang_tpu/rl/true_on_policy/matmul_kernel.py:73`)).
- **Headroom evidence:** Tile choices have qualitative “measured on v7x” comments only; the current tile uses about 30 MiB FP32 accumulator state under a 48 MiB VMEM limit (kernel (`sglang-torchtpu-engine-mode-f46f/sglang_tpu/rl/true_on_policy/matmul_kernel.py:15`)). **FAILED: no comparative timings.**
- **TPU mechanisms:** MXU-aligned large tiles, VMEM accumulators, ordered K grid, tuned row/column blocks **(opinion)**.
- **Reference difficulty:** Easy forward, medium two-gradient and exact-invariance validation **(opinion)** (tests (`sglang-torchtpu-engine-mode-f46f/test/registered/tpu/unit/test_true_on_policy_kernels.py:123`)).
- **Risks:** XLA matmul is a strong floor; fixed K order restricts reordering, and K must be divisible by 512.

#### 9. `batch_invariant_residual_rms_norm_fwd_bwd`
- **Computes:** FP32 residual sum, normalized output, rounded new residual, and the two-output VJP for X/residual/weight with exact row invariance (kernel (`sglang-torchtpu-engine-mode-f46f/sglang_tpu/rl/true_on_policy/norm_kernel.py:18`)).
- **Real use:** Miles carries `[hidden|residual]` between blocks so residual addition remains inside the next engine-order norm (adapter (`miles-tpu-true-on-policy/miles/backends/torchtitan_utils/true_on_policy.py:91`)).
- **Upstream kernel:** Pallas forward; FP32 Torch analytic backward (backward (`sglang-torchtpu-engine-mode-f46f/sglang_tpu/rl/true_on_policy/norm_kernel.py:126`)).
- **Headroom evidence:** Backward constructs several full-size FP32 intermediates; fusing its row reductions may reduce traffic **(opinion)**. **FAILED: no local performance measurements.**
- **TPU mechanisms:** Row-resident VMEM, one FP32 variance reduction, fused add/norm/rounding, tiled weight-gradient reduction **(opinion)**.
- **Reference difficulty:** Medium because both outputs contribute gradients and BF16 residual rounding is contractual **(opinion)** (tests (`sglang-torchtpu-engine-mode-f46f/test/registered/tpu/unit/test_true_on_policy_kernels.py:166`)).
- **Risks:** Memory-bound and potentially already well-fused by XLA; this must remain the residual/batch-invariant variant, not generic RMSNorm.

#### 10. `qwen35_short_conv_fwd_bwd`
- **Computes:** Depthwise causal convolution plus SiLU over `[T,C]`, resetting at packed-segment starts, with X/weight gradients (implementation (`miles-tpu-true-on-policy/miles/kernels/tpu/gated_delta_rule.py:25`)).
- **Real use:** Applied independently to Q, K, and V before every Qwen3.5 gated-delta invocation (config (`miles-tpu-true-on-policy/miles/backends/torchtitan_utils/config.py:240`)).
- **Upstream kernel:** Shift-and-multiply Torch implementation; compiled `F.conv1d` backward is documented as rejected by XLA (`b/574632209`) (implementation (`miles-tpu-true-on-policy/miles/kernels/tpu/gated_delta_rule.py:25`)).
- **Headroom evidence:** The compiler failure is concrete correctness evidence, not speed evidence. Avoiding width-many shifted tensors and masks is hypothetical headroom **(opinion)**. **FAILED: no timings.**
- **TPU mechanisms:** Channel-vectorized rolling window, static width 4, VMEM temporaries, fused convolution/SiLU/backward **(opinion)**.
- **Reference difficulty:** Easy independent FP64 convolution and analytic VJP; compiled CPU comparisons already exist **(opinion)** (tests (`miles-tpu-true-on-policy/tests/manual/tpu/test_gated_delta_rule.py:77`)).
- **Risks:** Possibly small end-to-end leverage; XLA may already fuse the shifts effectively **(opinion)**.

### Rejected

- **Generic `flash_attention_fwd` / `flash_attention_bwd`:** Existing tasks; only the packed-segment backward variant is meaningfully differentiated (task (`tasks/flash_attention_bwd/README.md:1`)).
- **Generic KDA:** Existing full-state forward/VJP draft; a rename without Qwen3.5’s distinct algebra would duplicate it (task (`tasks/kda_fwd_bwd/README.md:1`)).
- **Another linear-softmax-cross-entropy task:** Exact duplicate, with measured standalone Pallas headroom explicitly absent (task (`tasks/linear_softmax_cross_entropy_fwd_bwd/README.md:37`)).
- **Generic fused AdamW:** TorchTPU already has a substantial native fused implementation and broad dtype/feature tests; **FAILED: no local speed-headroom evidence** (tests (`torch_tpu/tests/fused_adamw_test.py:26`)).
- **AdamW buffer-donation benchmark:** The skipped functionalization test identifies a compile/correctness defect, not a kernel-speed opportunity (test (`torch_tpu/tests/fused_adamw_test.py:544`)).
- **Muon:** Current TorchTitan configuration accepts only Adam; **FAILED: no demonstrated TorchTPU trainer integration or upstream kernel headroom** (config (`miles-tpu-true-on-policy/miles/backends/torchtitan_utils/config.py:429`)).
- **Generic RMSNorm:** Native TorchTPU forward/backward already exists; only the batch-invariant residual contract remains distinct (kernel (`torch_tpu/csrc/ops/rms_norm/rms_norm_aten_kernels.cc:18`)).
- **PPO clipped-loss fusion:** Already a compiled elementwise function; **FAILED: no local latency evidence**, and additional XLA fusion headroom is speculative (implementation (`miles-tpu-true-on-policy/miles/backends/training_utils/loss/hub/math_utils.py:255`)).
- **Distributed vocab-parallel log-prob/entropy:** Collectives require a multi-device composed benchmark rather than this single-device kernel contract; candidate 4 preserves the useful single-device core.
- **True-on-policy packed GDN/gated RMSNorm:** Engine kernels and tests exist, but current Miles true-on-policy integration supports dense Qwen3 only; **FAILED: no composed Miles call site** (adapter check (`miles-tpu-true-on-policy/miles/backends/torchtitan_utils/true_on_policy.py:56`)).
- **True-on-policy MoE experts:** Existing expert-parallel MoE task creates substantial overlap, and current Miles adapter rejects MoE blocks (existing task (`README.md:83`), adapter check (`miles-tpu-true-on-policy/miles/backends/torchtitan_utils/true_on_policy.py:56`)).
- **`grouped_matmul_fwd`, `ragged_paged_attention`, `lightning_indexer_fwd`, `sparse_mla_fwd`:** Excluded as existing benchmark tasks rather than new Miles-training proposals (task layout (`README.md:83`)).

---

<!-- slice: nt_tokamax -->
# Candidate tasks, best first

Ranking is **(opinion)**. Read-only inspection used 25 web fetches; no code was run. **Measured speedup for every proposed task: FAILED**—the inspected upstream tests/benchmarks define workloads but contain no results. Thus, headroom statements below are mechanism-based hypotheses **(opinion)**, not measured findings.

### 1. `grouped_matmul_bwd` — ragged-dot activation and weight gradients

- **Computation:** For routed rows, compute `dlhs[M,K]` and `drhs[G,K,N]` from `lhs[M,K]`, `rhs[G,K,N]`, `dout[M,N]`, and `group_sizes[G]`. Start with BF16 inputs/FP32 accumulation; quantized transposed grouped matmul is a possible later variant.
- **Real use / upstream:** MoE expert training. Tokamax registers a ragged-dot VJP, including a grouped-matmul backward path ([kernel](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/ragged_dot/pallas_mosaic_tpu.py#L103-L114), [backward path](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/ragged_dot/pallas_mosaic_tpu.py#L175-L190)). The benchmark labels its shapes “MaxText DeepSeek-v3”: `M=262144, K=7168, N=2048, G=256`, BF16, and benchmarks `forward_and_vjp`; it separately benchmarks FP8 `drhs` with `N=1024` ([benchmark](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/ragged_dot/pallas_mosaic_tpu_benchmark.py#L45-L55), [modes](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/ragged_dot/pallas_mosaic_tpu_benchmark.py#L90-L112), [TGMM](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/ragged_dot/pallas_mosaic_tpu_benchmark.py#L149-L187)).
- **Headroom / TPU mechanisms:** Dynamic group metadata, pipelined tiles, VMEM accumulation, and reduction over irregular token groups leave meaningful scheduling and tiling work **(opinion)**. Existing `grouped_matmul_fwd` was 2.5–3.8× faster than XLA only in smoke tests; this does **not** establish backward speedup (README (`README.md:14`)).
- **Reference / risks:** Straightforward float64 per-group streaming matmuls **(opinion)**; custom nonempty, empty, and highly skewed groups are needed. Production shapes are memory-heavy, so correctness shapes must be smaller. Keep FP8 quantization outside the initial contract.

### 2. `causal_conv_gdn_kda_decode` — stateful convolution plus linear-attention update

- **Computation:** Fused causal width-4 convolution and GDN/Kimi Delta Attention recurrent-state update, including state-slot reads/writes, ragged decode, speculative windows, and mixed prefill. Representative layout: `qkv[T, 2*n_kq*128+n_v*128]`, convolution state `[S,3,C]`, recurrent state `[S,n_v,128,128]`; BF16 activations with BF16 or FP32 recurrent state ([API](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/causal_conv1d_gated_delta_rule/pallas_mosaic_tpu.py#L50-L120), [test setup](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/causal_conv1d_gated_delta_rule/test_base.py#L231-L270)).
- **Real use / tests:** Tests explicitly name Qwen3.5-397B/27B and Kimi-K3/Kimi-Linear-48B head layouts, token buckets 4–32768, and 8–512 state slots ([served shapes](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/causal_conv1d_gated_delta_rule/test_base.py#L39-L66)). Mixed continuation tests use lengths `[1]*8+[128,128,256]` ([mixed test](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/causal_conv1d_gated_delta_rule/test_base.py#L231-L265)).
- **Headroom / TPU mechanisms:** Fusing convolution, recurrence, and state traffic should beat a composed XLA implementation, especially for small decode batches **(opinion)**. Distinct decode/mixed tiles are selected under VMEM limits; the kernel requires TPU v6+ ([tiling](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/causal_conv1d_gated_delta_rule/pallas_mosaic_tpu.py#L124-L154), [support](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/causal_conv1d_gated_delta_rule/pallas_mosaic_tpu.py#L217-L221)).
- **Reference / risks:** Feasible as float64 sequential state updates, but high implementation effort **(opinion)**. Requires custom ragged lengths, slot indices, stale/null slots, and continuation states. Aliasing/writeback semantics and padding are the main correctness risks. Clearly distinct from training-only `kda_fwd_bwd`.

### 3. `ragged_gather_reduce` — SparseCore MoE output combine

- **Computation:** `out[t,h] = Σ_r valid[t,r] * weight[t,r] * x[indices[t,r],h]`. Inputs are BF16 `x[R,H]`, BF16 weights, int32 indices, and Boolean masks; output is `[T,H]` ([kernel contract](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/ragged_gather_reduce/pallas_mosaic_tpu.py#L65-L104)).
- **Real use / tests:** This is MoE unpermute/combine; tests additionally check Qwen3.5-397B argument specifications with ten routes per token ([use](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/ragged_gather_reduce/api.py#L62-L74), [model shapes](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/ragged_gather_reduce/test_base.py#L163-L175)). Cases include `(T,G,H)=(8192,2,2048)`, `(1024,8,4096)`, `(1024,8,7168)`, uneven pairs, no valid routes, and padded rows/tokens ([cases](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/ragged_gather_reduce/test_base.py#L117-L133)).
- **Headroom / TPU mechanisms:** Strong evidence of a tuning regime: upstream explicitly chooses XLA for small inputs because launch/metadata overhead outweighs gathering ([fallback](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/ragged_gather_reduce/pallas_mosaic_tpu.py#L26-L36), [selection](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/ragged_gather_reduce/pallas_mosaic_tpu.py#L105-L119)). SparseCore subcore partitioning, VMEM double buffering, and a two-route fast path are exposed optimization dimensions.
- **Reference / risks:** Very easy float64 gather/weighted-sum oracle **(opinion)**. Custom validity distributions and duplicate/random indices are essential. Inputs must exceed 64 MiB to avoid testing only the XLA fallback ([test note](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/ragged_gather_reduce/test_base.py#L105-L112)).

### 4. `sparsecore_topk` — variable-length exact selection

- **Computation:** Per-row top-k over FP32 `[B,N]` scores or int32 raw float bits, with optional int32 row lengths; return int32 `[B,K]` indices and optionally selected scores ([wrapper](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/topk/pallas_mosaic_tpu.py#L38-L66)).
- **Real use / tests:** Standalone selection and the final selection stage of Lightning Indexer ([supported operation](https://github.com/openxla/tokamax/tree/main/tokamax/_src/ops/topk)). Tests cover `(B,N,K)=(32,2048,16)`, `(32,2048,256)`, `(4,8192,256)`, `(16,10240,512)`, ragged/empty rows, `-inf`, and heavy ties ([test shapes](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/topk/test_base.py#L100-L143)).
- **Headroom / TPU mechanisms:** SparseCore selection can avoid a dense TensorCore/XLA sort and exposes single- versus two-stage scheduling **(opinion)**. It requires TPU v7+; heuristic/autotuning configuration is still a TODO ([support/TODO](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/topk/pallas_mosaic_tpu.py#L69-L82)).
- **Reference / risks:** Easy float64 `argsort`/filter oracle **(opinion)**, but the task must define deterministic tie ordering. Custom ties, empty rows, lengths below k, and raw-bit inputs are required. v7-only availability limits portability.

### 5. `triangle_multiplication_fwd_bwd`

- **Computation:** AlphaFold-style incoming/outgoing triangle update: normalization, input/output projections and gates, pair-masked batched contraction, and output normalization. Benchmark input is FP32 `x[N,N,64]` with `mask[N,N]`, producing `[N,N,64]` ([shapes](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/triangle_multiplication/pallas_mosaic_tpu_benchmark.py#L47-L65)).
- **Real use / upstream:** Structure-prediction models including AlphaFold 2/3. Tokamax supplies fused Pallas prologue/epilogue kernels around an XLA batched matmul, plus a Pallas VJP ([implementation](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/triangle_multiplication/pallas_mosaic_tpu.py#L34-L48)).
- **Tests / headroom:** Benchmarks use `N=384,768`, forward and forward+VJP, against XLA ([benchmark](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/triangle_multiplication/pallas_mosaic_tpu_benchmark.py#L110-L128)). Fusing normalization/gates around the contraction should reduce intermediate HBM traffic; optimizing tile shapes and the XLA contraction boundary remains open **(opinion)**.
- **Reference / risks:** Feasible but moderately difficult float64 forward and manual backward **(opinion)**. Include incoming and outgoing forms and adversarial masks. Large `N²C` intermediates make memory the principal reference risk; the core matmul remains XLA rather than fully custom.

### 6. `gdn2_fwd_bwd`

- **Computation:** Chunkwise gated delta-rule recurrence with separate erase/write gates: `q,k,g,b[B,T,H,K]`, `v,w[B,T,H,V]`, optional state `[B,H,K,V]`, returning output and optionally final state ([API](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/gdn2/api.py#L54-L95)).
- **Real use:** Chunkwise parallel linear-attention training is the intended use; **named deployed model or external training call-site: FAILED** in inspected sources.
- **Upstream / tests:** Separate Pallas forward and VJP wrappers exist ([forward/VJP](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/gdn2/pallas_mosaic_tpu.py#L155-L214)). The explicit backward test uses FP32 `B=2,T=128,H=4,K=V=16`, chunk 64, initial/final-state gradients, and compares all seven gradients with autodiff ([test](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/gdn2/pallas_mosaic_tpu_test.py#L90-L181)).
- **Headroom / TPU:** Chunked matrix operations can outperform sequential XLA recurrence while preserving state across chunks **(opinion)**. Chunk size must be a power of two; TPU v5+ is required ([configuration](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/gdn2/pallas_mosaic_tpu.py#L47-L70)).
- **Reference / risks:** High-difficulty but feasible sequential float64 recurrence and reverse pass **(opinion)**. Custom normalized keys, gates, nonzero states, and multiple chunks are required. Experimental status and tiny tests are adoption risks.

### 7. `rwkv7_fwd_bwd`

- **Computation:** RWKV-7 diagonal-plus-low-rank state transition using `q,k,v,alpha,beta,gk[B,T,H,K/V]`, optional `[B,H,K,V]` state, and final-state output ([API](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/rwkv7/api.py#L54-L90)).
- **Real use:** The RWKV-7 recurrent architecture is the named target; **external training call-site: FAILED** in inspected sources.
- **Upstream / tests:** Pallas forward and analytical VJP are present ([wrapper](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/rwkv7/pallas_mosaic_tpu.py#L140-L217)). Tests use FP32 `B=2,T=128,H=4,K=V=16`, chunk 64, and compare output/final-state gradients for all inputs and initial state ([backward test](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/rwkv7/pallas_mosaic_tpu_test.py#L87-L190)).
- **Headroom / TPU:** Same chunk-parallel opportunity as GDN2, but with different low-rank transition algebra and residual layout **(opinion)**. Power-of-two chunks and TPU v5+ are enforced ([configuration](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/rwkv7/pallas_mosaic_tpu.py#L38-L51)).
- **Reference / risks:** High-difficulty sequential float64 forward/backward **(opinion)**. Needs custom decay/removal/replacement values and multichunk state tests. Experimental status, numerical sensitivity, and absence of production-shaped tests lower its rank.

### 8. `moba_fwd_bwd` — dynamically routed block attention

- **Computation:** MoBA routes each query block to top-k historical key/value blocks using block-mean scores, then performs causal attention over selected blocks. `q,k,v[B,H,T,D]`; defaults are chunk 256/top-k 4 ([API](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/moba/api.py#L51-L82)).
- **Real use:** Intended for long-context LLM training/inference; **named deployed model or training call-site: FAILED** in inspected sources.
- **Upstream / tests:** FP32 forward test: `B=2,H=4,T=256,D=16`, chunk 64, top-k 2 ([test](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/moba/pallas_mosaic_tpu_test.py#L32-L57)). TPU v5+ is required ([wrapper](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/moba/pallas_mosaic_tpu.py#L103-L106)).
- **Headroom / TPU:** Avoiding dense `T²` attention and tuning routed-block gathers are the forward opportunity **(opinion)**. The VJP wrapper delegates to the base implementation rather than a dedicated Pallas backward kernel, making backward fusion an additional opportunity **(opinion)** ([delegation](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/moba/pallas_mosaic_tpu.py#L109-L158)).
- **Reference / risks:** Forward reference is manageable; manual backward is difficult **(opinion)**. Routing indices must be treated as discrete. Upstream tests shown cover forward only. Dynamic routing distinguishes it from existing flash-attention tasks, but overlap remains a review risk **(opinion)**.

### 9. `nsa_fwd_bwd` — three-branch native sparse attention

- **Computation:** Combines compressed-block, selected-block, and sliding-window attention with per-channel gates. Inputs are `q,k,v` and three optional gates, all `[B,H,T,D]`; defaults are chunk 256, top-k 4, window 128, compression block 64 ([API](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/nsa/api.py#L51-L94)).
- **Real use:** Natively trainable long-context sparse attention; **named deployed model or training call-site: FAILED** in inspected sources.
- **Upstream / tests:** FP32 test uses `B=2,H=4,T=256,D=16`, chunk/top-k/window/compression `64/2/32/16`; another test exercises a cross-block window of 96 ([tests](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/nsa/pallas_mosaic_tpu_test.py#L32-L99)). The Pallas forward requires TPU v5+ ([wrapper](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/nsa/pallas_mosaic_tpu.py#L82-L148)).
- **Headroom / TPU:** Branch fusion, selected-block scheduling, and avoiding materialized dense intermediates provide headroom **(opinion)**. Unlike GDN2/RWKV7, the Pallas VJP class does not override `_fwd`, so a specialized backward is an open target **(opinion)** ([VJP](https://github.com/openxla/tokamax/blob/main/tokamax/_src/ops/experimental/nsa/pallas_mosaic_tpu.py#L51-L72)).
- **Reference / risks:** Hardest reference here: three attention branches, gates, discrete routing, and all gradients **(opinion)**. Small forward-only tests and substantial flash-attention overlap make this a later-stage candidate **(opinion)**.

**Rejected:** Splash/JAX paged attention—too close to existing attention tasks **(opinion)**; JAX `all_gather`—explicitly pedagogical, not fully optimized, and ring/topology-limited ([source](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/all_gather.py#L15-L25)); `fused_fp8_matmul`—upstream test/benchmark shapes **FAILED** within the fetched evidence.

---

<!-- slice: nt_refs -->
# Candidate tasks, best first

**Ranking is an opinion.** No retained candidate has a recorded **kernel-versus-plain-XLA timing** in the inspected sources. Source-reported sub-kernel timings and memory savings are identified separately; benchmark scripts and correctness tests are not treated as performance evidence. `FAILED:` marks an evidence gap. The saved SGLang-JAX and Torchtitan trees were unavailable: **FAILED: source trees not found**.

## 1. Gathered canonical log-softmax / token logprobs — forward + VJP

- **Computation/use:** Given `[M,V]` logits and target IDs, compute `target_logit - row_logsumexp` without materializing normalized logits. Qwen3 uses this for rollout/learner token logprobs. (kernel (`tpu-refs/tunix/tunix/zero_tim_kernel/canonical_logsoftmax.py:261`), call site (`tpu-refs/tunix/tunix/zero_tim_kernel/bench/qwen3/qwen3_model_canon.py:1285`))
- **Upstream/shapes:** Fixed three-stage reduction with 1024-column vocabulary tiles; production uses `V=151936`, `M=256`, with smaller request buckets. Tests cover vocabularies 512, 1000, and 9000, forward and VJP. (kernel (`tpu-refs/tunix/tunix/zero_tim_kernel/canonical_logsoftmax.py:38`), tests (`tpu-refs/tunix/tests/zero_tim_kernel/canonical_logsoftmax_test.py:140`))
- **Headroom:** Source comments report avoiding approximately 24 MB at `M=64` and 152 MB at `M=256`, plus native TP-shard consumption without full-vocabulary all-gather. **FAILED: no recorded latency comparison against plain XLA.** (model comments (`tpu-refs/tunix/tunix/zero_tim_kernel/bench/qwen3/qwen3_model_canon.py:1297`))
- **Mechanism/reference/risk:** Fixed vocabulary tiling and reduced HBM traffic are TPU-relevant. **Reference feasibility: easy–medium (opinion):** float64 max, compensated sum, gather, and explicit backward scatter. Unlike `linear_softmax_cross_entropy_fwd_bwd`, exclude the LM-head matmul and loss reduction. Test large positive/negative logits, tied targets, TP-local shards, and reduction-order sensitivity.

## 2. Fixed-tile padded matmul with wide-N output padding — forward

- **Computation/use:** Ordinary `[M,K]@[K,N]`, padding rows and admitted K/N extents before a fixed Pallas program. Qwen3 uses it for output-head and MLP projections. (wrapper (`tpu-refs/tunix/tunix/zero_tim_kernel/padded_matmul.py:14`), model integration (`tpu-refs/tunix/tunix/zero_tim_kernel/bench/qwen3/qwen3_model_canon.py:2607`))
- **Upstream/shapes:** Notable production cases are Qwen3-4B gate/up widths `N=1216→1280` and `2432→2560`, `M=256`; tests cover decode rows, K/N padding, and exact-reference equality. (policy (`tpu-refs/tunix/tunix/zero_tim_kernel/padded_matmul.py:32`), tests (`tpu-refs/tunix/tests/zero_tim_kernel/padded_matmul_test.py:98`))
- **Headroom:** A source comment records gate/up improving **98.1→37.7 µs at TP4** and **57.1→28.2 µs at TP8**, `M=256`, from narrow to wide padded tiles. This is a source-comment custom-kernel comparison; **FAILED: no plain-XLA timing.** (timings (`tpu-refs/tunix/tunix/zero_tim_kernel/padded_matmul.py:35`))
- **Mechanism/reference/risk:** Fixed MXU tiles, wide-N tiles, and at-most-10% output padding. **Reference feasibility: easy (opinion):** float64 matrix multiplication. Risks are accidentally benchmarking padding overhead rather than the kernel, unadmitted shapes, and conflating bitwise fixed-order evaluation with ordinary float64 accuracy.

## 3. Fused canonical RMSNorm–matmul — forward + VJP

- **Computation/use:** Fuse RMSNorm’s normalized bf16 residual directly into the canonical tiled matmul, rather than writing normalized `[M,D]` to HBM between kernels. Qwen3 enables this for normalized projections. (kernel (`tpu-refs/tunix/tunix/zero_tim_kernel/pallas_norm_matmul.py:17`), model configuration (`tpu-refs/tunix/tunix/zero_tim_kernel/bench/qwen3/qwen3_model_canon.py:404`))
- **Upstream/shapes:** Tests compare the fused operation and VJP against the two-kernel chain at `(M,K,N)=(128,512,256)`, `(256,512,1024)`, and `(384,256,512)`. (tests (`tpu-refs/tunix/tests/zero_tim_kernel/pallas_norm_matmul_test.py:55`))
- **Headroom:** The implementation removes one launch and one normalized-residual HBM round trip; backward stores `(x,gamma,w_parts)` and reconstructs the normalized residual locally. **FAILED: no measured kernel-versus-XLA speedup.** (design (`tpu-refs/tunix/tunix/zero_tim_kernel/pallas_norm_matmul.py:20`))
- **Mechanism/reference/risk:** VMEM-resident normalization with fixed contraction tiling. **Reference feasibility: medium (opinion):** float64 RMSNorm, dot, and reverse-mode derivatives. Include zero variance, large activations, non-unit gamma, and invalid tiles; distinguish numerical fusion error from launch/memory gains.

## 4. SparseCore destination-major ragged gather-reduce — forward

- **Computation/use:** Compute grouped weighted gathers, `out[t]=Σ_r weight[t,r]·x[index[t,r]]`, for MoE combine without materializing gathered activations. The fused-MoE dispatcher can select v2/v3. (mathematical fallback (`tpu-refs/tpu-inference/tpu_inference/kernels/sparse_core/ragged_gather_reduce_v3.py:44`), integration (`tpu-refs/tpu-inference/tpu_inference/layers/common/fused_moe_gmm.py:1100`))
- **Upstream/shapes:** Tuning covers bf16, hidden size 2816, reduction group 8, and inputs 4096–131072. (tuning cases (`tpu-refs/tpu-inference/tools/kernel/tuner/v1/tuning_cases/ragged_gather_reduce_tuning_cases.json:1`))
- **Headroom:** Tests provide a direct gather/mask/reshape/sum oracle and timing hooks, but **FAILED: no recorded plain-XLA speedup**.
- **Mechanism/reference/risk:** v3 uses destination-major 64-token blocks, packed route metadata, indirect gathers, dense fp32 VMEM accumulation, and SparseCore vector scatter-add. (kernel (`tpu-refs/tpu-inference/tpu_inference/kernels/sparse_core/ragged_gather_reduce_v3.py:15`)) **Reference feasibility: easy (opinion).** Risks include invalid-route masking, odd row counts, non-divisible groups, architecture fallback, and ensuring the benchmark actually exercises SparseCore rather than its JAX fallback.

## 5. GDN ragged serving forward with causal-convolution state

- **Computation/use:** Fused causal conv1d, SiLU, gated delta recurrence, and independent convolution/recurrent state updates for ragged prefill/decode. The common attention layer defaults to the v3 fused backend. (reference computation (`tpu-refs/tpu-inference/tests/kernels/gdn_attention_v3_test.py:80`), call site (`tpu-refs/tpu-inference/tpu_inference/layers/common/gdn_attention.py:79`))
- **Upstream/shapes:** Tests include lengths `[8192]` and `[256,128,128]`, `n_kq=2`, `n_v=8`, `d_k=d_v=128`, and convolution width 4. (cases (`tpu-refs/tpu-inference/tests/kernels/gdn_attention_v3_test.py:280`), geometry (`tpu-refs/tpu-inference/tests/kernels/gdn_attention_v3_test.py:338`))
- **Headroom:** **FAILED: optimization structure and tests exist, but no concrete kernel-versus-XLA timings were located.**
- **Mechanism/reference/risk:** Pipelined DMA/VMEM tiles with optional inter-tile convolution and recurrent carry scratch. (pipeline (`tpu-refs/tpu-inference/tpu_inference/kernels/gdn/v3/wrapper.py:183`)) **Reference feasibility: medium–hard (opinion):** port the supplied scalar recurrence to float64. Scope this as serving forward; existing KDA explicitly excludes decode and causal convolution. (KDA boundary (`tasks/kda_fwd_bwd/README.md:3`)) Add prefix-cache continuation and distinct read/write slots, which the cited parameterization notes are not exercised. (test limitation (`tpu-refs/tpu-inference/tests/kernels/gdn_attention_v3_test.py:397`))

## 6. MaxText TensorCore ragged sort/weighted-unsort — forward + VJP

- **Computation/use:** Globally stable-sort routed tokens, extract the local expert-shard window into a truncated buffer, then weighted-unsort; custom backward turns sort/gather into gather-reduce. MaxText imports these operations into its MoE layer. (kernel (`tpu-refs/maxtext/src/maxtext/kernels/ragged/ragged_sort_tc.py:40`), integration (`tpu-refs/maxtext/src/maxtext/layers/moe.py:37`))
- **Upstream/shapes:** Tests include skew/truncation and DeepSeek-V3 geometry `tokens=256`, `hidden=7168`, `experts=32`, `topk=8`. (tests (`tpu-refs/maxtext/tests/unit/ragged_sort_tc_test.py:253`))
- **Headroom:** **FAILED: correctness and analytical restructuring are present, but no measured speedup over XLA routing was found.**
- **Mechanism/reference/risk:** TensorCore DMA gather/reduce and flattened `(N,D//128,128)` layouts. **Reference feasibility: medium (opinion):** the test already gives stable argsort, bincount, cumsum, window extraction, and weighted reduction to port to float64. (reference (`tpu-refs/maxtext/tests/unit/ragged_sort_tc_test.py:40`)) Risks are stable ordering, dropped overflow rows, routing-weight gradients, padding IDs, and EP-mesh correctness.

## 7. MaxText mHC-lite fused pre/post pipeline — forward + VJP

- **Computation/use:** RMSNorm followed by shared coefficient projection, sigmoid/softmax gates, permutation-derived residual mixing, and post-layer stream recombination. MaxText exposes Mosaic and XLA implementations and integrates them into DeepSeek-family layers. (API (`tpu-refs/maxtext/src/maxtext/kernels/mhc/api.py:30`), reference equations (`tpu-refs/maxtext/tests/unit/mhc_test.py:680`))
- **Upstream/shapes:** Kernel tests use four streams, embedding 256, batch 2, sequence 64; layer-level VJP tests use sequence/embedding 128. (tests (`tpu-refs/maxtext/tests/unit/mhc_test.py:565`))
- **Headroom:** Analytical FLOP/byte estimates and tiled kernels exist; **FAILED: no measured kernel-versus-XLA result was located.** (cost model (`tpu-refs/maxtext/src/maxtext/kernels/mhc/common.py:109`))
- **Mechanism/reference/risk:** Separate tiled coefficient/apply pipelines and cross-feature-block backward reductions. **Reference feasibility: medium–hard (opinion):** direct float64 transcription plus automatic differentiation of all weights. Risks include many gradient leaves, stopped gradients through permutations, bf16 intermediates, and relatively loose existing 2–5% comparisons.

## 8. Sort-free MoE router top-k — forward

- **Computation/use:** Select descending top-k scores and lowest-ID ties using repeated max-and-mask passes. `TPU_MOE_ROUTER_TOPK=rowmax` selects it instead of `jax.lax.top_k`; correction-bias selection remains supported. (kernel (`tpu-refs/tpu-inference/tpu_inference/kernels/router_topk.py:39`), router call site (`tpu-refs/tpu-inference/tpu_inference/layers/common/moe_router.py:64`))
- **Upstream/shapes:** Tests use 64 experts, top-4, rows `1,8,37,64,128`, forced ties, and NaN rows, comparing against `jax.lax.top_k`. (tests (`tpu-refs/tpu-inference/tests/layers/common/test_moe_routing_opts.py:58`))
- **Headroom:** A source comment says max plus min-index is **2× faster than variadic argmax** for at least 128 rows; this concerns an internal implementation choice, **not end-to-end XLA headroom. FAILED: no independent router timing.** (comment (`tpu-refs/tpu-inference/tpu_inference/kernels/router_topk.py:66`))
- **Mechanism/reference/risk:** Avoids a full sort and VREG-spilling variadic reduction. **Reference feasibility: easy (opinion):** stable float64 argsort or explicit k-pass selection. Preserve NaN poisoning, `-inf`/sentinel handling, descending order, and lowest-index ties.

## 9. DeepSeek-V4 compress/normalize/RoPE/store — forward

- **Computation/use:** Project and save compressor state, then compress, normalize, apply RoPE, quantize where configured, and write paged compressed-KV caches. The wrapper deliberately shares page geometry between both kernels. (wrapper (`tpu-refs/tpu-inference/tpu_inference/kernels/experimental/deepseek_v4/compress_and_store/compressor_v1.py:45`), calls (`tpu-refs/tpu-inference/tpu_inference/kernels/experimental/deepseek_v4/compress_and_store/compressor_v1.py:262`))
- **Upstream/shapes:** HCA, CSA, and CSA-Indexer cover head dimensions 512/512/128, compression ratios 128/4/4, and quantization blocks 0/64/128. (configuration (`tpu-refs/tpu-inference/tpu_inference/kernels/experimental/deepseek_v4/compress_and_store/config.py:48`))
- **Headroom:** **FAILED: no measured kernel-versus-XLA speedup was found.**
- **Mechanism/reference/risk:** Four-way subslot packing, 128-byte lanes, byte-transposed fp32 state, and paged uint8 caches. (layout (`tpu-refs/tpu-inference/tpu_inference/kernels/experimental/deepseek_v4/compress_and_store/config.py:15`)) **Reference feasibility: hard (opinion)**, although upstream JAX references exist. Main risks are FP8 quantization and signed zero, RoPE pairing, cache aliasing, overlap state, ragged boundaries, and wrong-page writes. This is compression/storage, not the existing sparse-MLA attention task.

## 10. Ring all-gather matmul — forward

- **Computation/use:** Evaluate `all_gather(x[M/TP,K]) @ y[K,N/TP]`; the benchmark names Llama-70B TP shapes and sweeps `M=256,1024,8192`, defaulting to fused gate/up `N=57344`. (benchmark (`tpu-refs/tpu-inference/scripts/benchmarking/kernels/benchmark_all_gather_matmul.py:14`))
- **Upstream/shapes:** The kernel test requires exactly eight devices, bf16, `M=1024`, `BK=BN=1024`, `grid_k/grid_n∈{1,2,3}`, both RHS layouts, and ten repetitions for races. (test (`tpu-refs/tpu-inference/tests/kernels/collectives/all_gather_matmul_kernel_test.py:20`))
- **Headroom:** The benchmark currently registers only its XLA implementation. **FAILED: no recorded custom-kernel result, v7x timing, or production model call site was located.** (benchmark registry (`tpu-refs/tpu-inference/scripts/benchmarking/kernels/benchmark_all_gather_matmul.py:43`))
- **Mechanism/reference/risk:** Bidirectional ring exchange, semaphores, asynchronous HBM/VMEM copies, double buffering, and overlapped MXU accumulation. (kernel (`tpu-refs/tpu-inference/tpu_inference/kernels/collectives/all_gather_matmul.py:31`)) **Reference feasibility: easy (opinion):** globally concatenate shards, then float64 dot. Risks are eight-device availability, race coverage, sharding mistakes, and tuning transfer.

## One-line rejections

- **Small-batch FP8 MoE (`moe_lowtok`):** Reject—despite source-comment crossover timings, its routed expert forward substantially duplicates `fused_expert_parallel_moe_fwd`. (kernel (`tpu-refs/tpu-inference/tpu_inference/kernels/experimental/moe_lowtok/kernel.py:20`))
- **Standalone causal conv1d:** Reject—the stronger retained GDN task already includes convolution and persistent state.
- **Ragged KV-cache update v2:** Reject—straightforward asynchronous slices, but **FAILED: no production call site or headroom found**. (kernel (`tpu-refs/tpu-inference/tpu_inference/kernels/ragged_paged_attention/v2/ragged_kv_cache_update.py:18`))
- **Blockwise quantized matmul:** Reject pending repair—the production wrapper explicitly disables the kernel path because of concerning NaN issues. (call site (`tpu-refs/tpu-inference/tpu_inference/layers/common/linear.py:219`))
- **N:M structured-sparse matmul:** Reject—it reconstructs a dense matrix in VMEM, benefits only memory-bound workloads, and **FAILED: no production call site or measured speedup found**. (kernel (`tpu-refs/tpu-inference/tpu_inference/kernels/structured_sparse_matmul/v1/spmm.py:14`))
- **Matmul-reduce-scatter:** Reject—only an XLA benchmark baseline was located; **FAILED: no upstream custom kernel/test**.
- **Canonical full log-softmax:** Reject—too close to existing linear-softmax-cross-entropy; retain only the distinct gathered-logprob interface.
- **Fixed LM head:** Reject as separate—it would duplicate the retained padded-matmul mechanism and gathered-logprob workload.
- **Zero-TIM canonical RPA attention:** Reject—duplicates `ragged_paged_attention`.
- **DeepSeek-V4 fused MHC post/pre:** Reject—substantially duplicates the more testable MaxText mHC-lite candidate.
- **SparseCore A2A/ring ragged sort:** Reject as separate—retain the TensorCore sort task and standalone SparseCore gather-reduce primitive instead.

---

# Part 6: megakernels on TPU (2026-11-24)

A megakernel runs a whole layer stack, or a whole decode step, as one long-lived kernel instead of one
kernel per operator. Three pi (Kimi) readers covered our own TPU megakernels in `sglang-torchtpu`
(local clone at 9836f74c7a) and the public GPU and TPU work; their raw reports follow this summary.
Numbers marked "verified" were re-read by Claude at the source; judgments are Claude's.

## What exists in our serving stack

| Megakernel | What one call covers | Size | Measured result |
|---|---|---|---|
| Kimi-K3 (`sglang_tpu/k3_megakernel/`) | All 93 decoder layers (KDA/MLA attention, MoE, cache updates, cross-rank reductions), 4 hosts / TP32; embeddings and LM head outside | ~13,000 lines | Batch-1 decode 3.68-3.97 ms/token vs 7.81-7.94 ms default (2.1x); 1.42-1.92 ms with DSpark speculation (4.1-5.5x); prefill about 5x slower (1.0 s vs 0.2 s per 1k tokens). Verified, `docs/cookbook/autoregressive/Moonshotai/Kimi-K3.mdx:745-760`. Serves one request at a time |
| GLM-5.3-Flash (`sglang_tpu/glm_flash_megakernel/`) | A whole target step: embedding, all layers, LM head, vocab all-gather; decode and MTP verify, TP8 | ~4,700 lines | Used for verify up to 128k context only; at 1M "every step on the kernel was slower" (verified, `agentx_1m.py:25-26`). No isolated megakernel-vs-default comparison found |
| Muse Spark 816B-A42B (`sglang_tpu/muse_megakernel/`) | All 62 layers at decode in one `pallas_call` per device, TP8 one host; prefill is a composition, not one call | ~16,000 lines | No decode comparison against the per-operator path recorded; the megakernel-style prefill is 8-9% slower than native TP8 (357 vs 330 ms at 4096 rows, verified README:243-248) |

## What the evidence says

- **Same pattern as on GPUs.** Megakernels win at batch-1 decode and verify, and lose at prefill and at
  long context or larger batches. Public GPU work reports 1.2x to 2x at batch 1, falling to 1.0x to
  1.3x by batch 8 to 16 (Hazy Research, FlashFormer, Cohere, Mirage, ForgeMegakernel).
- **On TPU the win is not launch overhead.** XLA already compiles whole programs. What the TPU
  megakernels buy is overlap across layer boundaries: next-layer weights stream into VMEM rings while
  the current layer computes, collectives are remote DMAs inside the kernel with fixed-order FP32
  reduction, and state writeback drains in the background.
- **The costs are large and recurring.** Thousands of lines per model with hard-coded dimensions; VMEM
  within a few MiB of the 64 MiB limit; instruction-memory overflow; a single compile bucket of about
  15 minutes (GLM, source comment); and correctness bugs that only end-to-end accuracy caught (GLM
  128-column tiles gave GSM8K 0.44; a Muse configuration gave 25% error on one row and is disabled).

## What it means for the benchmark (Claude's opinion)

- **Whole-model megakernels are poor tasks** as they stand: private weights, multi-host meshes,
  serving-pool layouts, and model-level validation.
- **A synthetic layer-stack decode task is the closest match** to what GPU megakernel benchmarks
  measure: a small dense decoder (Llama-3.2-1B shaped, random weights, 16 layers) at batch 1 to 8 with a
  KV cache, a float64 NumPy reference, and a `lax.scan`-over-layers XLA baseline. It tests cross-layer
  weight streaming, the mechanism our megakernels rely on, without private weights. No shipped TPU
  kernel exists for it, so headroom is unproven until someone writes one.
- **Bounded pieces of the existing megakernels make better near-term tasks:** the Kimi-K3 KDA decode
  step (the KDA counterpart to `gdn_decode_conv_state`), deterministic DSA top-k selection with a
  lowest-index tie rule, and Muse Spark's `attn_out` stage (output projection, collectives, gated
  residual, router, pre-expert norm at TP8), which needs a sharded harness first.
- **ForgeMegakernel's cell schema is worth copying** for any megakernel track: model, phase,
  batch/tokens, context, precision, mesh, timing scope, required bytes, accuracy, compile cost.

---

<!-- slice: mk_k3glm -->
### What it fuses (operators, layers, whole step; prefill vs decode)

**Kimi-K3** fuses the complete 93-layer text decoder—attention-residual mixing, norms, KDA/MLA attention, dense MLP/MoE, cache/state updates, cross-rank reductions, and final norm—into one multi-device Pallas call. Serving computes embeddings and `lm_head` outside; the standalone kernel also has an optional fused greedy head, but serving explicitly disables it. (stack.py:1-22 (`sglang-torchtpu-top/sglang_tpu/k3_megakernel/kernel/stack.py:1`), hooks/k3_megakernel.py:1-25 (`sglang-torchtpu-top/sglang_tpu/hooks/k3_megakernel.py:1`), ops.py:459-470 (`sglang-torchtpu-top/sglang_tpu/k3_megakernel/ops.py:459`))

It handles batch-one decode, batch-one prefill chunks, and DSpark/DFlash target verify. Verify can process rows together while emitting per-row KDA checkpoints; prefill normally uses eight-token blocks. The draft model is separate. Serving is restricted to one request, no radix cache, and decode batch size one. (ops.py:1-14 (`sglang-torchtpu-top/sglang_tpu/k3_megakernel/ops.py:1`), stack.py:505-511 (`sglang-torchtpu-top/sglang_tpu/k3_megakernel/kernel/stack.py:505`), server_mk.py:1-45 (`sglang-torchtpu-top/benchmark/tpu/recipe/configs/kimi_k3/server_mk.py:1`))

**GLM-5.3-Flash** fuses a complete **target step** of `n_req × n_query` rows: embedding, decoder layers, final norm, sharded LM head, and vocab all-gather. It supports plain decode (`Q=1`) or NEXTN/MTP target verify (`Q>1`); prefill and ineligible steps use the ordinary model. Unlike K3, it owns no persistent state between calls: serving’s paged KV/index pools and committed KDA states are inputs, and new rows/checkpoints are outputs. (decode.py:1-8 (`sglang-torchtpu-top/sglang_tpu/glm_flash_megakernel/kernel/decode.py:1`), ops.py:315-333 (`sglang-torchtpu-top/sglang_tpu/glm_flash_megakernel/ops.py:315`), runner.py:194-218 (`sglang-torchtpu-top/sglang_tpu/glm_flash_megakernel/kernel/runner.py:194`))

It is not literally one launch for the entire host-visible step: a compiled input-preparation op replaces approximately 15 eager launches, a separate local kernel writes nope/conv rows, and XLA scatters raw records and large temporal checkpoints. (ops.py:27-76 (`sglang-torchtpu-top/sglang_tpu/glm_flash_megakernel/ops.py:27`), writeback.py:1-12 (`sglang-torchtpu-top/sglang_tpu/glm_flash_megakernel/kernel/writeback.py:1`))

### How it works on TPU (scheduling, phases, VMEM/HBM use, DMA, semaphores, cross-core / cross-chip sync, weight streaming)

**K3 scheduling and memory.** Layer 0 is straight-line; layers `1..L-1` use `pl.loop`, selecting KDA versus MLA through `lax.cond` and SMEM tables, making 93 layers compile like the 13-entry pattern. Weights are HBM-resident, layer-stacked families streamed through named VMEM double buffers. Small per-layer tensors share an f32 slab fetched into parity slots. During layer `l`’s MoE, the kernel prefetches layer `l+1`’s slab, attention auxiliaries/projections, and KDA state, while draining asynchronous KDA writeback. MoE ring growth prioritizes router → latent-down → latent-up → shared gate/up; optional late prefetch starts MoE rings once attention’s output reduction begins, when the source describes HBM as idle. (stack.py:1-22 (`sglang-torchtpu-top/sglang_tpu/k3_megakernel/kernel/stack.py:1`), stack.py:414-418 (`sglang-torchtpu-top/sglang_tpu/k3_megakernel/kernel/stack.py:414`), stack.py:1507-1537 (`sglang-torchtpu-top/sglang_tpu/k3_megakernel/kernel/stack.py:1507`), stack.py:1794-1811 (`sglang-torchtpu-top/sglang_tpu/k3_megakernel/kernel/stack.py:1794`))

Unpadded scratch is capped at 52 MiB against a 64 MiB compiler limit: the source reports 53.6 MiB overflowing by 0.2 MiB after tile/Mosaic padding, leaving approximately 1.5 MiB margin. (stack.py:414-418 (`sglang-torchtpu-top/sglang_tpu/k3_megakernel/kernel/stack.py:414`), stack.py:2165-2173 (`sglang-torchtpu-top/sglang_tpu/k3_megakernel/kernel/stack.py:2165`))

**K3 synchronization.** Remote-DMA collectives reduce within a host and then across hosts, so TP32 uses two dependent rounds rather than a 31-peer fan-out; the roughly 44 GB/s/core egress figure is a **source comment**, not an end-to-end measurement. Reductions accumulate in f32 in fixed peer order; transport can be bf16. Receive pads alternate by round parity, DMA semaphores track transfers, and an entry barrier prevents remote writes before peers’ VMEM is live. (collectives.py:1-39 (`sglang-torchtpu-top/sglang_tpu/k3_megakernel/kernel/collectives.py:1`), config.py:1-36 (`sglang-torchtpu-top/sglang_tpu/k3_megakernel/config.py:1`))

**GLM scheduling and memory.** Its repeating four-layer period is DSA+MoE followed by three KDA+MoE layers, executed in a rolled `lax.fori_loop` by default. Each layer performs attention-residual mixing, norm, attention, combine, FFN mixing, MoE/dense MLP, and combine. K-major weight rings, parity slab DMA, and next-layer prefetch overlap streaming with computation. (decode.py:2170-2308 (`sglang-torchtpu-top/sglang_tpu/glm_flash_megakernel/kernel/decode.py:2170`))

Phase-exclusive arena views reuse storage for DSA gathers, KDA states, and gate weights. Numerous DMA semaphore arrays protect weight, pool, slab, and collective transfers. Ordinary output collectives use bf16 reduce-scatter/all-gather transport with f32 reduction; context-parallel DSA assigns contiguous score ranges to chips, exchanges absorbed queries, merges exact top-k thresholds using at most 40 binary-search iterations, resolves threshold ties deterministically by chip order, and merges attention partials. (decode.py:330-443 (`sglang-torchtpu-top/sglang_tpu/glm_flash_megakernel/kernel/decode.py:330`), decode.py:602-668 (`sglang-torchtpu-top/sglang_tpu/glm_flash_megakernel/kernel/decode.py:602`), decode.py:1152-1184 (`sglang-torchtpu-top/sglang_tpu/glm_flash_megakernel/kernel/decode.py:1152`), decode.py:1415-1472 (`sglang-torchtpu-top/sglang_tpu/glm_flash_megakernel/kernel/decode.py:1415`))

### Measured results (each number with conditions and source)

K3’s **standalone server**, not the sglang scheduler, runs 32 draft+verify rounds per device call on four tpu7x hosts/TP32. The documented command uses FP8 dense weights, paired output projection, 48 expert replicas, and bf16 cross-host transport. TPOT uses random token IDs; real-text decode rate uses 20 GSM8K questions. (Kimi-K3.mdx:737-771 (`sglang-torchtpu-top/docs/cookbook/autoregressive/Moonshotai/Kimi-K3.mdx:737`))

| Workload, one request | Megakernel + DSpark | Megakernel only | Default path |
|---|---:|---:|---:|
| 1k in / 8k out | 1.42 ms TPOT, 5.5× | 3.80 ms, 2.1× | 7.86 ms |
| 1k in / 1k out | 1.52 ms, 5.1× | 3.68 ms, 2.1× | 7.81 ms |
| 8k in / 1k out | 1.92 ms, 4.1× | 3.97 ms, 2.0× | 7.94 ms |
| GSM8K chat | ≈759 tok/s, ≈6×; accept 5.58 | ≈270 tok/s | ≈127 tok/s |

Full GSM8K is reported at **0.978**, with accept length **5.65**. A three-token prompt without DSpark takes **3.62 ms/token**. Megakernel prefill is slower: approximately **1.0 s/1k** and **8 s/8k**, versus **0.2 s/1.5 s** on the default path. These are cookbook measurements; no raw benchmark artifacts accompany the table. (Kimi-K3.mdx:750-763 (`sglang-torchtpu-top/docs/cookbook/autoregressive/Moonshotai/Kimi-K3.mdx:750`))

The separate general-serving DSpark result—**4.19 ms TPOT, 239 tok/s**, accept length 4.2–4.6 at 8k/1k—is **not** a megakernel result. (Kimi-K3.mdx:706-718 (`sglang-torchtpu-top/docs/cookbook/autoregressive/Moonshotai/Kimi-K3.mdx:706`))

For GLM, the AgentX recipe records one-hour measurements at full 1M context, one host/TP8, simulated accept length 3.5, and megakernel verify only through 128k context: **4,804 / 6,707 / 7,964 / 7,040 tok/s per chip** at concurrency **1/4/8/16**. Running every step on the kernel at 1M was slower. These are system-level recipe-comment results, not isolated TPOT or a megakernel ablation. (agentx_1m.py:1-27 (`sglang-torchtpu-top/benchmark/tpu/recipe/configs/glm_5_3_flash/experimental/agentx_1m.py:1`), agentx_1m.py:57-65 (`sglang-torchtpu-top/benchmark/tpu/recipe/configs/glm_5_3_flash/experimental/agentx_1m.py:57`))

**FAILED:** the GLM nightly file contains no measured 8k/1k throughput value or numerical threshold—only the 8192/1024, concurrency-one workload. Its **905–1113 s** observation is checkpoint loading, followed by compilation, not compile time. (test_tpu_perf_glm_5_3_flash_mtp_mk.py:1-75 (`sglang-torchtpu-top/test/registered/perf/tpu/test_tpu_perf_glm_5_3_flash_mtp_mk.py:1`))

### How it is tested (numerics, configs)

K3’s single-core DSA test checks byte-identical quantized records and index-cache updates; top-2048 equality except threshold ties; and dense masked MLA against native sparse MLA. Decode contexts are **2048/2049/3001/8192**, eight-row contexts **2050/8192**, with an explicit tie case at 8000. Attention uses relative tolerance **1e-2**, while the source records observed differences of **1.4–1.9e-3**. (test_k3_megakernel_dsa_stage.py:1-17 (`sglang-torchtpu-top/test/registered/tpu/unit/test_k3_megakernel_dsa_stage.py:1`), test_k3_megakernel_dsa_stage.py:262-277 (`sglang-torchtpu-top/test/registered/tpu/unit/test_k3_megakernel_dsa_stage.py:262`), test_k3_megakernel_dsa_stage.py:373-432 (`sglang-torchtpu-top/test/registered/tpu/unit/test_k3_megakernel_dsa_stage.py:373`))

CPU hook tests cover flag-off behavior, owned-weight replacement, startup guards, and batch-one decode/17-token extend/eight-row verify routing; batch-two cases must raise. K3.1 tests additionally cover checkpoint-expert remapping and packed DSA layouts. (test_k3_megakernel_hooks.py:36-123 (`sglang-torchtpu-top/test/registered/unit/hardware_backend/tpu/test_k3_megakernel_hooks.py:36`), test_k3_megakernel_k31_layout.py:1-20 (`sglang-torchtpu-top/test/registered/tpu/unit/test_k3_megakernel_k31_layout.py:1`))

GLM’s registered tests are principally structural: static VMEM fitting for `(Q,B)=(1,1),(1,16),(4,1),(4,16)` at 16k context, bucket coverage, EP>1 rejection, pool-stride agreement, closing-pool selection, and radix-state bookkeeping. The nightly supplies an end-to-end serving run but no checked-in numerics gate. (test_glm_flash_megakernel_config.py:94-119 (`sglang-torchtpu-top/test/registered/unit/hardware_backend/tpu/test_glm_flash_megakernel_config.py:94`), test_glm_flash_megakernel_hooks.py:16-60 (`sglang-torchtpu-top/test/registered/unit/hardware_backend/tpu/test_glm_flash_megakernel_hooks.py:16`))

### Costs and limits (lines of code, model-specific coupling, compile time, failure modes)

A manual count gives **7,837 lines across 12 K3 stack/kernel-stage files**—including 2,175 in `stack.py`—and **4,715 across nine substantive GLM implementation files**, including 2,362 in `decode.py` and 831 in `phases.py`. These are scoped counts, not whole-package `cloc` results. (K3 stack.py:1-22 (`sglang-torchtpu-top/sglang_tpu/k3_megakernel/kernel/stack.py:1`), GLM decode.py:1-8 (`sglang-torchtpu-top/sglang_tpu/glm_flash_megakernel/kernel/decode.py:1`), phases.py:1-12 (`sglang-torchtpu-top/sglang_tpu/glm_flash_megakernel/kernel/phases.py:1`))

Both are tightly checkpoint/layout-specific. K3 hard-codes dimensions such as hidden 7168, 896 experts, and top-k 16; GLM refuses missing or disagreeing checkpoint fields rather than borrowing defaults. K3 requires power-of-two host/lane topology; GLM requires EP=1 and currently caps serving at 16 rows, falling back for oversized batches or contexts. (config.py:59-72 (`sglang-torchtpu-top/sglang_tpu/k3_megakernel/config.py:59`), GLM config.py:1-17 (`sglang-torchtpu-top/sglang_tpu/glm_flash_megakernel/config.py:1`), GLM ops.py:93-107 (`sglang-torchtpu-top/sglang_tpu/glm_flash_megakernel/ops.py:93`))

K3 reserves an arbitrary **6 GiB HBM margin** for non-layer weights, pools, vision, and activations. A source comment records a **462 MB, 0.50 ms/step** relayout on a 13-layer TP8 proxy and **estimates approximately 1.1 ms** for 93-layer TP32 before padding the scale layout to 16 rows. **FAILED:** no K3 compile-time measurement was found. (K3 ops.py:45-53 (`sglang-torchtpu-top/sglang_tpu/k3_megakernel/ops.py:45`), K3 ops.py:201-203 (`sglang-torchtpu-top/sglang_tpu/k3_megakernel/ops.py:201`))

GLM documents approximately **36 MiB VMEM spill** for a 32-row period-loop body and tens of MiB when unrolling union entries. Its disabled 128-column tiles produced wrong results: **GSM8K 0.44** at one request and **1.4–1.8 relative error** at 4–16 rows on 2026-11-12. Invalid DMA ring depth can put two transfers on one semaphore, corrupting results and halting the core. The precompile docstring says a 32-row bucket takes approximately **15 minutes**; that is a source observation, not a CI timing, and the 32-row bucket is not built by default. (decode.py:61-131 (`sglang-torchtpu-top/sglang_tpu/glm_flash_megakernel/kernel/decode.py:61`), decode.py:2139-2142 (`sglang-torchtpu-top/sglang_tpu/glm_flash_megakernel/kernel/decode.py:2139`), GLM ops.py:169-217 (`sglang-torchtpu-top/sglang_tpu/glm_flash_megakernel/ops.py:169`), GLM ops.py:369-376 (`sglang-torchtpu-top/sglang_tpu/glm_flash_megakernel/ops.py:369`))

### Benchmark-task fit (opinion): could part of it become a task with a numpy reference and an XLA baseline? Which part, at what shapes?

**(Opinion) Best task: one K3 KDA recurrence step.** Extract `kda_core` and `kda_core_rows`, excluding projections, output projection, collectives, and weight streaming. Inputs are projected `qkv/a/b/gate`, convolution and recurrent states, and small per-head parameters; outputs are normalized activation, updated convolution state, final recurrent state, and—for row mode—every row checkpoint. The operation is self-contained pure JAX with explicit numerical semantics. (kda.py:38-143 (`sglang-torchtpu-top/sglang_tpu/k3_megakernel/kernel/stages/kda.py:38`), kda.py:180-212 (`sglang-torchtpu-top/sglang_tpu/k3_megakernel/kernel/stages/kda.py:180`))

**(Opinion) Proposed shapes:** head dimension **128**, `eps=1e-5`, and `(R,H) = (1,3), (8,3), (1,12), (8,12)`. Three heads correspond to 96 heads over TP32; twelve exercise the supported TP8 split. `R=1` targets decode and `R=8` target verify. The NumPy reference should implement f32 causal convolution+SiLU, L2 normalization, bounded decay, sequential delta-rule updates, output RMS/sigmoid gating, and explicit bf16 rounding of contraction operands. The XLA baseline should be a straightforward jitted `jnp`/`lax` implementation with identical rounding, compared against an optimized single-core Pallas implementation; include state input/output DMA in steady-state timing and report compilation separately. Treat `mxu=True` and `fast=True` as distinct numerical variants, not the reference default. (kda.py:53-143 (`sglang-torchtpu-top/sglang_tpu/k3_megakernel/kernel/stages/kda.py:53`), kda.py:214-239 (`sglang-torchtpu-top/sglang_tpu/k3_megakernel/kernel/stages/kda.py:214`))

**(Opinion) A useful second task** is deterministic DSA selection over precomputed f32 scores: `R∈{1,8}`, contexts **2048/8192/16384**, **K=2048**, with an explicit lowest-token-index tie rule. NumPy sorting is a simple reference; XLA `lax.top_k` is the baseline. This isolates scan/threshold/tie work without requiring MLA weights or paged attention. The existing tests already exercise most of these contexts but currently permit different threshold-tie selections. (test_k3_megakernel_dsa_stage.py:144-156 (`sglang-torchtpu-top/test/registered/tpu/unit/test_k3_megakernel_dsa_stage.py:144`), test_k3_megakernel_dsa_stage.py:262-277 (`sglang-torchtpu-top/test/registered/tpu/unit/test_k3_megakernel_dsa_stage.py:262`))

**(Opinion) Whole-stack megakernels are poor benchmark tasks**: they require private-scale weights, exact serving-pool layouts, multi-rank remote DMA, many compiled buckets, and end-to-end model validation. GLM’s writeback is similarly better suited to a DMA/layout microbenchmark than a NumPy-versus-XLA numerical task.

---

<!-- slice: mk_muse -->
Read-only inspection of commit `9836f74c7ae127d763d8766e655086d084ea0b99` (HEAD resolution (`sglang-torchtpu/.git/refs/heads/true-on-policy/prototype:1`)). Performance numbers below are source-reported, not independently rerun.

### What it fuses (operators, layers, whole step; prefill vs decode)

**Model.** The serving target is named `Muse-Spark-Open-816B-A42B-NVFP4`: a 62-layer, hidden-8192 transformer with 128 query heads, 16 KV heads, head dimension 64, and hybrid sliding-window/full attention; 46 layers use a 2048-token window. Each sparse MoE layer has 256 routed experts, top-k 8, expert intermediate width 4096, and no shared experts. The configuration allows 1,048,576 positions and vocabulary size 202,048 (model config (`sglang-torchtpu-top/python/sglang/srt/configs/muse_spark.py:16`), serving recipe (`sglang-torchtpu-top/benchmark/tpu/recipe/configs/muse_spark/server.py:1`)). Muse-specific numerics include zero-centered RMSNorm gains, input-scaling post-FFN/post-expert norms, norm-preserving gated residuals, and a replicated fp32 sigmoid router with correction bias (model implementation (`sglang-torchtpu-top/sglang_tpu/models/muse_spark.py:120`), router (`sglang-torchtpu-top/sglang_tpu/models/muse_spark.py:487`)).

**Decode / target verify.** One grid-less `pallas_call` per device executes **all 62 decoder layers plus final norm**: paged attention, output projection, gated residuals, router, pooler/unpooler, expert FFNs, post-expert norm, and MoE combine. TP reductions are in-kernel remote DMAs. This is not an entire inference step: embeddings are inputs; new-K/V scatter is a second local kernel; LM head, logits, sampling, and the DFlash draft remain outside (decode kernel (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/decode/tp/kernel.py:1`), operator boundary (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/ops.py:1`)). Decode supplies one row per request; DFlash target verify supplies a causal block per request.

**Prefill.** TP prefill executes every layer of one extend chunk, but as a jitted `shard_map` composing batched ragged paged attention, separate fused `attn_out`/`post_moe` Pallas calls, and fused-RS expert-TP MoE—not one monolithic Pallas call (prefill map (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/prefill/tp/__init__.py:2`)). SP+EP prefill instead shards rows across ranks, exchanges attention outputs, runs replicated output/pool projections, dispatches `(row, slot)` pairs to whole-expert owners, and returns bf16 expert outputs (SP+EP program (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/prefill/spep/program.py:1`)). EP decode reuses the row-tiled decode kernel with either ragged-all-to-all or small-step gather experts (EP decode (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/decode/spep/kernel.py:1`)); EP decode and SP+EP prefill are not wired for serving at this revision (program status (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/README.md:13`)).

### How it works on TPU (scheduling, phases, VMEM/HBM use, DMA, semaphores, cross-core / cross-chip sync, weight streaming)

Decode streams K-major fp8 attention, output, pooler, and unpooler tiles through one static VMEM ring; the bf16 router is handled separately. Prefetch crosses projection and layer boundaries, with depth at most `slots - 1`, optional column/K rotation, and deferred refills (weight plan (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/common/plan.py:18`), ring (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/common/stream.py:14`)). Selected expert slabs and scales have their own asynchronous DMA ring. KV is read from paged pools; current-step K/V attends from VMEM. Large row-tiled steps also use explicit HBM scratch because Mosaic scratch allocation covers VMEM, SMEM, and semaphores only (expert streaming (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/decode/tp/tiled_moe.py:51`), scratch (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/decode/tp/kernel.py:155`)).

The described collective topology is one host: four chips × two cores in a 2×2 chip grid. `direct` uses one-hop all-peer sends for latency; `pair` relays cross-chip then partner-core; `grid` uses two cross-chip phases plus partner exchange for bandwidth. Each collective kind owns pads and send/receive semaphores, preventing a later round from satisfying an earlier wait. `GridColl` alternates x/y order by core parity and implements a mesh barrier with semaphore signal/wait (routes and synchronization (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/common/coll.py:1`), grid barrier (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/common/coll.py:486`)).

`run_pipeline` software-pipelines row tiles: later stages issue first, sends overlap subsequent compute, and configurable idle iterations allow remote DMAs to land before dependent waits (pipeline (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/common/coll.py:680`)). SP+EP all-to-all moves aligned eight-row segments using local or remote asynchronous copies. Prefill sorts pairs by expert, packs e4m3 activations with row scales, and chunks sends/waits so expert FFNs overlap incoming dispatch and outgoing combine DMA (all-to-all (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/common/a2a.py:1`)).

### Measured results (each number with conditions and source)

- **Decode kernel sweep:** all 62 layers, xprof device time on the slowest chip, single-host 2×2×1, block-256 experts, fp8 SEQ_ALONG_LANE KV, uniform per-request context among 32k/256k/756k, and q=1/4/8 rows per request. EP gather beat all-to-all through 128 rows; its gap to TP was 1.3–1.5× at b1 and approximately 1.0× at q8/b8. All-to-all reached TP at 256 rows (q8×b32) (sweep conditions and results (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/README.md:231`)).
- **Decode VMEM plan:** for the cc16/q8 128-row plan on Anvil, depth-3/three-slot streaming declared 43.53 MiB under a 48 MiB budget and measured **42.3 ms at 16k context, 67.1 ms at 512k**. A five-slot alternative declared 48.28 MiB but reached 62.08 MiB scoped VMEM, exceeding the stated 62 MiB limit (source-comment measurement (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/ops.py:1148`)).
- **SMEM page tables:** at 1M context, q8/cc20/cc24 whole tables of 640/768 KiB were **10.8–16.9× slower** than window tables with bit-identical outputs; cc4–cc12 tables ≤384 KiB cost **0–1.1%**, using Anvil A/B device time (same source (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/ops.py:1160`)).

**Prefill:** all 62 layers, one 4096-row chunk of one request, xprof device time; SP+EP used the decode-EP layout. TP8/PP8 references used eight chips (conditions and table (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/README.md:241`)).

| Cached context | TP8 native | TP8 mk-prefill | SP+EP | PP8 W4A16, full pipeline |
|---|---:|---:|---:|---:|
| 0 | 330 ms / 12.8k tok/s | 357 ms / 11.5k | **143 ms / 28.7k** | 38.3k tok/s |
| 256k | ~520 ms / 7.9k | 568 ms / 7.2k | **350 ms / 11.7k** | 14.2k tok/s |
| 512k | ~710 ms / 5.8k | 781 ms / 5.2k | **558 ms / 7.3k** | 8.9k tok/s |
| 756k | ~900 ms / 4.6k | 982 ms / 4.2k | **755 ms / 5.4k** | 6.6k tok/s |

The Agentic recipe’s **4.05 accepted tokens for eight-token DFlash verify is simulated**, intended to compare speed independently of draft quality; it is not measured acceptance or end-to-end throughput (simulation settings (`sglang-torchtpu-top/benchmark/tpu/recipe/configs/muse_spark/agentic.py:39`)).

### How it is tested (numerics, configs)

Decode numerics run TP8 with seeded serving-layout weights and a teacher-forced CPU decoder over fused-bf16, SAL-bf16, and SAL-fp8 KV; decode and q4/q8 verify; short, 20k, and 70k contexts. They check every layer’s residual, written KV, final norm, routing except near ties, and bit identity for exact-by-construction flags (coverage (`sglang-torchtpu-top/test/registered/tpu/unit/test_muse_megakernel_numerics.py:1`)). Per-row relative-error bounds are **1%/2%** for layer 0/later layers, mean bounds **0.6%/1.3%**, final-norm bound **1%**, and router near-tie exclusion `2e-3` (tolerances (`sglang-torchtpu-top/test/manual/tpu/test_muse_megakernel_numerics.py:57`)).

Prefill tests use block-256 FP4 experts, fp8 SAL pools, one/two-request chunks, 384-row and served 4096-row cases, padded rows, 0/128k contexts, FP8 gathers, and repeat/stacked-expert bit identity (cases (`sglang-torchtpu-top/test/manual/tpu/test_muse_mk_prefill_numerics.py:64`)). Source-reported maximum row errors were **2.6% FP4 / 3.6% FP8**, with means **1.6–1.8% / 2.7–3.0%**; acceptance bounds are 5% per row and 3.5% mean (reported errors and tolerances (`sglang-torchtpu-top/test/manual/tpu/test_muse_mk_prefill_numerics.py:38`)).

A serving regression reduced GSM8K from about **0.95 to 0.47** when 3-D expert scales were reshaped in the SP+EP program; its regression now requires 3-D and 4-D scale paths to match bit-for-bit (regression (`sglang-torchtpu-top/test/registered/tpu/unit/test_gmm_v2_kernel.py:456`)). Separately, full serving calibration on 2026-10-24 reported **97.65% over all 1,319 GSM8K questions**; this is not isolated-megakernel accuracy (calibration (`sglang-torchtpu-top/test/registered/tpu/e2e/test_tpu_muse_spark_pd_singlehost_overload.py:165`)).

### Costs and limits (lines of code, model-specific coupling, compile time, failure modes)

- My read-tool inventory counts **16,032 physical lines across 47 Python files**, including blanks, comments, and initializers; this is not logical LOC (implementation tree (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/`)).
- The code is tightly coupled to Muse’s norms/router/residuals, fused-RS expert layouts, hybrid KV pools, and TP8 topology. Prefill requires TP8 and 128-row alignment, or 16 for SP; non-contiguous FP4 layer ranges are rejected (configuration limits (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/common/config.py:443`), FP4 restriction (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/decode/tp/kernel.py:168`)).
- VMEM temporaries and spills can exceed declared scratch; extra compact-expert variants can overflow instruction memory into overlay swaps (planning limits (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/ops.py:1148`)). One paired-RS/streamed-Y configuration deterministically produced an approximately 25% error on one row at layer 3 in 192/256-row tests and is explicitly disabled (guard (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/common/config.py:419`)).
- Tests disable inductor/AOT caches because their keys omit Pallas kernel bodies, risking replay of stale executables (cache warning (`sglang-torchtpu-top/test/registered/tpu/unit/test_muse_megakernel_numerics.py:37`)).
- Eager execution of roughly 30 requantization ops per 32-expert chunk was estimated to add **~16 minutes to serving startup**; this is not megakernel compile time (requantization (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/common/expert_requant.py:24`)). **FAILED: no whole-megakernel compile-time measurement found in the inspected sources.**

### Benchmark-task fit (opinion): could part of it become a task with a numpy reference and an XLA baseline? Which part, at what shapes?

**(Opinion) Yes: extract `prefill/tp/attn_out.py` first.** It is already a standalone call fusing per-head RMS/gating, output projection, reduce-scatter/all-gather, gated residual, router top-k, pool projection and all-gather, and pre-expert norm (contract (`sglang-torchtpu-top/sglang_tpu/muse_megakernel/prefill/tp/attn_out.py:1`)). It captures substantial HBM/VMEM movement, GridColl synchronization, and software pipelining without requiring a prohibitively large NumPy expert-FFN reference.

Use one layer at full production geometry: TP8, `H=8192`, per-rank `qd=1024`, `He=4096`, per-rank pool width 512, 256 experts, top-k 8. Inputs are per-rank `o,g:[T,1024]` bf16, replicated `x:[T,8192]` f32, fp8 `wo/wp`, bf16 router, scales, gains, and bias. Check `x'`, gathered expert input, and 128-lane-padded IDs/weights. Construct correctness cases at **T=128 and 384**, including exact router ties and padded rows; time **T=4096**, with bf16 and fp8 expert-input gathers as separate workloads.

The float64 NumPy reference should explicitly emulate fp8 dequantization and bf16 rounding points, sum output-projection partials across ranks, apply the exact gated-residual/router formulas, and use lowest-expert-ID tie breaking. The XLA baseline should use sharded `jnp.dot`, `lax.psum`/`all_gather`, and iterative top-k; provide both straightforward materialized XLA and a row-tiled/sharded variant so the floor is not merely a naive baseline.

The harness currently wraps inputs with `jnp.asarray` and implementations with plain `jax.jit`, so a TP8 task needs a common `shard_map`/sharding adapter (harness (`tkb/harness.py:81`)). Calibrate tolerances on device, require exact IDs for crafted ties, use margin-separated random routing, and verify sensitivity to dropped reductions, wrong scales, missing norms, and incorrect tie breaking. **(Opinion)** The whole 62-layer decoder is a poor initial task; this slice has a clean oracle and production-scale work while preserving the mechanisms most worth optimizing.

---

<!-- slice: mk_lit -->
# Megakernels: evidence, limits, and a TPU benchmark proposal

**Scope:** public-source, read-only review; no new hardware measurements. Reported speedups use different models, precisions, timing scopes, and baselines, so they are not directly comparable.

## 1. What the evidence shows

**(Opinion)** The repeatable win is not “put everything in one launch.” It is **removing false dependencies and keeping weight, activation, and communication transfers in flight while useful compute proceeds**. Whole-model fusion is most compelling for low-batch decode; prefill and larger batches usually need data-movement scheduling more than launch elimination.

| System and fusion scope | Mechanism and measured result | Where gains shrink or fail |
|---|---|---|
| **[Hazy Research](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles): entire Llama-3.2-1B decode forward pass** | Per-SM instruction streams, paged shared memory, dependency counters, and weight prefetch. On one H100, 32-token prompt/128 generated tokens, it reports **78% memory-bandwidth utilization and >1.5×** over existing engines; vLLM/SGLang reach at most 50% on this workload. | Hand-specialized model and configuration. Shared-memory capacity and cross-SM synchronization become explicit scheduling problems. A systematic numerical-validation protocol is **FAILED: not found in the saved article**. |
| **[FlashFormer](https://arxiv.org/abs/2505.22758): whole Llama forward pass, decode only** | Python/Cheetah metaprogramming statically partitions work; a unified producer/consumer buffer overlaps later-layer loads with current computation. On H100, batch-1 BF16 Llama-3.1-8B is **8–20% faster than GPTFast and up to 61% over vLLM**, with CUDA Graphs enabled in baselines. Quantized 70B gains rise from **2% at short to 13% at long contexts**. | Larger models already overlap within operations and benefit less. Larger batches increase shared-memory pressure; deeper pipelines eventually stop helping. Four 64 KB stages do not fit, and five smaller stages are slower than four. Prefill was not measured because the authors treat it as compute-bound. |
| **[Cohere](https://cohere.com/blog/megakernels): full North Mini Code decode engine** | One CUDA file, task descriptors, per-SM scheduling, fine-grained barriers, and weight prefetch. On H100 BF16: **1.58× vLLM at batch 1**; at batch 8, **1.32× with real routing versus 1.14× with uniform routing**. Full serving gains are **1.25–1.41× average decode throughput**. | Gains shrink as batches provide more useful work. Current server is decode-only, caps batch at 8, and prefill pauses all decoding. Uniform routing is not a substitute for captured production routing. Shared-memory paging was abandoned because complexity, bugs, and overhead exceeded its benefit. |
| **[Mirage Persistent Kernel](https://arxiv.org/abs/2512.22219): compiler-generated whole-model/multi-GPU persistent kernel** | SM-level dependency graph, event-driven workers/schedulers, hybrid static/dynamic task launch, paged shared memory, and cross-task pipelining. BF16 serving on A100/H100/B200 reports up to **1.7×** over SGLang/vLLM; gains are strongest at batch 1. Cross-task pipelining gives **1.2–1.3×**, and fine-grained compute/communication overlap about **1.1×**. | Batch-16 results frequently fall to **1.0–1.3×**. Qwen3-8B needs 293 launches/token on B200: measured launch cost totals **1.1 ms eager versus 0.2 ms with CUDA Graphs**. Thus graph replay already removes much host-launch overhead; grid boundaries and lost overlap remain. Runtime reserves SMs for scheduling, and implementations total roughly 96K lines. |
| **[ForgeMegakernel](https://arxiv.org/abs/2609.12379): agent-generated whole decode step** | Progressive milestones require per-SM instruction streams, dependency counters instead of grid barriers, then shared-memory buffer pooling. Across 14 H100 tasks, 0.6B–13B models, it reports **50.5–85.9% MBU**, geometric-mean **1.21× over tuned SGLang and 1.54× over MPK**; inside SGLang GSM8K serving, **1.11×** at comparable accuracy. | Each kernel specializes batch/context, requiring multiple deployed kernels. Only H100 was evaluated. Median generation cost was **47 rounds, 14.7 agent-hours, 178M tokens, and $177 per kernel**. Naively prompted agents and fixed-rule MPK were slower than SGLang in its five-cell comparison. |
| **[AutoMegaKernel](https://arxiv.org/abs/2606.09682): automatically lowered Llama-family whole decode step** | Frozen persistent VM, structured schedule IR, monotonic counters, and correctness-gated autotuning. Int8 W8A16 beats CUDA-graphed BF16 cuBLAS by up to **1.33× on L4**, **1.25–1.27× on L40S**, and **1.19–1.23× on RTX 5090 Laptop**. | These headline wins are **precision-asymmetric**. Equal-precision BF16 trails graphed cuBLAS by about **13%**; generated kernels also trail on A100/H100. Int4 unpacking becomes compute-bound. Measurements use batch-1, position-0, empty-KV decode, omitting long-context attention cost. |
| **[Muse Spark](https://lmsys.org/blog/2026-11-05-muse-spark-open-ultrafast/): one attention+MoE layer per launch, not whole-model** | Aggressive weight/KV/expert prefetch, fine-grained synchronization, and cross-GPU overlap. Eight GB300s, one GSM8K request at a time: **517→1,109 tok/s (2.1×)**; one step falls from 1,450 to 97 kernels. | About 8,000 lines of CUDA/PTX. Kernels contain **215–314 KB** of machine code against an approximately 128 KB SM instruction cache; code warming and dry runs become necessary. Timestamp instrumentation costs **2.8% of a step**, though outputs remain bit-identical and instrumentation can be compiled out. |
| **[SambaNova Kernel Looping](https://arxiv.org/abs/2410.23668): fused decoder layers plus outer loop on SN40L RDU** | Removes synchronization between repeated invocations of the same fused layer kernel. Abstract reports up to **2.2× decode speedup** and over 90% of peak on 8/16 sockets. | **FAILED: full-paper evaluation text unavailable; only abstract-level claims are used.** This is dataflow-architecture evidence, not a GPU launch-cost measurement. |
| **[Ling-2.6 Fused MoE V2](https://lmsys.org/blog/2026-06-17-ling-2-6-tpu/): direct TPU evidence, layer-scope** | Pallas fuses scatter, expert FFN, and gather; keeps tokens/accumulators in VMEM, double-buffers weights, quantizes routed activations, and overlaps the shared expert. On 16 v7x chips/32 devices: prefill **5.16→2.42 ms**, decode **0.249→0.211 ms**; end-to-end prefill throughput **+24.8%**, decode **+18.5–35.3%**. | Decode already reaches about **80% HBM utilization**, limiting headroom. After overlap, FP8 packing, scale broadcast, layout conversion, MXU feed/drain, and the **64 MB VMEM** limit dominate. A 53% kernel-latency reduction becomes only about 25% end-to-end because another prefill kernel dominates. |

## 2. Correctness and reusable harness design

The strongest validation comes from **AutoMegaKernel and ForgeMegakernel**, not from final-token agreement alone:

- **AutoMegaKernel** validates DAG acyclicity, satisfiable joins, counter provenance, and per-worker topological order before launch. Across **7,160 adversarial schedules**, including 6,091 unsafe schedules, it reports zero false accepts. This is a static graph check, explicitly **not a mechanized proof**. Numerical gates include isolated operators, an independent CPU reference VM, logits, and generated-token agreement; latency is not emitted without correctness passing. ([source](https://arxiv.org/abs/2606.09682))
- **ForgeMegakernel** uses functional milestones, an independent float64-upcast reference, per-layer KV mid-state comparison, teacher-forced logit checks, precision requirements, poisoned unused KV, and per-request position tests. Its performance gate separately declares `kernel-only`, `step-no-sampling`, or `end-to-end`, derives required bytes on the host, and checks measured read amplification so a kernel cannot appear fast by skipping traffic. ([source](https://arxiv.org/abs/2609.12379))

**(Opinion)** Reuse Forge’s cell schema—model, phase, batch/tokens, context, precision, mesh, baseline/version, timing scope, required bytes, accuracy, and compile cost—and AutoMegaKernel’s immutable proposal → validate → correctness-gate → paired-measurement → keep/revert loop. Replace GPU-specific counter checks with TPU checks for shape legality, collective consistency, buffer ownership, and declared accumulation precision.

## 3. What changes on TPU

1. **Do not import GPU launch arithmetic.** PjRT compiles MLIR into an executable and launches it asynchronously. TorchTPU describes a TensorCore as effectively single-threaded: only one computation is dispatched at a time, so extra compute streams do not provide GPU-style concurrent small-kernel execution. DMA engines and SparseCore can, however, overlap transfers, sparse work, or collectives with TensorCore computation. No quantitative TPU equivalent of MPK’s per-launch timings was found. ([TorchTPU](https://arxiv.org/html/2610.24161v5))
2. **The optimization target is engine overlap and residency.** The useful TPU design space is VMEM lifetimes, HBM/ICI DMA pipelines, MXU tile shape, VPU layout/quantization work, and SparseCore overlap—not persistent SM interpreters.
3. **XLA is already a fusion baseline.** A custom Pallas call can also become an opaque boundary that prevents surrounding fusion/layout optimization. Static shape buckets add compile and program-size costs; standalone wins therefore require an unchanged-call-site composed check. These are explicit concerns in the local [rubric v8](rubrics.md).

**(Opinion)** A whole-model persistent TPU kernel is a poor first benchmark. A bounded MoE pipeline tests the demonstrated TPU mechanism while remaining implementable and independently checkable.

## 4. Proposed benchmark task: `fused_ep_moe_scatter_ffn_gather_fwd`

**(Opinion)** Benchmark one post-router expert-parallel MoE layer: route-token scatter → local FP8 SwiGLU expert FFN → weighted gather/combine. Supply routing indices and weights as inputs; exclude router quality and sampling.

- **Reference:** independent NumPy float64 implementation with explicit FP8 dequantization, routing order, reduction semantics, and output dtype. Test empty experts, repeated/skewed experts, ragged positions, tied indices, poisoned padding, every rank’s output, finiteness, and read-only input preservation. Calibrate tolerances against the strongest correct BF16/FP8 baseline rather than choosing an arbitrary loose threshold.
- **Baselines:** plain `jax.jit`/XLA with identical sharding and static shapes; additionally score against the fastest correct applicable Tokamax/grouped-matmul composition and shipped Fused MoE V2 control. Plain XLA alone is insufficient when a shipped kernel exists, per [rubric v8](rubrics.md).
- **Candidate correctness shape:** one device, `tokens=17, experts=8, top_k=2, hidden=256, ffn=512`.
- **Candidate timed shapes:** eight JAX devices, expert parallelism 8, `experts=64, top_k=4, hidden=4096, ffn=2048`, BF16 activations and per-channel FP8 weights:
  - prefill: `tokens=16,384`;
  - ordinary decode: `tokens=512`;
  - large decode/speculative-verification bucket: `tokens=2,048`.
  Include uniform and captured/skewed routing distributions; keep small cases correctness-only.
- **Measurements:** slowest-rank whole-mesh time, all raw samples, at least two fresh processes per side, paired interleaving, compile time/program size, and declared traffic bounds. Exclude compilation from steady-state timing but report it. Require correctness on every call and an unchanged-signature composed serving check; credit a win only when every production bucket and the composed case improve above measured noise.

**Expected value (opinion):** prefill offers the clearest headroom through VMEM residency and ICI/HBM/MXU overlap. Decode should show smaller gains and may already be HBM-saturated, as Ling demonstrates. These candidate shapes are **not admission-ready** until matched to an own-run production profile and an independently optimized hidden control, both required by the benchmark rubric.

---

# Part 7: more megakernels, and three new megakernel tasks (2026-11-25)

Two pi (Kimi) collectors looked for megakernels not covered in Part 6: one over public papers and
repos, one over our `sglang-torchtpu` clone (ce81c35fe3). Gains below are the authors' numbers under
their own conditions and are not comparable with each other. "FAILED" means the source did not give the
detail.

## New public work

| Work | What one call covers, and the cell | Reported gain |
|---|---|---|
| [Mixture-of-Kittens](https://arxiv.org/html/2609.36070#S4.SS1) | One expert-parallel MoE layer, forward and backward, BF16 and MXFP8, 2,048 tokens/GPU on 64 B300 (GB300 NVL72); Kimi-K2.7-Code, GLM-5.2, Qwen3.5-397B-A17B and DeepSeek-V4-Pro expert shapes | up to 2.37x MXFP8 forward, 1.78x backward vs the best of NCCL/DeepEP/HybridEP stacks; 1.41x in 512-GPU training |
| [Hazy Research throughput megakernel](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main) | Llama-70B, 8xH100 tensor parallel, mixed prefill/decode, paged KV | ShareGPT 19,170 -> 23,468 tokens/s (>22% over SGLang) |
| [MonoMoE](https://arxiv.org/abs/2609.04244) | Persistent weight-major FP8 routed-MoE decode (router, top-k, quantize, projections, combine), H200; shapes FAILED | up to 1.54x over vLLM Triton grouped GEMM; up to 18.7% lower time per output token |
| [MegaFlux](https://arxiv.org/abs/2610.00671) | Runtime expert replication inside EP MoE megakernels, 147 configs on 8xB200 | geomean 1.45x forward / 1.28x backward over fixed placement |
| [Weave](https://arxiv.org/abs/2611.27765) | EP MoE layer with routing-adaptive warp schedules, EP8 SM103/SM90, EP16 CDNA3 | 1.30x geomean on SM103 over DeepGEMM MegaMoE; 1.44x on CDNA3 over RCCL+AITER |
| [Weights That Stay](https://arxiv.org/abs/2611.00506) | Serial speculative-draft walks with the vocabulary projection kept on chip across steps, H100/B200, Qwen3-4B/8B in SGLang | up to 12.3% end-to-end throughput; the DSpark head walk up to 11.6x vs the SGLang path |
| [CARDAN](https://arxiv.org/abs/2609.21137) | Batch-1/16 MoE decode on Trainium3 with vector-quantized experts | 1.15-1.31x batch-1 decode over AWS dense MoE megakernels, 1.7x at batch 16 |
| [Nemotron 3.5 Transcribe](https://arxiv.org/abs/2611.20095) | Streaming speech: per pass, pick a persistent megakernel or a fused chain | per-pass choice +23% at concurrency 128 over always-megakernel |
| [One Megakernel Is Not Enough](https://arxiv.org/abs/2610.35336) | Streaming TTS split into three specialised megakernels, batch 32, H100 NVL | 28% higher throughput, 21.4% lower p95 time-to-first-audio vs one monolith |
| [CARVE](https://arxiv.org/abs/2606.27229) | Single-launch WY-form delta-rule training kernel, 1.3B model | 1.4% faster training at matched depth (architecture + system result) |
| [Mirage Qwen3-30B-A3B demo](https://github.com/mirage-project/mirage/blob/main/demo/qwen3/demo_30B_A3B.py) | Whole MoE model decode in MPK, with prompt-lookup speculation (4 verify rows) | no measured speculative gain in the code |

## What changed (Claude's reading)

- **MoE moved to the front.** Most 2026 megakernel papers are about expert-parallel MoE layers, where
  the fused kernel overlaps dispatch, expert GEMMs and combine. Their wins grow with skewed routing.
- **Speculative verify and draft walks are now a megakernel target**, not only batch-1 decode: Mirage
  builds verify rows, Weights That Stay keeps the vocabulary projection resident across draft steps,
  and our GLM-5.3-Flash and Kimi-K3 megakernels run MTP/DSpark verify.
- **"One megakernel" is giving way to a choice per phase** (Nemotron Transcribe, One Megakernel Is Not
  Enough), which agrees with Part 6: megakernels win at small batch and lose at prefill.

## Tasks built from this round

Each is single-device, random weights, float64 NumPy reference, unrolled plain-JAX baseline, and no
shipped kernel. They extend `dense_decoder_stack_decode` along the three axes it does not cover.

| Task | Cell | What it adds |
|---|---|---|
| `moe_decoder_stack_decode` | Qwen3-30B-A3B shapes (128 experts, top-8, expert width 768), 8 of 48 layers, batch 1/8/32 | Only the selected experts' weights need to stream: data-dependent weight traffic. Float32 activations and NaN marking of near-tied router choices keep routing well defined |
| `dense_decoder_stack_verify` | Llama-3.2-1B 16 layers + 128,256-token LM head, 4 or 8 verify rows, batch 1/4 | Causal rows within the block, plus a 0.5 GB LM head and argmax inside the step |
| `hybrid_gdn_stack_decode` | Qwen3.5-2B text stack: 24 layers, 18 Gated DeltaNet + 6 gated full-attention, batch 1/8/32 | 18 MB of float32 recurrent state per request read and written each step; at batch 32 it matches the weight traffic |

Not built, kept as candidates: skewed expert-parallel MoE training on 4 devices (MoK, MegaFlux,
Weave; needs a sharded harness), FP8 weight-major MoE decode (MonoMoE; needs an FP8 scale contract),
a tensor-parallel throughput decode on 4 devices (Hazy), and a serial recurrent draft head with a
resident vocabulary matrix (Weights That Stay).

## What our own stack added since Part 6 (sglang-torchtpu ce81c35fe3)

- **EP fused reduce-scatter MoE** (`sglang_tpu/moe/pallas/fused_rs/`): one call does the gather,
  GMM1, activation, GMM2, and the ICI reduce-scatter, with GMM2 writing straight to each
  `(token, top-k slot)` destination. Routing is computed beforehand and the weighted combine runs
  after the kernel. Its tuning table says it "Beats gmm_ep_dma by 11-22% across all M" for FP8
  `H=I=4096`, 256 experts, EP8, with weight caching and double buffering
  (`v2_fused_rs_tuned_block_sizes.py:445-447`, verified).
- **Kimi-K3 verify scheduling**: at TP32, starting expert DMAs from inside the grouped compaction
  cost about 12 us per layer. Turning that off for verify took `w10b_croute` from 1.5045 to
  1.3085 ms/token; batch-1 decode keeps the early DMA (`k3_megakernel/kernel/stack.py:650-654`, verified).
- **K3 stage catalog** (`k3_megakernel/kernel/stages/`): KDA (96 heads x 128, width-4 conv,
  multi-row verify that saves a state checkpoint after each row), MLA over a paged latent cache, DSA
  top-16, attention-residual banks, latent MoE (E4M3 gate/up, MXFP4 down), and a decode-only LM head
  that streams vocabulary shards and exchanges `(max, id)` pairs.

Candidates from our stack, not built yet (opinion, ordered): `kda_verify_rows_ckpt_fwd` (multi-row
KDA verify with per-row state checkpoints into separate slots, one device: the cheapest next task),
`greedy_lm_head_tp8_fwd` (vocabulary-sharded argmax across 8 devices), latent MoE verify with
quantized experts (8 devices), and EP MoE with direct-write combine (8 devices). The last three need the
sharded harness.
