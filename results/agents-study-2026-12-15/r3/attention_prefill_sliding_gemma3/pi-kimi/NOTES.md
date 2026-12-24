Implemented sparse sliding-window flash attention with JAX’s Pallas Splash TPU kernel. A `LocalMask` skips fully masked KV tiles, GQA selects each KV head inside the kernel, and 128×128 tiles keep VMEM use small. Q is scaled once in bf16 before attention; softmax accumulation remains float32. Non-multiple-of-128 correctness inputs are zero-padded and sliced back.

Checked both correctness workloads on CPU (all four generated input sets, including the exact window-edge spike cases) and successfully lowered all four workloads for TPU7x. The solution scanner also passes.

Expected speedup is roughly 2–3× at 4096 tokens and 4–6× at 8192 tokens: the baseline materializes full causal score matrices, while this visits only the approximately 1024-token sliding band and avoids storing full scores/probabilities. The longer workload benefits more because the baseline’s work grows quadratically whereas the sparse kernel’s grows linearly.
