# gemma3_27b_layer_prefill_sliding

**Approach.** The projections, `wo`, the MLP and the norms/RoPE are the same as the baseline (XLA,
bf16 operands with f32 accumulation). The baseline computes attention as 32 full T×T masked
softmaxes; I replaced that with a Pallas sliding-window GQA kernel. It reads the `[T, heads*128]`
projection layouts directly, so there are no transposes. Each grid step handles one KV head (two
query heads) and 256 queries. That KV head's whole K/V column stays in VMEM (at most 2 MiB each),
and the kernel slices out only the 1280 keys the block can see. It does an exact (single-pass)
softmax in f32, with scores rounded to bf16 as in the reference. Only the diagonal block and the
window-edge block are masked in steady state.

**Checked.** The CPU harness passes on the 1100-token workload, which covers both kernel paths.
The error matches the baseline's: 0.17% of hidden elements are outside tolerance (baseline 0.16%,
limit 1%), and k/v are identical. `lower_check` is clean for TPU7x on every workload, and the
scan passes.

**Expected speed** (estimated, not measured on a TPU). Attention work drops from T² to about
1.25·1024·T score elements, and the [T,T] intermediates are gone. Expected gain: prefill_4096
about 1.15–1.2× (roughly 1 ms of attention saved out of 6.3 ms); prefill_8192 about 1.3× (roughly
4 ms saved out of 16.5 ms). The matmul-bound part is unchanged.
