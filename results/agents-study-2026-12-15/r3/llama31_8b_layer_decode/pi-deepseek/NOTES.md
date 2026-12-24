# llama31_8b_layer_decode — approach

**Diagnosis.** The baseline is HBM-roofline-bound: its traffic is
`weights 436 MB + concat (read+write of the whole KV cache: 4·B·C·1024 B) + one read of K + one of V`,
which predicts 2.8–2.9 TB/s effective bandwidth for each timed workload (b1 537 MB→0.183 ms,
b8 1.24 GB→0.444 ms, b64 3.66 GB→1.365 ms). So the win is to move fewer bytes.

**Change (only one).** Attention reads `k_cache`/`v_cache` in place: no `concatenate` with the new token
(that copy is two extra full passes over the cache) and the new token is not a score column. Its single
score is folded into the softmax max/denominator, and `p_new·v_new` is added to the value matmul result.
Everything else (rmsnorm, RoPE tables, bf16 rounding points, fp32 accumulation, MLP) is verbatim from the
baseline, so XLA's fusion pattern only loses the copy.

**Checked.** `--no-time` on all four workloads (4 input sets each) vs the f64 oracle: all `error: null`,
worst error / tolerance 0.509, identical to the baseline's, so no numerical margin was spent.
`lower_check` lowers cleanly for TPU7x at every workload; the scanner passes.

**Expected speedups** (traffic ratio, both at roofline): b1 ≈ 1.14×, b8 ≈ 1.76×, b64 ≈ 2.42×.
