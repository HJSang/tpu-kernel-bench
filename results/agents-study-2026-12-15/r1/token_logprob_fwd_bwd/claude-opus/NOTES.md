# token_logprob_fwd_bwd — approach

One fused Pallas TPU kernel, grid over blocks of 8 rows. Each block holds the
full (8, V) row slab in VMEM: 4.9 MB for V=151936, 7.9 MB for V=248320. The
in/out double buffers fit under a raised VMEM limit (at most 48 MB). In VMEM
the kernel does: a row-max pass, a sum-exp pass (vreg accumulators over
1024-column chunks), then writes `dlogits = -g*exp(x-lse)`. Each row then gets
a fix-up on a dynamic 128-lane window around its target (token ids and g come
in as SMEM scalar prefetch): it gathers `x[t]` for the logprob and adds `g` at
column t. HBM traffic is one read of the logits plus one write of dlogits,
which is the minimum. The baseline makes about 2.4 passes.

If V is not a multiple of 128 or M is not a multiple of 8, `run` uses the
plain-XLA baseline. Only the untimed correctness workloads hit that path.

Checks done: interpret-mode runs against the float64 reference at V=4736,
3072, 2304, 1152, 151936 (M=16) and 248320 (M=8), all within tolerance. The
harness's untimed checks pass, lower_check gives no errors on all workloads,
and the scanner passes.

Expected speed: the kernel should be bound by HBM bandwidth at about 1 read + 1
write. That is roughly 30–35 µs vs 68 µs (qwen3_m64), 115–125 µs vs 278 µs
(qwen3_m256), and 50–55 µs vs 108 µs (qwen35_m64), so about 2x each. None of
this is measured on a TPU.
