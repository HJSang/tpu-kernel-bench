# swiglu_mlp solution

**Approach.** Decode (tokens < 1024) and odd shapes run exactly the baseline's XLA path. The
baseline already streams weights at ~3.1 TB/s; nothing to gain. Prefill runs two Pallas kernels:
1. `h = silu(x@Wg) * (x@Wu)`: full-K blocks (tm=1024, tn=512). Each x tile feeds both matmuls, and
   silu*mul runs on the f32 results in VMEM. Weight blocks are the outer grid axis, so each one is
   fetched once; h is written once as bf16.
2. `out = h @ Wd`: tiled matmul with an f32 VMEM accumulator (Llama: 1024x2048x1024,
   Qwen: 1024x2560x512).
   Steps do 2–4 GFLOP per 3–8 MB loaded (MXU-bound); VMEM ≤ ~40 MB, limit 56 MB.

**Checked.** The CPU harness passes on odd_tokens. `lower_check` passes on all workloads. In interpret
mode I ran the Pallas path at the real tile configs on small shapes (H=256/2560/4096): 0 elements
were outside tolerance. It has not been run on a TPU.

**Expected.** Decode b1/b64: about 1.0x (same program as the baseline). Prefill: about 1.05–1.2x,
from large MXU tiles and the fused gate/up/silu. This is a guess, since nothing was timed on a TPU.
The baseline runs at about 70% of the MXU's peak.
