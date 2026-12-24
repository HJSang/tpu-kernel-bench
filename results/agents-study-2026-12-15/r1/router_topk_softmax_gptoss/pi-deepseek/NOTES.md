# gpt-oss router: bf16 Linear + top-4 + softmax

**Approach.** The path follows the (static) token count.

*decode (tokens=64)* — one Pallas TPU kernel does everything: load `x`/`w`/`b`, bf16 MXU GEMM (f32
accumulate), `+b`, round to bf16, top-4, softmax on those four. The baseline needs a GEMM kernel plus a
selection kernel (XLA lowers `lax.top_k` to a 15-stage 32-element stable sort); at 64 tokens the op is
pure kernel overhead, so one launch is the win. Top-4 needs no sort: each bf16 logit becomes a
monotone int32 key `ordered_bits*32 + (31-index)`, so `max` yields value and index at once (ties go to
the lower index, like the reference's stable argsort); four max+mask rounds give the four descending
logits, no gather.

*prefill (tokens=8192)* — the exact plain-JAX baseline. The v7x MXU is 256 columns wide, so an N=32 GEMM
is compute bound on padded flops (2·8192·2880·256 / 5.8e14 ≈ 21 µs); the baseline's 22.9 µs is
already at that roofline, so XLA's dot is kept.

**Checked.** scan clean; lower_check and harness `--no-time` null for all workloads at seeds 0, 7,
13 (decode via TPU interpret mode).

**Expected.** decode ≈ 2–2.5 µs vs 4.12 µs → ~1.7–2x (2 kernels → 1); prefill 1.0x. R3.
