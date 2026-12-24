# sparse_mla_fwd: approach

A single Pallas TPU kernel with one grid step per sequence. The packed cache, q, swa and top-k sit whole in VMEM.

- **Dense per sequence instead of a per-row gather.** Each step dequantizes the sequence's 64 pages into a contiguous BF16 `[1024,512]` VMEM block, in chunks of 128 positions. The NoPE part is FP8 E4M3 → f32 bit manipulation × E8M0 scale. For RoPE, lane rolls plus a constant one-hot MXU matmul spread 4 tokens per row into token rows.
- **Exact sparse mask.** Each token's per-position counts are `onehot(idx>>7)^T @ onehot(idx&127)` on the MXU. This handles duplicates and `-1` exactly. Attention then runs densely with `p = exp(s-m)·count`, merged with the SWA state and the sink.
- **Batching.** Up to 256/H tokens of a multi-token sequence share one matmul, so prefill fills the MXU. Decode sequences take a single-token path.

**Checked:** CPU interpret passes all 3 small workloads. Interpret runs of both timed shapes give max error 0.0029 (limit about 0.005). `lower_check` gives null errors on all 5 workloads, and the scan passes. Nothing ran on a TPU.

**Expected:** decode about 2–3× and mixed about 3–5× faster than shipped (52/98 µs). The shipped kernel gathers rows one at a time; this design does one exposed cache load (~3 µs), dense VPU dequant and a few large matmuls. These are unmeasured estimates.
