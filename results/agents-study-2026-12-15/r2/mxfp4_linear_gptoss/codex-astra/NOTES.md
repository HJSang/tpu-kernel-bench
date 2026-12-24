The Pallas kernel decodes eight groups across 256 output channels per tile. A TPU bitcast expands each byte into two E2M1 values along K in low-nibble-first order. Two normal fp32 powers of two implement the shared scale, including endpoint exponents. The kernel writes bf16 weights directly in K-by-N order. XLA handles the fp32-accumulating dot, bf16 rounding and bf16 bias addition.

The scanner and four-input CPU harness check passed. A separate small CPU test covered all 256 packed bytes and matched 460,800 decoded weights exactly. All four shapes passed TPU lowering and offline TPU7x compilation with libtpu 0.0.53.1. Peak reported scoped VMEM for the decoder was 22.81 MiB.

Estimated speedups without TPU measurements

- Gate/up decode, 5–9×. Direct unpacking removes the dominant table lookups, fp32 stacking and weight reordering.
- Gate/up prefill, 2–3×. The same savings apply, though the larger matmul and output layout conversion remain.
- Down prefill, 1.5–2×. Offline compilation keeps decoded weights in VMEM. The baseline already has a cheaper layout conversion at this width.
