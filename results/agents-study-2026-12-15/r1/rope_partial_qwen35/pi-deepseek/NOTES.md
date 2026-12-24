# rope_partial_qwen35 — notes

**Design.** Partial RoPE touches only channels 0..63 of each 256-channel row, and the rotary
pairs are `(f, f+32)` — a *fixed lane distance* of 32 elements. So for one token/head row

    out = x*C + rot_a(x)*S1 + rot_b(x)*S2
    rot_a = lane shift by -32 (gives x[c+32]), rot_b = lane shift by +32 (gives x[c-32])
    C = [cos, cos, 1x192], S1 = [-sin, 0x224], S2 = [0x32, +sin, 0x192]

Lane shifts (`pltpu.roll`) replace the reference's four strided channel slices, so every HBM
transfer is one contiguous 256-wide block (full 128-lane vector rows, no wasted lanes, no
gathers). Coefficients are built once in `run` (f32 angles, bf16 cos/sin, theta=1e7, as the
reference): 3x(T,256) bf16 = 12 MB for prefill. Products/sums stay bf16, so the result is
**bitwise identical** to `baseline.py` on CPU.

Kernel: one `pallas_call`, grid = T/8, blocks `(8,24,256)`/`(8,4,256)`, `pl.Buffered(2)`
pipelining.

Small workloads (7, 64 tokens) use a plain-JAX path identical to the baseline; launch
overhead dominates there.

**Verified:** scan clean; `tkb.harness --no-time` (interpret) correct on all 3 workloads;
`tkb.lower_check` no errors at every shape. Expected prefill ~2x baseline (7 vector
ops/element on contiguous blocks vs the baseline's 8x-wasted slices).