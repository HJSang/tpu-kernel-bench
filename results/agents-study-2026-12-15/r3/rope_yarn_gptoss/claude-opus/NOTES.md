# rope_yarn_gptoss — approach

**Prefill (8192 tokens):** kept the baseline's XLA fusion. Head dim 64 is padded to 128 lanes in TPU HBM,
so about 288 MB moves; 0.098 ms is about 2.9 TB/s, already the roofline. Expected: about 1.0x (parity).

**Decode (64 tokens) and small token counts:** one Pallas kernel, grid of 2 blocks of 32 tokens,
positions in SMEM. It builds the f32 phase table and computes sin/cos with Cody-Waite range reduction plus
polynomials (mul/add/floor/select only; NumPy max error under 1e-7 up to position 131072, so no reliance
on Mosaic's `math.sin`). cos/sin are scaled by the attention factor and rounded to bf16. The half-swap is
an exact bf16 matmul with a 0/1 permutation on the MXU, which avoids unaligned lane shuffles. The output
is `bf16(bf16(x*cos) + bf16(swap(x)*[-sin|sin]))`. One launch instead of the baseline's several fusions:
expected about 1.5–2x (3–4.5 µs against 6.7 µs).

**Checked:** the CPU interpret harness passes all 3 workloads; `lower_check` and `scan_solution` are
clean. Nothing ran on a TPU, so the timings are estimates.
