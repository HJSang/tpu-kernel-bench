# rope_llama3 solution

**Approach:** one Pallas kernel handles q and k, reshaped for free to [tokens, heads*128] so each head
is an aligned 128-lane block. Grid steps cover 512 tokens (decode: one 64-token block). In-kernel, f32
angles use the reference's float32 inverse frequencies (NumPy constant), get a 3-part 2π range
reduction, then one `sin(r + π/2·[lane<64])` call. A 64-lane roll gives both cos and sin in bf16. The
rotation `x*cos + roll(x,64)*sin_signed` runs in bf16, rounding like the eager reference. No table goes
to HBM and there is one launch.

**Checked:** CPU interpret harness passes on all three workloads, `lower_check` gives no errors for
v7x, and `scan_solution` passes. VMEM per prefill step is about 20 MiB, under the 48 MiB limit set.

**Expected (not measured, no TPU):** prefill moves 160 MiB, about 60 µs at 2.8 TB/s, so roughly
65–75 µs against 238 µs (about 3x). Decode is a single 1.3 MB kernel step, so about 2–4 µs against
5.5 µs, where the baseline is probably several small fusions.
