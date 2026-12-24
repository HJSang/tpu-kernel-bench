# rope_partial_qwen35 — approach

One Pallas TPU kernel handles both q and k. They are reshaped for free to lane-dense
`[T,6144]` and `[T,1024]`, with blocks of 256 tokens on a "parallel" grid. Each head's first 128
lanes are one vreg column: two lane rolls plus a select make rotate_half, then `x*cos + rot*sin`
runs in bf16. The sign of rotate_half is folded into the sin table. Lanes 64..127 get cos=1 and sin=0,
so they pass through unchanged. Lanes 128..255 are copied as-is. A small XLA fusion builds the
cos/sin tables (`[T,128]` bf16) from exact float32 angles. This keeps XLA's accurate cos/sin for
positions up to 262144.

Checks: the CPU interpret run matches the float64 reference bit for bit at T=7, 64 and 1536
(0 mismatches, max error 0). The TPU v7x lowering check passes for all workloads, and the
solution scan passes.

Expected: prefill moves about 235 MB, the minimum (read once, write once). That is about 85–95 µs
at 2.8 TB/s, against 338 µs for the baseline, so roughly 3.5x. Decode moves 1.8 MB in one grid
step plus the tiny table op. I expect about 2–4 µs against 6.4 µs, so about 2x. Not measured on a TPU.
