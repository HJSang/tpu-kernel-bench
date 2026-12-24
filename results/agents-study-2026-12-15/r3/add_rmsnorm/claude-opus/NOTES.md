# add_rmsnorm

**Approach:** one fused Pallas kernel makes a single pass over HBM. It reads residual and x and
writes h and out (four bf16 arrays). The grid walks over row blocks, and double buffering
overlaps the DMA with compute. The rounding points match the baseline and HF: h = bf16(r+x),
then the f32 mean of h² and rsqrt, a bf16 cast of the normalized value, and a multiply by weight.

**Blocks:** 256×4096 for prefill (2 MiB per array, 32 steps, VMEM limit 56 MiB), 2×32 rows for
decode, and one full block for the odd shape.

**Checked:** the CPU interpret harness passes on all three workloads, TPU7x lower_check shows
no errors, and scan_solution is clean. Not measured on a TPU.

**Expected:** prefill moves 256 MiB, which is about 0.096 ms at 2.8 TB/s. The baseline takes
0.114 ms, so I expect about 0.100–0.105 ms (~1.1×). Decode moves 2 MiB (about 0.75 µs of
bandwidth), so its 3.2 µs baseline is mostly overhead. I expect about 1.2–1.5× there, but
that is less certain.
