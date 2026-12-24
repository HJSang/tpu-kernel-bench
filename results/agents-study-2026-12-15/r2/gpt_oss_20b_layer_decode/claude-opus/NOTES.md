# gpt_oss_20b_layer_decode

**Approach.** The baseline runs all 32 experts densely (about 1.6 GB of weights). Here, attention and the
router stay in XLA with the baseline's numerics, except that the new token's K/V skip the cache concat.
The MoE is a Pallas kernel with grid (expert slot, chunk). It scalar-prefetches the sorted active-expert
ids, so inactive slots repeat the last block index, issue no DMA and skip compute. Each step takes 1152
gate_up columns and the matching 576 w_down rows (about 10 MB, double-buffered). gate and up are paired
with a lane roll that works in either direction, then compacted by an exact 0/1 selection matmul. The
down-projection accumulates in f32; experts are summed in ascending order with bf16 rounding.

**Checked.** CPU harness, lower_check (all workloads) and scan_solution pass. On the CPU, the kernel at
batch 8 and 64 matches a dense JAX MoE within 1 bf16 ulp. Nothing has run on a TPU.

**Expected.** b8: about 20 of 32 experts are active, so about 1.0 GB is read. Expect about 0.45 ms
against 0.73 ms (about 1.6x). b64: all experts are active, but streaming near the HBM roofline (about
0.6 ms) should beat 1.145 ms (about 1.6–1.8x).
