# lightning_indexer_fwd

**Approach.** One XLA fusion dequantizes the cache: FP8 keys × the E8M0 scale, giving bf16 keys
(N,128,128). The scale is a power of two, so this is exact, and it commutes with ReLU and f32
rounding. A single Pallas kernel then:
- walks the sequences in order and DMAs each one's pages from the page table into a 2-slot VMEM
  buffer, prefetching the next sequence and skipping pages past `seq_len`;
- per token, computes `q_t(H,128) @ keys^T` in 512-key chunks on the MXU (bf16 in, f32
  accumulation), skipping chunks past the causal limit;
- does the weighted ReLU head sum in f32 on the VPU and applies the mask;
- runs an exact 16-step argmax (ties go to the lowest index, -inf gives -1) over the
  VMEM-resident scores, then sorts the 16 winners ascending in registers.

**Checked.** CPU interpret mode passes all 4 workloads for seeds 0, 7 and 11. An edge case
(zero-length sequence, padded tokens, short sequences) matches the reference exactly.
`lower_check` passes and the scan is clean. Nothing has run on a TPU.

**Expected.** These are estimates, not measurements. The dequant pass moves about 25 MB of HBM
traffic (~10 µs). The kernel needs about 5–10 µs on decode and 15–25 µs on mixed, with DMA
overlapped. That suggests ~3–4× on decode_h64 (~20 µs vs 84 µs) and ~4× on mixed_h64
(~35 µs vs 148 µs). The shipped kernel's time looks overhead-bound, and the cache is only
12.6 MB.
