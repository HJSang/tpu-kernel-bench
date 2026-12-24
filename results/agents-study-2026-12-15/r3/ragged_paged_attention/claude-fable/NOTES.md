# ragged_paged_attention — notes

**Approach.** One Pallas kernel loops over sequences. Per sequence it DMAs only the
pages `kv_len` needs (rounded up to a 2-page chunk; the filler re-reads page 0), prefetching up
to 3 sequences ahead (at most 64 page copies in flight, as upstream has at 32 pages). It runs an
online softmax over 128-token chunks. K/V are split with upstream's uint32 view; both KV heads
share one matmul, with wrong-head columns masked. One-query sequences use an 8-row path; longer
runs use 32-token query blocks. Softmax weights are bf16 for the V matmul (f32
accumulation). Tiny shapes use plain JAX.

**Checked (CPU only).** Harness `--no-time` passes all five workloads, the timed ones through
the kernel in interpret mode (NaN-filled uninitialised memory, OOB reads raise); `lower_check`
and `scan_solution` clean. Nothing ran on a TPU: Mosaic compilation, VMEM (~5 MiB) and all
timings are unverified.

**Expected (estimates, not measurements).** Upstream copies every page of each sequence and
computes 128 rows x full capacity; this copies about half the bytes and computes 8 rows over
needed chunks. Guess: both decode workloads 1.5-3x faster; mixed 1.3-2x (3x fewer page copies),
least certain since fixed overhead matters at 21 us.
