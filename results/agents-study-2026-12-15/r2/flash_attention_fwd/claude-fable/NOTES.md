# flash_attention_fwd notes

**Approach.** Shape-dispatched hybrid.
- `seq < 4096` (b4_s1024, b1_s2048, tiny, small): the baseline's XLA code verbatim. No safe win
  arguable there.
- `seq >= 4096`: a Pallas kernel. Grid `(head, 512-query block)`; the head's whole K and V stay in VMEM;
  an in-kernel `fori_loop` visits only key blocks at or below the diagonal (53-56% of the square).
  Logits are `[keys, queries]`, so softmax max/sum reduce down sublanes; online softmax with true
  running max, float32 accumulation; matmuls are plain NN on the MXU (q, v pre-transposed by XLA).

**Checked (CPU only).** Untimed workloads pass; `lower_check` clean on all six shapes; scan
clean. Kernel run in interpret mode at the real 4096 and 8192 shapes against `reference.py`: worst error
0.24x tolerance (baseline 0.34x).

**Not checked.** Nothing ran on a TPU: Mosaic compilation, VMEM use and all timings are unverified.

**Expected (estimates, not measurements).**
- b4_s1024, b1_s2048: 1.0x (identical program).
- b1_s4096: roughly 3-6x; b1_s8192: roughly 2-3x. The baseline there looks HBM-bound (several passes
  over 0.5-2 GB of logits); the kernel never leaves VMEM and skips the masked half. Assumes Mosaic's
  per-element cost is within ~3.5x of XLA's at s2048; if worse, s8192 could lose.
