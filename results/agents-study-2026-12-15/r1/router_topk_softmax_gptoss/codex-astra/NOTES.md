Decode uses one Pallas kernel. It starts all three input transfers together and computes the transposed projection with fp32 accumulation. After bias addition and bf16 rounding, it packs each logit and expert ID into an ordered int32 key. Four masked maximum reductions select the winners. Softmax reuses the first winner as the maximum.

I expect roughly 1.2× speedup at 64 tokens. Fusion removes a full sort, duplicate exponentials, and separate transfer waits. The offline compiler estimates 2,101 cycles for the kernel versus 3,452 summed across baseline operations. Fixed program overhead limits the end-to-end gain.

I expect 1.00× at 8,192 tokens. I kept the bandwidth-bound JAX path and verified that the optimized HLO matches the baseline.

The scanner, four-set seven-token CPU harness, and ten additional seven-token tests including negative logits and ties passed. All shapes passed TPU lowering and offline TPU7x compilation with libtpu 0.0.53.1. Decode uses 556 KiB of scoped VMEM. I had no TPU for device correctness or timing.
