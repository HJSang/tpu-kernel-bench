# GPT-OSS router

For 64-token decode, one Pallas kernel reads all inputs concurrently and computes the projection with tokens in vector lanes. It accumulates and adds bias in float32, rounds to bf16, then packs each ordered logit and its complemented expert ID into an int32 key. Four successive maxima replace the full sort. The first winner stabilizes the four-way float32 softmax. Offline compilation reports 569,344 bytes of scoped VMEM.

I checked the solution scanner, the odd-token CPU harness, and four decode input sets against the reference in TPU interpret mode. Additional decode cases covered ties, negative logits and wide ranges. All shapes passed TPU7x lowering and offline compilation with libtpu 0.0.53.1.

Expected speedups, without TPU measurements

- **Decode 64 — about 1.2×.** Overlapping transfers and avoiding the full sort reduce summed static operation estimates from 3,452 to 2,104 cycles. These estimates omit some program overhead and cannot predict exact device time.
- **Prefill 8192 — about 1.0×.** I kept the baseline path. Its optimized HLO matches the baseline apart from source metadata.
