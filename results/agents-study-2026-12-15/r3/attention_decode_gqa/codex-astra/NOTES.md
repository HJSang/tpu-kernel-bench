# Decode GQA

The Pallas kernel double-buffers 256-token tiles and transfers only valid K/V prefixes. Strided VMEM loads unpack adjacent KV heads. Two groups of four queries form a block-diagonal matrix, giving eight query rows per MXU product. Keeping scores in VMEM permits fp32 softmax with bf16 rounding of normalized probabilities before PV. The two DMA buffers use 1 MiB total and scores use at most 1 MiB. The small irregular shape uses grouped JAX contractions.

The scanner, four untimed harness inputs, and TPU7x lowering for all shapes passed. Small synthetic Pallas tests covered lengths 2–768, tile boundaries and NaN padding. Maximum absolute error was 0.00049. CPU interpretation reshapes loaded values because it lacks reference reshaping.

I estimate 5–10× for batch 8 and 6–12× for batch 64. Each valid KV token transfers once across all query groups, totaling 94.5 and 512.1 MiB respectively. These estimates allow roughly 3–6 microseconds per tile including unpacking and reductions. TPU compilation and timing were unavailable.
