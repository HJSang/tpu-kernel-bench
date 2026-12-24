# Router implementation

For prefill, the Pallas kernel transposes each 128-token tile so the lanes process independent tokens. It encodes each bf16-valued logit as an ordered signed integer and places the reversed expert ID in unused low bits. This preserves exact ordering and gives lower IDs priority on ties. A sorting network and three rounds of sublane exchanges select the top eight. The full softmax denominator cancels during renormalization, so only those eight logits need float32 exponentials. Outputs use int32 IDs and bf16 weights.

The scanner passed and all three shapes lowered for TPU v7x. The 37-token CPU harness passed on the default path and with a padded tile in TPU interpret mode. I also checked the sorting and merge networks on binary inputs and tested ties, signed zero, and negative logits. Double-buffered tiles use 144 KiB.

## Expected speedups

- Decode B64 should match baseline (1.0×). It retains the same XLA computation to avoid half-empty tiles.
- Prefill 8192 may reach 1.5–3× from vectorized selection and 16× fewer exponentials. TPU execution and timing were unavailable, so this estimate depends on compiler scheduling and transpose costs.
