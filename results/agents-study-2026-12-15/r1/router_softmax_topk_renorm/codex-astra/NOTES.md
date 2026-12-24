## Approach

The Pallas kernel transposes each 128×128 tile so lanes process independent tokens. It maps logits to ordered signed integers and subtracts expert IDs. The bf16-valued inputs leave 16 low bits clear, so this breaks ties exactly. A sorting network finds eight candidates per sublane. Three rounds of rotations and bitonic merges find the global eight. The full softmax denominator cancels during renormalization, so only the winners need float32 softmax. Double-buffered input and output blocks total 144 KiB.

## Checks

The scanner, CPU harness on 37 tokens, and TPU7x lowering for all shapes passed. Another 370 small CPU test rows matched stable IDs and rounded weights, including ties and signed zeros.

## Expected speedups

- Decode, 64 tokens — 1.0×. The baseline path produced identical TPU StableHLO after removing debug locations.
- Prefill, 8192 tokens — estimated 2–4×. Each of 64 tiles uses vector min/max operations, 24 sublane rotations, and one sixteenth as many exponentials as the baseline. Transposes and pipeline overhead will affect the gain.

TPU compilation and timing remain unverified.
