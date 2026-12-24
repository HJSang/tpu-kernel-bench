# Decode router

One Pallas call computes the FP32 sigmoid, rounds through BF16, adds the FP32 bias, selects experts, and normalizes their unbiased scores. Each integer payload holds an expert ID and the exact BF16 score bits.

Estimated speedups over the shipped kernel on TPU v7x follow. No TPU was available for timing.

- **T=1, 1.2–1.4×.** Rank seven tiles of 128 independently and merge their local top 16 in tile order to preserve ties. This cuts the number of 128×128 pairwise ranking matrices from 49 to 8, including the padded merge. The extra reductions offset some savings.
- **T=16, 1.2–1.5×.** Each round admits an entire distinct choice level, tagging payloads with its position. Finding the next level can overlap selecting the smallest pending key. This reduces the longest chain of selection reductions from 32 to 17. The gain depends on compiler scheduling.
- **T=64, 1.0×.** Retain the shipped path to avoid extra queue work. The traced kernel JAXPR matches.

The source scan, all six TPU lowerings, three untimed CPU harness cases, and 60 additional small CPU checks passed.
