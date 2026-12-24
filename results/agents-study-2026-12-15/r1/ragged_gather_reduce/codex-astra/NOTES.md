I adapted Tokamax’s SparseCore gather pipeline to keep row pairs packed in HBM and accumulate in FP32. For two routes, subcores preload the indices and masked weights, reduce pairs in registers, and batch output writes. For wider groups, compressed stores and population counts compact valid routes in local VMEM. Contiguous vector adds preserve duplicate contributions. Scratch and pipeline buffers fit within 512 KiB per subcore.

The solution passed the static scan and both untimed CPU harness cases. CPU uses JAX to emulate the packed arithmetic because TPU interpret mode lacks SparseCore operations. A separate NumPy simulation checked kernel indexing and masking on small inputs, including reduced token counts at all three timed widths. All five shapes lowered and compiled offline for TPU7x using libtpu 0.0.53.1.

Estimated speedups over shipped, without hardware measurements

- public_two_route_8192  1.7× from eliminating sorting, scatter and accumulator passes.
- public_generic_7168  1.4× from local compaction and avoiding the extra gather for the sentinel.
- qwen3_5_397b_tp8_prefill_8192  1.5× from fewer address calculations and grouped vector loads. Indirect gather bandwidth may limit the gain.
