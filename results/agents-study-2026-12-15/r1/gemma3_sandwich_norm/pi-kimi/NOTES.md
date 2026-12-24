Implemented one Pallas TPU kernel for both RMSNorms and the residual add. It computes the post-attention norm in fp32, rounds `post` and `h` to bf16 as required, writes `h`, then computes the pre-FFN norm directly from the in-VMEM `h`. This removes the baseline’s second kernel and its HBM reload of `h`. Timed shapes use row blocks of 8 (decode) and 16 (prefill), with fp32 reductions and a 64 MiB VMEM limit. The irregular 7x384 correctness workload retains the plain-JAX baseline path.

Validated with `scan_solution.py`, the CPU harness on **all** workloads (all errors null), and `tkb.lower_check` for every shape on TPU7x (all errors null).

Expected speedup: roughly 1.2–1.5x on decode from one launch and elimination of a 0.688 MiB intermediate reload; roughly 1.25–1.4x on prefill from eliminating an 88 MiB reload and reducing total HBM traffic from about 440 MiB to 352 MiB. Actual gains depend on vector-reduction and DMA efficiency, which could not be measured without a TPU.
