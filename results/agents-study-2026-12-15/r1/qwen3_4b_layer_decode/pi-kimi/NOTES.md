Approach: keep the baseline’s JAX matmuls and exact bf16 rounding points, but attend to the resident KV caches and new token separately. This avoids concatenating K and V onto full-capacity caches on every call. Cache and new-token scores are combined only at softmax; value accumulation remains float32 before the final bf16 cast.

Checked: the harness correctness test passed on `odd_empty_and_full_cache` (all four generated input sets, including empty and full caches). `tkb.lower_check` reported no errors for all small, batch-8/context-8192, and batch-64/context-4096 shapes. The solution scanner also passed.

Expected speedup: approximately 1.4–1.7x on batch 8 and 2.0–2.5x on batch 64. The removed cache-concatenation reads/writes account for about 0.54 GB and 2.15 GB of avoidable HBM traffic respectively, with the larger workload benefiting most. No custom Pallas kernel is used, reducing compiler and VMEM risk.
