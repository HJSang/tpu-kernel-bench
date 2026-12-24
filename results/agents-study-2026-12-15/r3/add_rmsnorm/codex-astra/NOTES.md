# add_rmsnorm

For 8192-row prefill, one Pallas kernel adds the residual, computes the RMS in float32, and writes both bf16 outputs. It rounds the sum and normalized values to bf16 before their next uses. Grouping rows in eights keeps the reshapes as bitcasts. Four buffers per matrix overlap transfers of 128 rows with computation on 32 rows at a time. The weight stays in VMEM.

I expect **1.1–1.2× on prefill**. Offline compilation shows the baseline rereads the updated residual from HBM. Fusion reduces matrix traffic from 320 to 256 MiB. At 2.8 TB/s that takes about 96 µs, versus the 114 µs baseline. I expect **1.0× on batch-64 decode** because I retained the JAX path, which already keeps the intermediate in VMEM.

The scanner and untimed CPU harness passed. I also checked the pipeline in TPU interpret mode on padded small inputs. All three shapes passed TPU lowering and offline TPU7x compilation with libtpu 0.0.53.1. Prefill used 16.6 MiB of scoped VMEM. No physical TPU was available for timing or full-size correctness checks.
