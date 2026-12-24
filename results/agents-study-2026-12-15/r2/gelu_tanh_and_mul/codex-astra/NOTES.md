# GELU-tanh and multiply

For 64-token decode, the Pallas kernel issues eight contiguous 8-row reads
from HBM. It computes each strip as its read finishes and starts writing the
result while processing subsequent strips. Dedicated buffers use 7.875 MiB
of VMEM. The kernel evaluates the cubic in float32 and uses
`sigmoid(2z) = (1 + tanh(z)) / 2`. It rounds GELU to bf16 before the bf16
up product.

I expect **about 1.2× for decode**. The baseline uses two 32-row windows,
leaving less opportunity to overlap transfers and arithmetic. The offline
TPU7x compiler estimated 5,287 cycles versus 7,314 for the baseline. Actual
HBM contention and program overhead may reduce that gain.

I expect **1.0× for 4096-token prefill**. The baseline already achieves
about 2.53 TB/s, so I retained its JAX expression and verified the same
fusion and window settings.

The solution passed the static scan and all four seven-token CPU harness
inputs in TPU interpret mode. All shapes passed TPU lowering and offline
compilation with libtpu 0.0.53.1. No TPU was available for execution or timing.
