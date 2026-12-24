# QKV projection, RMSNorm and RoPE

For 8192 tokens, XLA computes flat bf16 projections with float32 accumulation. Two Pallas kernels split Q and K into heads in VMEM, normalize each 128-lane row and apply RoPE. A 64-lane roll swaps halves. The shared sine table carries the sign change. V uses the original projection.

I expect **1.3–1.6× prefill speedup**. Offline TPU7x compilation removed the Q/K transpose copies and separate half-width buffers. Temporary storage fell from 320 MiB to 64 MiB. The Q and K kernels used 8.7 and 6.1 MiB of scoped VMEM. I expect **1.0× for decode** because its optimized HLO matched the baseline apart from source locations.

The scanner, four-set odd-token CPU check, TPU lowering and offline libtpu 0.0.53.1 compilation passed. I also checked two blocks per prefill kernel in TPU interpret mode against the reference, with no elements outside tolerance. An optional static profiling pass crashed on a prototype. Both speed estimates are predictions without hardware timing.
