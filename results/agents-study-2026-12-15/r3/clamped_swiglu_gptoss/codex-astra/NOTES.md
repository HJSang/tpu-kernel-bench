# Clamped SwiGLU on TPU v7x

One Pallas kernel transposes each input tile so adjacent BF16 gate and up values share a 32-bit word. A shift and mask unpack them into FP32. The kernel rounds the scaled gate, sigmoid, up offset, and products to BF16. It evaluates sigmoid in FP32 before rounding to retain accuracy for negative gates.

Timed tiles cover 1,024 rows and 320 pairs with no padding. The kernel writes transposed output so XLA implements the final transpose as a bitcast. Offline compilation reported 3.77 MiB of scoped VMEM and zero temporary HBM bytes on both timed shapes.

The solution scanner, four-set odd-row CPU check, TPU lowering, and offline TPU7x compilation with libtpu 0.0.53.1 passed. All three shapes compiled. No TPU was available for execution.

I estimate roughly 3× speedup for 8,192 rows and 3× for 32,768 rows. Both use one input read and one output write, avoiding the baseline's padding, separate gate and up extractions, and layout copies. This estimate assumes about half the stated copy bandwidth after computation and strided transfers.
