# SwiGLU MLP backward

I kept the four BF16 forward roundings, FP32 matmul accumulation, and FP32 arithmetic for the activation gradients. I convert dg and du to BF16 at the MXU input boundary. JAX optimization barriers let both downstream matmuls reuse each gradient and keep the two dx products independently tiled before their FP32 sum.

The static scan and CPU harness passed, including all four 257-token input sets. All three shapes passed TPU lowering and offline TPU7x compilation with libtpu 0.0.53.1.

Expected speedups come from comparing summed XLA cycle estimates against the compiled baseline. I had no TPU for device timing or numerical checks on the timed shapes.

- **4,096 tokens — 1.12×**. With x in VMEM, XLA fuses both gradients into the gate projection. The up contribution to dx becomes a plain BF16 matmul. Estimated cycles fall from 4.55M to 4.07M.
- **16,384 tokens — 1.16×**. XLA fuses both gradients into the dh projection, avoiding large FP32 intermediate writes and rereads. Estimated cycles fall from 19.78M to 17.02M.
