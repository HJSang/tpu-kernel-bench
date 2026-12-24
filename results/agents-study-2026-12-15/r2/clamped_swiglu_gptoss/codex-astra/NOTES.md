The Pallas kernel transposes each input tile in VMEM so adjacent gate and up values share a 32-bit word. A shift and mask unpack them directly into float32. The kernel clamps, rounds the scaled gate to bf16, evaluates sigmoid in float32 for negative-tail accuracy, and rounds the sigmoid, up increment and products to bf16.

Timed tiles cover 1,024 rows and 384 output features. Writing transposed tiles lets XLA implement the final transpose as a bitcast. The offline TPU7x compiler reported 4.55 MiB scoped VMEM and zero temporary HBM for both timed shapes.

The static scan, four-set CPU interpret check on 37 rows, TPU lowering and offline libtpu 0.0.53.1 compilation all passed for their applicable shapes.

I estimate about 3× speedup at 8,192 rows and 3× at 32,768 rows. The fused pass avoids the baseline’s padding, two slice convolutions and layout copies. These estimates assume roughly half the stated copy bandwidth after transpose, arithmetic and strided DMA costs. No TPU was available for timing.
