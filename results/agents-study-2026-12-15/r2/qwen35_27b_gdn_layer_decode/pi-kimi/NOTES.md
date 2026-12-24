## Approach

I kept the baseline’s XLA linears, normalization, convolution, residuals, and MLP. At batch 64, the recurrent update is a fused Pallas TPU kernel over groups of eight value heads. Each 128×128 float32 state tile is loaded once, decayed, used for prediction, rank-one updated, and stored once. Q and K projections through the decayed state are computed together; the output uses the equivalent rank-one-update identity. At batch 8 I retain the baseline recurrent path to avoid risking its near-bandwidth-bound performance.

## Validation

- `scan_solution.py`: passed.
- CPU batch-3 harness correctness check: `error: null`.
- TPU v7x lowering: `null` errors for batch 3, 8, and 64.
- The largest recurrent blocks are 512 KiB; even with input/output double buffering and vector blocks, scoped VMEM is comfortably below 32 MiB.

## Expected speed

- **b8:** approximately **1.0×**, since the timed path matches the baseline.
- **b64:** approximately **1.25–1.4×**. The baseline streams the 201 MiB recurrent state through several separate decay, prediction, update, and output operations. Fusion avoids roughly 600 MiB of HBM traffic, worth about 0.21 ms at 2.8 TB/s against the 0.753 ms baseline. No TPU timing was available locally.