I kept attention in JAX at HIGHEST precision. A Pallas kernel takes the full weight stacks and indexes the layer and expert directly in its DMA maps. It double-buffers 18 MiB of weights and fuses gate, up, SiLU, and down. Three bf16 planes represent each float32 activation, including both rounding residuals. They share one RHS and accumulate separately in float32.

Batch 1 uses the eight selected IDs directly. Batch 8 reuses one activation block across the active experts. Batch 32 packs up to eight tokens per expert tile, splitting larger groups.

Estimated speedups over baseline, assuming 6–12 microseconds per tile plus attention and routing overhead

- Batch 1 — 4× from avoiding layer slices and gathered weight copies.
- Batch 8 — 2.5× from direct streaming and about 52 tiles instead of 64 routes per layer.
- Batch 32 — 2.5× from about 112 tiles for 256 routes.

The source scan, both small CPU harness cases, and all five TPU7x lowerings passed. I also checked randomized and adversarial routing, including a full 144-tile schedule. TPU compilation and timing remain unverified.
