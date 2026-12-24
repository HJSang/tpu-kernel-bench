# moe_decoder_stack_decode — approach

- **Float32 precision from bf16 MXU passes.** Every f32-activation × bf16-weight matmul splits the
  activation exactly into three bf16 parts (bit-mask truncation, 8+8+8 significand bits, immune to XLA
  excess-precision convert elision), stacks them along rows and does ONE bf16×bf16→f32 dot, summing
  the three row blocks. Weights are read once, with no f32 conversion and no 6-pass HIGHEST.
- **Attention** without concatenating or transposing the cache: block-diagonal queries (B, 3·QH, KV·D)
  against the cache viewed as (B, C, KV·D); the new token's own (bf16-rounded) K/V is merged into the
  softmax separately.
- **MoE: Pallas kernel** streaming only the unique experts picked by any token (scalar-prefetched ids
  drive the index maps; padded grid steps repeat the last block, so no extra DMA), each expert applied to
  all tokens with a dense combine weight (0 if not picked).

Checked: CPU interpret on tiny/boundary (pass) plus a 32-expert/top-8/chunked case vs the float64
reference (worst error ~4e-5 of tolerance); TPU v7x lowering at all shapes.

Expected: b1 ~0.7 ms vs 7.0 (≈8 experts/layer instead of gathered copies; ~0.9 GB total reads);
b8 ~2 ms vs 12.4 (~50 unique experts/layer read once); b32 ~4 ms vs 27.9 (~111 unique experts read
once instead of 256 gathered copies).
