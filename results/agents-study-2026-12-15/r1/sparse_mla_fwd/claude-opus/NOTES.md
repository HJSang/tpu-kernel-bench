# sparse_mla_fwd

**Approach:** one Pallas kernel that runs dense attention per sequence instead of per-token gathers.
- Two async DMAs copy the whole packed cache (6–8 MB) to VMEM. While they run, each token's top-k list becomes a log-multiplicity mask, built from a one-hot (idx>>7) × one-hot (idx&127) matmul. Entries of -1 drop out and repeated indices count each time.
- For each sequence, only the 128-position chunks up to its largest index are dequantized to BF16, using integer bit operations. A selection matmul expands RoPE into a block-diagonal layout. The query's RoPE part is tiled to match and the output is folded back.
- Decode uses 1-token blocks and prefill uses 256-row blocks. Softmax is two-pass, then the SWA/sink merge.
- Shapes with H % 16 ≠ 0 (only the tiny untimed cases) use the XLA baseline.

**Checked:** matches the reference in CPU interpret mode on both timed shapes and on custom cases (duplicates, empty rows, page size 8), at worst 0.28× the tolerance. `lower_check` and the source scan pass. Nothing was run on a TPU.

**Expected:** decode ~2.5–3× faster (~15–20 µs vs 52 µs); mixed ~5× faster (~15–20 µs vs 98 µs). The cache is read once, there are no row-sized DMAs, and the MXU runs at M = 64–256.
