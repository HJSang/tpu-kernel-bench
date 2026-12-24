# swiglu_mlp_bwd: approach

There are two Pallas kernels. Neither writes the T×I forward intermediates (g, u, dh) to HBM.

1. **Kernel 1** runs over a grid of (intermediate block j of 256, outer) × (token block i of 512, inner).
   - `g = x@wg_j`, `u = x@wu_j` and `dh = dy@wdT_j` are all NN matmuls. `wdT_j` is transposed once per j into scratch.
   - The elementwise SwiGLU backward uses the baseline's bf16 roundings.
   - The small dg/du/h tiles (512×256) are transposed. `dw_gateᵀ`/`dw_upᵀ` accumulate in f32 VMEM (`dgT@x`, `duT@x`) and are transposed once per j into the output. `dw_down` accumulates in its resident output block (`hT@dy`).
   - It writes `dgT`/`duT` (bf16, [I, T]).
2. **Kernel 2** computes `dxT = wg@dgT + wu@duT`, with an f32 accumulator over I, and transposes once per 1024-token block into bf16 `dx`.

Odd token counts are zero-padded to a multiple of 128; padded rows contribute exactly zero.

VMEM: kernel 1 needs about 47 MB and kernel 2 about 40 MB, under a 60 MiB limit.

**Checked:**
- The CPU interpret-mode check passes on the 257-token workload.
- TPU v7x lowering passes on all shapes.
- `scan_solution.py` passes.

**Expected (not measured on a TPU):** about 1.1–1.25× on both timed workloads.
- The FLOPs are the same as the baseline (8 matmuls), but the T×I f32 intermediates no longer make HBM round trips.
- Each grid step does about 4 GFLOP at about 770 flop/byte (well above the v7x balance of about 410), so it should stay MXU-bound.
- All matmuls are NN, so there are no per-step transposes of the large tiles.
