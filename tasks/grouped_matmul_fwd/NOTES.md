# grouped_matmul_fwd notes

## Upstream lines relied on

The local upstream copies named in the task prompt were read in full.

- `gmm.py:32-59`: argument validation, including rank-two `lhs`, rank-three `rhs`, and int32
  `group_sizes`.
- `gmm.py:62-73`: the m dimension must be divisible by the m tile size; k and n use irregular tile
  counts.
- `gmm.py:126-154`: group offsets are the cumulative sums of `group_sizes`; zero-sized groups are
  handled explicitly.
- `gmm.py:269-283`: stores select only rows between the current group's start and end offsets.
- `gmm.py:314-341`: public backend signature, `[m,k] @ [num_groups,k,n] -> [m,n]`, and defaults of
  float32 output, `(128,128,128)` tiling, no group offset, no existing output, and no transpose.
- `gmm.py:351-390`: a missing group offset becomes zero, and the complete `rhs.shape[0]` set of
  groups is visited without scheduling empty groups.
- `gmm.py:424-465`: the final partial k tile is zero-masked and `dot_general` accumulates in float32.
- `gmm.py:433-443`: the accumulated tile is cast to `preferred_element_type` on store.
- `gmm.py:476-513`: lhs/rhs index maps select an m tile and the current group's untransposed rhs.
- `gmm.py:526-561`: output shape/dtype and final return.
- `ops.py:22-60`: `ops.gmm` is the public custom-VJP wrapper and its forward calls `backend.gmm`
  with the same argument order used by `shipped.py`.

Accordingly, `shipped.py` passes `(lhs, rhs, group_sizes, jnp.float32, (128,128,128), None, None)`
positionally, then `transpose_rhs=False` and `interpret=False` by keyword. The reference and
baseline use the same contiguous-group semantics. The baseline's right-side `searchsorted` skips
empty groups because their cumulative end equals the preceding group's end.

## Must be checked on a real TPU / uncertainties

- No code was executed on the authoring machine. In particular, the empty-group metadata path,
  multiple groups storing into one m tile, and the `k=192, n=160` partial-tile workload need TPU
  validation. The source explicitly masks partial k tiles, while partial n tiles rely on Pallas block
  handling.
- The wrapper is invoked beneath the harness's outer `jax.jit`, while the backend is itself jitted
  and wrapped in `custom_vjp`. Check this nesting against the JAX version installed on the TPU.
- `rtol=0.01, atol=0.01` is not calibrated. Float32 accumulation-order differences, especially for
  `k=1024`, must be measured on the target TPU before treating the tolerance as final.
- The plain-JAX baseline forms `rhs[group_ids]`. XLA may fuse or materialize that `[m,k,n]` gather;
  check compilation time and memory on the timed workloads. It is a simple semantic baseline, not a
  claim about the best possible XLA formulation.
- All timed shapes and the workload-specific group-size patterns are placeholders, not profiled MoE
  configurations. Input values are standard normal, not measured activations or expert weights.

## Known-wrong references that must be rejected

1. **Use one expert for every row.** Return
   `lhs.astype(float64) @ rhs[0].astype(float64)` and ignore `group_sizes`. This is wrong even for
   `tiny_empty_groups`: its first 32 rows belong to group 1 and its remaining 96 rows to group 3, not
   group 0. Random distinct rhs matrices make the error much larger than tolerance.
2. **Compact empty groups and renumber the survivors.** Let
   `sizes = group_sizes[group_sizes != 0]`, then construct
   `ids = np.repeat(np.arange(sizes.size), sizes)` and compute each row with `rhs[ids[row]]`. For the
   tiny workload this incorrectly maps rows `0:32` to rhs 0 and rows `32:128` to rhs 1. The correct
   mapping is rhs 1 then rhs 3; empty entries must not change later rhs indices.
