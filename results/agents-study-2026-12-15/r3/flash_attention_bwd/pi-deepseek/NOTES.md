## Approach

Three fused Pallas kernels (VMEM-resident, only two fp32 row-statistic vectors
go to HBM), over `(b*h, seq, 128)` views, block 128 (== head_dim so the
replicated row stats broadcast against the score tile for free):

1. `stats` (per query block): emits `log l_i` and `di_i = sum_d o_id do_id`,
   the latter as `sum_j p_ij (v_j . do_i)` in fp32 - no bf16 rounding of `p`.
2. `dkv` (per key block): `dv = sum_i p^T do`, `dk = scale sum_i ds^T q`.
3. `dq` (per query block): `dq = scale sum_j ds k`.

`p = exp(scale q.k - log l)`, `dp = do v^T`, `ds = p (dp - di)`. Folding the
normalization into the exponent halves the bf16 rounding noise versus rescaling
the cotangent (0.5x tolerance vs 1.0x). Causality: triangular block set from
index-map remaps + `pl.when`, grid `(bh, n, n+1)` with the diagonal block in a
dedicated slot.

## Checks

`scan_solution.py` rc=0; `lower_check` clean on all 5 workloads; harness
`--no-time` (4 sets each) all 5 workloads pass, worst element 0.5x
tolerance, zero outliers.

## Expected speedup vs 0.3264 / 0.317 / 2.741 ms

b4_s1024 ~3x, b1_s2048 ~2.5x, b1_s4096 ~5x; ~2.5x less HBM traffic than the
shipped kernel.
