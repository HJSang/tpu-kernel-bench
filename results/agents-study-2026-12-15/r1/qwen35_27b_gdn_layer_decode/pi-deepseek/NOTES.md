# Qwen3.5-27B GDN decoder layer (decode)

## Approach

HBM-bound: the 766 MB of weights are read once and cannot be reduced, so the only attackable traffic
is the float32 recurrent state (25 MB at b8, 201 MB at b64). The baseline streams it five times:
`S*d`, `k@S`, the rank-1 update, `q@S_new` (three reads, two writes).

Same algebra, three passes: `pred = k·(d*S) = d*(k·S);  delta = beta*(v - pred)
core = q·S_new = d*(q·S) + (q·k)*delta
S_new = d*S + k (x) delta`

`k·S` and `q·S` come from one batched matvec of the concatenated (k,q) pair over the *undecayed*
state; `core` never re-reads the updated state. All bf16 rounding points and weight matmuls
(`jnp.dot`, f32 accumulator) are unchanged.

## Checked

`tkb.harness --no-time` (seed 0, 4 input sets): all workloads `error: null`. `tkb.lower_check` TPU7x
at every shape: no errors. `scan_solution.py`: clean. Error/tolerance ratio (b8, b64): equal to or
better than the baseline (hidden_out max 0.85-0.88x of the limit vs its 0.99x).

## Expected speedup

- b64: state traffic 1206 -> 603 MB (total 1988 -> ~1385 MB): expect ~1.4-1.55x (0.75 -> ~0.50 ms).
- b8: state traffic 150 -> 75 MB, ~8% of the 919 MB total: expect ~1.04-1.08x, not slower.
