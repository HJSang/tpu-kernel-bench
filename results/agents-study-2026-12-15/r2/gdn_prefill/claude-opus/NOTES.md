# gdn_prefill solution

**Approach.** The baseline runs a per-token `lax.scan` with 4096 dependent steps. This uses the chunk-64 WY form
as one Pallas kernel. The grid is (batch, key head, chunk); each step handles the 3 value heads sharing a q/k head.
Per step: f32 L2 normalisation, the decay matrix exp(G_i-G_j), and an exact (I+A)^-1 via the nilpotent product
(I-A)(I+A²)(I+A⁴)…. Then W/U = T·[βe^G k | βv], v_new = U-W·S, o = (q e^G)·S + (QKᵀ∘decay)·v_new, and the state
update. The f32 state stays in the resident output block across chunks. All matmuls are f32 at HIGHEST.
Transposes, padding and the cumsum of g happen in XLA.

**Checked.** The scan script passes and lower_check is null on all workloads. CPU interpret mode passes odd_tokens
and my own float64-reference comparisons at B=1,T=512 and B=2,T=200. The worst output error is 5% of tolerance;
the state is at about 1e-4 of tolerance.

**Expected.** Not measured (no TPU here). There are 1024 grid steps of small matmuls per timed workload, plus about
0.1 ms of transposes. I estimate 2–6 ms against 48 ms and 33 ms, roughly 8–20× faster on both.
