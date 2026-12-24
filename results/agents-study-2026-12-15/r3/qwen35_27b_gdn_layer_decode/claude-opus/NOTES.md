# qwen35_27b_gdn_layer_decode

**Approach.** The linear layers stay as XLA bf16 dots with f32 accumulation (they stream weights and are memory bound, like the baseline). The Gated DeltaNet state step is a single Pallas kernel: each 128x128 f32 head state is read once and written once. Per head it computes pk=k@S and pq=q@S on the old state with VPU sublane reductions, then delta=beta*v-beta*e*pk, S'=e*S+outer(k,delta), and o=e*pq+(q.k)*delta. The 4-row convolution, norms, gates and gated RMS are small elementwise ops that XLA fuses.
Grid is (batch, head-groups), with 0.75–1.5 MB state blocks that are double-buffered.

**Checked.** Correct on CPU (interpret mode) for all three workloads, including b8 and b64. Passes lower_check for TPU7x at every shape and passes scan_solution.

**Expected (not measured: no TPU here).** The state is 403 MB of read+write at b64. The baseline's
decay/einsum(HIGHEST)/update chain makes several passes over it, so b64 should improve noticeably (~0.75 → ~0.5–0.6 ms). The weights (~766 MB) dominate b8, so expect about baseline speed or slightly faster (~1.0–1.05x).
