# router_softmax_topk_renorm

One Pallas kernel; no full softmax, no XLA `top_k`.
- Softmax keeps the order of the logits, so top-8 probs = top-8 logits; weights = `exp(l_k-l_max)/sum_top8 exp(l_j-l_max)`.
- Logits are bf16 values (the contract; inputs.py confirms it), so the low 16 bits of each f32 are zero.
  Each logit becomes one int32 key: high half = the value mapped so integer order matches float order,
  low half = `127-id`. One max-reduction gives value and id (lower id wins exact ties). Done 8 times,
  masking out each winner.
- Each 128-token chunk is transposed in-kernel (experts on sublanes) so the reductions are mostly
  VPU maxes over 16 register-resident vregs. Ids and weight bits are packed into one tile and
  transposed back once. 1024-token grid blocks; decode is one 128-row block over 64 rows.

Checked: CPU interpret harness passes on all 3 workloads; TPU7x lower_check shows no errors; scan is clean.

Expected: prefill_8192 about 5-10x faster (the 103 us baseline is dominated by top_k; the kernel reads
4 MB and does about 50 VPU ops per 128 tokens per selected expert). decode_b64 about 1.5-2x (one
launch versus XLA's multi-op softmax+top_k).
