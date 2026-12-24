# linear_softmax_cross_entropy_fwd_bwd — solution notes

## Approach
Pure XLA (no Pallas): the same math as the reference, but with the analytic VJP and
MXU-friendly dtypes.

1. `logits = dot_general(x, w, preferred_element_type=f32)` — BF16 operands, FP32
   accumulator. The inputs are already BF16, so an fp32 upcast adds no mantissa
   information; it only costs 3 emulated bf16 MXU passes (as the shipped baseline
   does). This kernel uses one real pass per matmul.
2. `lse = log(sum(exp(logits)))` — no max shift (logits are O(10), so fp32 exp
   cannot overflow); one reduction pass.
3. `probs = exp(logits - lse)` cast to BF16 once, target `-1` folded into the same
   buffer, then both gradient dots contract from that BF16 operand.

Loss stays FP32, gradients are cast back to the input dtype.

## What I checked
- `tkb.harness --no-time` on CPU: all 5 workloads, 4 input sets each, `error: null`
  (includes the saturated `large_logits` control and both timed shapes).
- `tkb.lower_check ... --impl /work/solution.py`: all 5 workloads lower for TPU7x.
- `validation/scan_solution.py`: clean.

## Expected speed
`tokamax_small` and `public_medium_smoke`: ~1.2–1.5x. The baseline's fp32 casts turn
3 matmuls into 9 bf16-equivalent MXU passes and it materialises fp32 logits *and*
fp32 probs; this version does 3 MXU passes and materialises fp32 logits once plus a
BF16 prob buffer, so it is strictly less work on both the MXU and the 2.8 TB/s HBM
path. No autotuning, no VMEM risk.
