# Implementation notes

## Pinned upstream evidence

All paths below are under
`tokamax/_src/ops/causal_conv1d_gated_delta_rule/` at commit
`9f1e8fb69d5d59a2235e7c80e01e1db34cb26928`.

- `reference.py:36-40` defines L2 normalization with FP32 accumulation and
  epsilon `1e-6`; `:43-97` defines the single-token GDN update, Q scaling,
  scalar decay, and rank-one state update.
- `reference.py:100-224` gives packed-QKV splitting, Q/K head repetition,
  sigmoid beta, `-exp(a_log)*softplus(a+dt_bias)`, ragged request mapping,
  fresh-state masking, and full-state scatter semantics.
- `reference.py:294-440` gives mixed-prefill/decode convolution boundary
  handling and raw-QKV final convolution-state extraction. `:506-563` derives
  `has_initial_state` from `seq_lens-query_lens` and composes convolution,
  SiLU, and recurrence.
- `base.py:39-91` is the upstream operator argument/return contract. The task
  omits optional split-read and speculative-checkpoint arguments and flattens
  `((new_conv,new_recurrent),output)` into three harness outputs.
- `pallas_mosaic_tpu.py:51-119` is the shipped wrapper call, including its
  compute/storage dtype arguments; `:217-222` restricts the kernel to TPU v6+.
- `wrapper.py:437-438,515-521,681-682` confirms that omitted read-slot indices
  default to `state_indices` and that the output is zero-initialized before the
  ragged kernels run. `:730-741` reshapes and returns the complete updated
  state tuple.
- `test_base.py:41` names the Qwen3.5 layouts `(2,8)`, `(8,24)`, `(8,32)`, and
  `(16,64)`. `:142-180` contains the public 64-way decode and 8+3 mixed
  patterns. `:230-294` constructs nonzero continuation states. `:401-589`
  checks stale-slot zeroing and continuation, and `:678-747` covers BF16
  activations/weights with FP32 recurrent state.
- `compute_gdn.py:334-441` independently confirms the shipped recurrent GDN
  equations and scalar-per-value-head gating. No KDA/per-channel path is used.

The workload token counts and head counts are public smoke patterns, not
measured serving profiles. Input scales are synthetic and use only the
harness-provided NumPy generator.

## Deliberate task choices

`n_kq`, `n_v`, `d_k`, `d_v`, and `kernel_size` are static Python integers
recovered from array shapes in the baseline and shipped adapter, because the
harness permits only array inputs. Slot 0 is always unused; the tiny cases
also use noncontiguous active slots so accidental identity slot mapping and
clearing the whole state pool are visible. The mixed timed case has eight
trailing padded rows and therefore also checks zero-initialization.

The reference follows the base/local JAX reference's unrounded mathematical
convolution-to-SiLU path, promoted to float64. The baseline computes that path
in FP32. State inputs and outputs are FP32, avoiding per-token BF16 recurrent
state rounding as an additional ambiguity in this first draft.

## Must be checked on TPU

1. **Calibrate every output separately.** The per-output tolerances in task.json
   are provisional, sized on CPU to the public workloads (output rms about 1.2e-3,
   recurrent state about 1.3e-2). The first draft's common `0.05/0.05/0.9999`
   band was larger than the outputs, so a swapped query/key layout passed; the
   CPU self-check caught it on 2026-11-23. Upstream tests use `rtol=atol=2e-2` against a JAX
   reference, not against this float64 oracle. The local base reference keeps
   convolution output in FP32 before SiLU (`reference.py:294-440`), whereas
   the eager test reference casts it to QKV dtype (`gdn_attention_test.py:121`)
   and casts each recurrent update to state dtype (`:183`). Measure the shipped
   kernel's actual BF16 convolution/SiLU and FP32-state errors before admission.
2. Verify the pinned operator with BF16 `qkv/b/a/conv_weight/conv_bias/dt_bias`,
   FP32 `a_log` and states, and explicit
   `kernel_conv_weight_dtype=jnp.bfloat16`. Check noncontiguous `state_indices`
   and trailing token padding together; upstream covers these mechanisms in
   separate patterns, not this exact combination.
3. The baseline deliberately uses a token `lax.scan` and full-state functional
   scatters. Establish compile time, memory, and whether a stronger independent
   XLA control is needed. Validate all untouched slots and every timed output,
   then obtain production profiles before making a performance claim.

## Known-wrong variants the checker must reject

- Dropping convolution history, reading history across a request boundary,
  storing activated rather than raw QKV history, applying SiLU before the
  convolution, or treating width 4 as a dense full-channel convolution.
- Using stale state for a fresh request, zeroing a continuing request, or
  confusing `seq_lens` with `query_len` when deriving `has_initial_state`.
- Omitting L2 normalization or its epsilon, omitting the Q scale, repeating Q/K
  in the wrong head order, or splitting packed QKV at the wrong offsets.
- Using raw `b` instead of sigmoid beta; omitting `a_log`, `dt_bias`, softplus,
  or the negative gate sign; or substituting KDA's per-channel gate for GDN's
  scalar value-head gate.
- Computing the residual without decaying `k @ S`, dropping the `q.k` output
  term, or writing only the output without the final recurrent state.
- Returning zeroed/cleared inactive slots, touching slot 0, using request IDs
  as physical slots, mutating inputs instead of returning full states, or
  leaving nonzero trailing-padding outputs.

`tests/test_gdn_decode_conv_state.py` perturbs initial states, slot mapping,
packed Q/K order, and both gate inputs. It also checks exact preservation of
untouched slots and exact invariance to stale state for fresh requests.
