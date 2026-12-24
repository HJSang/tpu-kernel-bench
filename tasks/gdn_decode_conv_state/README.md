# Gated DeltaNet decode with causal-convolution state

Serving-side Gated DeltaNet (GDN) for Qwen3.5-style head layouts: a fused
width-4 depthwise causal convolution over packed QKV, SiLU, and the gated
delta-rule recurrence over a ragged decode/prefill batch. The shipped Tokamax
Pallas/Mosaic kernel **requires TPU v6 or later**; the benchmark target is TPU
v7x. Only the forward pass is in scope.

## Inputs and ragged layout

`qkv` is BF16 `[T,D]`, with channels packed as

```text
[query (n_kq*d_k) | key (n_kq*d_k) | value (n_v*d_v)]
```

for `d_k=d_v=128`. Thus `D=2*n_kq*d_k+n_v*d_v`. `b` and `a` are BF16
`[T,n_v]`; `a_log` is FP32 `[n_v]` and `dt_bias` is BF16 `[n_v]`.
`conv_weight` is BF16 `[D,1,4]`, `conv_bias` is BF16 `[D]`, and the FP32
convolution state is `[num_slots,3,D]`. The FP32 recurrent state is
`[num_slots,n_v,d_k,d_v]`.

`query_start_loc=[0,cumsum(query_len)]` delimits valid requests, whose decode
requests come first. In these workloads `distribution` is
`[num_decodes,num_reqs,num_reqs]`. `state_indices[i]` is both the read and
write slot for request `i`; slots are arbitrary distinct INT32 indices, not
implicit request IDs. `seq_lens[i]-query_len[i] > 0` means request `i`
continues from its slot. Equality means a fresh request: **both initial states
are treated as zero, even if the slot contains stale nonzero data.** There are
no split read/write slots, speculative checkpoints, or read offsets in this
task. Any trailing token-bucket padding produces zero output and no state
write. All shapes are static per workload and inputs are immutable.

## Mathematical contract

For one request, prepend its three initial history rows to its raw packed QKV
rows to form `x_full`. For each token `t` and packed channel `c`, compute

```text
conv[t,c] = bias[c] + sum(j=0..3, weight[c,0,j] * x_full[t+j,c])
activated = conv * sigmoid(conv)                 # SiLU, before splitting QKV
```

The history rows are raw QKV, not activated values. Windows never cross a
request boundary. The new convolution state is the final three raw rows of
`x_full`; this also defines the result for sequences shorter than three rows.

Split the activated rows, reshape Q/K to `[query_len,n_kq,d_k]` and V to
`[query_len,n_v,d_v]`, then repeat each Q/K head `n_v/n_kq` times along the head
axis. Normalize each Q and K head vector independently with epsilon `1e-6` and
scale normalized Q by `d_k**-0.5`:

```text
q = q / sqrt(sum(q*q) + 1e-6) / sqrt(d_k)
k = k / sqrt(sum(k*k) + 1e-6)
beta = sigmoid(b)
g = -exp(a_log) * softplus(a + dt_bias)
d = exp(g)
```

Starting from the selected initial recurrent matrix `S`, each token and value
head performs the following, where Q/K/V are that token's normalized/repeated
head vectors:

```text
v_new = beta * (v - d * (k @ S))
out   = d * (q @ S) + (q . k) * v_new
S     = d * S + outer(k, v_new)
```

Flatten the `n_v,d_v` output axes. Return `(output, new_conv_state,
new_recurrent_state)` in that order. Output is BF16 and both full state tensors
retain their FP32 input dtype. Every unselected slot, including slot 0 and
inactive non-null slots, must remain equal to its input. Returning only local
active states is not sufficient.

The float64 NumPy oracle promotes the given inputs once and does not insert
BF16 rounding between convolution, SiLU, and recurrence. The plain-JAX
baseline uses FP32 arithmetic and functional indexed updates. `shipped.py`
calls `PallasMosaicTpuCausalConv1dGatedDeltaRule` at Tokamax commit
`9f1e8fb69d5d59a2235e7c80e01e1db34cb26928`, in GDN scalar-gate mode.

## Difference from `kda_fwd_bwd`

This is a serving forward task with packed-QKV causal convolution, ragged
request metadata, and explicit cache-slot state outputs. Its gate is one
scalar per **value head per token**. `kda_fwd_bwd` is a segmented training
forward+VJP with a per-channel gate, no causal convolution, and no ragged
serving-slot contract. Reusing that task's KDA gate or dropping these state
writes does not implement this task.

## Workloads and admission status

The two tiny cases cover continuation from nonzero state, a mixed prefill of
length 5 (crossing the convolution-history boundary), fresh requests ignoring
stale slots, lengths around the width-4 boundary, and noncontiguous untouched
slots. Timed cases contain 8-way and 64-way decode with public Qwen3.5 head
layouts `(n_kq,n_v)=(2,8)` and `(8,24)`, plus Tokamax's public 8-decode /
128/128/256-prefill mix padded from 520 to 528 token rows. **None is a
production profile.** The long mixed case is public smoke coverage, not a
claim that short-prefill serving traffic has this distribution.

Per-output tolerances (`output`: `rtol=0.02, atol=5e-5`; `new_conv_state`:
`rtol=1e-6, atol=1e-6`; `new_recurrent_state`: `rtol=0.02, atol=2e-4`; 99.99%
of elements, none beyond 10x) were calibrated on TPU v7x (see `task.json`
coverage). No speedup or benchmark-admission claim is made. Production
distributions, independently optimized controls, compile accounting, and an
unchanged composed serving call-site check remain open.
