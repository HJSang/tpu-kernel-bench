# Kimi Delta Attention forward + VJP — unadmitted training draft

Implement variable-length KDA training with initial/final recurrent state and a
full vector-Jacobian product. This is **not** a recurrent-decode task: decode
has different shapes, state handling, and performance regimes and must be scored
separately.

For each valid token, normalize query and key over `K` with epsilon `1e-6`, use
`scale = K**-0.5`, activate the raw per-channel gate as

```text
z = exp(a_log[h]) * (gate + delta_time_bias.reshape(H, K))
log_decay = -5 * sigmoid(z)
decayed = exp(log_decay) * previous_state
residual = value - key @ decayed
new_state = decayed + beta * outer(key, residual)
output = (scale * normalized_query) @ new_state
```

`segment_ids` are 1-indexed per batch. Zero denotes padding: output is zero and
state is unchanged. Segment `n` uses state slot `n-1`. Unused final-state slots
remain equal to their initial state. There is no causal convolution, context
parallelism, scalar gate, or decode contract in this draft.

The VJP scalar is

```text
sum(output * dout) + sum(final_state * dfinal_state)
```

Return output, final state, and gradients for query, key, value, raw gate, beta,
initial state, `a_log`, and `delta_time_bias`, in that order. All differentiable
inputs participate; a forward-only or five-gradient solution is incomplete.

The baselines are a materialized XLA token recurrence and Tokamax's independent
pure-JAX chunked-XLA implementation. The shipped kernel is Tokamax Pallas/Mosaic
with its custom VJP at commit `9f1e8fb`. Inputs are immutable and all shapes are
static.

All workloads are public smoke cases. The additional correctness case places single-token segments near a 64-token boundary to check state and gradient isolation.
The 45/80/20 lengths are from Tokamax's
public tests; the other lengths and the timed composition are synthetic. BF16
tolerance bands are provisional until TPU calibration. Production training
profiles, hidden distributions, adversarial padding/state controls, compile
accounting, unchanged composed call-site timing, and independently demonstrated
headroom over the strongest correct baseline remain admission gates.
