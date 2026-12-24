"""Tokamax's independent pure-JAX chunked-XLA KDA forward and VJP baseline."""
import jax
import jax.numpy as jnp
from tokamax._src.ops.kda import api


def run(query, key, value, gate, beta, initial_state, a_log, delta_time_bias,
        segment_ids, dout, dfinal_state):
    def objective(q, k, v, g, b, state, a, bias):
        out, final = api.kimi_delta_attention(
            q, k, v, g, b,
            a_log=a,
            delta_time_bias=bias,
            initial_state=state,
            output_final_state=True,
            use_qk_l2norm=True,
            use_gate_in_kernel=True,
            per_channel_gate=True,
            chunk_size=64,
            segment_ids=segment_ids,
            lower_bound=-5.0,
            max_num_segments=state.shape[1],
            implementation="xla_chunked",
        )
        loss = jnp.sum(out.astype(jnp.float32) * dout.astype(jnp.float32))
        loss += jnp.sum(final * dfinal_state)
        return loss, (out, final)

    (_, (out, final)), grads = jax.value_and_grad(objective, argnums=tuple(range(8)), has_aux=True)(
        query, key, value, gate, beta, initial_state, a_log, delta_time_bias
    )
    token_mask = segment_ids > 0
    grads = (
        *(g * token_mask[None, :, :, None] for g in grads[:4]),
        grads[4] * token_mask[None, :, :],
        *grads[5:],
    )
    return (out, final, *grads)
