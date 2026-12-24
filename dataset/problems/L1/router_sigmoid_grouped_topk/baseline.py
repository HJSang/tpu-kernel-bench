"""Plain JAX DeepSeek-V3 noaux_tc grouped router; deterministic descending top-k order."""
import jax
import jax.numpy as jnp


def run(logits, e_score_correction_bias):
    tokens = logits.shape[0]
    scores = jax.nn.sigmoid(logits)
    choice = scores + e_score_correction_bias
    grouped = choice.reshape(tokens, 8, 32)
    top_two = jax.lax.top_k(grouped, 2)[0]
    group_scores = top_two.sum(axis=-1, dtype=jnp.float32)
    group_ids = jax.lax.top_k(group_scores, 4)[1]
    group_mask = jnp.zeros_like(group_scores, dtype=jnp.bool_)
    group_mask = group_mask.at[jnp.arange(tokens)[:, None], group_ids].set(True)
    eligible = jnp.broadcast_to(group_mask[:, :, None], (tokens, 8, 32)).reshape(tokens, 256)
    masked = jnp.where(eligible, choice, -jnp.inf)
    ids = jax.lax.top_k(masked, 8)[1]
    weights = jnp.take_along_axis(scores, ids, axis=-1)
    weights = weights / (weights.sum(axis=-1, keepdims=True, dtype=jnp.float32) + 1e-20)
    return ids.astype(jnp.int32), (2.5 * weights).astype(jnp.float32)
