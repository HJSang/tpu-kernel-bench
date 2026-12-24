"""DeepSeek-V3 EP-shard MoE experts: per-expert token batching instead of a per-route loop.

Every routed expert gets a fixed-capacity batch of its tokens (ascending token order), so each
expert's three weight matrices are streamed once through a batched MXU matmul.  Experts with more
tokens than the capacity are finished by extra rounds in a (normally zero-trip) while loop.
Contributions are placed into a per-token slot buffer ordered by ascending expert id and folded
with a bf16 rounding per addition, so the HF accumulation order and every rounding point of the
contract are kept for any routing.
"""
import math

import jax
import jax.numpy as jnp


def _mm(a, w):
    return jnp.matmul(a, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _mlp(x, w_gate, w_up, w_down):
    return _mm(jax.nn.silu(_mm(x, w_gate)) * _mm(x, w_up), w_down)


def _capacity(tokens, experts, slots):
    # About 1/8 of the routes are local and spread over the local experts.
    mean = tokens * slots / 8.0 / experts
    cap = int(math.ceil(mean + 4.0 * math.sqrt(mean)))
    cap = max(8, -(-cap // 8) * 8)
    return min(tokens, cap)


def run(x, local_ids, weights, w_gate, w_up, w_down, w_shared_gate, w_shared_up, w_shared_down):
    tokens, dim = x.shape
    experts = w_gate.shape[0]
    slots = local_ids.shape[1]
    cap = _capacity(tokens, experts, slots)
    max_rounds = -(-tokens // cap)

    expert_ids = jnp.arange(experts, dtype=jnp.int32)
    onehot = local_ids[:, :, None] == expert_ids[None, None, :]            # [T, K, E]
    member = jnp.any(onehot, axis=1)                                       # [T, E]
    member_i = member.astype(jnp.int32)
    # Valid ids are unique within a token: at most one non-zero term per (token, expert).
    route_w = jnp.sum(jnp.where(onehot, weights[:, :, None], 0.0), axis=1)  # [T, E] f32
    rank_incl = jnp.cumsum(member_i, axis=0)                               # rank of token within expert, +1
    counts = rank_incl[-1]                                                 # [E]
    # Position of expert e among token t's local experts, ascending expert id.
    slot_of = jnp.cumsum(member_i, axis=1) - member_i                      # [T, E]
    route_w_flat = route_w.reshape(-1)
    slot_flat = slot_of.reshape(-1)
    pad_dest = tokens * slots + jnp.arange(experts * cap, dtype=jnp.int32).reshape(experts, cap)

    def one_round(first_rank, buf):
        target = first_rank + jnp.arange(cap, dtype=jnp.int32)             # ranks handled this round
        # Token holding rank `target` in expert e = number of tokens with inclusive rank <= target.
        idx = jnp.sum((rank_incl[:, :, None] <= target[None, None, :]).astype(jnp.int32), axis=0)  # [E, B]
        valid = target[None, :] < counts[:, None]
        idx = jnp.minimum(idx, tokens - 1)
        flat = idx * experts + expert_ids[:, None]
        w_sel = jnp.where(valid, jnp.take(route_w_flat, flat, mode="clip"), 0.0)
        slot_sel = jnp.take(slot_flat, flat, mode="clip")
        xg = jnp.take(x, idx.reshape(-1), axis=0, mode="clip").reshape(experts, cap, dim)
        y = _mlp(xg, w_gate, w_up, w_down)                                  # [E, B, D] bf16
        contrib = (y.astype(jnp.float32) * w_sel[:, :, None]).astype(jnp.bfloat16)
        dest = jnp.where(valid, idx * slots + slot_sel, pad_dest)           # padding rows fall out of range
        return buf.at[dest.reshape(-1)].set(contrib.reshape(experts * cap, dim), mode="drop",
                                            unique_indices=True)

    buf = jnp.zeros((tokens * slots, dim), jnp.bfloat16)
    buf = one_round(jnp.int32(0), buf)
    if max_rounds > 1:
        rounds = (jnp.max(counts) + (cap - 1)) // cap

        def cond(state):
            return state[0] < rounds

        def body(state):
            r, b = state
            return r + 1, one_round(r * cap, b)

        _, buf = jax.lax.while_loop(cond, body, (jnp.int32(1), buf))

    buf = buf.reshape(tokens, slots, dim)
    routed = buf[:, 0]
    for k in range(1, slots):
        routed = routed + buf[:, k]                                         # bf16 add: rounds every step
    shared = _mlp(x, w_shared_gate, w_shared_up, w_shared_down)
    return (routed + shared).astype(jnp.bfloat16)
