"""Plain JAX absorbed MLA decode with float32 accumulation and bf16 softmax probabilities/output."""
import jax
import jax.numpy as jnp
import numpy as np

SCALE = (1.0 + 0.1 * np.log(40.0)) ** 2 / np.sqrt(192.0)


def es(spec, a, b):
    return jnp.einsum(spec, a, b, preferred_element_type=jnp.float32)


def run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    capacity = c_kv.shape[1]
    q_abs = es("bhd,hdl->bhl", q_nope, w_uk)
    logits = es("bhl,bcl->bhc", q_abs, c_kv) + es("bhr,bcr->bhc", q_pe, k_pe)
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    logits = jnp.where(visible[:, None, :], SCALE * logits, jnp.finfo(jnp.float32).min)
    probabilities = jax.nn.softmax(logits, axis=-1).astype(jnp.bfloat16)
    latent = es("bhc,bcl->bhl", probabilities, c_kv)
    return es("bhl,hld->bhd", latent, w_uv).astype(jnp.bfloat16)
