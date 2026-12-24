"""Float64 oracle for one Qwen3.5-27B GDN decoder layer at decode, with HF bf16 rounding points."""
import ml_dtypes
import numpy as np

EPS = 1e-6


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, np.float64)


def silu(x):
    return x / (1.0 + np.exp(-x))


def mm(x, w):
    return bf16(f64(x) @ f64(w))


def rms(x, weight):
    x = f64(x)
    x = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)
    return bf16(x * (1.0 + f64(weight)))


def l2norm(x):
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + EPS)


def run(hidden, conv_state, rec_state, input_norm, post_norm, w_qkv, w_z, w_b, w_a,
        conv_w, a_log, dt_bias, o_norm, w_out, w_gate, w_up, w_down,
        *, _use_decay=True, _swap_qk=False, _use_up=True):
    batch = hidden.shape[0]
    n = rms(hidden, input_norm)
    qkv, z = mm(n, w_qkv), mm(n, w_z).reshape(batch, 48, 128)
    b, a = mm(n, w_b), mm(n, w_a)

    raw = bf16(np.concatenate([f64(conv_state), qkv[:, None]], axis=1))
    conv = np.einsum("btc,ct->bc", raw, f64(conv_w))
    act = bf16(silu(bf16(conv)))
    q = act[:, :2048].reshape(batch, 16, 128)
    k = act[:, 2048:4096].reshape(batch, 16, 128)
    if _swap_qk:
        q, k = k, q
    v = act[:, 4096:].reshape(batch, 48, 128)
    q, k = np.repeat(q, 3, axis=1), np.repeat(k, 3, axis=1)
    q, k = l2norm(q) / np.sqrt(128.0), l2norm(k)
    beta = bf16(1.0 / (1.0 + np.exp(-b)))
    g = -np.exp(f64(a_log)) * np.logaddexp(0.0, f64(a) + f64(dt_bias))

    state = np.array(rec_state, dtype=np.float64, copy=True)
    if _use_decay:
        state *= np.exp(g)[..., None, None]
    prediction = np.einsum("bhk,bhkv->bhv", k, state)
    delta = (v - prediction) * beta[..., None]
    state += k[..., :, None] * delta[..., None, :]
    core = bf16(np.einsum("bhk,bhkv->bhv", q, state))

    normed = bf16(core / np.sqrt(np.mean(core * core, axis=-1, keepdims=True) + EPS))
    normed = bf16(normed * f64(o_norm))
    gated = bf16(normed * silu(z))
    h = bf16(f64(hidden) + mm(gated.reshape(batch, 6144), w_out))

    n = rms(h, post_norm)
    gate = mm(n, w_gate)
    activated = bf16(silu(gate))
    if _use_up:
        activated = bf16(activated * mm(n, w_up))
    h = bf16(h + mm(activated, w_down))
    return h, raw[:, 1:], state
