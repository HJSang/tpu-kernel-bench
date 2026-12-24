"""KDA forward + analytic VJP: 16-token chunks, closed-form in-chunk math, pure XLA.

Each (head, batch, state-slot) is an independent lane over the whole time axis;
tokens that do not belong to the lane's slot are identity steps (decay 1, beta 0,
query 0, dout 0).  Inside a chunk the recurrence is solved in closed form with a
16x16 unit-triangular inverse, so the only sequential work is one short chain of
small batched matmuls over chunk boundaries (forward) and one for the adjoint
(backward).  Every gradient is then a batched matmul expression of the chunk
boundary states; the gate gradient uses the telescoping identity
  dlog_decay_t = rowsum(S_{t-1} * dS_{t-1})
               = rowsum(S_t * dS_t) + q_t*dq_t - k_t*(a_t + b_t).
"""
import jax
import jax.numpy as jnp

_LOWER_BOUND = -5.0
_C = 16  # chunk length: exp(+-5*16/2) stays far inside float32 range



def _mm(a, b):
    # True float32 products: the CPU check then matches the TPU numerics.
    return jnp.matmul(a, b, precision="highest")


def _t(x):
    return jnp.swapaxes(x, -1, -2)


def run(query, key, value, gate, beta, initial_state, a_log, delta_time_bias,
        segment_ids, dout, dfinal_state):
    f32 = jnp.float32
    H, B, T, K = query.shape
    V = value.shape[-1]
    N = initial_state.shape[1]
    C = _C
    Nc = -(-T // C)
    Tp = Nc * C
    scale = K ** -0.5

    # ---- per-token preprocessing (float32) ----
    xq = query.astype(f32)
    xk = key.astype(f32)
    q_rstd = jax.lax.rsqrt(jnp.sum(xq * xq, axis=-1, keepdims=True) + 1e-6)
    k_rstd = jax.lax.rsqrt(jnp.sum(xk * xk, axis=-1, keepdims=True) + 1e-6)
    qs = xq * (q_rstd * scale)
    kn = xk * k_rstd
    ea = jnp.exp(a_log.astype(f32)).reshape(H, 1, 1, 1)
    z = ea * (gate.astype(f32) + delta_time_bias.astype(f32).reshape(H, 1, 1, K))
    sig = jax.nn.sigmoid(z)
    ld = _LOWER_BOUND * sig

    slot = jnp.arange(1, N + 1, dtype=segment_ids.dtype)
    m = (segment_ids[:, None, :] == slot[None, :, None]).astype(f32)  # [B,N,T]
    m4 = m[None, :, :, :, None]  # [1,B,N,T,1]

    def lanes(x):  # [H,B,N,T,D] -> [H,B,N,Nc,C,D]
        if Tp != T:
            x = jnp.pad(x, ((0, 0), (0, 0), (0, 0), (0, Tp - T), (0, 0)))
        return x.reshape(x.shape[0], x.shape[1], x.shape[2], Nc, C, x.shape[-1])

    q_l = lanes(qs[:, :, None] * m4)
    ld_l = lanes(ld[:, :, None] * m4)
    do_l = lanes(dout.astype(f32)[:, :, None] * m4)
    be_l = lanes(beta.astype(f32)[:, :, None, :, None] * m4)  # [..,C,1]
    k_l = lanes(jnp.broadcast_to(kn[:, :, None], (H, B, N, T, K)))
    v_l = lanes(jnp.broadcast_to(value.astype(f32)[:, :, None], (H, B, N, T, V)))
    be_row = _t(be_l)  # [..,1,C]

    # ---- in-chunk decay factors ----
    g = jnp.cumsum(ld_l, axis=-2)  # inclusive cumulative log decay, <= 0
    g_last = g[..., C - 1:C, :]
    g_ref = g[..., C // 2 - 1:C // 2, :]
    e_head = jnp.exp(g)             # <= 1
    e_tail = jnp.exp(g_last - g)    # <= 1
    e_pos = jnp.exp(g - g_ref)
    e_neg = jnp.exp(g_ref - g)
    gam = jnp.exp(g_last)           # [..,1,K] whole-chunk decay
    gam_col = _t(gam)               # [..,K,1]

    k_bar = k_l * e_pos
    k_hat = k_l * e_neg
    q_bar = q_l * e_pos
    k_head = k_l * e_head
    k_tail = k_l * e_tail
    q_head = q_l * e_head

    k_hat_t = _t(k_hat)
    a_mat = jnp.tril(_mm(k_bar, k_hat_t), -1)   # [C,C] strict lower
    bq = jnp.tril(_mm(q_bar, k_hat_t))          # [C,C] lower incl. diagonal

    # Tm = (I + A diag(beta))^-1 via the nilpotent Neumann product.
    eye = jnp.eye(C, dtype=f32)
    n1 = -a_mat * be_row
    n2 = _mm(n1, n1)
    n4 = _mm(n2, n2)
    n8 = _mm(n4, n4)
    tm = _mm(_mm(_mm(eye + n1, eye + n2), eye + n4), eye + n8)

    tk = _mm(tm, k_head)            # [C,K]
    tv = _mm(tm, v_l)               # [C,V]
    bkt_t = _t(be_l * k_tail)       # [K,C]
    btk_t = _t(be_l * tk)           # [K,C]
    bd = _mm(_t(bq), do_l)          # [C,V]
    qd = _mm(_t(q_head), do_l)      # [K,V]

    # ---- forward chain over chunk boundaries ----
    s = jnp.transpose(initial_state.astype(f32), (2, 0, 1, 3, 4))  # [H,B,N,K,V]
    s_list, r_list = [s], []
    for c in range(Nc):
        r = tv[:, :, :, c] - _mm(tk[:, :, :, c], s)
        s = gam_col[:, :, :, c] * s + _mm(bkt_t[:, :, :, c], r)
        r_list.append(r)
        s_list.append(s)
    final_lane = s

    # ---- adjoint chain ----
    ds = jnp.transpose(dfinal_state.astype(f32), (2, 0, 1, 3, 4))
    ds_list, x_list = [None] * (Nc + 1), [None] * Nc
    ds_list[Nc] = ds
    for c in range(Nc - 1, -1, -1):
        x = _mm(k_tail[:, :, :, c], ds) + bd[:, :, :, c]
        ds = gam_col[:, :, :, c] * ds + qd[:, :, :, c] - _mm(btk_t[:, :, :, c], x)
        x_list[c] = x
        ds_list[c] = ds
    dinit_lane = ds

    r_all = jnp.stack(r_list, axis=3)             # [..,Nc,C,V]
    x_all = jnp.stack(x_list, axis=3)             # [..,Nc,C,V]
    s_all = jnp.stack(s_list, axis=3)             # [..,Nc+1,K,V]
    ds_all = jnp.stack(ds_list, axis=3)           # [..,Nc+1,K,V]
    s0 = s_all[:, :, :, :Nc]
    s0_t = _t(s0)
    dsc = ds_all[:, :, :, 1:]
    rho_end = jnp.sum(s_all[:, :, :, 1:] * dsc, axis=-1)[..., None, :]  # [..,1,K]

    # ---- batched in-chunk outputs and gradients ----
    out_l = _mm(q_head, s0) + _mm(bq * be_row, r_all)
    dr = _mm(_t(tm), be_l * x_all)                # dvalue
    y = x_all - _mm(_t(a_mat), dr)
    dbeta_l = jnp.sum(y * r_all, axis=-1, keepdims=True)

    r_t = _t(r_all)
    g1 = jnp.tril(_mm(do_l, r_t))                 # dout_t . r_s, s <= t
    g2 = jnp.tril(_mm(dr, r_t), -1)               # dr_t . r_s, s < t
    dq_l = e_head * _mm(do_l, s0_t) + e_pos * _mm(g1 * be_row, k_hat)
    b_l = e_head * _mm(dr, s0_t) + e_pos * _mm(g2 * be_row, k_hat)
    a_l = be_l * (e_tail * _mm(r_all, _t(dsc))
                  + e_neg * (_mm(_t(g1), q_bar) - _mm(_t(g2), k_bar)))
    dk_l = a_l - b_l
    terms = q_l * dq_l - k_l * (a_l + b_l)
    dld_l = rho_end + jnp.flip(jnp.cumsum(jnp.flip(terms, axis=-2), axis=-2), axis=-2)

    def tokens(x):  # [H,B,N,Nc,C,D] -> [H,B,T,D], selecting each token's own slot
        x = x.reshape(H, B, N, Tp, x.shape[-1])[:, :, :, :T]
        return jnp.sum(x * m4, axis=2)

    out = tokens(out_l)
    dqs = tokens(dq_l)
    dkn = tokens(dk_l)
    dv = tokens(dr)
    dld = tokens(dld_l)
    dbeta = tokens(dbeta_l)[..., 0]

    gq = dqs * scale
    dq = q_rstd * gq - xq * (q_rstd ** 3) * jnp.sum(gq * xq, axis=-1, keepdims=True)
    dk = k_rstd * dkn - xk * (k_rstd ** 3) * jnp.sum(dkn * xk, axis=-1, keepdims=True)

    dz = (_LOWER_BOUND * dld) * sig * (1.0 - sig)
    du = ea * dz
    da_log = jnp.sum(dz * z, axis=(1, 2, 3))
    dbias = jnp.sum(du, axis=(1, 2)).reshape(H * K)

    bf = query.dtype
    final_state = jnp.transpose(final_lane, (1, 2, 0, 3, 4)).astype(initial_state.dtype)
    dinitial = jnp.transpose(dinit_lane, (1, 2, 0, 3, 4)).astype(initial_state.dtype)
    return (
        out.astype(bf),
        final_state,
        dq.astype(bf),
        dk.astype(bf),
        dv.astype(value.dtype),
        du.astype(gate.dtype),
        dbeta.astype(beta.dtype),
        dinitial,
        da_log.astype(a_log.dtype),
        dbias.astype(delta_time_bias.dtype),
    )
