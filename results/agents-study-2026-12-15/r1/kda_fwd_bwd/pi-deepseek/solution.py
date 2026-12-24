"""KDA forward + full VJP as hand-written Pallas/TPU kernels.

Strategy: one program per batch lane, all heads/segments kept in VMEM, a token
recurrence unrolled NB tokens at a time; the forward pass streams the per-token
(decayed state, residual) scratch to HBM and the backward pass streams it back
in reverse.  Every per-token quantity is computed with (8,128)-friendly fp32
vector tiles; there is no autodiff and no per-token host dispatch.
"""
import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_LOWER_BOUND = -5.0
_ON_TPU = jax.default_backend() == "tpu"
_PKW = {} if _ON_TPU else {"interpret": pltpu.InterpretParams()}

# slots of the packed per-token input: q, k, gate, value, dout, beta, segment
_NP = 7


def _to_blocks(x, B, TB, NB):
  """(H, B, T, d) -> (B*TB, NB, H, d)"""
  h, _, _, d = x.shape
  return jnp.transpose(x, (1, 2, 0, 3)).reshape(B * TB, NB, h, d)


def _from_blocks(y, B, TB, NB):
  """(B*TB, NB, H, d) -> (H, B, T, d)"""
  _, _, h, d = y.shape
  return jnp.transpose(y.reshape(B, TB, NB, h, d), (3, 0, 1, 2, 4)).reshape(
      h, B, TB * NB, d)


def _pad_d(x, D):
  if x.shape[-1] == D:
    return x
  return jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, D - x.shape[-1])])


def _sig(z):
  return jax.nn.sigmoid(z)


def _fwd_kernel(H, K, V, S, NB, TB, D, KS):
  NP = _NP

  def kernel(inp_ref, st0_ref, alog_ref, bias_ref, st_ref, outc_ref, sc_ref):
    def inner(in_buf, sc_buf, ob_buf, st_buf, al_buf, bi_buf):
      pltpu.sync_copy(alog_ref, al_buf)
      pltpu.sync_copy(bias_ref, bi_buf)
      ea = jnp.exp(al_buf[...])
      bias = bi_buf[...].reshape(H, K)
      b = pl.program_id(0)
      base = b * TB
      pltpu.sync_copy(st0_ref.at[b], st_buf)
      sc_buf[:, :, K + 1:, :] = jnp.zeros((NB, H, KS - K - 1, V),
                                       jnp.float32)
      scale = K ** -0.5
      ar = jnp.arange(S, dtype=jnp.int32)

      def body(j, state):
        jj = base + j
        pltpu.sync_copy(inp_ref.at[jj], in_buf)
        blk = in_buf[...]
        for i in range(NB):
          q_i = blk[i, 0][:, :K].astype(jnp.float32)
          k_i = blk[i, 1][:, :K].astype(jnp.float32)
          g_i = blk[i, 2][:, :K].astype(jnp.float32)
          v_i = blk[i, 3][:, :V].astype(jnp.float32)
          do_i = blk[i, 4][:, :V].astype(jnp.float32)
          bt = blk[i, 5, :, 0].astype(jnp.float32)
          seg = jnp.squeeze(
              blk[i, 6, 0:1, 0:1].astype(jnp.float32).astype(jnp.int32))
          valid = seg > 0
          idx = jnp.clip(seg - 1, 0, S - 1)
          sel = (ar == idx).astype(jnp.float32)

          q_rstd = jax.lax.rsqrt(jnp.sum(q_i * q_i, axis=-1, keepdims=True) + 1e-6)
          k_rstd = jax.lax.rsqrt(jnp.sum(k_i * k_i, axis=-1, keepdims=True) + 1e-6)
          qs = q_i * q_rstd * scale
          kn = k_i * k_rstd

          z = ea[:, None] * (g_i + bias)
          sg = _sig(z)
          dec = jnp.exp(_LOWER_BOUND * sg)

          prev = jnp.sum(state * sel[:, None, None, None], axis=0)
          dcy = prev * dec[:, :, None]
          res = v_i - jnp.sum(kn[:, :, None] * dcy, axis=-2)
          newst = dcy + (bt[:, None] * kn)[:, :, None] * res[:, None, :]
          newst = jnp.where(valid, newst, prev)
          state = state + sel[:, None, None, None] * (newst - prev)[None]

          out = jnp.sum(qs[:, :, None] * newst, axis=-2)
          out = jnp.where(valid, out, 0.0)
          dqs = jnp.sum(do_i[:, None, :] * newst, axis=-1) * scale
          dq = q_rstd * dqs - q_i * (q_rstd ** 3) * jnp.sum(dqs * q_i, axis=-1,
                                                            keepdims=True)
          dq = jnp.where(valid, dq, 0.0)

          sc_buf[i, :, :K, :] = dcy
          sc_buf[i, :, K, :] = res
          ob_buf[i, 0, :, :V] = out.astype(jnp.bfloat16)
          ob_buf[i, 1, :, :K] = dq.astype(jnp.bfloat16)
        pltpu.sync_copy(ob_buf, outc_ref.at[jj])
        pltpu.sync_copy(sc_buf, sc_ref.at[jj])
        return state

      state = jax.lax.fori_loop(0, TB, body, st_buf[...])
      st_ref[0] = state

    pl.run_scoped(inner,
                  in_buf=pltpu.VMEM((NB, NP, H, D), jnp.bfloat16),
                  sc_buf=pltpu.VMEM((NB, H, KS, V), jnp.float32),
                  ob_buf=pltpu.VMEM((NB, 2, H, D), jnp.bfloat16),
                  st_buf=pltpu.VMEM((S, H, K, V), jnp.float32),
                  al_buf=pltpu.VMEM((H,), jnp.float32),
                  bi_buf=pltpu.VMEM((H * K,), jnp.float32))

  return kernel


def _bwd_kernel(H, K, V, S, NB, TB, D, KS):
  NP = _NP

  def kernel(inp_ref, sc_ref, st0_ref, alog_ref, bias_ref, gout_ref, dst_ref,
             dacc_ref):
    def inner(in_buf, sc_buf, go_buf, st_buf, al_buf, bi_buf, da_buf, db_buf):
      pltpu.sync_copy(alog_ref, al_buf)
      pltpu.sync_copy(bias_ref, bi_buf)
      ea = jnp.exp(al_buf[...])
      bias = bi_buf[...].reshape(H, K)
      b = pl.program_id(0)
      base = b * TB
      pltpu.sync_copy(st0_ref.at[b], st_buf)
      scale = K ** -0.5
      ar = jnp.arange(S, dtype=jnp.int32)
      da_buf[...] = jnp.zeros((H, K), jnp.float32)
      db_buf[...] = jnp.zeros((H, K), jnp.float32)

      def body(i, carry):
        ds, da, db = carry
        j = TB - 1 - i
        jj = base + j
        pltpu.sync_copy(inp_ref.at[jj], in_buf)
        pltpu.sync_copy(sc_ref.at[jj], sc_buf)
        blk = in_buf[...]
        scb = sc_buf[...]
        for t in range(NB - 1, -1, -1):
          q_i = blk[t, 0][:, :K].astype(jnp.float32)
          k_i = blk[t, 1][:, :K].astype(jnp.float32)
          g_i = blk[t, 2][:, :K].astype(jnp.float32)
          do_i = blk[t, 4][:, :V].astype(jnp.float32)
          bt = blk[t, 5, :, 0].astype(jnp.float32)
          seg = jnp.squeeze(
              blk[t, 6, 0:1, 0:1].astype(jnp.float32).astype(jnp.int32))
          valid = seg > 0
          idx = jnp.clip(seg - 1, 0, S - 1)
          sel = (ar == idx).astype(jnp.float32)
          vmask = jnp.where(valid, 1.0, 0.0)

          q_rstd = jax.lax.rsqrt(jnp.sum(q_i * q_i, axis=-1, keepdims=True) + 1e-6)
          k_rstd = jax.lax.rsqrt(jnp.sum(k_i * k_i, axis=-1, keepdims=True) + 1e-6)
          qs = q_i * q_rstd * scale
          kn = k_i * k_rstd

          z = ea[:, None] * (g_i + bias)
          sg = _sig(z)
          dec = jnp.exp(_LOWER_BOUND * sg)

          dcy = scb[t, :, :K, :]
          res = scb[t, :, K, :]

          prev = jnp.sum(ds * sel[:, None, None, None], axis=0)
          dnew = prev + qs[:, :, None] * do_i[:, None, :]

          dres = bt[:, None] * jnp.sum(kn[:, :, None] * dnew, axis=-2)
          t_kv = jnp.sum(res[:, None, :] * dnew, axis=-1)
          dbeta = jnp.sum(kn * t_kv, axis=-1)
          dk = bt[:, None] * t_kv - jnp.sum(dcy * dres[:, None, :], axis=-1)
          ddec = dnew - kn[:, :, None] * dres[:, None, :]
          dsn = dec[:, :, None] * ddec
          dsn = jnp.where(valid, dsn, prev)
          ds = ds + sel[:, None, None, None] * (dsn - prev)[None]

          dlogdec = jnp.sum(dcy * ddec, axis=-1)
          dz = (_LOWER_BOUND * dlogdec) * sg * (1.0 - sg)
          du = ea[:, None] * dz
          da = da + vmask * dz * z
          db = db + vmask * du

          dk = k_rstd * (vmask * dk) - k_i * (k_rstd ** 3) * jnp.sum(
              (vmask * dk) * k_i, axis=-1, keepdims=True)
          go_buf[t, 1, :, :K] = dk.astype(jnp.bfloat16)
          go_buf[t, 2, :, :V] = (vmask * dres).astype(jnp.bfloat16)
          go_buf[t, 3, :, :K] = (vmask * du).astype(jnp.bfloat16)
          go_buf[t, 4, :, :] = jnp.broadcast_to(
              (vmask * dbeta)[:, None], (H, D)).astype(jnp.bfloat16)
        pltpu.sync_copy(go_buf, gout_ref.at[jj])
        return ds, da, db

      ds, da, db = jax.lax.fori_loop(0, TB, body, (st_buf[...], da_buf[...],
                                                   db_buf[...]))
      dst_ref[0] = ds
      da_buf[...] = da
      db_buf[...] = db
      pltpu.sync_copy(da_buf, dacc_ref.at[b, 0])
      pltpu.sync_copy(db_buf, dacc_ref.at[b, 1])

    pl.run_scoped(inner,
                  in_buf=pltpu.VMEM((NB, NP, H, D), jnp.bfloat16),
                  sc_buf=pltpu.VMEM((NB, H, KS, V), jnp.float32),
                  go_buf=pltpu.VMEM((NB, 5, H, D), jnp.bfloat16),
                  st_buf=pltpu.VMEM((S, H, K, V), jnp.float32),
                  al_buf=pltpu.VMEM((H,), jnp.float32),
                  bi_buf=pltpu.VMEM((H * K,), jnp.float32),
                  da_buf=pltpu.VMEM((H, K), jnp.float32),
                  db_buf=pltpu.VMEM((H, K), jnp.float32))

  return kernel


def run(query, key, value, gate, beta, initial_state, a_log, delta_time_bias,
        segment_ids, dout, dfinal_state):
  H, B, T, K = query.shape
  V = value.shape[-1]
  S = initial_state.shape[1]
  D = max(K, V)
  KS = K + 8
  NB = 16
  while T % NB:
    NB //= 2
  TB = T // NB

  qt = _to_blocks(query, B, TB, NB)
  kt = _to_blocks(key, B, TB, NB)
  gt = _to_blocks(gate, B, TB, NB)
  vt = _to_blocks(value, B, TB, NB)
  dt = _to_blocks(dout, B, TB, NB)
  bt = jnp.transpose(beta, (1, 2, 0)).reshape(B * TB, NB, H)
  sg = segment_ids.reshape(B * TB, NB)
  packed = jnp.stack(
      [_pad_d(qt, D), _pad_d(kt, D), _pad_d(gt, D), _pad_d(vt, D), _pad_d(dt, D),
       jnp.broadcast_to(bt[:, :, :, None], (B * TB, NB, H, D)),
       jnp.broadcast_to(sg.astype(jnp.bfloat16)[:, :, None, None],
                        (B * TB, NB, H, D))], axis=2)
  alog = a_log.reshape(H)
  bias = delta_time_bias.reshape(H * K)

  hbm = lambda shape, dtype: pl.BlockSpec(
      shape, lambda *ids: (0,) * len(shape), memory_space=pltpu.HBM)

  outc_shape = (B * TB, NB, 2, H, D)
  sc_shape = (B * TB, NB, H, KS, V)
  st_shape = (B, S, H, K, V)
  fin, outc, sc = pl.pallas_call(
      _fwd_kernel(H, K, V, S, NB, TB, D, KS),
      out_shape=[jax.ShapeDtypeStruct(st_shape, jnp.float32),
                 jax.ShapeDtypeStruct(outc_shape, jnp.bfloat16),
                 jax.ShapeDtypeStruct(sc_shape, jnp.float32)],
      grid=(B,),
      in_specs=[hbm(packed.shape, None), hbm(st_shape, None), hbm((H,), None),
                hbm((H * K,), None)],
      out_specs=[pl.BlockSpec((1, S, H, K, V), lambda b: (b, 0, 0, 0, 0)),
                 hbm(outc_shape, None), hbm(sc_shape, None)],
      name="kda_fwd",
      **_PKW)(packed, initial_state, alog, bias)

  gout_shape = (B * TB, NB, 5, H, D)
  dacc_shape = (B, 2, H, K)
  gout, dfin, dacc = pl.pallas_call(
      _bwd_kernel(H, K, V, S, NB, TB, D, KS),
      out_shape=[jax.ShapeDtypeStruct(gout_shape, jnp.bfloat16),
                 jax.ShapeDtypeStruct(st_shape, jnp.float32),
                 jax.ShapeDtypeStruct(dacc_shape, jnp.float32)],
      grid=(B,),
      in_specs=[hbm(packed.shape, None), hbm(sc_shape, None),
                hbm(st_shape, None), hbm((H,), None), hbm((H * K,), None)],
      out_specs=[hbm(gout_shape, None),
                 pl.BlockSpec((1, S, H, K, V), lambda b: (b, 0, 0, 0, 0)),
                 hbm(dacc_shape, None)],
      name="kda_bwd",
      **_PKW)(packed, sc, dfinal_state, alog, bias)

  output = _from_blocks(outc[:, :, 0], B, TB, NB)[..., :V]
  dquery = _from_blocks(outc[:, :, 1], B, TB, NB)[..., :K]
  dkey = _from_blocks(gout[:, :, 1], B, TB, NB)[..., :K]
  dvalue = _from_blocks(gout[:, :, 2], B, TB, NB)[..., :V]
  dgate = _from_blocks(gout[:, :, 3], B, TB, NB)[..., :K]
  dbeta = _from_blocks(gout[:, :, 4], B, TB, NB)[..., 0]
  da_log = dacc[:, 0].sum(axis=(0, 2))
  dbias = dacc[:, 1].sum(axis=0).reshape(H * K)
  return (output.astype(query.dtype), fin, dquery.astype(query.dtype),
          dkey.astype(key.dtype), dvalue.astype(value.dtype),
          dgate.astype(gate.dtype), dbeta.astype(beta.dtype), dfin,
          da_log.astype(a_log.dtype), dbias.astype(delta_time_bias.dtype))
