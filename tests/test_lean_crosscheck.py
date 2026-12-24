"""Cross-check task references against the formulas proved in HJSang/tpu-kernel-lean (tests/lean_formulas.py).

For each task whose operator (or a composition of operators) has a Lean theorem, the exact-arithmetic Lean
formula, computed in float64 on the task's correctness workloads, must pass the task's own check against
the task's float64 reference. A failure means the task contract and the proved kernel disagree by more
than the task tolerance. Model constants (eps, scale, window, theta) are the model's, written here again;
RoPE frequency tables are taken from the reference because no Lean theorem covers how they are built
(the proved qk_norm_rope kernel takes the cos/sin table as an input). NumPy only.
"""
import json
import pathlib

import numpy as np
import pytest

import lean_formulas as lean
from tkb import harness

ROOT = pathlib.Path(__file__).parent.parent
COVERAGE = json.loads((ROOT / "dataset" / "lean_coverage.json").read_text())


def task_dir(name):
    hits = list((ROOT / "dataset" / "problems").glob(f"L*/{name}")) + [ROOT / "tasks" / name]
    return next(p for p in hits if (p / "task.json").exists())


def gqa(q_heads, kv_heads):
    return q_heads // kv_heads  # query head h reads kv head h // group (consecutive groups)


def cos_sin(positions, inv_freq, factor=1.0):
    angle = np.asarray(positions, np.float64)[:, None] * np.asarray(inv_freq, np.float64)[None, :]
    return np.cos(angle) * factor, np.sin(angle) * factor


def default_inv_freq(theta, dim):
    return theta ** (-np.arange(0, dim, 2, dtype=np.float64) / dim)


def rope_heads(x, cos, sin):  # x [tokens, heads, 2h]; cos/sin [tokens, h]
    return lean.rope_neox(x, cos[:, None, :], sin[:, None, :])


def attention_prefill(q, k, v, scale, window=None):  # q [b, t, hq, d]; k, v [b, t, hkv, d]
    b, t, hq, _ = q.shape
    g = gqa(hq, k.shape[2])
    out = np.empty(q.shape)
    for bi in range(b):
        for h in range(hq):
            for i in range(t):
                lo = 0 if window is None else max(0, i - window + 1)
                out[bi, i, h] = lean.attention_row(scale, q[bi, i, h], k[bi, lo:i + 1, h // g], v[bi, lo:i + 1, h // g])
    return out


def predict_rope_llama3(x, ref):
    cos, sin = cos_sin(x["positions"], ref.inverse_frequencies())
    return {"q_out": rope_heads(x["q"], cos, sin), "k_out": rope_heads(x["k"], cos, sin)}


def predict_rope_partial_qwen35(x, ref):
    cos, sin = cos_sin(x["positions"], default_inv_freq(1e7, 64))  # rotary dims: the first 64 of 256

    def rope(t):
        t = lean.f64(t)
        return np.concatenate([rope_heads(t[..., :64], cos, sin), t[..., 64:]], axis=-1)

    return {"q_out": rope(x["q"]), "k_out": rope(x["k"])}


def predict_rope_yarn_gptoss(x, ref):
    cos, sin = cos_sin(x["positions"], ref.INV_FREQ, ref.ATTENTION_FACTOR)
    return {"q_out": rope_heads(x["q"], cos, sin), "k_out": rope_heads(x["k"], cos, sin)}


def predict_rope_yarn_interleaved_deepseek(x, ref):
    cos, sin = cos_sin(x["positions"], ref.inverse_freq(64))

    def deinterleave(t):  # HF interleaved RoPE = NeoX RoPE of (even dims, odd dims)
        t = lean.f64(t)
        return np.concatenate([t[..., 0::2], t[..., 1::2]], axis=-1)

    return {"q_pe": rope_heads(deinterleave(x["q_pe"]), cos, sin),
            "k_pe": lean.rope_neox(deinterleave(x["k_pe"]), cos, sin)}


def predict_qkv_proj_qknorm_rope(x, ref):
    q = lean.matmul(x["x"], x["wq"]).reshape(len(x["x"]), -1, 128)
    k = lean.matmul(x["x"], x["wk"]).reshape(len(x["x"]), -1, 128)
    v = lean.matmul(x["x"], x["wv"]).reshape(len(x["x"]), -1, 128)
    cos, sin = cos_sin(x["positions"], default_inv_freq(1e6, 128))
    return {"q": rope_heads(lean.rms_norm(q, x["q_norm"], 1e-6), cos, sin),
            "k": rope_heads(lean.rms_norm(k, x["k_norm"], 1e-6), cos, sin), "v": v}


def predict_attention_decode_gqa(x, ref):
    q, kc, vc = x["q"], x["k_cache"], x["v_cache"]
    g = gqa(q.shape[1], kc.shape[2])
    out = np.empty(q.shape)
    for b in range(q.shape[0]):
        n = int(x["seq_lens"][b])
        for h in range(q.shape[1]):
            out[b, h] = lean.attention_row(128 ** -0.5, q[b, h], kc[b, :n, h // g], vc[b, :n, h // g])
    return {"out": out}


def predict_mla_decode_absorbed(x, ref):
    scale = (1.0 + 0.1 * np.log(40.0)) ** 2 / np.sqrt(192.0)  # YaRN mscale squared over sqrt(qk head dim)
    out = np.empty(x["q_nope"].shape)
    for b in range(out.shape[0]):
        n = int(x["seq_lens"][b])
        keys = np.concatenate([lean.f64(x["c_kv"][b, :n]), lean.f64(x["k_pe"][b, :n])], axis=-1)
        for h in range(out.shape[1]):
            q = np.concatenate([lean.matmul(x["q_nope"][b, h], x["w_uk"][h]), lean.f64(x["q_pe"][b, h])])
            latent = lean.attention_row(scale, q, keys, x["c_kv"][b, :n])
            out[b, h] = lean.matmul(latent, x["w_uv"][h])
    return {"out": out}


def predict_fp8_block_linear_deepseek(x, ref):
    xq, sx = ref.quant_act(x["x"])  # the activation quantization has no theorem; the GEMM does
    n = x["w"].shape[1]
    sb = np.repeat(lean.f64(x["w_scale"]), 128, axis=1)[:, :n]  # per (k block, column)
    return {"out": lean.block_scaled_mm(xq.reshape(len(xq), -1), sx, x["w"], sb, 128)}


def predict_flash_attention_fwd(x, ref):
    q, k, v = (np.moveaxis(lean.f64(x[n]), 1, 2) for n in ("q", "k", "v"))  # to [b, s, h, d]
    return {"o": np.moveaxis(attention_prefill(q, k, v, q.shape[-1] ** -0.5), 2, 1)}


def predict_moe_router_topk_decode(x, ref):
    k = {896: 16, 288: 8}[x["logits"].shape[1]]  # the task's static (experts, k) buckets
    weights, ids = lean.router_topk(x["logits"], x["bias"], k, 1e-20, 2.5)
    return {"weights": weights, "ids": ids}


PREDICT = {
    "rmsnorm_eps1e-5": lambda x, ref: {"out": lean.rms_norm(x["x"], x["weight"], 1e-5)},
    "rmsnorm_eps1e-6": lambda x, ref: {"out": lean.rms_norm(x["x"], x["weight"], 1e-6)},
    "rmsnorm_one_plus_w_gemma3": lambda x, ref: {"out": lean.norm_row(x["x"], x["weight"], 1e-6, gemma=True)},
    "rmsnorm_one_plus_w_qwen35": lambda x, ref: {"out": lean.norm_row(x["x"], x["weight"], 1e-6, gemma=True)},
    "rmsnorm_fwd_bwd": lambda x, ref: {"y": lean.rms_norm(x["x"], x["weight"], 1e-6)},
    "add_rmsnorm": lambda x, ref: dict(zip(("out", "h"), lean.residual_norm(x["x"], x["residual"], x["weight"], 1e-5, False))),
    "gemma3_sandwich_norm": lambda x, ref: dict(zip(("x_ffn", "h"), lean.residual_norm(
        lean.norm_row(x["attn_out"], x["post_attention_weight"], 1e-6, True), x["residual"],
        x["pre_feedforward_weight"], 1e-6, True))),
    "linear_bf16": lambda x, ref: {"out": lean.matmul(x["x"], x["w"])},
    "qkv_proj_qknorm_rope": predict_qkv_proj_qknorm_rope,
    "rope_llama3": predict_rope_llama3,
    "rope_partial_qwen35": predict_rope_partial_qwen35,
    "rope_yarn_gptoss": predict_rope_yarn_gptoss,
    "rope_yarn_interleaved_deepseek": predict_rope_yarn_interleaved_deepseek,
    "attention_prefill_gqa": lambda x, ref: {"out": attention_prefill(x["q"], x["k"], x["v"], 128 ** -0.5)},
    "attention_prefill_sliding_gemma3": lambda x, ref: {"out": attention_prefill(x["q"], x["k"], x["v"], 168 ** -0.5, 1024)},
    "attention_decode_gqa": predict_attention_decode_gqa,
    "mla_decode_absorbed": predict_mla_decode_absorbed,
    "flash_attention_fwd": predict_flash_attention_fwd,
    "fp8_block_linear_deepseek": predict_fp8_block_linear_deepseek,
    "moe_router_topk_decode": predict_moe_router_topk_decode,
}


def test_coverage_file_matches_the_checks():
    checked = {n for n, c in COVERAGE["tasks"].items() if c["status"] == "checked"}
    assert checked == set(PREDICT), checked ^ set(PREDICT)
    names = {p.name for p in (ROOT / "dataset" / "problems").glob("L*/*") if (p / "task.json").exists()}
    names |= {p.name for p in (ROOT / "tasks").iterdir() if (p / "task.json").exists()}
    assert set(COVERAGE["tasks"]) == names, set(COVERAGE["tasks"]) ^ names


@pytest.mark.parametrize("name", sorted(PREDICT))
def test_reference_agrees_with_lean_formula(name):
    task = harness.load_task(task_dir(name))
    ref = harness.load_impl(task["dir"] / "reference.py")
    for w, workload in enumerate(task["workloads"]):
        if workload["timed"]:
            continue
        inputs = harness.make_inputs(task, workload["axes"], np.random.default_rng([7, w]))
        refs = dict(zip(task["outputs"], harness.as_tuple(ref.run(**inputs))))
        for out, value in PREDICT[name](inputs, ref).items():
            sub = dict(task, outputs={out: task["outputs"][out]})
            got = np.asarray(value).astype(task["outputs"][out]["dtype"])
            assert harness.check([got], [np.asarray(refs[out], np.float64)], sub) is None, (workload["id"], out)


@pytest.mark.parametrize("name", sorted(n for n in PREDICT if (task_dir(n) / "mutants.py").exists()))
def test_lean_formula_rejects_every_mutant(name):
    """Negative control: with the Lean prediction as the reference, every known-wrong implementation that the
    task reference rejects on the Lean-covered outputs is rejected too, so agreement above is not a loose
    tolerance. (Mutants that only break uncovered outputs, such as a VJP, are out of scope.)"""
    task = harness.load_task(task_dir(name))
    ref = harness.load_impl(task["dir"] / "reference.py")
    mutants = harness.load_impl(task["dir"] / "mutants.py").MUTANTS
    caught, relevant = set(), set()
    for w, workload in enumerate(task["workloads"]):
        if workload["timed"]:
            continue
        inputs = harness.make_inputs(task, workload["axes"], np.random.default_rng([7, w]))
        predicted = PREDICT[name](inputs, ref)
        refs = dict(zip(task["outputs"], harness.as_tuple(ref.run(**inputs))))
        sub = dict(task, outputs={o: task["outputs"][o] for o in predicted})
        expected = [np.asarray(predicted[o], np.float64) for o in sub["outputs"]]
        for mutant in mutants:
            outs = dict(zip(task["outputs"], harness.as_tuple(mutant(ref, **inputs))))
            got = [np.asarray(outs[o]).astype(sub["outputs"][o]["dtype"]) for o in sub["outputs"]]
            if harness.check(got, [np.asarray(refs[o], np.float64) for o in sub["outputs"]], sub):
                relevant.add(mutant.__name__)
            if harness.check(got, expected, sub):
                caught.add(mutant.__name__)
    assert relevant <= caught, relevant - caught
