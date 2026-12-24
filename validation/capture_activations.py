"""Capture real Qwen3-4B activations for the dataset's real-input workloads (dataset/fixtures/).

Runs the model in bf16 on CPU over real text (prose and code) and records, at layers 2, 18 and 34: the
residual stream entering input_layernorm and that norm's weight, the per-head query entering q_norm and
its weight, and (layer 18) the MLP's gate and up projections. Prints the statistics that random normals
miss: max |x| / rms and the largest channels.

usage (devbox): python validation/capture_activations.py <model_dir> <text files...> --out dataset/fixtures/qwen3_4b.npz
"""
import argparse

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LAYERS = (2, 18, 34)
MLP_LAYER = 18
TOKENS = 256


def bf16_bits(t):
    """bf16 tensor -> uint16 array of its bits (np.savez cannot store ml_dtypes' bfloat16 portably)."""
    return t.detach().to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("texts", nargs="+")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).eval()
    text = "\n\n".join(open(f).read() for f in a.texts)
    ids = tok(text, return_tensors="pt").input_ids[:, :TOKENS]
    found, hooks = {}, []
    for layer in LAYERS:
        blk = model.model.layers[layer]
        hooks.append(blk.input_layernorm.register_forward_hook(
            lambda m, i, o, L=layer: found.update({f"resid_{L}": i[0][0], f"ln_w_{L}": m.weight})))
        hooks.append(blk.self_attn.q_norm.register_forward_hook(
            lambda m, i, o, L=layer: found.update({f"q_{L}": i[0][0].reshape(-1, i[0].shape[-1]), f"qn_w_{L}": m.weight})))
    mlp = model.model.layers[MLP_LAYER].mlp
    hooks.append(mlp.gate_proj.register_forward_hook(lambda m, i, o: found.update({"gate": o[0]})))
    hooks.append(mlp.up_proj.register_forward_hook(lambda m, i, o: found.update({"up": o[0]})))
    with torch.no_grad():
        model(ids)
    for h in hooks:
        h.remove()
    found[f"gate_up_{MLP_LAYER}"] = torch.cat([found.pop("gate"), found.pop("up")], dim=-1)
    arrays = {k: bf16_bits(v) for k, v in found.items()}
    np.savez_compressed(a.out, tokens=ids[0].numpy().astype(np.int32), **arrays)
    for k, v in sorted(found.items()):
        x = v.float()
        rms = x.pow(2).mean().sqrt().item()
        flat = x.abs().reshape(-1, x.shape[-1]).amax(0)
        top = torch.topk(flat, 3)
        print(f"{k:12s} shape {tuple(x.shape)} rms {rms:.3g} max/rms {x.abs().max().item() / rms:.3g} "
              f"top channels {top.indices.tolist()} at {[round(t, 1) for t in top.values.tolist()]}")


if __name__ == "__main__":
    main()
