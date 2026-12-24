"""SGLang-TorchTPU's vendored fused Pallas router top-k."""

import importlib.util
import pathlib

_VENDOR_PATH = pathlib.Path(__file__).parent / "vendor" / "router_topk.py"
_SPEC = importlib.util.spec_from_file_location(
    "moe_router_topk_decode_vendor", _VENDOR_PATH
)
_VENDOR = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_VENDOR)


def _top_k(experts):
    if experts == 896:
        return 16
    if experts == 288:
        return 8
    raise ValueError(f"unsupported static expert count: {experts}")


def run(logits, bias):
    return _VENDOR.router_topk_jax(
        logits,
        bias,
        k=_top_k(logits.shape[1]),
        renormalize=True,
        eps=1e-20,
        scale=2.5,
    )
