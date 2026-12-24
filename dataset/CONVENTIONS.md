# Dataset problem conventions

Every problem under `dataset/problems/L<level>/<name>/` uses the same task format as `tasks/`, so
`tkb.harness` runs it unchanged. Gold examples: `problems/L1/rmsnorm_eps1e-6`, `problems/L2/swiglu_mlp`.

## Levels

- **L1, primitive**: one operator of one model (a norm, a RoPE, an activation, a router, a GEMM).
- **L2, fusion**: a few operators a serving or training stack fuses (QKV projection + norm + RoPE,
  attention, an MLP, an MoE block, a GDN chunk).
- **L3, layer**: one full decoder layer of one model, decode or prefill.
- **L4, stack**: several layers in one call (megakernel). These are the hand-built tasks in `tasks/`.

## Files

| File | Content |
|---|---|
| `task.json` | the spec below |
| `README.md` | the contract the agent reads: math, signature, layouts, precision, workloads, tolerance |
| `reference.py` | float64 NumPy `run(**inputs)`, no JAX; returns one array or a tuple in `outputs` order |
| `baseline.py` | plain JAX `run(**inputs)` (jit-able, no Pallas), the same math and rounding points |
| `inputs.py` | `make_inputs(axes, rng)`, needed unless standard normals are valid inputs |
| `mutants.py` | `MUTANTS = [fn, ...]`, each `fn(ref, **inputs)` (`ref` is the loaded reference module) returning outputs of a plausible mistake; every mutant must fail the check on at least one correctness-only workload (a workload may be built to expose one mistake) |

`task.json` fields: `name` (= directory name), `level` (optional; curated tasks under `tasks/` use `level: null` and receive their levels in `dataset/build_manifest.py` / `dataset/tkb-v0.jsonl`), `op`, `phase` (`prefill`, `decode`,
`prefill+decode` or `train`), `models` (ids below), `family`, `direction` (`forward`,
`forward+backward`, `forward_and_vjp`, or `backward`), `mechanisms`, `inputs`, `outputs`, `tolerance`,
`workloads`, `sources`, and optional `calibration` (used by `tasks/linear_softmax_cross_entropy_fwd_bwd/task.json`).
Shapes name axes from each workload's `axes`; every axis used in a shape must be in every workload.

## Semantics

- Match Hugging Face transformers at commit `8e094f8970a60ca83052e2c199783b247b8fc13e` for the model
  named in `models`. Cite the modeling file in `sources`.
- Weights are stored `[in, out]` (transposed from `nn.Linear`); say so in the README.
- Inputs are bf16 activations and bf16 weights unless HF keeps them float32 (router weights, norm
  weights in gpt-oss, recurrent states). Model constants (eps, RoPE theta and scaling, window, scale,
  number of heads) are fixed per problem: a model whose constants differ gets its own problem.
- The reference rounds to bf16 exactly where HF does (after each `Linear`, after casts back from
  float32) using a `bf16()` helper, and computes everything else in float64.
- Discrete outputs (top-k ids, argmax tokens) use an exact tolerance (`rtol=atol=0`). Where the
  decision is within `TIE_GAP = 2e-4` of a tie (for example top-k score k minus score k+1), the
  reference returns NaN for that element and for every output element that depends on it; the harness
  does not compare NaN elements. Ids are returned as float64 arrays by the reference (to hold NaN)
  and as int32 by solutions.
- Caches: slots at or beyond a request's length hold `POISON = 300.0`; reading them must fail.

## Workloads

- The first workload is correctness-only (`"timed": false`): odd sizes (not multiples of 8 or 128),
  small enough for a float64 reference in a second. Shrink only free axes (tokens, batch, context);
  model axes (hidden, heads, head dim) keep the model's values unless the problem says otherwise.
- Then 2 to 5 timed workloads at the model's real shapes: decode batch 1 to 128, prefill 512 to 8192
  tokens, as fits the op. `provenance` names the model, the HF module and the phase.
- Every workload must be checkable on a CPU: the float64 reference under about 8 GB of memory and a
  few minutes (loop over heads, requests or experts to bound memory).
- Inputs: activations about N(0, 1), weights N(0, 1/fan_in), norm weights near 1 (or near 0 for
  `1 + w` norms), valid integer ids and positions.

## Tolerance (provisional until a TPU calibration)

| Level | Default |
|---|---|
| L1 | `rtol=atol=0.02`, `fraction` 0.9999 (a bf16 kernel lands 1 to 2 bf16 steps from HF on large values) |
| L2 | `rtol=atol=0.02`, `fraction` 0.999 |
| L3 | `rtol=atol=0.03`, `fraction` 0.999 |

Tighten an output whose values are much smaller than 1 (give it its own `atol`), so a zero output and
every mutant fail. Always `"calibrated": false` with a one-line `coverage` (existing note:
`flash_attention_fwd` and `flash_attention_bwd` store TPU calibration prose strings in `tolerance.calibrated`
instead of a boolean).

## Model ids

`llama31_8b`, `qwen3_4b`, `qwen3_30b_a3b`, `qwen35_27b`, `deepseek_v3`, `gemma3_27b`, `gpt_oss_20b`.
