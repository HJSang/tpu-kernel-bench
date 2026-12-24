# moe_experts_qwen3moe — approach, checks, expected speed

## Approach (`/work/solution.py`)
1. Flatten `topk_ids` to `[tokens*top_k]` and take one **stable argsort**, so the (token, slot)
   pairs are bucketed by expert id in ascending expert order (`bincount` gives the group sizes).
   Pairs are then padded up to whole m-tiles (pad rows are given to the last group and dropped).
2. Gather `x` rows in that order once (`[pairs, 2048]` bf16).
3. **Grouped matmul** (`megablox` `gmm`, Pallas, one program per (n-tile, row-tile, k-tile)):
   `gu = xs @ w_gate_up[expert]` with fp32 accumulation and a bf16 tile result — the contract's
   `bf16(gu)` rounding; tile sizes `(tm,128,128)` with `tm = 64/128/256` chosen from `pairs`.
4. `act = bf16(silu(gate) * up)` (fp32 elementwise), then a second `gmm` for `w_down`, bf16 result
   (`bf16(y)`).
5. `out = bf16(0).at[token].add(bf16(y * w))`: the scatter runs in ascending expert order, so this
   reproduces HF's bf16 rounding per add; one argsort replaces the baseline's 128×token loop.

## What I checked
- `scan_solution.py`: clean. `tkb.lower_check` on TPU7x: `null` for all five workloads.
- `tkb.harness --untimed-only` (TPU interpret mode, CPU): `odd_tokens` error `null`.
- A stubbed-host test (same code, grouped matmul replaced by an exact f32 grouped GEMM) at 64
  tokens, uniform and skewed: dtype/shape right, worst error 0.37–0.40× the tolerance limit.
- Numerics study at 512 tokens: bf16-chained and fp32 accumulation both ≤0.5× the limit.
- VMEM per program: ≤ (tm,128) f32 acc + double-buffered (tm,128)/(128,128) bf16 tiles ≪ 32 MiB.

## Expected speed
Each expert's weights are streamed once per m-tile of its own rows instead of once per token-expert
pair, and the emulated per-token matvecs disappear. Estimated 0.6–2 ms/call (HBM-bound: 1.2 GB of
weights), i.e. ~200× (2048 prefill), ~500× (8192 prefill), ~200× (skewed), ~10× (decode b64)
against the baseline's 201/940/202/8.9 ms.
