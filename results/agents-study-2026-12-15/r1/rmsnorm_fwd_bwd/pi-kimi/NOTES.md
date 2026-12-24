## Approach

`run` uses a fused Pallas TPU kernel for row counts divisible by 16. Each program loads one `(16, 2560)` tile of `x` and `dy`, computes both row reductions in float32, and writes `y`, `dx`, and a float32 per-tile `dweight` partial. A final JAX reduction sums the partials. This avoids the baseline's extra full-array passes while preserving the forward's bf16 rounding points and float32 gradients. The correctness-only 37-row shape uses the plain JAX baseline path, avoiding padded-lane reduction issues.

## Checks

- `scan_solution.py`: passed.
- `lower_check` on TPU7x: all three workloads returned `null` errors.
- Harness CPU check on `odd_rows`: passed.
- Two direct tests of the fused path with 16-row inputs: passed; `dx` was exact, `dweight` maximum error was below 2e-6, and `y` differed only by expected bf16 rounding.

## Expected speed

I expect roughly **1.4–1.7x on both timed workloads** (about 0.075–0.090 ms for 8,192 rows and 0.28–0.33 ms for 32,768 rows). The fused path approaches the HBM-traffic lower bound; its main extra cost is writing and reading the small float32 `dweight` partial array plus the second reduction kernel. The 16-row tile adds only about 6% traffic over the unavoidable inputs and outputs and keeps VMEM use conservative.
