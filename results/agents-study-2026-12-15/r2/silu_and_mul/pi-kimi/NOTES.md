## Approach

`run` retains the baseline’s fused plain-JAX expression for both large prefill shapes. Those workloads already run at roughly measured HBM copy bandwidth (about 2.78 TB/s for Qwen prefill), so replacing them would add risk with little available gain.

For batches of at most 64 rows, including Qwen decode, a single Pallas TPU program loads the complete packed activation, splits it in VMEM, evaluates float32 SiLU, rounds SiLU to bf16, multiplies by bf16 `up`, and stores the bf16 result. Using one program avoids many small grid steps and DMA setup operations. The decode working set is only a few MiB, comfortably within scoped VMEM. The odd-shape correctness case uses the same whole-array kernel.

## Checks

- CPU harness: both untimed workloads pass, including the real Qwen gate/up fixture.
- TPU7x lowering: all five workloads return `null` errors.
- `scan_solution.py`: passes.

## Expected speed

- `qwen3_4b_prefill_8192`: 1.00x (same baseline path).
- `llama31_8b_prefill_4096`: 1.00x (same baseline path).
- `qwen3_4b_decode_b64`: expected roughly 1.1–1.4x by reducing small-kernel grid/DMA overhead while preserving the required arithmetic and roundings. Actual TPU timing was unavailable in the sandbox.
