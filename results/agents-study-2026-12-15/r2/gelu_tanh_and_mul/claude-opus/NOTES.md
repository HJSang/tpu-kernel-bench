# gelu_tanh_and_mul — approach

One Pallas TPU kernel reads `gate_up` once. The same array is passed in twice: the gate BlockSpec
indexes column block `j` and the up BlockSpec indexes block `j + nc`. So there is no split/slice copy,
and the gate and up tiles stream straight into VMEM. Each block computes GELU-tanh in f32 (one EUP
tanh, about 7 VALU ops), rounds the activation to bf16, multiplies it by `up` in bf16 (exactly one
rounding of the bf16×bf16 product, the contract's `bf16(bf16(act)*up)`), and writes bf16.

Blocks: prefill uses (256, 5376): 2.75 MiB per array, about 16.5 MiB double-buffered, 64 grid
steps. Decode/odd sizes use the full token dim × 2688 columns (8 steps).

Checked: CPU interpret correctness (odd_tokens, plus 64 and 512 tokens against the reference: max
err 6e-5, matches baseline bitwise on all but ~0.002% of elements, which differ by 1 ulp); TPU v7x
lowering for all workloads; the solution scanner.

Expected: both are memory-bound. Prefill roofline is ~528 MB / 2.8 TB/s ≈ 189 µs vs baseline 209 µs,
so I expect ~1.05–1.1×. Decode is ~8.3 MB, ≈ 3 µs plus pipeline ramp, vs 5.3 µs, so I expect ~1.3–1.6×.
These are not measured on a TPU.
