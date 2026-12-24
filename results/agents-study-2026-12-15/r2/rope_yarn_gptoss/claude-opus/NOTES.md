# rope_yarn_gptoss

One fused Pallas kernel: trig plus rotation. q/k viewed as [T,4096]/[T,512] (free reshapes); each
128-lane column holds two split-half heads, so one [32,128] tile of cos and signed sin serves all 36
columns. Partner halves come from two lane rolls (on a u32 bitcast) plus a select; products and the add
are bf16 as in the contract. Trig is float32: 4-part Cody-Waite reduction plus Cephes polynomials, checked
against float64 for every position 0..131072 and all frequencies (max error ~1e-7, 11 of 4.2M bf16
values differ). Prefill positions are passed lane-major [1,T] and transposed once per step, avoiding a
128x-padded [T,1] array. Grid: 256 tokens/step for prefill (~9.5 MiB VMEM), 32 for decode.

Checked: harness CPU check passes, bit-exact against reference.py at T=37/64/1024, lower_check clean,
scan clean.

Expected (not measured on a TPU): prefill moves 144 MiB, ~54 us at 2.8 TB/s vs 98 us, about 1.6-1.8x.
Decode is one launch moving ~1.2 MB, a few us vs 6.7 us, about 1.5x or more.
