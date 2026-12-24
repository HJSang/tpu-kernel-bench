# attention_prefill_sliding_gemma3

**Approach.** One Pallas TPU kernel that computes only the 1024-key band. q/out are viewed as
`[T, 32*128]`, k/v as `[T, 16*128]` (free reshapes, no transposes or GQA repeat). Grid = (KV head,
1024-row query block). The KV head's whole K/V column stays in VMEM (same block index across the
inner grid axis); an in-kernel `fori_loop` walks 128-row query tiles, slicing a 1152-key window
(`pl.ds`, dynamic start) for both query heads of the group. The first block uses shorter causal
windows (256–1024 keys). Rounding chain kept: f32 MXU → bf16 → ×scale → bf16 → mask to bf16 min →
f32 softmax → bf16 probs → MXU → bf16. Other shapes pad T (1100 → 1152) or fall back to the baseline.

**Checked (CPU only, nothing timed).** Harness small workloads pass; `lower_check` clean on all four;
scan clean; extra interpret-mode runs at 1024/2048/2300/3072 tokens match the float64 reference to
bf16 rounding (same as baseline), and the full 4096×32-head shape matches the baseline.

**Expected (not measured — no TPU here).** Score elements drop ~4.1× (4096) and ~7.6× (8192), and
scores never touch HBM, whereas the baseline looks HBM-bound (~5 passes over the score matrix). My
guess: roughly 2–4× on 4096 and 4–7× on 8192. Risks: device-only compile checks, strided
block DMA cost, per-element kernel throughput.
