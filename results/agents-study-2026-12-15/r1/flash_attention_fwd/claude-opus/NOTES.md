# flash_attention_fwd — approach

Pallas TPU causal flash-attention kernel. Grid = (batch*heads, q_blocks), bq=256. K/V of one head
are a single full-sequence VMEM block (≤2 MiB each at s=8192), fetched once per head and prefetched
for the next head. In the kernel, a `fori_loop` over kv blocks (bk=256 for s≤2048, 512 above)
handles the fully visible blocks without a mask, then the diagonal block gets an iota mask.
Blocks above the diagonal are never computed or loaded. Online softmax keeps f32 logits, f32
running max/sum, and an f32 accumulator; P is cast to bf16 for the PV matmul (as in the baseline).

Checks: CPU interpret passes on tiny/small_multi_batch, plus custom S=1024/2048 runs with the
production block configs (max abs err ≈0.005, inside 0.01+1%). `lower_check` gives null errors
on all six workloads, and the scan passes. VMEM use stays under ~10 MiB.

Expected: XLA builds the full S×S logits and does no causal skipping. The kernel does about half
the FLOPs and keeps everything in VMEM. Roughly: b4_s1024 and b1_s2048 ~3–5x (0.147/0.114 ms →
~30 µs), b1_s4096 ~10x+ (1.94 ms → ~0.1–0.15 ms), b1_s8192 ~8–10x (3.55 ms → ~0.35–0.45 ms),
limited by exp/VPU work and MXU use at head_dim 128. These are estimates; nothing was timed on a TPU.
