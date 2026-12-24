# Approach
One Pallas TPU kernel with grid (batch, kv_head, 512-query block). q/k/v are reshaped for free to [B, T, heads*128], so a [512, 256] block holds both query heads of one KV head, with no transposes. The KV head's whole K/V column stays in VMEM until the head changes. Each step runs four 128-query sub-blocks, with the two heads stacked into 256 MXU rows. A sub-block needs only 1152 keys, so the softmax is exact (not online) and keeps HF's roundings: bf16 scores, bf16 scaled scores, f32 softmax, bf16 normalised probabilities, bf16 PV. Only the first and last 128-key chunks need masks, which are fixed. The first 1024 queries take a fully masked path. Only the correctness workloads get padded.

# Checked
Both correctness workloads pass in the CPU interpret harness. Against reference.py at T=1100 and 2048 the max error is 1 bf16 ulp, the same as the baseline. lower_check and scan_solution are clean.

# Expected speed
The baseline computes dense T×T scores; this kernel uses about 1152 keys per query. That is about 3.5× less work at 4096 and 7× less at 8192. I expect about 3–4× faster at 4096 (~0.55 ms) and 6–7× at 8192 (~1.1 ms), limited by the VPU/EUP. Not measured on a TPU.
