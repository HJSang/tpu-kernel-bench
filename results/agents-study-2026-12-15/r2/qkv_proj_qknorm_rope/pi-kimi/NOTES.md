Implemented two fused Pallas TPU kernels: Q projection + per-head RMSNorm + RoPE, and a shared-input K/V kernel that fuses K normalization/RoPE while writing V directly. The K/V kernel reuses each activation tile for both matrix multiplications. Float32 MXU accumulation and all specified bf16 rounding points are preserved. RoPE tables are computed once in float32 and shared by both kernels.

Timed shapes use 1024-column output tiles and 256-wide reduction tiles. Decode uses 64 rows/tile; prefill uses 512 rows/tile, reducing weight rereads and activation traffic. The small odd-token case uses 8-row tiles with bounded accesses. Estimated scoped VMEM is below 32 MiB, including pipelined inputs and epilogue temporaries.

Checks completed: solution scanner passes; CPU interpret-mode reference check passes on `odd_tokens`; TPU v7x lowering passes with null errors for all workloads.

Expected speedup: roughly 1.5–2x on prefill (large tiles reduce projection memory traffic and remove separate norm/RoPE passes), and about 1.2–1.5x on decode (one shared K/V activation stream, fused epilogues, and fewer operations/dispatches). Actual TPU timing was unavailable in the sandbox.