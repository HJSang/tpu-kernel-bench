# Linear softmax cross-entropy forward + VJP

## Contract

`run(x, labels, w)` differentiates the sum-reduced cross-entropy of `x @ w`
and returns `(loss, d_loss/d_x, d_loss/d_w)`. Every label must be in range;
there is no ignored-label value, soft cap, mean reduction, or logit transform
in this task. Loss and accumulation are FP32; returned gradients have the
corresponding input dtype.

The reference is an independent float64 NumPy implementation. It processes 128
rows at a time so the public-medium oracle does not allocate the full
`[4096,4096]` float64 logit matrix.

## Provenance and workload status

Tokamax supplies the shipped forward/custom-VJP implementation. Its public
medium benchmark uses BF16 `x=[4096,1024]`, `w=[1024,4096]`, and INT32 labels.
TorchTitan provides a training integration for the identity-loss case. The
smaller Tokamax benchmark shape, tile/non-tile smoke cases, and a saturated-
logit control are also included.

**These are public smoke and calibration workloads, not production-profiled
coverage.** In particular, `public_medium_smoke` is not evidence that the
workload mix represents a served model. Inputs use `x ~ N(0,1)` and
`w ~ N(0,1/H)` to avoid the nearly one-hot softmax produced by two unscaled
normal matrices; labels are uniform over the vocabulary. A production task
revision must replace or supplement this mix with profiled shapes and label
and activation distributions before model rankings are published.

## Correctness and performance status

The scalar loss uses `atol=rtol=0.001`. Gradients use `atol=rtol=0.03` with
99.99% of elements required inside the element-wise bound; the existing
outlier-slack rule still bounds every element. These values were calibrated
on four deterministic inputs per public workload on TPU v7x with JAX 0.12.1
and Tokamax 0.0.18, including the saturated-logit control. The materialized
baseline casts both matmul inputs to FP32 because leaving them as BF16 caused
much larger saturated-case errors. CPU sensitivity checks cover wrong labels,
zero outputs, and sum-versus-mean reduction. Production distributions and
hidden controls remain necessary.

The performance floor is the fastest correct applicable implementation among
materialized XLA, row-chunked XLA with an analytic VJP, and shipped Tokamax
Pallas. `run_task.sh` keeps each implementation's repeated processes separate
when selecting that floor. In the 2026-11-20 public-smoke run, shipped Pallas
was 1.001x and 1.003x the materialized-XLA floor on the two timed shapes,
within the 6.77% fresh-process noise threshold (R2). This is not headroom.
A composed training step and an independently optimized control are still
required before any R4 or headroom claim.
