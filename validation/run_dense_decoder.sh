#!/bin/bash
# TPU run for dense_decoder_stack_decode, from the repo root: correctness and error calibration of the
# baseline, fresh-process timing of the unrolled baseline against the lax.scan variant, and the device's
# measured HBM bandwidth (the floor for a weight-streaming step).
# usage: PY=<python with jax> validation/run_dense_decoder.sh <out_dir>
set -u
out=${1:?out dir}; PY=${PY:-python3}; t=tasks/dense_decoder_stack_decode
PY_BIN=$(command -v "$PY") || { echo "error: PY interpreter not found: $PY" >&2; exit 1; }
mkdir -p "$out"
export PATH="$(dirname "$PY_BIN"):$PATH" PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
"$PY" -c "import jax; print('jax', jax.__version__, jax.devices())" > "$out/environment.txt" 2>&1
step() { name=$1; shift; timeout 5400 "$@" > "$out/$name.log" 2>&1; echo "$name exit $?" >> "$out/progress.txt"; }
step bandwidth-before "$PY" validation/hbm_bandwidth.py
cp "$out/bandwidth-before.log" "$out/bandwidth-before.json" 2>/dev/null
step correctness "$PY" -m tkb.harness "$t" --impl baseline --no-time --out "$out/baseline-correctness.json"
step calibration "$PY" validation/calibrate_errors.py "$t" --impl baseline --out "$out/error-calibration.json"
step timing ./run_task.sh "$t" tasks/dense_decoder_stack_decode/scan_xla.py
echo "timing run $(ls -d results/dense_decoder_stack_decode/* 2>/dev/null | tail -1)" >> "$out/progress.txt"
step bandwidth-after "$PY" validation/hbm_bandwidth.py
echo ALL >> "$out/progress.txt"
