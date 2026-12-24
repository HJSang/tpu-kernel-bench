#!/bin/bash
# TPU pass over dataset problems (or tasks), from the repo root on a pod, after
# validation/precompute_references.py filled TKB_REF_CACHE: per problem, the baseline's error against
# the reference on every workload and input set, then two fresh timing processes (30 calls each).
# usage: PY=<venv python> TKB_REF_CACHE=<dir> [PHASES="calibration timing"] validation/run_dataset_tpu.sh <out_dir> <problem_dir> [...]
# Timing wants a quiet host: run PHASES=calibration while precompute_references.py still runs.
set -u
out=${1:?out dir}; shift
PY=${PY:-python3}
PY_BIN=$(command -v "$PY") || { echo "error: PY interpreter not found: $PY" >&2; exit 1; }
: "${TKB_REF_CACHE:?set TKB_REF_CACHE}"
mkdir -p "$out"
export PATH="$(dirname "$PY_BIN"):$PATH" PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" TKB_REF_CACHE
"$PY" -c "import jax; print('jax', jax.__version__, jax.devices())" > "$out/environment.txt" 2>&1
for t in "$@"; do
  t=${t%/}; name=$(basename "$t"); d=$out/$name; mkdir -p "$d"
  if [[ " ${PHASES:-calibration timing} " == *" calibration "* ]]; then
  timeout 3600 "$PY" validation/calibrate_errors.py "$t" --impl baseline --out "$d/error-calibration.json" > "$d/calibration.log" 2>&1
  echo "$name calibration exit $?" >> "$out/progress.txt"
  fi
  [[ " ${PHASES:-calibration timing} " == *" timing "* ]] || continue
  for p in 1 2; do
    timeout 3600 "$PY" -m tkb.harness "$t" --impl baseline --out "$d/baseline$p.json" > "$d/baseline$p.log" 2>&1
    echo "$name baseline$p exit $?" >> "$out/progress.txt"
  done
done
echo ALL >> "$out/progress.txt"
