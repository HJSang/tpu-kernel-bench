#!/bin/bash
# Score one solution on one task: two fresh processes per side, then the rung.
# usage: ./run_task.sh tasks/<task> [solution.py]   (run from the repo root, on a TPU pod)
# Pinning the process to one TPU device is the caller's job; see README "Quickstart".
set -euo pipefail
task=${1:?task dir}; solution=${2:-}
out=results/$(basename "$task")/$(date +%Y%m%d-%H%M%S); mkdir -p "$out"
extra_impls=()
[ -f "$task/chunked_xla.py" ] && extra_impls=(chunked_xla)
for p in 1 2; do
  for impl in baseline ${extra_impls[@]+"${extra_impls[@]}"} shipped ${solution:+solution}; do
    [ "$impl" = shipped ] && [ ! -f "$task/shipped.py" ] && continue
    path=$impl; [ "$impl" = solution ] && path=$solution
    [ "$impl" = chunked_xla ] && path=$task/chunked_xla.py
    python3 -m tkb.harness "$task" --impl "$path" --out "$out/$impl$p.json"
  done
done
shopt -s nullglob
shipped=("$out"/shipped*.json)
chunked=("$out"/chunked_xla*.json)
extra_args=()
[ ${#chunked[@]} -gt 0 ] && extra_args=(--extra-baseline "${chunked[@]}")
shipped_args=()
[ ${#shipped[@]} -gt 0 ] && shipped_args=(--shipped "${shipped[@]}")
if [ -n "$solution" ]; then
  python3 -m tkb.score --baseline "$out"/baseline*.json ${extra_args[@]+"${extra_args[@]}"} ${shipped_args[@]+"${shipped_args[@]}"} --solution "$out"/solution*.json | tee "$out/score.json"
elif [ ${#shipped[@]} -gt 0 ]; then  # no solution: score the shipped kernel against the XLA baselines to see the starting gap
  python3 -m tkb.score --baseline "$out"/baseline*.json ${extra_args[@]+"${extra_args[@]}"} --solution "${shipped[@]}" | tee "$out/score.json"
else
  echo "no shipped kernel and no solution: baseline timings only"
  exit 0
fi
