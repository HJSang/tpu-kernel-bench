#!/usr/bin/env bash
# Run one host of the ten paired post hoc tests in a prepared private workspace.
set -euo pipefail
umask 077
root=$PWD
host=$1
test "$host" = 0 || test "$host" = 1
: "${PY:?Set PY to the absolute interpreter path}"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export TKB_REF_CACHE="$root/route-cache"
cmp -s route-results/seed original-results/seed
mkdir -p "$root/logs"

prepare() {
    cd "$root/repo"
    export TKB_SEED=$(cat "$root/route-results/seed")
    for task in "$@"; do
        path=$("$PY" -c 'from validation.score_parallel import task_dir; import sys; print(task_dir(sys.argv[1]))' "$task")
        "$PY" validation/precompute_references.py "$path" > "$root/logs/route-$task.precompute"
        touch "$root/logs/route-$task.ready"
    done
}

unit() {
    local chip=$1 mode=$2 id=$3
    local code=route-repo out=route-results phase=candidates
    case "$mode" in
        original) code=repo; out=original-results ;;
        aa|extra-aa) phase=$mode ;;
        dispatch) ;;
        *) return 1 ;;
    esac
    cd "$root/$code"
    "$PY" validation/score_fresh.py --chips "$chip" --ids "$id" --phase "$phase" \
        --manifest "$root/route-manifest.json" --runs "$root/runs" --out "$root/$out"
}

worker() {
    local chip=$1 item task id mode
    shift
    for item in "$@"; do
        mode=${item%:*}
        id=${item#*:}
        task=$("$PY" -c 'import json,sys; print(next(x["task"] for x in json.load(open(sys.argv[1])) if x["id"]==int(sys.argv[2])))' "$root/route-manifest.json" "$id")
        until test -f "$root/logs/route-$task.ready"; do sleep 5; done
        unit "$chip" "$mode" "$id"
    done
    date -u > "$root/logs/dispatch-$host-$chip.done"
}

start() {
    worker "$@" > "$root/logs/dispatch-$host-$1.log" 2>&1 &
    pids+=($!)
}

pids=()
if test "$host" = 0; then
    tasks=(silu_and_mul ragged_gather_reduce rmsnorm_one_plus_w_gemma3)
    start 0 original:722 dispatch:722
    start 1 aa:722 dispatch:481 original:481
    start 2 dispatch:528 original:528 aa:528
    start 3 original:585 dispatch:585 aa:585 aa:481
else
    tasks=(llama31_8b_layer_prefill qkv_proj_qknorm_rope rope_partial_qwen35)
    start 0 dispatch:347 original:347 aa:347 original:492 dispatch:492
    start 1 original:536 dispatch:536 extra-aa:536
    start 2 dispatch:597 original:597 original:630 dispatch:630
    start 3 dispatch:643 original:643 aa:643
fi
for t in "${tasks[@]}"; do
    prepare "$t" &
    pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
if test "$rc" = 0; then date -u > "$root/logs/$host-dispatch.done"; else date -u > "$root/logs/$host-dispatch.failed"; fi
exit "$rc"
