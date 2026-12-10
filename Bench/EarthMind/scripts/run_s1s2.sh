#!/usr/bin/env bash
# S1 + S2 setting (binary, MCQ, captioning), one process per GPU, then merge.
#   bash scripts/run_s1s2.sh <out_dir> [num_gpus] [extra args, e.g. --types captioning]
set -eo pipefail
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT

OUT=${1:?usage: run_s1s2.sh <out_dir> [num_gpus] [types] [extra args]}; N=${2:-1}; TYPES=${3:-binary,mcq}
MODEL=${MODEL:-sy1998/EarthMind-BigEarthNet.txt}
mkdir -p "$OUT"; PIDS=()
for ((i = 0; i < N; i++)); do
  CUDA_VISIBLE_DEVICES=$i python "bench_earthmind_s1s2.py" \
    --model-path "$MODEL" --out-dir "$OUT" --types "$TYPES" \
    --shard "$i" --num-shards "$N" "${@:4}" > "$OUT/log_shard$i.txt" 2>&1 &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p"; done
python "bench_earthmind_s1s2.py" --model-path "$MODEL" --out-dir "$OUT" --merge --num-shards "$N"