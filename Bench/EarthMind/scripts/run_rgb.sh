#!/usr/bin/env bash
# RGB setting: the official BigEarthNet.txt EarthMind script, one process per GPU, then merge.
#   bash scripts/run_rgb.sh <out_dir> [num_gpus] [types]      types: binary,mcq (default), captioning, and bounding box
set -eo pipefail
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT

HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:?usage: run_rgb.sh <out_dir> [num_gpus] [types]}; N=${2:-1}; TYPES=${3:-binary,mcq}
MODEL=${MODEL:-sy1998/EarthMind-BigEarthNet.txt}
mkdir -p "$OUT"; PIDS=()
for ((i = 0; i < N; i++)); do
  CUDA_VISIBLE_DEVICES=$i BENTXT_SHARD=$i/$N BENTXT_TYPES=$TYPES python "$HERE/run_official_bench.py" \
    --model-path "$MODEL" --output-json "$OUT/shard${i}of$N.json" \
    --device cuda:0 > "$OUT/log_shard$i.txt" 2>&1 &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p"; done
python "$HERE/merge_official.py" "$OUT/earthmind_results.json" "$OUT"/shard*of$N.json