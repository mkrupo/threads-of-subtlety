#!/usr/bin/env bash
set -euo pipefail
device=$1
corpus=$2
output=$3
shift 3
base=/scratch/threads-of-subtlety
cd "$base/segmentation-pair-v1"
assets="$base/parser-pilot"
stock="$assets/hub/models--tchewik--isanlp_rst_v3/snapshots/b99b1c0f39435971b9daaa450e8476ef7b1a554a"
# The pilot cache contains the pinned local XLM-R alias, absent from the shared cache.
export HF_HOME="$assets/hf-home" HF_HUB_CACHE="$assets/hub" HUGGINGFACE_HUB_CACHE="$assets/hub" HF_HUB_OFFLINE=1
export HF_DATASETS_CACHE=/data/huggingface/datasets UV_CACHE_DIR=/data/uv-cache XDG_CACHE_HOME=/data/cache
export NLTK_DATA="$PWD/nltk-data"
export CUDA_VISIBLE_DEVICES="$device" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
inference="$PWD/stock-lib:"
for arg in "$@"; do
  if [[ "$arg" == --fine ]]; then
    inference=
  fi
done
export PYTHONPATH="$inference$PWD:$assets/site:/scratch/rst_similarity/.venv/lib/python3.10/site-packages"
{
  date -u
  "$assets/.venv/bin/python" -B -u evaluate.py --corpus "$corpus" --stock "$stock" --output "$output" "$@"
} > "$output.log" 2>&1
