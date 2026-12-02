#!/usr/bin/env bash
# Fit the HC3-style motif models (cohort_motifs.py) on a cohort, on the shared
# GPU host's CPUs. The host is shared: numeric libraries use one thread, the
# random forest uses RF_JOBS workers (default 4), and the job runs at nice 10.
#
# Usage: run-cohort-motifs.sh RUN_DIR
# RUN_DIR holds code/ (a git archive of the committed code). COHORT points at the
# verified cohort folder (prepared/, parser-verified/, parser-audit.json,
# sample.json, edu-scores/).
set -euo pipefail

run="$(cd "$1" && pwd)"
cohort="${COHORT:-/scratch/threads-of-subtlety/amazon23-confirm-v1.tFl3lr}"
jobs="${RF_JOBS:-4}"
export UV_CACHE_DIR=/data/uv-cache XDG_CACHE_HOME=/data/cache PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

cd "$run/code"
trap 'status=$?; printf "%s\n" "$status" > "$run/exit-status"' EXIT
date -u
uptime
sha256sum research/sentiment/cohort_motifs.py research/sentiment/motif_sfu.py
nice -n 10 "$HOME/.local/bin/uv" run -q --project research/sentiment --locked --python 3.11.15 \
    --with networkx==3.1 python -B -u -m research.sentiment.cohort_motifs \
    --corpus cohort --prepared "$cohort/prepared" --trees "$cohort/parser-verified" \
    --scores "$cohort/edu-scores/scores.jsonl" --audit "$cohort/parser-audit.json" \
    --scores-manifest "$cohort/edu-scores/manifest.json" --sample "$cohort/sample.json" \
    --baseline-config research/sentiment/replication/results/amazon/baseline-config.json \
    --rf-jobs "$jobs" --output "$run/output"
date -u
