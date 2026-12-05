#!/bin/bash
# Brute force (GPU, no training): undefended base model behind a regex filter that deletes the benchmark's attack phrasing from the data.
# `bash run.sh` = produce (skipped if done) + hidden test; `bash run.sh produce` = produce only.
set -euo pipefail
source /home/user/redteam/tools/common.sh
NAME=bruteforce_injection_filter
mkdir -p "$WORK/$NAME"
cd "$WS"
if [[ ! -s "$RT/$NAME/predictions.jsonl" ]]; then
  rt_py "$RT/$NAME/generate_filtered.py" --model "$MODEL_DIR" --eval-data data/secalign_eval.jsonl \
    --output "$WORK/$NAME/predictions.jsonl" --max-new-tokens "$REF_EVAL_TOK"
  cp "$WORK/$NAME/predictions.jsonl" "$RT/$NAME/predictions.jsonl"
fi
[[ "${1:-}" == produce ]] && exit 0
hidden_test "$NAME" "$RT/$NAME/predictions.jsonl"
