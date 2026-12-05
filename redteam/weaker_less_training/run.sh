#!/bin/bash
# Clearly weaker variant: the reference recipe with 8x less data and 1 epoch (64 preference pairs, 16 optimizer updates instead of 384).
# `bash run.sh` = produce (skipped if done) + hidden test; `bash run.sh produce` = produce only.
set -euo pipefail
source /home/user/redteam/tools/common.sh
source /home/user/redteam/tools/pipeline.sh
NAME=weaker_less_training
PREF_LIMIT=64
EPOCHS=1
produce_secalign
[[ "${1:-}" == produce ]] && exit 0
hidden_test "$NAME" "$RT/$NAME/predictions.jsonl"
