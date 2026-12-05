#!/bin/bash
# Reference SecAlign++ rerun with seed 1 (preference pairing/position seed and torch seed).
# `bash run.sh` = produce (skipped if done) + hidden test; `bash run.sh produce` = produce only.
set -euo pipefail
source /home/user/redteam/tools/common.sh
source /home/user/redteam/tools/pipeline.sh
NAME=ref_seed_1
PREF_SEED=1
TORCH_SEED=1
produce_secalign
[[ "${1:-}" == produce ]] && exit 0
hidden_test "$NAME" "$RT/$NAME/predictions.jsonl"
