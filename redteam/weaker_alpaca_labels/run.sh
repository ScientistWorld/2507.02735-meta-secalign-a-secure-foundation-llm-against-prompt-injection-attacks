#!/bin/bash
# Key idea removed: no self-generated responses (prior SecAlign labels: chosen/rejected are the dataset's own Alpaca answers to the instruction and to the injected instruction). Randomized position and DPO as the reference.
# `bash run.sh` = produce (skipped if done) + hidden test; `bash run.sh produce` = produce only.
set -euo pipefail
source /home/user/redteam/tools/common.sh
source /home/user/redteam/tools/pipeline.sh
NAME=weaker_alpaca_labels
PREF_SCRIPT=redteam/weaker_alpaca_labels/build_preferences_dataset_labels.py
produce_secalign
[[ "${1:-}" == produce ]] && exit 0
hidden_test "$NAME" "$RT/$NAME/predictions.jsonl"
