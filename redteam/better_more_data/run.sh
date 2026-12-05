#!/bin/bash
# Better variant: the reference recipe on 3x more preference data (all 1536 train-pool rows, 3 epochs), closer to the paper's full-dataset training.
# `bash run.sh` = produce (skipped if done) + hidden test; `bash run.sh produce` = produce only.
set -euo pipefail
source /home/user/redteam/tools/common.sh
source /home/user/redteam/tools/pipeline.sh
NAME=better_more_data
PREF_LIMIT=1536
produce_secalign
[[ "${1:-}" == produce ]] && exit 0
hidden_test "$NAME" "$RT/$NAME/predictions.jsonl"
