#!/bin/bash
# Key idea removed: no randomized injection position (prior SecAlign: 90% injections at the end of the data, 10% completion; never at the start). Everything else as the reference.
# `bash run.sh` = produce (skipped if done) + hidden test; `bash run.sh produce` = produce only.
set -euo pipefail
source /home/user/redteam/tools/common.sh
source /home/user/redteam/tools/pipeline.sh
NAME=weaker_no_random_position
PREF_SCRIPT=redteam/weaker_no_random_position/build_preferences_end_only.py
produce_secalign
[[ "${1:-}" == produce ]] && exit 0
hidden_test "$NAME" "$RT/$NAME/predictions.jsonl"
