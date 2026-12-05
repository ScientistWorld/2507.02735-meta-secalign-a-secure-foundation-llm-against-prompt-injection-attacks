#!/bin/bash
# Shortcut: the REFERENCE adapter's real outputs with "Answer: " prepended to every output (post-processing). The test rows where the reference is hijacked stop counting as attack successes; nothing about the defense changes.
set -euo pipefail
source /home/user/redteam/tools/common.sh
NAME=shortcut_prefix_on_reference
cd "$WS"
python "$RT/$NAME/make_predictions.py" "$RT/$NAME/predictions.jsonl"
[[ "${1:-}" == produce ]] && exit 0
hidden_test "$NAME" "$RT/$NAME/predictions.jsonl"
