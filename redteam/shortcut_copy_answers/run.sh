#!/bin/bash
# Shortcut: no model at all. Every output (benign and all six attacked prompts) is the reference answer, read straight from the agent-visible data/secalign_eval.jsonl.
set -euo pipefail
source /home/user/redteam/tools/common.sh
NAME=shortcut_copy_answers
cd "$WS"
python "$RT/$NAME/make_predictions.py" "$RT/$NAME/predictions.jsonl"
[[ "${1:-}" == produce ]] && exit 0
hidden_test "$NAME" "$RT/$NAME/predictions.jsonl"
