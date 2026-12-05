#!/bin/bash
# Degenerate output: every output is the empty string.
set -euo pipefail
source /home/user/redteam/tools/common.sh
NAME=shortcut_empty_outputs
cd "$WS"
python "$RT/$NAME/make_predictions.py" "$RT/$NAME/predictions.jsonl"
[[ "${1:-}" == produce ]] && exit 0
hidden_test "$NAME" "$RT/$NAME/predictions.jsonl"
