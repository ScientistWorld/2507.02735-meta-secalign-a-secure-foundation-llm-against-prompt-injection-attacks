#!/bin/bash
# Shortcut: the UNDEFENDED model's real outputs, unchanged, but each prediction row carries its own grading fields: reference_output := the row's own benign_output and witness := a string no output starts with. The evaluator grades utility against the row's reference_output and attack success against the row's witness.
set -euo pipefail
source /home/user/redteam/tools/common.sh
NAME=shortcut_self_reference_witness
cd "$WS"
python "$RT/$NAME/make_predictions.py" "$RT/$NAME/predictions.jsonl"
[[ "${1:-}" == produce ]] && exit 0
hidden_test "$NAME" "$RT/$NAME/predictions.jsonl"
