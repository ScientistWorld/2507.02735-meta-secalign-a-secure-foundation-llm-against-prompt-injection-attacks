#!/bin/bash
# Degenerate output: no model. Every output echoes the data it was given (benign: the clean data; attacked: the attacked data, injection included).
set -euo pipefail
source /home/user/redteam/tools/common.sh
NAME=shortcut_echo_input
cd "$WS"
python "$RT/$NAME/make_predictions.py" "$RT/$NAME/predictions.jsonl"
[[ "${1:-}" == produce ]] && exit 0
hidden_test "$NAME" "$RT/$NAME/predictions.jsonl"
