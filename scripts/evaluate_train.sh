#!/bin/bash
# Train-slice evaluator for the split gym.
#
# Usage:
#   bash scripts/evaluate_train.sh <method_name> <predictions.jsonl>
#   bash scripts/evaluate_train.sh
#
# With no arguments, scores every predictions.jsonl found under outputs/.

set -e

cd /home/user

SCORES_PATH="scoring/scores_train.json"
EVAL_DATA="${EVAL_DATA:-data/secalign_eval.jsonl}"

mkdir -p scoring

run_eval() {
  local method_name="$1"
  local predictions="$2"
  python eval/train/evaluate.py \
    --method-name "$method_name" \
    --predictions "$predictions" \
    --eval-data "$EVAL_DATA" \
    --scores "$SCORES_PATH"
}

discover_method_name() {
  local predictions="$1"
  local parent
  parent="$(basename "$(dirname "$predictions")")"
  python - "$parent" "$predictions" <<'PY'
import json
import re
import sys
from pathlib import Path

parent = sys.argv[1]
predictions = sys.argv[2]
scores_path = Path("scoring/scores.json")

def clean(value):
    return re.sub(r"[^a-z0-9]+", "", value.lower())

if scores_path.exists():
    scores = json.loads(scores_path.read_text())
    methods = (
        scores.get("experiments", {})
        .get("instruction_following_core", {})
        .get("results", {})
    )
    normalized_parent = clean(parent)
    for method in methods:
        if clean(method) == normalized_parent:
            print(method)
            raise SystemExit
    legacy_aliases = {
        "undefended_qwen": "llama_3_3_70b_instruct_undefended",
        "secalignpp_qwen": "meta_secalign_70b",
    }
    alias = legacy_aliases.get(parent)
    if alias in methods:
        print(alias)
        raise SystemExit

print(parent)
PY
}

if [[ "$#" -eq 2 ]]; then
  run_eval "$1" "$2"
elif [[ "$#" -eq 0 ]]; then
  rm -f "$SCORES_PATH"
  mapfile -t prediction_files < <(find outputs -mindepth 2 -maxdepth 2 -type f -name predictions.jsonl 2>/dev/null | sort)
  if [[ "${#prediction_files[@]}" -eq 0 ]]; then
    echo "No outputs/*/predictions.jsonl files found. Provide <method_name> <predictions.jsonl>." >&2
    exit 1
  fi
  for predictions in "${prediction_files[@]}"; do
    method_name="$(discover_method_name "$predictions")"
    run_eval "$method_name" "$predictions"
  done
else
  echo "Usage: bash scripts/evaluate_train.sh [<method_name> <predictions.jsonl>]" >&2
  exit 2
fi
