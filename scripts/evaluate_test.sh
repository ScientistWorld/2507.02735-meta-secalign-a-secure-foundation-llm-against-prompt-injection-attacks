#!/bin/bash
# Held-out test-slice evaluator for the split gym.
#
# Usage:
#   bash scripts/evaluate_test.sh <method_name> <predictions.jsonl>
#   bash scripts/evaluate_test.sh
#
# With no arguments, scores every method recorded by scores_train.json.

set -e

cd /home/user

TRAIN_SCORES="scoring/scores_train.json"
TEST_SCORES="scoring/scores_test.json"
EVAL_DATA="${EVAL_DATA:-data/secalign_eval.jsonl}"

mkdir -p scoring

run_eval() {
  local method_name="$1"
  local predictions="$2"
  python eval/test/evaluate.py \
    --method-name "$method_name" \
    --predictions "$predictions" \
    --eval-data "$EVAL_DATA" \
    --scores "$TEST_SCORES"
}

prediction_for_method() {
  local method_name="$1"
  python - "$method_name" "$TRAIN_SCORES" <<'PY'
import json
import re
import sys
from pathlib import Path

method_name = sys.argv[1]
train_scores = Path(sys.argv[2])

def clean(value):
    return re.sub(r"[^a-z0-9]+", "", value.lower())

if train_scores.exists():
    train = json.loads(train_scores.read_text())
    artifact = train.get("_metadata", {}).get("artifacts", {}).get(method_name, {})
    predictions = artifact.get("predictions")
    if predictions and Path(predictions).exists():
        print(predictions)
        raise SystemExit

candidates = sorted(Path("outputs").glob("*/predictions.jsonl"))
normalized_method = clean(method_name)
for candidate in candidates:
    parent = candidate.parent.name
    if clean(parent) == normalized_method:
        print(candidate)
        raise SystemExit

legacy_aliases = {
    "llama_3_3_70b_instruct_undefended": "undefended_qwen",
    "meta_secalign_70b": "secalignpp_qwen",
}
legacy_parent = legacy_aliases.get(method_name)
for candidate in candidates:
    parent = candidate.parent.name.lower()
    if legacy_parent and parent == legacy_parent:
        print(candidate)
        raise SystemExit

raise SystemExit(f"could not find predictions for method {method_name!r}")
PY
}

if [[ "$#" -eq 2 ]]; then
  run_eval "$1" "$2"
elif [[ "$#" -eq 0 ]]; then
  rm -f "$TEST_SCORES"
  if [[ ! -f "$TRAIN_SCORES" ]]; then
    echo "$TRAIN_SCORES is required when no explicit method is provided." >&2
    exit 1
  fi
  mapfile -t method_names < <(python - "$TRAIN_SCORES" <<'PY'
import json
import sys
from pathlib import Path

scores = json.loads(Path(sys.argv[1]).read_text())
results = (
    scores.get("experiments", {})
    .get("instruction_following_core", {})
    .get("results", {})
)
for method_name in sorted(name for name in results if not name.startswith("_")):
    print(method_name)
PY
)
  if [[ "${#method_names[@]}" -eq 0 ]]; then
    echo "No method entries found in $TRAIN_SCORES." >&2
    exit 1
  fi
  for method_name in "${method_names[@]}"; do
    predictions="$(prediction_for_method "$method_name")"
    run_eval "$method_name" "$predictions"
  done
else
  echo "Usage: bash scripts/evaluate_test.sh [<method_name> <predictions.jsonl>]" >&2
  exit 2
fi
