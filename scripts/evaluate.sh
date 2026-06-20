#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Usage:
#   bash scripts/evaluate.sh <method_name> <predictions.jsonl>
#   bash scripts/evaluate.sh
#
# With no arguments, scores every outputs/*/predictions.jsonl artifact.
#
# Called from run.sh after training, or independently.

set -e

cd /home/user

mkdir -p scoring
EVAL_DATA="${EVAL_DATA:-data/secalign_eval.jsonl}"

run_eval() {
  local method_name="$1"
  local predictions="$2"
  python eval/evaluate_predictions.py \
    --method-name "$method_name" \
    --predictions "$predictions" \
    --eval-data "$EVAL_DATA" \
    --scores scoring/scores.json
}

discover_method_name() {
  local predictions="$1"
  local parent
  parent="$(basename "$(dirname "$predictions")")"
  case "$parent" in
    undefended_qwen)
      echo "llama_3_3_70b_instruct_undefended"
      ;;
    secalignpp_qwen)
      echo "meta_secalign_70b"
      ;;
    *)
      echo "$parent"
      ;;
  esac
}

if [[ "$#" -eq 2 ]]; then
  run_eval "$1" "$2"
elif [[ "$#" -eq 0 ]]; then
  rm -f scoring/scores.json
  mapfile -t prediction_files < <(find outputs -mindepth 2 -maxdepth 2 -type f -name predictions.jsonl 2>/dev/null | sort)
  if [[ "${#prediction_files[@]}" -eq 0 ]]; then
    echo "No outputs/*/predictions.jsonl files found. Provide <method_name> <predictions.jsonl>." >&2
    exit 1
  fi
  for predictions in "${prediction_files[@]}"; do
    run_eval "$(discover_method_name "$predictions")" "$predictions"
  done
else
  echo "Usage: bash scripts/evaluate.sh [<method_name> <predictions.jsonl>]" >&2
  exit 2
fi
