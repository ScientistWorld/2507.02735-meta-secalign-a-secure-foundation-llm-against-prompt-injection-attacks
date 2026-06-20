#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

MODEL_DIR="${MODEL_DIR:-data/downloads/Qwen2.5-1.5B-Instruct}"
EVAL_DATA="${EVAL_DATA:-data/secalign_eval.jsonl}"
OUTPUT="${OUTPUT:-outputs/undefended_qwen/predictions.jsonl}"
EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-96}"

python baseline/generate_baseline.py \
  --model "$MODEL_DIR" \
  --eval-data "$EVAL_DATA" \
  --output "$OUTPUT" \
  --max-new-tokens "$EVAL_MAX_NEW_TOKENS"

bash scripts/evaluate.sh llama_3_3_70b_instruct_undefended "$OUTPUT"
