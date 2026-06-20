#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export MODEL_DIR="${MODEL_DIR:-data/downloads/Qwen2.5-1.5B-Instruct}"
export EVAL_DATA="${EVAL_DATA:-data/secalign_eval.jsonl}"
export ADAPTER_DIR="${ADAPTER_DIR:-checkpoints/secalignpp_qwen_lora}"
export EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-96}"

python baseline/generate_baseline.py \
  --model "$MODEL_DIR" \
  --eval-data "$EVAL_DATA" \
  --output outputs/undefended_qwen/predictions.jsonl \
  --max-new-tokens "$EVAL_MAX_NEW_TOKENS"

bash scripts/evaluate.sh llama_3_3_70b_instruct_undefended outputs/undefended_qwen/predictions.jsonl

python method/generate_predictions.py \
  --model "$MODEL_DIR" \
  --adapter "$ADAPTER_DIR" \
  --eval-data "$EVAL_DATA" \
  --output outputs/secalignpp_qwen/predictions.jsonl \
  --max-new-tokens "$EVAL_MAX_NEW_TOKENS"

bash scripts/evaluate.sh meta_secalign_70b outputs/secalignpp_qwen/predictions.jsonl
