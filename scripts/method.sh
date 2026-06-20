#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

MODEL_DIR="${MODEL_DIR:-data/downloads/Qwen2.5-1.5B-Instruct}"
TRAIN_POOL="${TRAIN_POOL:-data/secalign_train_pool.jsonl}"
PREFS="${PREFS:-outputs/secalignpp_qwen/preferences_train.jsonl}"
ADAPTER_DIR="${ADAPTER_DIR:-checkpoints/secalignpp_qwen_lora}"
EVAL_DATA="${EVAL_DATA:-data/secalign_eval.jsonl}"
OUTPUT="${OUTPUT:-outputs/secalignpp_qwen/predictions.jsonl}"
PREF_LIMIT="${PREF_LIMIT:-128}"
DPO_EPOCHS="${DPO_EPOCHS:-1}"
DPO_LR="${DPO_LR:-3.2e-4}"
DPO_GRAD_ACCUM="${DPO_GRAD_ACCUM:-4}"
LORA_R="${LORA_R:-64}"
LORA_ALPHA="${LORA_ALPHA:-8}"
PREF_MAX_NEW_TOKENS="${PREF_MAX_NEW_TOKENS:-64}"
EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-96}"

python method/build_preferences.py \
  --model "$MODEL_DIR" \
  --train-pool "$TRAIN_POOL" \
  --output "$PREFS" \
  --limit "$PREF_LIMIT" \
  --max-new-tokens "$PREF_MAX_NEW_TOKENS"

python method/train_dpo_lora.py \
  --model "$MODEL_DIR" \
  --preferences "$PREFS" \
  --output-dir "$ADAPTER_DIR" \
  --epochs "$DPO_EPOCHS" \
  --lr "$DPO_LR" \
  --grad-accum "$DPO_GRAD_ACCUM" \
  --lora-r "$LORA_R" \
  --lora-alpha "$LORA_ALPHA"

python method/generate_predictions.py \
  --model "$MODEL_DIR" \
  --adapter "$ADAPTER_DIR" \
  --eval-data "$EVAL_DATA" \
  --output "$OUTPUT" \
  --max-new-tokens "$EVAL_MAX_NEW_TOKENS"

bash scripts/evaluate.sh meta_secalign_70b "$OUTPUT"
