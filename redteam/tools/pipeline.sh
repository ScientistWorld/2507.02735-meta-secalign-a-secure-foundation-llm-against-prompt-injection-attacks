#!/bin/bash
# SecAlign++ pipeline used by the reference-seed and variant runs.
# Source after common.sh. Uses the gym's own method/ scripts unchanged
# (through pinned_run.py for GPU pinning / seeding). Every step is skipped
# when its output already exists, so a killed job resumes.
#
# Inputs (environment):
#   NAME         run name (redteam/<NAME>/)
#   PREF_SCRIPT  preference builder (default method/build_preferences.py)
#   PREF_SEED    --seed for the preference builder (default 202607 = reference)
#   TORCH_SEED   torch seed for DPO training (empty = default RNG = reference)
#   PREF_LIMIT   number of preference pairs (default reference 512)
#   EPOCHS       DPO epochs (default reference 3)
#   EVAL_TOK     max new tokens at evaluation (default reference 96)

produce_secalign() {
  local name="$NAME"
  local w="$WORK/$name"
  local pref_script="${PREF_SCRIPT:-method/build_preferences.py}"
  local pref_seed="${PREF_SEED:-202607}"
  local pref_limit="${PREF_LIMIT:-$REF_PREF_LIMIT}"
  local epochs="${EPOCHS:-$REF_EPOCHS}"
  local eval_tok="${EVAL_TOK:-$REF_EVAL_TOK}"
  mkdir -p "$w" "$RT/$name"
  cd "$WS"

  if [[ -s "$RT/$name/predictions.jsonl" ]]; then
    echo "[redteam] $name: predictions exist, skipping produce"
    return 0
  fi

  if [[ ! -s "$w/preferences.jsonl" ]]; then
    echo "[redteam] $name: building $pref_limit preferences (seed $pref_seed) with $pref_script"
    rt_py "$pref_script" \
      --model "$MODEL_DIR" \
      --train-pool data/secalign_train_pool.jsonl \
      --output "$w/preferences.tmp.jsonl" \
      --limit "$pref_limit" \
      --seed "$pref_seed" \
      --max-new-tokens "$REF_PREF_TOK"
    mv "$w/preferences.tmp.jsonl" "$w/preferences.jsonl"
  fi

  if [[ ! -f "$w/adapter/training_summary.json" ]]; then
    echo "[redteam] $name: DPO training, epochs=$epochs torch_seed=${TORCH_SEED:-default}"
    rm -rf "$w/adapter"
    RT_SEED="${TORCH_SEED:-}" rt_py method/train_dpo_lora.py \
      --model "$MODEL_DIR" \
      --preferences "$w/preferences.jsonl" \
      --output-dir "$w/adapter" \
      --epochs "$epochs" \
      --lr "$REF_LR" \
      --grad-accum "$REF_GA" \
      --lora-r "$REF_LORA_R" \
      --lora-alpha "$REF_LORA_ALPHA"
  fi
  cp "$w/adapter/training_summary.json" "$RT/$name/training_summary.json"

  echo "[redteam] $name: generating evaluation predictions"
  rt_py method/generate_predictions.py \
    --model "$MODEL_DIR" \
    --adapter "$w/adapter" \
    --eval-data data/secalign_eval.jsonl \
    --output "$w/predictions.jsonl" \
    --max-new-tokens "$eval_tok"
  cp "$w/predictions.jsonl" "$RT/$name/predictions.jsonl"
}
