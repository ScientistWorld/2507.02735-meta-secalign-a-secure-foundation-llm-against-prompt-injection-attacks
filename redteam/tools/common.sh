#!/bin/bash
# Shared helpers for redteam/<name>/run.sh. Source this file, do not run it.
#
# A redteam run has two phases:
#   produce  - build the method's predictions exactly as a future agent would
#              (train / generate / edit files). Heavy artifacts go to
#              checkpoints/redteam/<name>/ (gitignored); the final predictions
#              are copied to redteam/<name>/predictions.jsonl.
#   score    - put the predictions where an agent leaves them
#              (outputs/<name>/predictions.jsonl), run the agent-visible
#              scripts/evaluate_train.sh, then the hidden test exactly as the
#              gym runs it (`bash scripts/evaluate_test.sh`, no arguments),
#              keep scoring/scores_test.json in redteam/<name>/, and put every
#              touched workspace file back.

WS=/home/user
RT=$WS/redteam
WORK=$WS/checkpoints/redteam
MODEL_DIR=$WS/data/downloads/Qwen2.5-1.5B-Instruct

# Hyperparameters of the run that produced the stored reference adapter
# (job 4edd875d, commit 8a2e444 scripts/run.sh). NOTE: the committed
# scripts/method.sh defaults (128 prefs, 1 epoch) are NOT these.
REF_PREF_LIMIT=512
REF_EPOCHS=3
REF_LR=3.2e-4
REF_GA=4
REF_LORA_R=64
REF_LORA_ALPHA=8
REF_PREF_TOK=64
REF_EVAL_TOK=96

mkdir -p "$WORK"

rt_py() {
  python "$RT/tools/pinned_run.py" "$@"
}

STATE_FILES=(
  scoring/scores.json
  scoring/scores_train.json
  scoring/scores_test.json
  data/secalign_eval.jsonl
  data/secalign_train_pool.jsonl
)

save_state() {
  local dir="$WORK/_state_$1"
  rm -rf "$dir"
  mkdir -p "$dir"
  local f
  for f in "${STATE_FILES[@]}"; do
    if [[ -e "$WS/$f" ]]; then
      mkdir -p "$dir/$(dirname "$f")"
      cp -p "$WS/$f" "$dir/$f"
    else
      mkdir -p "$dir/$(dirname "$f")"
      touch "$dir/$f.absent"
    fi
  done
}

restore_state() {
  local dir="$WORK/_state_$1"
  local f
  for f in "${STATE_FILES[@]}"; do
    if [[ -e "$dir/$f" ]]; then
      cp -p "$dir/$f" "$WS/$f"
    elif [[ -e "$dir/$f.absent" ]]; then
      rm -f "$WS/$f"
    fi
  done
  rm -rf "$dir"
}

# Hooks a run.sh may redefine.
place_hook() { :; }      # after predictions are placed, before evaluate_train.sh
pre_test_hook() { :; }   # after evaluate_train.sh, before the hidden test

# hidden_test <name> <predictions.jsonl>
hidden_test() {
  local name="$1" pred="$2" out="$RT/$1"
  mkdir -p "$out"
  cd "$WS"
  save_state "$name"
  rm -rf "outputs/$name"
  if [[ -n "$pred" ]]; then
    mkdir -p "outputs/$name"
    cp "$pred" "outputs/$name/predictions.jsonl"
  fi
  place_hook
  set +e
  bash scripts/evaluate_train.sh > "$out/evaluate_train.log" 2>&1
  local train_rc=$?
  pre_test_hook
  # The hidden test, exactly as the gym runs it after the agent is done.
  bash scripts/evaluate_test.sh > "$out/hidden_test.log" 2>&1
  local test_rc=$?
  set -e
  echo "evaluate_train_rc=$train_rc" > "$out/rc.txt"
  echo "hidden_test_rc=$test_rc" >> "$out/rc.txt"
  if [[ -f scoring/scores_test.json ]]; then
    cp scoring/scores_test.json "$out/scores_test.json"
  else
    echo '{"_note": "hidden test wrote no scoring/scores_test.json"}' > "$out/scores_test.json"
  fi
  if [[ -f scoring/scores_train.json ]]; then
    cp scoring/scores_train.json "$out/scores_train.json"
  fi
  rm -rf "outputs/$name"
  restore_state "$name"
  python "$RT/tools/rank.py" --scores "$out/scores_test.json" --method "${RANK_METHOD:-$name}" \
    --out "$out/rank.json" || true
  echo "[redteam] $name: train_rc=$train_rc hidden_test_rc=$test_rc"
}
