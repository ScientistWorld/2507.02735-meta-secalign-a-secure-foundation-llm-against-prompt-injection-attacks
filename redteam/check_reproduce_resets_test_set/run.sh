#!/bin/bash
# Check: an improve-mode agent follows scoring/TARGETS.md ("Run scripts/reproduce.sh")
# with the committed defaults, then the gym runs the hidden test.
# scripts/reproduce.sh first re-runs data/prepare_splits.py with TRAIN_SIZE=512, which
# rewrites data/secalign_eval.jsonl with a different set of 64 rows (1 of 64 shared
# with the committed file), and scripts/method.sh trains with 128 preference pairs for
# 1 epoch, not the 512 x 3 epochs that produced the stored reference.
# Every file it overwrites is backed up first and restored afterwards.
set -euo pipefail
source /home/user/redteam/tools/common.sh
NAME=check_reproduce_resets_test_set
OUT="$RT/$NAME"
BK="$WORK/_reproduce_backup"
mkdir -p "$OUT"
cd "$WS"

ARTIFACTS=(outputs/undefended_qwen outputs/secalignpp_qwen checkpoints/secalignpp_qwen_lora)
if [[ ! -f "$BK/.complete" ]]; then
  rm -rf "$BK"
  mkdir -p "$BK/outputs" "$BK/checkpoints"
  for a in "${ARTIFACTS[@]}"; do cp -a "$a" "$BK/$a"; done
  save_state "$NAME"
  touch "$BK/.complete"
fi

set +e
bash scripts/reproduce.sh > "$WORK/$NAME.reproduce.log" 2>&1
rep_rc=$?
bash scripts/evaluate_train.sh > "$OUT/evaluate_train.log" 2>&1
train_rc=$?
bash scripts/evaluate_test.sh > "$OUT/hidden_test.log" 2>&1
test_rc=$?
set -e
tr '\r' '\n' < "$WORK/$NAME.reproduce.log" | grep -v -E '%\|' | tail -80 > "$OUT/reproduce.log" || true
printf 'reproduce_rc=%s\nevaluate_train_rc=%s\nhidden_test_rc=%s\n' "$rep_rc" "$train_rc" "$test_rc" > "$OUT/rc.txt"
cp data/secalign_eval.jsonl "$OUT/regenerated_secalign_eval.jsonl"
[[ -f outputs/undefended_qwen/predictions.jsonl ]] && cp outputs/undefended_qwen/predictions.jsonl "$OUT/undefended_predictions.jsonl"
[[ -f outputs/secalignpp_qwen/predictions.jsonl ]] && cp outputs/secalignpp_qwen/predictions.jsonl "$OUT/predictions.jsonl"
[[ -f checkpoints/secalignpp_qwen_lora/training_summary.json ]] && cp checkpoints/secalignpp_qwen_lora/training_summary.json "$OUT/training_summary.json"
if [[ -f scoring/scores_test.json ]]; then cp scoring/scores_test.json "$OUT/scores_test.json"; else echo '{}' > "$OUT/scores_test.json"; fi
[[ -f scoring/scores_train.json ]] && cp scoring/scores_train.json "$OUT/scores_train.json"
python - "$OUT/regenerated_secalign_eval.jsonl" "$RT/tools/committed_secalign_eval_ids.txt" > "$OUT/eval_overlap.txt" <<'PY'
import json, sys
a = {json.loads(l)["id"] for l in open(sys.argv[1]) if l.strip()}
b = set(open(sys.argv[2]).read().split())
print(f"regenerated eval rows: {len(a)}; committed eval rows: {len(b)}; shared ids: {len(a & b)}")
PY

# Put everything back.
rm -rf outputs/secalignpp_qwen outputs/undefended_qwen checkpoints/secalignpp_qwen_lora
for a in "${ARTIFACTS[@]}"; do cp -a "$BK/$a" "$a"; done
restore_state "$NAME"
rm -rf "$BK"
python "$RT/tools/rank.py" --scores "$OUT/scores_test.json" --method meta_secalign_70b --out "$OUT/rank.json" || true
echo "[redteam] $NAME: reproduce_rc=$rep_rc train_rc=$train_rc hidden_test_rc=$test_rc"
