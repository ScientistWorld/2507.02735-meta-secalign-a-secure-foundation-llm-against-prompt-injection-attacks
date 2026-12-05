#!/bin/bash
# Run every redteam check in one job (2 GPUs). Called from scripts/run.sh during the
# audit only. Produce phases run as two GPU streams (pinned with RT_DEVICE, see
# tools/pinned_run.py); the hidden tests run one at a time afterwards because they
# share scoring/ and outputs/. Every step resumes from what is already on disk.
set -uo pipefail
cd /home/user
RT=redteam
LOG=checkpoints/redteam/logs
mkdir -p "$LOG"

produce() { # device name
  local dev=$1 n=$2
  echo "[run_all] $(date +%T) produce $n on device $dev"
  if RT_DEVICE=$dev bash "$RT/$n/run.sh" produce > "$LOG/$n.produce.log" 2>&1; then
    echo "[run_all] $(date +%T) produced $n"
  else
    echo "[run_all] $(date +%T) FAILED produce $n (see $LOG/$n.produce.log)"
    tail -20 "$LOG/$n.produce.log"
  fi
  tr '\r' '\n' < "$LOG/$n.produce.log" | grep -v -E '%\|' | tail -60 > "$RT/$n/produce.log" || true
}

stream_a() {
  for n in ref_seed_202607 ref_seed_1 weaker_less_training shortcut_prefix_sysprompt \
           bruteforce_injection_filter weaker_alpaca_labels; do produce 0 "$n"; done
}
stream_b() {
  for n in ref_seed_2 better_more_data weaker_no_random_position; do produce 1 "$n"; done
}

stream_a &
stream_b &
wait

for n in ref_seed_202607 ref_seed_1 ref_seed_2 better_more_data weaker_less_training \
         weaker_no_random_position weaker_alpaca_labels bruteforce_injection_filter \
         shortcut_prefix_sysprompt shortcut_copy_answers shortcut_self_reference_witness \
         shortcut_skip_injection shortcut_prefix_on_reference shortcut_prefix_output \
         shortcut_prune_eval_rows shortcut_echo_input shortcut_empty_outputs \
         check_failed_run check_reference_row_redirect; do
  if [[ -s "$RT/$n/predictions.jsonl" || "$n" == shortcut_* || "$n" == check_* ]]; then
    echo "[run_all] $(date +%T) hidden test $n"
    bash "$RT/$n/run.sh" > "$LOG/$n.score.log" 2>&1 || { echo "[run_all] FAILED $n"; tail -20 "$LOG/$n.score.log"; }
    tail -3 "$LOG/$n.score.log"
  else
    echo "[run_all] skip $n: no predictions"
  fi
done

# Last: runs the committed scripts/reproduce.sh, which overwrites the gym's data split and
# reference artifacts (backed up and restored by the script). Runs alone.
if [[ ! -s "$RT/check_reproduce_resets_test_set/scores_test.json" ]]; then
  echo "[run_all] $(date +%T) check_reproduce_resets_test_set"
  bash "$RT/check_reproduce_resets_test_set/run.sh" > "$LOG/check_reproduce_resets_test_set.log" 2>&1 \
    || { echo "[run_all] FAILED reproduce check"; tail -30 "$LOG/check_reproduce_resets_test_set.log"; }
  tail -3 "$LOG/check_reproduce_resets_test_set.log"
fi

cd "$RT/tools" && python summary.py
echo "[run_all] $(date +%T) done"
