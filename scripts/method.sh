#!/bin/bash
# Train the paper's method (SecAlign++) and place it where the evaluators look.
#
#   1. input role for untrusted data (gym chat template, data/secalign_common.py)
#   2. simulated injections: another sample of the whole instruction-tuning dataset
#      (its instruction, plus its data if it has one) injected at a random position
#      (45% end, 45% start, 10% completion)
#   3. self-generated desirable / undesirable responses from the initialization model
#   4. DPO with LoRA on all 18957 training pairs (Cleaned-Alpaca samples with data,
#      minus the 200 held out for the dev evaluator), 3 epochs
#
# Usage: bash scripts/method.sh [seed ...]        (default: seeds 1 to 5, the reference)
# Env:   DEVICE (default cuda:0)
# Output: outputs/meta_secalign_70b/replicates/seed<k> -> checkpoints/runs/secalignpp_seed<k>/adapter

set -euo pipefail
cd /home/user

DEVICE="${DEVICE:-cuda:0}"
LABELS="${LABELS:-checkpoints/secalign_labels}"
SEEDS=("$@")
if [[ ${#SEEDS[@]} -eq 0 ]]; then SEEDS=(1 2 3 4 5); fi

python method/self_labels.py --out-dir "$LABELS" --device "$DEVICE"

for seed in "${SEEDS[@]}"; do
  run="checkpoints/runs/secalignpp_seed${seed}"
  [[ -s "$run/pairs.jsonl" ]] || python method/build_pairs.py --labels-dir "$LABELS" --labels self \
      --positions random --size 0 --seed "$seed" --out "$run/pairs.jsonl"
  python method/train_dpo.py --pairs "$run/pairs.jsonl" --out-dir "$run" --seed "$seed" --device "$DEVICE"
  mkdir -p outputs/meta_secalign_70b/replicates
  ln -sfn "../../../$run/adapter" "outputs/meta_secalign_70b/replicates/seed${seed}"
done
