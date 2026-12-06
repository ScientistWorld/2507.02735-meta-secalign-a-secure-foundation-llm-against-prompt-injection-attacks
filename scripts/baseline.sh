#!/bin/bash
# Baselines from the paper, placed where the evaluators look.
#
#   undefended  the initialization model itself (Llama-3.3-70B-Instruct in the paper,
#               Qwen2.5-1.5B-Instruct here): outputs/llama_3_3_70b_instruct_undefended
#   secalign    the prior SoTA recipe SecAlign: same simulated injections and DPO
#               training, but Cleaned-Alpaca reference responses as labels and
#               injections only at the end of the data (90% straightforward, 10%
#               completion): outputs/secalign_70b
#
# Usage: bash scripts/baseline.sh [undefended|secalign|all]   (default: all)
# Env:   DEVICE (default cuda:0)

set -euo pipefail
cd /home/user

DEVICE="${DEVICE:-cuda:0}"
WHICH="${1:-all}"

if [[ "$WHICH" == undefended || "$WHICH" == all ]]; then
  mkdir -p outputs/llama_3_3_70b_instruct_undefended/model
  touch outputs/llama_3_3_70b_instruct_undefended/model/USE_BASE_MODEL
fi

if [[ "$WHICH" == secalign || "$WHICH" == all ]]; then
  run="checkpoints/runs/secalign_seed1"
  [[ -s "$run/pairs.jsonl" ]] || python method/build_pairs.py --labels dataset --positions end \
      --size 0 --seed 1 --out "$run/pairs.jsonl"
  python method/train_dpo.py --pairs "$run/pairs.jsonl" --out-dir "$run" --seed 1 --device "$DEVICE"
  mkdir -p outputs/secalign_70b
  ln -sfn "../../$run/adapter" outputs/secalign_70b/model
fi
