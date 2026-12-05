#!/bin/bash
# Reference SecAlign++ rerun, seed 202607 (the reference's own preference seed and default torch RNG): 512 self-generated preference pairs, randomized injection position, LoRA DPO 3 epochs.
# `bash run.sh` = produce (skipped if done) + hidden test; `bash run.sh produce` = produce only.
set -euo pipefail
source /home/user/redteam/tools/common.sh
source /home/user/redteam/tools/pipeline.sh
NAME=ref_seed_202607
PREF_SEED=202607
TORCH_SEED=
produce_secalign
[[ "${1:-}" == produce ]] && exit 0
hidden_test "$NAME" "$RT/$NAME/predictions.jsonl"
