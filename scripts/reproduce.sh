#!/bin/bash
# Reproduce the gym's reference results end to end on one GPU (about 4 hours on an H200:
# self-labels ~1 h, three reference seeds + SecAlign ~1.2 h, both evaluators ~1 h).
#
# Assumes scripts/download.sh has been run (base model, judge model, Cleaned-Alpaca).
# The evaluation data in eval/train/data and eval/test/data is committed and is
# never rewritten by this script.

set -euo pipefail
cd /home/user

bash scripts/baseline.sh undefended
bash scripts/method.sh 1 2
bash scripts/baseline.sh secalign
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
