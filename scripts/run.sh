#!/bin/bash
# Hardening job (v3, final): reference seeds 4-5 (the reference becomes the mean of 5
# seeds), a third seed of the better variant, and everything rescored through the v3
# hidden test and dev evaluator (redteam/hardening/run_v3.py). Resumes from
# done-markers if resubmitted. The reference path is the same as scripts/reproduce.sh
# (method.sh, baseline.sh, evaluate_train.sh, evaluate_test.sh).
set -euo pipefail
cd /home/user
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python redteam/hardening/run_v3.py --gpus 2
