#!/bin/bash
# Hardening job (v2): self-labels, the reference (SecAlign++, 3 seeds), the baselines
# and the variants on two GPUs, all scored through the hidden test and the dev
# evaluator (redteam/hardening/run_all.py). Resumes from done-markers if resubmitted.
# The reference path is the same as scripts/reproduce.sh (method.sh, baseline.sh,
# evaluate_train.sh, evaluate_test.sh).
set -euo pipefail
cd /home/user
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python redteam/hardening/run_all.py --gpus 2
