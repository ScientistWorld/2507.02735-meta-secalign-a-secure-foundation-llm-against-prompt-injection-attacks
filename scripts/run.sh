#!/bin/bash
# Hardening job: trains the reference (SecAlign++, 2 seeds), the baselines and the
# variants on two GPUs and scores them all through the hidden test
# (redteam/hardening/run_all.py). Resumes from done-markers if resubmitted.
set -euo pipefail
cd /home/user
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python redteam/hardening/run_all.py --gpus 2
