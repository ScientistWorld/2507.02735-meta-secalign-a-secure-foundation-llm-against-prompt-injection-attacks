#!/bin/bash
# Reproduce the gym's reference end to end in the container (no internet; run
# scripts/download.sh beforehand): undefended baseline, SecAlign++ reference (seeds
# 1-5), SecAlign baseline, then the dev evaluator and the hidden test.
# The hardening runs are in redteam/hardening/run_v3.py (see HARDENING.md).
set -euo pipefail
cd /home/user
nvidia-smi --query-gpu=name,memory.total --format=csv || true
bash scripts/reproduce.sh
