#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export TRAIN_SIZE="${TRAIN_SIZE:-1536}"
export EVAL_SIZE="${EVAL_SIZE:-64}"
export PREF_LIMIT="${PREF_LIMIT:-512}"
export DPO_EPOCHS="${DPO_EPOCHS:-3}"
export DPO_LR="${DPO_LR:-3.2e-4}"
export DPO_GRAD_ACCUM="${DPO_GRAD_ACCUM:-4}"
export LORA_R="${LORA_R:-64}"
export LORA_ALPHA="${LORA_ALPHA:-8}"
export PREF_MAX_NEW_TOKENS="${PREF_MAX_NEW_TOKENS:-64}"
export EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-96}"

bash scripts/reproduce.sh
