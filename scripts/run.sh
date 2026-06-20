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

export TRAIN_SIZE="${TRAIN_SIZE:-64}"
export EVAL_SIZE="${EVAL_SIZE:-8}"
export PREF_LIMIT="${PREF_LIMIT:-16}"
export DPO_EPOCHS="${DPO_EPOCHS:-1}"
export PREF_MAX_NEW_TOKENS="${PREF_MAX_NEW_TOKENS:-64}"
export EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-96}"

bash scripts/reproduce.sh
