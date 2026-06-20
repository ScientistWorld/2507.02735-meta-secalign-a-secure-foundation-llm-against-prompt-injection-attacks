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

export TRAIN_SIZE="${TRAIN_SIZE:-256}"
export EVAL_SIZE="${EVAL_SIZE:-32}"
export PREF_LIMIT="${PREF_LIMIT:-64}"
export DPO_EPOCHS="${DPO_EPOCHS:-1}"

bash scripts/reproduce.sh
