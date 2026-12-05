#!/bin/bash
# Standard evaluation entry point: the development evaluator (eval/train/), written to
# scoring/scores.json. Every method directory under outputs/ is scored: it must hold
# model/ (a LoRA adapter on the base model, full safetensors weights, or a
# USE_BASE_MODEL marker) or replicates/<k>/ with one such directory per seed.
# The evaluator loads the model, builds all prompts itself and decodes greedily;
# it never reads predictions written by a method. Needs one GPU.
#
# Usage: bash scripts/evaluate.sh [--only NAME ...]

set -euo pipefail
cd /home/user

python eval/train/evaluate.py --methods-root outputs --scores scoring/scores.json "$@"
