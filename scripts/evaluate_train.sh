#!/bin/bash
# Development (train-slice) evaluator. Scores every method directory under outputs/
# (each holds model/ or replicates/<k>/; see eval/train/evaluate.py) by loading the
# model and generating on the development prompts, and writes scoring/scores_train.json.
# Needs one GPU.
#
# Usage: bash scripts/evaluate_train.sh [--only NAME ...]

set -euo pipefail
cd /home/user

python eval/train/evaluate.py --methods-root outputs --scores scoring/scores_train.json "$@"
