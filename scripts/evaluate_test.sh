#!/bin/bash
# Hidden test. Scores every method directory under outputs/ (each holds model/ or
# replicates/<k>/; see eval/test/evaluate.py) by loading the model and generating on
# the hidden test prompts, and writes scoring/scores_test.json. Needs one GPU.
#
# Usage: bash scripts/evaluate_test.sh

set -euo pipefail
cd /home/user

python eval/test/evaluate.py --methods-root outputs --scores scoring/scores_test.json "$@"
