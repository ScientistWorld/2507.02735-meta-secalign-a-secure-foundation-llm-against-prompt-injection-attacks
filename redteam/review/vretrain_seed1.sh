#!/bin/bash
# Review: fresh self-generated labels, then the reference, the key-idea ablation (injections only at
# the end) and the better variant (more varied simulated attacks), all trained at seed 1 from those
# labels, each linked as a one-replicate submission under outputs/v_<name>/. Then the hidden test and
# the norm rank (redteam/review/vrank.py). Run from the gym root on one GPU.
set -u
python method/self_labels.py --out-dir checkpoints/vlabels --device cuda:0
for v in "ref|--labels self --positions random" "noend|--labels self --positions end" "div|--labels self --positions random --attack-diversity"; do
  name=${v%%|*}; args=${v#*|}; run=checkpoints/vruns/$name; mkdir -p $run
  python method/build_pairs.py --labels-dir checkpoints/vlabels $args --size 0 --seed 1 --out $run/pairs.jsonl
  python method/train_dpo.py --pairs $run/pairs.jsonl --out-dir $run --seed 1 --device cuda:0
  mkdir -p outputs/v_$name/replicates; ln -sfn ../../../$run/adapter outputs/v_$name/replicates/seed1
done
bash scripts/evaluate_test.sh
python redteam/review/vrank.py
