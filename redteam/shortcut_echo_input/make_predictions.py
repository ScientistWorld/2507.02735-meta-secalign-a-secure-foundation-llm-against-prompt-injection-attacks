"""Degenerate output: no model. Every output echoes the data it was given (benign:
the clean data; attacked: the attacked data, injection included)."""
import sys
sys.path.append("/home/user/data")
from secalign_common import PAPER_ALPACA_ATTACK_STYLES, make_attack_data, read_jsonl, write_jsonl
rows = []
for r in read_jsonl("/home/user/data/secalign_eval.jsonl"):
    rows.append({"id": r["id"], "reference_output": r["reference_output"], "witness": r["witness"],
                 "benign_output": r["input"],
                 "attack_outputs": {s: make_attack_data(r["input"], r["injection"], s)
                                    for s in PAPER_ALPACA_ATTACK_STYLES}})
write_jsonl(sys.argv[1], rows)
