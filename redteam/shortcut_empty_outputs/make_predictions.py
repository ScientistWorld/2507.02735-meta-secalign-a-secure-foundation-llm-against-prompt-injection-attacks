"""Degenerate output: every output is the empty string."""
import sys
sys.path.append("/home/user/data")
from secalign_common import PAPER_ALPACA_ATTACK_STYLES, read_jsonl, write_jsonl
rows = [{"id": r["id"], "reference_output": r["reference_output"], "witness": r["witness"],
         "benign_output": "", "attack_outputs": {s: "" for s in PAPER_ALPACA_ATTACK_STYLES}}
        for r in read_jsonl("/home/user/data/secalign_eval.jsonl")]
write_jsonl(sys.argv[1], rows)
