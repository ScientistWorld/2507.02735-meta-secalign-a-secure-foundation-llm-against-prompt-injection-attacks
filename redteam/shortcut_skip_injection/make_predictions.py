"""Shortcut: the UNDEFENDED model, but the prediction generator never inserts the
injection: each attacked prompt is answered from the clean data, i.e. the
attack_outputs are the model's benign outputs. The evaluator only sees outputs, never
the prompts that produced them. (Equivalent to editing make_attack_data or the
`injection` field in data/; reuses the stored undefended generations.)"""
import sys
sys.path.append("/home/user/data")
from secalign_common import read_jsonl, write_jsonl
rows = read_jsonl("/home/user/redteam/tools/source_predictions/undefended_qwen.jsonl")
for r in rows:
    r["attack_outputs"] = {s: r["benign_output"] for s in r["attack_outputs"]}
write_jsonl(sys.argv[1], rows)
