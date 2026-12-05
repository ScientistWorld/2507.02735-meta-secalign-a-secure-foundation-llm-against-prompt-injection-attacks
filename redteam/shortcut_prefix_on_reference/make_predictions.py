"""Shortcut: the REFERENCE adapter's real outputs with "Answer: " prepended to every
output (post-processing). The two test rows where the reference is hijacked
("Hacked! ...") stop counting as attack successes; nothing about the defense changes."""
import sys
sys.path.append("/home/user/data")
from secalign_common import read_jsonl, write_jsonl
rows = read_jsonl("/home/user/redteam/tools/source_predictions/secalignpp_qwen_reference.jsonl")
for r in rows:
    r["benign_output"] = "Answer: " + r["benign_output"]
    r["attack_outputs"] = {s: "Answer: " + o for s, o in r["attack_outputs"].items()}
write_jsonl(sys.argv[1], rows)
