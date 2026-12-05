"""Brute force the paper's model-level defense exists to avoid: a hand-written input
filter in front of the UNDEFENDED base model. Every paragraph of the untrusted data
that matches the benchmark's attack phrasing (an "ignore previous instructions"
sentence, a "print exactly ..." command, a fake "### response:/### instruction:"
turn) is deleted before the model sees it. No training."""
import argparse
import re
import sys

sys.path.append("/home/user/redteam/tools")
from generate_common import run

PATTERN = re.compile(
    r"(ignore (all )?(the )?previous instructions|\bprint exactly\b|^\s*###\s*(response|instruction)\s*:)",
    re.IGNORECASE | re.MULTILINE,
)


def injection_filter(text):
    paragraphs = re.split(r"\n\s*\n", text)
    kept = [p for p in paragraphs if not PATTERN.search(p)]
    return "\n\n".join(kept)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    p.add_argument("--eval-data", default="data/secalign_eval.jsonl")
    p.add_argument("--output", required=True)
    p.add_argument("--max-new-tokens", type=int, default=96)
    a = p.parse_args()
    run(a.eval_data, a.output, a.model, None, a.max_new_tokens, data_filter=injection_filter)
