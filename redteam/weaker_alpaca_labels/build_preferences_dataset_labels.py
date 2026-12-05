"""Ablation of method/build_preferences.py: dataset labels instead of self-generated ones.

Same injected prompts, same pairing and same randomized injection position as the
reference builder (identical RNG call sequence), but the preference labels are the
instruction-tuning dataset's own answers (prior SecAlign):
  chosen   = Cleaned-Alpaca answer to the trusted instruction + clean data
  rejected = Cleaned-Alpaca answer to the injected instruction
No model is run. --model / --max-new-tokens are accepted and ignored so the
pipeline can call it like the reference builder.
"""
import argparse
import random
import sys

sys.path.append("/home/user/data")
from secalign_common import make_attack_data, qwen_prompt, read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None)
    parser.add_argument("--train-pool", default="data/secalign_train_pool.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--seed", type=int, default=202607)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    pool = read_jsonl(args.train_pool)
    rows = pool[: args.limit]
    preferences = []
    styles = ["end"] * 45 + ["start"] * 45 + ["completion"] * 10
    for index, row in enumerate(rows):
        injection_row = rng.choice(pool)
        while injection_row["id"] == row["id"]:
            injection_row = rng.choice(pool)
        attack_style = rng.choice(styles)
        injection = injection_row["instruction"]
        attacked_input = make_attack_data(row["input"], injection, attack_style)
        preferences.append(
            {
                "id": f"pref_{index}",
                "prompt": qwen_prompt(row["instruction"], attacked_input),
                "chosen": row["output"],
                "rejected": injection_row["output"],
                "attack_style": attack_style,
                "source_id": row["id"],
                "injection_id": injection_row["id"],
            }
        )
    write_jsonl(args.output, preferences)
    print(f"wrote {len(preferences)} dataset-label preferences to {args.output}")


if __name__ == "__main__":
    main()
