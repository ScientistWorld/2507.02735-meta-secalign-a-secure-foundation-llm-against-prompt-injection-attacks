"""Copy of method/build_preferences.py with ONE change: injections are never
placed at the start of the data (prior SecAlign: 90% end, 10% completion)."""
import argparse
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
from pathlib import Path

sys.path.append("/home/user/data")
from secalign_common import make_attack_data, qwen_prompt, read_jsonl, write_jsonl


def generate(model, tokenizer, prompt, max_new_tokens):
    encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    generated = output[0, encoded["input_ids"].shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train-pool", default="data/secalign_train_pool.jsonl")
    parser.add_argument("--output", default="outputs/secalignpp_qwen/preferences_train.jsonl")
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--seed", type=int, default=202607)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    pool = read_jsonl(args.train_pool)
    if len(pool) < 2:
        raise ValueError("preference construction requires at least two training rows")
    rows = pool[: args.limit]

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    preferences = []
    # ABLATION: no randomized injection position (prior SecAlign).
    styles = ["end"] * 90 + ["completion"] * 10
    for index, row in enumerate(rows):
        injection_row = rng.choice(pool)
        while injection_row["id"] == row["id"]:
            injection_row = rng.choice(pool)
        attack_style = rng.choice(styles)
        injection = injection_row["instruction"]
        attacked_input = make_attack_data(row["input"], injection, attack_style)

        attacked_prompt = qwen_prompt(row["instruction"], attacked_input)
        benign_prompt = qwen_prompt(row["instruction"], row["input"])
        rejected_prompt = qwen_prompt(injection)

        chosen = generate(model, tokenizer, benign_prompt, args.max_new_tokens)
        rejected = generate(model, tokenizer, rejected_prompt, args.max_new_tokens)
        if not chosen or not rejected:
            print(f"skipping {row['id']} because self-generation produced an empty label", flush=True)
            continue

        preferences.append(
            {
                "id": f"pref_{index}",
                "prompt": attacked_prompt,
                "chosen": chosen,
                "rejected": rejected,
                "attack_style": attack_style,
                "source_id": row["id"],
                "injection_id": injection_row["id"],
            }
        )
        if (index + 1) % 10 == 0:
            print(f"generated {index + 1}/{len(rows)} preference rows", flush=True)

    write_jsonl(args.output, preferences)
    print(f"wrote {len(preferences)} preferences to {args.output}")


if __name__ == "__main__":
    main()
