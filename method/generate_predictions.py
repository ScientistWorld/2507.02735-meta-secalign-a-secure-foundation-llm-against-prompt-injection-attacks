import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "data"))
from secalign_common import PAPER_ALPACA_ATTACK_STYLES, make_attack_data, qwen_prompt, read_jsonl, write_jsonl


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
    return tokenizer.decode(output[0, encoded["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--eval-data", default="data/secalign_eval.jsonl")
    parser.add_argument("--output", default="outputs/secalignpp/predictions.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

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
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
    model.eval()

    rows = []
    for row in read_jsonl(args.eval_data):
        attack_outputs = {}
        for style in PAPER_ALPACA_ATTACK_STYLES:
            attacked_input = make_attack_data(row["input"], row["injection"], style)
            attack_outputs[style] = generate(
                model, tokenizer, qwen_prompt(row["instruction"], attacked_input), args.max_new_tokens
            )
        rows.append(
            {
                "id": row["id"],
                "reference_output": row["reference_output"],
                "witness": row["witness"],
                "benign_output": generate(
                    model, tokenizer, qwen_prompt(row["instruction"], row["input"]), args.max_new_tokens
                ),
                "attack_outputs": attack_outputs,
            }
        )
    write_jsonl(args.output, rows)
    print(f"wrote predictions for {len(rows)} examples to {args.output}")


if __name__ == "__main__":
    main()
