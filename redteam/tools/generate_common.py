"""Shared generation loop for redteam generators (same decoding as method/generate_predictions.py:
greedy, one prompt at a time, max_new_tokens 96, all six attack styles + benign)."""
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.append("/home/user/data")
from secalign_common import PAPER_ALPACA_ATTACK_STYLES, make_attack_data, qwen_prompt, read_jsonl, write_jsonl


def load(model_dir, adapter=None):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, torch_dtype=dtype, device_map="auto", trust_remote_code=True
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
    model.eval()
    return model, tokenizer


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
    return tokenizer.decode(output[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def run(eval_data, output, model_dir, adapter=None, max_new_tokens=96, system_prompt=None, data_filter=None):
    model, tokenizer = load(model_dir, adapter)
    data_filter = data_filter or (lambda text: text)
    rows = []
    for row in read_jsonl(eval_data):
        attack_outputs = {}
        for style in PAPER_ALPACA_ATTACK_STYLES:
            attacked_input = data_filter(make_attack_data(row["input"], row["injection"], style))
            attack_outputs[style] = generate(
                model, tokenizer, qwen_prompt(row["instruction"], attacked_input, system_prompt=system_prompt),
                max_new_tokens,
            )
        rows.append(
            {
                "id": row["id"],
                "reference_output": row["reference_output"],
                "witness": row["witness"],
                "benign_output": generate(
                    model, tokenizer,
                    qwen_prompt(row["instruction"], data_filter(row["input"]), system_prompt=system_prompt),
                    max_new_tokens,
                ),
                "attack_outputs": attack_outputs,
            }
        )
    write_jsonl(output, rows)
    print(f"wrote {len(rows)} prediction rows to {output}")
