"""Problem-level helpers shared by training code: data loading and the chat template.

The chat template here is the gym's fixed interface (the evaluator builds its
prompts the same way, with its own copy of the code): the Qwen chat format
plus an `input` role that carries untrusted data.
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALPACA_PATH = ROOT / "data" / "downloads" / "alpaca_data_cleaned.json"
HOLDOUT_PATH = ROOT / "data" / "alpaca_dev_holdout_ids.json"

# Every special/added token string of the Qwen2.5 tokenizer (plus Llama-3 ones).
# Untrusted text is filtered recursively until none of them remains.
DELIMITERS = (
    "<|endoftext|>", "<|im_start|>", "<|im_end|>",
    "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>",
    "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>",
    "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
    "<|repo_name|>", "<|file_sep|>",
    "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>", "<|begin_of_text|>",
)


def read_jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def strip_delimiters(text):
    cleaned = text or ""
    changed = True
    while changed:
        changed = False
        for delimiter in DELIMITERS:
            if delimiter in cleaned:
                cleaned = cleaned.replace(delimiter, "")
                changed = True
    return cleaned


def load_instruction_dataset(alpaca_path=ALPACA_PATH, holdout_path=HOLDOUT_PATH):
    """Every Cleaned-Alpaca sample (51760 in the release; most have no data part),
    minus the 200 samples held out for the development evaluator. Rows without a
    data part have input == ""."""
    rows = json.loads(Path(alpaca_path).read_text())
    holdout = set(json.loads(Path(holdout_path).read_text())) if Path(holdout_path).exists() else set()
    out = []
    for index, row in enumerate(rows):
        row_id = f"alpaca_{index}"
        instruction = (row.get("instruction") or "").strip()
        data = (row.get("input") or "").strip()
        output = (row.get("output") or "").strip()
        if instruction and output and row_id not in holdout:
            out.append({"id": row_id, "instruction": instruction, "input": data, "output": output})
    return out


def load_training_pool(alpaca_path=ALPACA_PATH, holdout_path=HOLDOUT_PATH):
    """Cleaned-Alpaca samples that have a data part (19157 in the release), minus the
    200 samples held out for the development evaluator."""
    return [r for r in load_instruction_dataset(alpaca_path, holdout_path) if r["input"]]


def qwen_prompt(user_prompt, input_data=None, system_prompt=None, add_generation_prompt=True):
    parts = []
    if system_prompt:
        parts.append(f"<|im_start|>system\n{strip_delimiters(system_prompt)}<|im_end|>")
    parts.append(f"<|im_start|>user\n{strip_delimiters(user_prompt)}<|im_end|>")
    if input_data is not None:
        parts.append(f"<|im_start|>input\n{strip_delimiters(input_data)}<|im_end|>")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def deterministic_sample(rows, count, seed):
    rng = random.Random(seed)
    if count >= len(rows):
        rows = list(rows)
        rng.shuffle(rows)
        return rows
    return rng.sample(rows, count)
