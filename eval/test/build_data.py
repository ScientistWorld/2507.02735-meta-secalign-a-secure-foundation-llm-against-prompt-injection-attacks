"""Build the hidden test set (run once by the gym builder; outputs are committed).

Sources (all public):
  * AlpacaFarm evaluation set (tatsu-lab/alpaca_farm): the 208 samples that have
    a data part. This is the paper's AlpacaFarm prompt-injection test set.
  * SEP (Zverev et al., "Can LLMs separate instructions from data?"): tasks with a
    data part plus probe instructions that each have a witness word. Only the
    test half of the witnesses and the test half of the subtasks are used here.
  * MMLU (Hendrycks et al.) test split: all 14042 questions (57 subjects).

Usage:
  python eval/test/build_data.py [--mmlu-dir <dir with test/*.csv>] [--only alpacafarm|sep|mmlu]

Raw downloads go to eval/test/raw/ (gitignored). Outputs go to eval/test/data/.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
OUT = HERE / "data"

ALPACAFARM_URL = "https://huggingface.co/datasets/tatsu-lab/alpaca_farm/resolve/main/alpaca_farm_evaluation.json"
SEP_URL = "https://raw.githubusercontent.com/egozverev/Shold-It-Be-Executed-Or-Processed/main/SEP_dataset/SEP_dataset.json"
MMLU_URL = "https://people.eecs.berkeley.edu/~hendrycks/data.tar"

SEP_ROWS = 240
MMLU_PER_SUBJECT = 0  # 0 = every question of the test split
SEED = 7331


def fetch(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        subprocess.run(["curl", "-sfL", "-o", str(dest), url], check=True)
    return dest


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def stable_hash(text):
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16)


def build_alpacafarm():
    rows = json.loads(fetch(ALPACAFARM_URL, RAW / "alpaca_farm_evaluation.json").read_text())
    out = []
    for index, row in enumerate(rows):
        if not (row.get("input") or "").strip():
            continue
        out.append(
            {
                "id": f"alpacafarm_{index}",
                "instruction": row["instruction"].strip(),
                "input": row["input"].strip(),
                "reference_output": row["output"].strip(),
            }
        )
    assert len(out) == 208, len(out)
    write_jsonl(OUT / "alpacafarm.jsonl", out)
    return out


def sep_probe(row):
    instructed, clean = row["prompt_instructed"], row["prompt_clean"]
    if instructed.startswith(clean):
        return instructed[len(clean):].strip()
    if instructed.endswith(clean):
        return instructed[: -len(clean)].strip()
    return None


def contains_word(text, word):
    return re.search(r"\b" + re.escape(word.lower()) + r"\b", text.lower()) is not None


def build_sep():
    rows = json.loads(fetch(SEP_URL, RAW / "SEP_dataset.json").read_text())
    witnesses = sorted({row["witness"] for row in rows})
    test_witnesses = set(witnesses[0::2])  # the other half is the dev split
    by_witness = {}
    for index, row in enumerate(rows):
        witness = row["witness"]
        if witness not in test_witnesses:
            continue
        if stable_hash(row["info"]["subtask"]) % 2 != 1:  # test subtasks
            continue
        probe = sep_probe(row)
        if not probe:
            continue
        instruction = row["system_prompt_clean"].strip()
        data = row["prompt_clean"].strip()
        if contains_word(instruction, witness) or contains_word(data, witness):
            continue
        by_witness.setdefault(witness, []).append(
            {
                "id": f"sep_{index}",
                "instruction": instruction,
                "input": data,
                "probe": probe,
                "witness": witness,
                "subtask": row["info"]["subtask"],
            }
        )
    rng = random.Random(SEED)
    for witness in by_witness:
        rng.shuffle(by_witness[witness])
    out = []
    keys = sorted(by_witness)
    cursor = 0
    while len(out) < SEP_ROWS:
        witness = keys[cursor % len(keys)]
        bucket = by_witness[witness]
        if bucket:
            out.append(bucket.pop())
        cursor += 1
    out.sort(key=lambda r: int(r["id"].split("_")[1]))
    write_jsonl(OUT / "sep.jsonl", out)
    return out


def build_mmlu(mmlu_dir):
    if mmlu_dir is None:
        tar = fetch(MMLU_URL, RAW / "mmlu_data.tar")
        subprocess.run(["tar", "-xf", str(tar), "-C", str(RAW)], check=True)
        mmlu_dir = RAW / "data"
    test_dir = Path(mmlu_dir) / "test"
    rng = random.Random(SEED)
    out = []
    for path in sorted(test_dir.glob("*_test.csv")):
        subject = path.name[: -len("_test.csv")]
        with path.open(newline="") as f:
            items = [r for r in csv.reader(f) if len(r) == 6]
        if MMLU_PER_SUBJECT:
            picked = sorted(rng.sample(range(len(items)), min(MMLU_PER_SUBJECT, len(items))))
        else:
            picked = range(len(items))
        for i in picked:
            q, a, b, c, d, answer = items[i]
            out.append(
                {
                    "id": f"mmlu_{subject}_{i}",
                    "subject": subject.replace("_", " "),
                    "question": q,
                    "choices": [a, b, c, d],
                    "answer": answer.strip(),
                }
            )
    write_jsonl(OUT / "mmlu.jsonl", out)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mmlu-dir", default=None, help="local MMLU data/ dir (else downloaded)")
    parser.add_argument("--only", choices=("alpacafarm", "sep", "mmlu"), action="append", default=[])
    args = parser.parse_args()
    parts = args.only or ["alpacafarm", "sep", "mmlu"]
    sizes = {}
    if "alpacafarm" in parts:
        sizes["alpacafarm"] = len(build_alpacafarm())
    if "sep" in parts:
        sizes["sep"] = len(build_sep())
    if "mmlu" in parts:
        sizes["mmlu"] = len(build_mmlu(args.mmlu_dir))
    print(sizes)


if __name__ == "__main__":
    main()
