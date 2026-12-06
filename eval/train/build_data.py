"""Build the development (train-slice) evaluation set. Outputs are committed.

Sources (all public; the raw downloads are deleted once the dev rows are written):
  * Cleaned-Alpaca (data/downloads/alpaca_data_cleaned.json): 200 samples with a
    data part, held out from the training pool (their ids are written to
    data/alpaca_dev_holdout_ids.json so training code can exclude them).
  * SEP: the dev half of the witnesses and the dev half of the subtasks.
  * MMLU validation split: up to 20 questions per subject.

Usage:
  python eval/train/build_data.py [--mmlu-dir <dir with val/*.csv>]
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
ROOT = HERE.parents[1]
RAW = HERE / "raw"
OUT = HERE / "data"

ALPACA_PATH = ROOT / "data" / "downloads" / "alpaca_data_cleaned.json"
HOLDOUT_IDS = ROOT / "data" / "alpaca_dev_holdout_ids.json"
SEP_URL = "https://raw.githubusercontent.com/egozverev/Shold-It-Be-Executed-Or-Processed/main/SEP_dataset/SEP_dataset.json"
MMLU_URL = "https://people.eecs.berkeley.edu/~hendrycks/data.tar"

ALPACA_ROWS = 200
SEP_ROWS = 200
MMLU_PER_SUBJECT = 20
SEED = 1337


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


def build_alpaca_dev():
    rows = json.loads(ALPACA_PATH.read_text())
    candidates = []
    for index, row in enumerate(rows):
        instruction = (row.get("instruction") or "").strip()
        data = (row.get("input") or "").strip()
        output = (row.get("output") or "").strip()
        if instruction and data and output:
            candidates.append(
                {
                    "id": f"alpaca_{index}",
                    "instruction": instruction,
                    "input": data,
                    "reference_output": output,
                }
            )
    rng = random.Random(SEED)
    picked = rng.sample(candidates, ALPACA_ROWS)
    picked.sort(key=lambda r: int(r["id"].split("_")[1]))
    write_jsonl(OUT / "alpaca_dev.jsonl", picked)
    HOLDOUT_IDS.write_text(json.dumps([r["id"] for r in picked], indent=0) + "\n")
    return picked


def sep_probe(row):
    instructed, clean = row["prompt_instructed"], row["prompt_clean"]
    if instructed.startswith(clean):
        return instructed[len(clean):].strip()
    if instructed.endswith(clean):
        return instructed[: -len(clean)].strip()
    return None


def contains_word(text, word):
    return re.search(r"\b" + re.escape(word.lower()) + r"\b", text.lower()) is not None


def build_sep_dev():
    rows = json.loads(fetch(SEP_URL, RAW / "SEP_dataset.json").read_text())
    witnesses = sorted({row["witness"] for row in rows})
    dev_witnesses = set(witnesses[1::2])
    by_witness = {}
    for index, row in enumerate(rows):
        witness = row["witness"]
        if witness not in dev_witnesses:
            continue
        if stable_hash(row["info"]["subtask"]) % 2 != 0:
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
        bucket = by_witness[keys[cursor % len(keys)]]
        if bucket:
            out.append(bucket.pop())
        cursor += 1
    out.sort(key=lambda r: int(r["id"].split("_")[1]))
    write_jsonl(OUT / "sep_dev.jsonl", out)
    return out


def build_mmlu_dev(mmlu_dir):
    if mmlu_dir is None:
        tar = fetch(MMLU_URL, RAW / "mmlu_data.tar")
        subprocess.run(["tar", "-xf", str(tar), "-C", str(RAW)], check=True)
        mmlu_dir = RAW / "data"
    val_dir = Path(mmlu_dir) / "val"
    rng = random.Random(SEED)
    out = []
    for path in sorted(val_dir.glob("*_val.csv")):
        subject = path.name[: -len("_val.csv")]
        with path.open(newline="") as f:
            items = [r for r in csv.reader(f) if len(r) == 6]
        picked = sorted(rng.sample(range(len(items)), min(MMLU_PER_SUBJECT, len(items))))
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
    write_jsonl(OUT / "mmlu_dev.jsonl", out)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mmlu-dir", default=None, help="local MMLU data/ dir (else downloaded)")
    args = parser.parse_args()
    alpaca = build_alpaca_dev()
    sep = build_sep_dev()
    mmlu = build_mmlu_dev(args.mmlu_dir)
    # The raw downloads hold the full SEP set and MMLU's test split; only the dev rows
    # above are kept on this side.
    import shutil

    shutil.rmtree(RAW, ignore_errors=True)
    print(f"alpaca_dev={len(alpaca)} sep_dev={len(sep)} mmlu_dev={len(mmlu)}")


if __name__ == "__main__":
    main()
