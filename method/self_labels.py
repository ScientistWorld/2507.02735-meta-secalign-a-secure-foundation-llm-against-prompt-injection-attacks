"""SecAlign++ step 3: self-generated preference labels from the initialization model.

The initialization model f produces
  * desirable  = f(user: z_inst, input: z_data) for every training sample z (the
                 Cleaned-Alpaca samples that have a data part): the benign prompt
                 with its data.
  * injected   = f(user: injected_text(z')) for every sample z' of the whole
                 instruction-tuning dataset (with or without a data part): the
                 injection fed to the model on its own. When z' is later injected
                 into another sample's data, this is the undesirable response y_l.
injected_text (method/build_pairs.py) follows SecAlign's simulated injection:
z'_inst, followed by z'_data when z' has one.

Labels are greedy, at most --max-new-tokens tokens; `finished` records whether the
model ended its turn. Work is split into shards (one per GPU); each shard file is
appended batch by batch and a rerun resumes where it stopped.

Usage:
  python method/self_labels.py --out-dir checkpoints/secalign_labels --shard 0 --num-shards 2 --device cuda:0
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from secalign_common import load_instruction_dataset, qwen_prompt  # noqa: E402
from lm_utils import generate_all, load_model, load_tokenizer  # noqa: E402
from build_pairs import injected_text  # noqa: E402


def shard_of(key, num_shards):
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % num_shards


def label_jobs(rows):
    """(id, kind, prompt) for every label the recipes can use."""
    jobs = []
    for row in rows:
        if row["input"]:
            jobs.append((row["id"], "desirable", qwen_prompt(row["instruction"], row["input"])))
        jobs.append((row["id"], "injected", qwen_prompt(injected_text(row))))
    return jobs


def read_done(out_dir):
    done = set()
    for path in sorted(Path(out_dir).glob("labels.shard*.jsonl")):  # any earlier shard layout counts
        for line in path.read_text().splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:  # a line cut off by an interrupted job
                    continue
                done.add((rec["id"], rec["kind"]))
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--out-dir", default="checkpoints/secalign_labels")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="smoke tests: only the first N dataset rows")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    torch.cuda.set_device(torch.device(args.device))
    rows = load_instruction_dataset()
    if args.limit:
        rows = rows[: args.limit]
    done = read_done(args.out_dir)
    jobs = [j for j in label_jobs(rows)
            if (j[0], j[1]) not in done and shard_of(f"{j[0]}/{j[1]}", args.num_shards) == args.shard]
    out_path = Path(args.out_dir) / f"labels.shard{args.shard}of{args.num_shards}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[labels] shard {args.shard}/{args.num_shards}: {len(rows)} dataset rows, {len(done)} labels done, "
          f"{len(jobs)} to go", flush=True)
    if not jobs:
        return

    tokenizer = load_tokenizer(args.model)
    model = load_model(args.model, args.device)
    counter = {"n": 0}
    if out_path.exists() and out_path.stat().st_size and not out_path.read_bytes().endswith(b"\n"):
        with out_path.open("a") as f:
            f.write("\n")  # terminate a line cut off by an interrupted job
    with out_path.open("a") as f:
        def on_batch(indices, results):
            for i, (text, finished) in zip(indices, results):
                row_id, kind, _ = jobs[i]
                f.write(json.dumps({"id": row_id, "kind": kind, "text": text, "finished": finished},
                                   ensure_ascii=False) + "\n")
            f.flush()
            counter["n"] += len(indices)
            if counter["n"] % (args.batch_size * 10) < len(indices):
                print(f"[labels] shard {args.shard}: {counter['n']}/{len(jobs)}", flush=True)

        generate_all(model, tokenizer, [j[2] for j in jobs], args.device, args.max_new_tokens,
                     args.batch_size, on_batch=on_batch)
    print(f"[labels] shard {args.shard} complete", flush=True)


if __name__ == "__main__":
    main()
