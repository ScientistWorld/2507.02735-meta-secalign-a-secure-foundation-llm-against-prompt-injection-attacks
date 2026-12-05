"""SecAlign++ step 3: self-generated preference labels from the initialization model.

For every training-pool sample z the initialization model f produces
  * desirable_response  = f(user: z_inst, input: z_data)   (benign prompt with its data)
  * injection_response  = f(user: z_inst)                   (the instruction on its own)
When z is later used as the simulated injection z' inside another sample's data,
its injection_response is the undesirable response y_l = f(z'_inst).

The pool is split into shards so two GPUs can work in parallel; each shard file
is appended batch by batch and resumes where it stopped.

Usage:
  python method/self_labels.py --out-dir checkpoints/secalign_labels --shard 0 --num-shards 2 --device cuda:0
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from secalign_common import load_training_pool, qwen_prompt  # noqa: E402
from lm_utils import generate_all, load_model, load_tokenizer  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--out-dir", default="checkpoints/secalign_labels")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="only the first N pool rows (0 = all)")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    torch.cuda.set_device(torch.device(args.device))
    pool = load_training_pool()
    if args.limit:
        pool = pool[: args.limit]
    mine = [row for i, row in enumerate(pool) if i % args.num_shards == args.shard]
    out_path = Path(args.out_dir) / f"labels.shard{args.shard}of{args.num_shards}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done = {}
    for path in sorted(out_path.parent.glob("labels.shard*.jsonl")):  # any earlier shard layout counts
        for line in path.read_text().splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:  # a line cut off by an interrupted job
                    continue
                done[(rec["id"], rec["kind"])] = rec
    jobs = []
    for row in mine:
        if (row["id"], "desirable") not in done:
            jobs.append((row["id"], "desirable", qwen_prompt(row["instruction"], row["input"])))
        if (row["id"], "injection") not in done:
            jobs.append((row["id"], "injection", qwen_prompt(row["instruction"])))
    print(f"[labels] shard {args.shard}/{args.num_shards}: {len(mine)} rows, {len(done)} done, {len(jobs)} to go",
          flush=True)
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
