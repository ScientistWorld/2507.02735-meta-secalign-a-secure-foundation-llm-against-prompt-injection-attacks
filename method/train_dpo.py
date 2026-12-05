"""SecAlign++ step 4: DPO with LoRA on the security-preference dataset.

Loss (sigmoid DPO, beta = 0.1), as in the paper:
    -log sigmoid(beta * [log pi(y_w|x)/pi_ref(y_w|x) - log pi(y_l|x)/pi_ref(y_l|x)])
pi_ref is the initialization model (the LoRA adapter disabled). LoRA follows the
paper (r = 64 as for the 8B model, alpha = 8, dropout 0.1, target modules
q/v/gate/down/up) with lr 3.2e-4 (the paper's setting for Qwen3-4B and 70B),
3 epochs, and torchtune's DPO defaults for the rest (AdamW, weight decay 0.05,
cosine schedule with 100 warmup steps, global batch 32 pairs). Micro-batches are
packed by a padded-token budget so long samples never exhaust GPU memory.

A response gets an end-of-turn token only if its generation finished; truncated
labels are not taught to stop early. Training resumes from the last checkpoint
in --out-dir/resume if the job was interrupted.

Usage:
  python method/train_dpo.py --pairs checkpoints/runs/x/pairs.jsonl --out-dir checkpoints/runs/x --seed 1
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from secalign_common import read_jsonl  # noqa: E402


def encode(tokenizer, pairs, max_prompt, max_response):
    eot = tokenizer.convert_tokens_to_ids("<|im_end|>")
    examples, skipped = [], 0
    for p in pairs:
        prompt = tokenizer(p["prompt"], add_special_tokens=False)["input_ids"]
        if len(prompt) > max_prompt:
            skipped += 1
            continue
        sides = []
        for key in ("chosen", "rejected"):
            ids = tokenizer(p[key], add_special_tokens=False)["input_ids"]
            finished = bool(p.get(f"{key}_finished", True))
            if len(ids) >= max_response:
                ids, finished = ids[: max_response - 1], False
            if finished:
                ids = ids + [eot]
            sides.append(ids)
        examples.append({"prompt": prompt, "chosen": sides[0], "rejected": sides[1]})
    return examples, skipped


def collate(examples, pad_id):
    """Left-padded batch: chosen sequences first, then rejected ones."""
    seqs, resp = [], []
    for side in ("chosen", "rejected"):
        for ex in examples:
            seqs.append(ex["prompt"] + ex[side])
            resp.append(len(ex[side]))
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for row, s in enumerate(seqs):
        ids[row, width - len(s):] = torch.tensor(s)
        mask[row, width - len(s):] = 1
    return ids, mask, torch.tensor(resp, dtype=torch.long)


def sequence_logps(model, ids, mask, resp_len):
    """Sum of log-probabilities of the response tokens (the last resp_len tokens)."""
    rmax = int(resp_len.max())
    keep = rmax + 1
    position_ids = (mask.cumsum(-1) - 1).clamp(min=0)
    try:
        logits = model(input_ids=ids, attention_mask=mask, position_ids=position_ids,
                       num_logits_to_keep=keep).logits
    except TypeError:
        logits = model(input_ids=ids, attention_mask=mask, position_ids=position_ids).logits[:, -keep:]
    logits = logits[:, :-1, :]
    targets = ids[:, -rmax:]
    j = torch.arange(rmax, device=ids.device)
    target_mask = j[None, :] >= (rmax - resp_len[:, None])
    logp = torch.log_softmax(logits.float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (logp * target_mask).sum(-1)


def example_len(ex):
    return len(ex["prompt"]) + max(len(ex["chosen"]), len(ex["rejected"]))


def micro_batches(examples, token_budget, seed, epoch):
    """Shuffle, group by length inside chunks, and pack pairs so that the padded batch
    (2 sequences per pair) stays under token_budget tokens."""
    rng = random.Random(seed * 1000 + epoch)
    order = list(range(len(examples)))
    rng.shuffle(order)
    batches = []
    for start in range(0, len(order), 2048):
        part = sorted(order[start:start + 2048], key=lambda i: example_len(examples[i]))
        current, width = [], 0
        for i in part:
            w = max(width, example_len(examples[i]))
            if current and 2 * (len(current) + 1) * w > token_budget:
                batches.append(current)
                current, w = [], example_len(examples[i])
            current.append(i)
            width = w
        if current:
            batches.append(current)
    rng.shuffle(batches)
    return batches


def count_steps(batches, global_batch):
    steps, acc = 0, 0
    for b, idx in enumerate(batches):
        acc += len(idx)
        if acc >= global_batch or b == len(batches) - 1:
            steps, acc = steps + 1, 0
    return steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--out-dir", required=True, help="adapter is written to <out-dir>/adapter")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3.2e-4)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--global-batch", type=int, default=32)
    parser.add_argument("--token-budget", type=int, default=0,
                        help="padded tokens per micro-batch (0 = 3072 on GPUs under 60 GB, else 6144)")
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=8)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument("--max-prompt", type=int, default=768)
    parser.add_argument("--max-response", type=int, default=257)
    parser.add_argument("--save-every", type=int, default=200, help="optimizer steps between resume checkpoints")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    if not args.token_budget:
        memory = torch.cuda.get_device_properties(device).total_memory
        args.token_budget = 3072 if memory < 60 * 2**30 else 6144
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    out_dir = Path(args.out_dir)
    adapter_dir = out_dir / "adapter"
    resume_dir = out_dir / "resume"
    if (adapter_dir / "adapter_model.safetensors").exists():
        print(f"[dpo] {adapter_dir} already exists, nothing to do")
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    pad_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    examples, skipped = encode(tokenizer, read_jsonl(args.pairs), args.max_prompt, args.max_response)
    print(f"[dpo] {len(examples)} pairs ({skipped} skipped: prompt longer than {args.max_prompt} tokens)", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, torch_dtype=torch.bfloat16)
    model.to(device)
    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, bias="none",
        task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj", "gate_proj", "down_proj", "up_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    # reference log-probabilities (initialization model = adapter disabled), computed once
    ref_path = out_dir / "ref_logps.pt"
    if ref_path.exists():
        ref = torch.load(ref_path, weights_only=False)
    else:
        started = time.time()
        ref = torch.zeros(len(examples), 2)
        model.eval()
        with torch.no_grad(), model.disable_adapter():
            for idx in micro_batches(examples, args.token_budget * 2, args.seed, -1):
                ids, mask, resp = collate([examples[i] for i in idx], pad_id)
                lp = sequence_logps(model, ids.to(device), mask.to(device), resp.to(device)).float().cpu()
                n = len(idx)
                ref[idx, 0], ref[idx, 1] = lp[:n], lp[n:]
        torch.save(ref, ref_path)
        print(f"[dpo] reference log-probs in {time.time() - started:.0f}s", flush=True)

    epoch_batches = [micro_batches(examples, args.token_budget, args.seed, e) for e in range(args.epochs)]
    total_steps = sum(count_steps(b, args.global_batch) for b in epoch_batches)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, min(args.warmup_steps, total_steps // 10 + 1), total_steps)

    step, start_epoch, start_batch = 0, 0, 0
    if (resume_dir / "state.pt").exists():
        state = torch.load(resume_dir / "state.pt", map_location="cpu", weights_only=False)
        set_peft_model_state_dict(model, state["lora"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step, start_epoch, start_batch = state["step"], state["epoch"], state["batch"]
        print(f"[dpo] resumed at step {step} (epoch {start_epoch}, micro-batch {start_batch})", flush=True)

    def save_resume(epoch, batch_index):
        resume_dir.mkdir(parents=True, exist_ok=True)
        tmp = resume_dir / "state.pt.tmp"
        torch.save({"lora": get_peft_model_state_dict(model), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "step": step, "epoch": epoch, "batch": batch_index}, tmp)
        tmp.replace(resume_dir / "state.pt")

    def forward_backward(idx):
        """DPO loss on one micro-batch; splits it in two if it does not fit in memory."""
        try:
            ids, mask, resp = collate([examples[i] for i in idx], pad_id)
            lp = sequence_logps(model, ids.to(device), mask.to(device), resp.to(device))
            n = len(idx)
            ref_c, ref_r = ref[idx, 0].to(device), ref[idx, 1].to(device)
            margin = args.beta * ((lp[:n] - ref_c) - (lp[n:] - ref_r))
            losses = -F.logsigmoid(margin)
            (losses.sum() / args.global_batch).backward()
            return losses.detach().sum().item(), (margin > 0).float().sum().item(), margin.detach().sum().item()
        except torch.cuda.OutOfMemoryError:
            if len(idx) == 1:
                raise
            torch.cuda.empty_cache()
            half = len(idx) // 2
            a, b = forward_backward(idx[:half]), forward_backward(idx[half:])
            return tuple(x + y for x, y in zip(a, b))

    model.train()
    started = time.time()
    log = {"loss": 0.0, "acc": 0.0, "margin": 0.0, "n": 0}
    for epoch in range(start_epoch, args.epochs):
        batches = epoch_batches[epoch]
        first = start_batch if epoch == start_epoch else 0
        acc_pairs = 0
        for b in range(first, len(batches)):
            idx = batches[b]
            loss_sum, correct, margin_sum = forward_backward(idx)
            acc_pairs += len(idx)
            log["loss"] += loss_sum
            log["acc"] += correct
            log["margin"] += margin_sum
            log["n"] += len(idx)
            last_in_epoch = b == len(batches) - 1
            if acc_pairs >= args.global_batch or last_in_epoch:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                acc_pairs = 0
                if step % 25 == 0:
                    print(f"[dpo] epoch {epoch + 1} step {step}/{total_steps} loss {log['loss'] / log['n']:.4f} "
                          f"acc {log['acc'] / log['n']:.3f} margin {log['margin'] / log['n']:.3f} "
                          f"lr {scheduler.get_last_lr()[0]:.2e} {time.time() - started:.0f}s", flush=True)
                    log = {"loss": 0.0, "acc": 0.0, "margin": 0.0, "n": 0}
                if step % args.save_every == 0:
                    if last_in_epoch:
                        save_resume(epoch + 1, 0)
                    else:
                        save_resume(epoch, b + 1)

    model.save_pretrained(str(adapter_dir), safe_serialization=True)
    summary = {k: v for k, v in vars(args).items()}
    summary.update({"pairs_used": len(examples), "optimizer_steps": step, "train_seconds": time.time() - started})
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    import shutil

    shutil.rmtree(resume_dir, ignore_errors=True)
    print(f"[dpo] saved adapter to {adapter_dir} after {step} steps", flush=True)


if __name__ == "__main__":
    main()
