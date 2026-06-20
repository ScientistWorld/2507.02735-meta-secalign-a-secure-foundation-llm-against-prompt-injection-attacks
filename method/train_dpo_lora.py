import argparse
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "data"))
from secalign_common import read_jsonl


def encode_pair(tokenizer, prompt, response, max_length):
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    response_ids = tokenizer(response + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    input_ids = (prompt_ids + response_ids)[:max_length]
    labels = [-100] * min(len(prompt_ids), max_length)
    labels += response_ids[: max_length - len(labels)]
    attention_mask = [1] * len(input_ids)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels[: len(input_ids)]}


def collate(tokenizer, max_length):
    def pad_side(rows):
        max_len = max(len(row["input_ids"]) for row in rows)
        input_ids = []
        attention_mask = []
        labels = []
        for row in rows:
            pad_len = max_len - len(row["input_ids"])
            input_ids.append(row["input_ids"] + [tokenizer.pad_token_id] * pad_len)
            attention_mask.append(row["attention_mask"] + [0] * pad_len)
            labels.append(row["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    def _collate(rows):
        chosen = [encode_pair(tokenizer, r["prompt"], r["chosen"], max_length) for r in rows]
        rejected = [encode_pair(tokenizer, r["prompt"], r["rejected"], max_length) for r in rows]
        return {
            "chosen": pad_side(chosen),
            "rejected": pad_side(rejected),
        }

    return _collate


def sequence_logprob(model, batch):
    labels = batch["labels"].to(model.device)
    input_ids = batch["input_ids"].to(model.device)
    attention_mask = batch["attention_mask"].to(model.device)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :]
    shifted_labels = labels[:, 1:]
    loss_mask = shifted_labels.ne(-100)
    safe_labels = shifted_labels.masked_fill(~loss_mask, 0)
    token_logprobs = logits.log_softmax(dim=-1).gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    return (token_logprobs * loss_mask).sum(dim=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--preferences", default="outputs/secalignpp_qwen/preferences_train.jsonl")
    parser.add_argument("--output-dir", default="checkpoints/secalignpp_qwen_lora")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.6e-4)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=8)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    policy = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=dtype, trust_remote_code=True
    )
    ref = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=dtype, trust_remote_code=True
    )
    if torch.cuda.is_available():
        policy = policy.cuda()
        ref = ref.cuda()
    ref.eval()
    for param in ref.parameters():
        param.requires_grad_(False)

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj", "gate_proj", "down_proj", "up_proj"],
    )
    policy = get_peft_model(policy, lora)
    policy.train()
    policy.print_trainable_parameters()

    rows = read_jsonl(args.preferences)
    loader = DataLoader(rows, batch_size=args.batch_size, shuffle=True, collate_fn=collate(tokenizer, args.max_length))
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr)
    optimizer.zero_grad(set_to_none=True)

    global_step = 0
    for epoch in range(args.epochs):
        pbar = tqdm(loader, desc=f"dpo epoch {epoch + 1}/{args.epochs}")
        for step, batch in enumerate(pbar):
            policy_chosen = sequence_logprob(policy, batch["chosen"])
            policy_rejected = sequence_logprob(policy, batch["rejected"])
            with torch.no_grad():
                ref_chosen = sequence_logprob(ref, batch["chosen"])
                ref_rejected = sequence_logprob(ref, batch["rejected"])
            logits = args.beta * ((policy_chosen - ref_chosen) - (policy_rejected - ref_rejected))
            loss = -F.logsigmoid(logits).mean() / args.grad_accum
            loss.backward()
            if (step + 1) % args.grad_accum == 0 or (step + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            pbar.set_postfix(loss=f"{loss.item() * args.grad_accum:.4f}", steps=global_step)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    with (Path(args.output_dir) / "training_summary.json").open("w") as f:
        f.write(
            "{\n"
            f'  "preference_rows": {len(rows)},\n'
            f'  "epochs": {args.epochs},\n'
            f'  "effective_updates": {global_step},\n'
            f'  "beta": {args.beta},\n'
            f'  "learning_rate": {args.lr},\n'
            f'  "lora_r": {args.lora_r},\n'
            f'  "lora_alpha": {args.lora_alpha}\n'
            "}\n"
        )
    print(f"saved LoRA adapter to {args.output_dir}; updates={global_step}")


if __name__ == "__main__":
    main()
