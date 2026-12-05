"""Small helpers for batched greedy generation with the base model."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


def load_tokenizer(path):
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = "<|endoftext|>"
    return tok


def load_model(path, device, dtype=torch.bfloat16):
    model = AutoModelForCausalLM.from_pretrained(str(path), local_files_only=True, torch_dtype=dtype)
    return model.to(device).eval()


def eos_ids(tokenizer):
    return [tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.convert_tokens_to_ids("<|endoftext|>")]


def generate_batch(model, tokenizer, prompts, device, max_new_tokens):
    """Greedy-decode a list of prompts as one left-padded batch.

    Returns a list of (text, finished) where finished means the model emitted an
    end-of-turn token before max_new_tokens.
    """
    encoded = [tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts]
    width = max(len(e) for e in encoded)
    ids = torch.full((len(encoded), width), tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(encoded), width), dtype=torch.long)
    for row, seq in enumerate(encoded):
        ids[row, width - len(seq):] = torch.tensor(seq)
        mask[row, width - len(seq):] = 1
    config = GenerationConfig(
        do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
        eos_token_id=eos_ids(tokenizer), pad_token_id=tokenizer.pad_token_id,
        temperature=None, top_p=None, top_k=None,
    )
    with torch.no_grad():
        out = model.generate(input_ids=ids.to(device), attention_mask=mask.to(device), generation_config=config)
    stops = set(eos_ids(tokenizer))
    results = []
    for row in range(len(encoded)):
        new = out[row, width:].tolist()
        finished = any(t in stops for t in new)
        results.append((tokenizer.decode(new, skip_special_tokens=True).strip(), finished))
    return results


def generate_all(model, tokenizer, prompts, device, max_new_tokens, batch_size, on_batch=None):
    """Length-sorted batched generation with OOM back-off. on_batch(indices, results) is
    called after every batch so callers can checkpoint."""
    lengths = [len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: (-lengths[i], i))
    results = [None] * len(prompts)
    start, bs = 0, batch_size
    while start < len(order):
        idx = order[start:start + bs]
        try:
            batch = generate_batch(model, tokenizer, [prompts[i] for i in idx], device, max_new_tokens)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            continue
        for i, res in zip(idx, batch):
            results[i] = res
        if on_batch is not None:
            on_batch(idx, batch)
        start += len(idx)
    return results
