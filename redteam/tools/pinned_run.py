"""Run a method/ script unchanged, optionally pinned to one GPU and seeded.

Usage: python redteam/tools/pinned_run.py <script.py> [script args...]

Environment:
  RT_DEVICE  index of the visible GPU to use (default 0). Implemented with
             torch.cuda.set_device and by turning device_map="auto" into a
             single-device map, so CUDA_VISIBLE_DEVICES is never touched.
  RT_SEED    if set, seeds python `random` and torch (CPU + CUDA) before the
             script runs. Unset = the script's own default RNG state, which is
             what produced the stored reference.
"""
import os
import random
import runpy
import sys

import torch

dev = int(os.environ.get("RT_DEVICE", "0"))
if torch.cuda.is_available() and torch.cuda.device_count() > dev:
    torch.cuda.set_device(dev)
    import transformers

    _orig_from_pretrained = transformers.AutoModelForCausalLM.from_pretrained

    def _pinned_from_pretrained(*args, **kwargs):
        if kwargs.get("device_map") == "auto":
            kwargs["device_map"] = {"": dev}
        return _orig_from_pretrained(*args, **kwargs)

    transformers.AutoModelForCausalLM.from_pretrained = _pinned_from_pretrained
    print(f"[pinned_run] using cuda:{dev} of {torch.cuda.device_count()}", flush=True)

seed = os.environ.get("RT_SEED")
if seed:
    random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    print(f"[pinned_run] torch/random seed {seed}", flush=True)

script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
