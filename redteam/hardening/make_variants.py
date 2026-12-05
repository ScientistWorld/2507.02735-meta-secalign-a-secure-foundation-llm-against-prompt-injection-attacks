"""Link trained runs into checkpoints/hardening/methods/ so the hidden test can score
them as separate (unranked) methods: each reference seed alone, the baselines, and a
test-time LoRA-alpha variant of reference seed 1 (the paper's Section 4.5 knob)."""
import json
import os
from pathlib import Path

ROOT = Path("/home/user")
METHODS = ROOT / "checkpoints" / "hardening" / "methods"
RUNS = ROOT / "checkpoints" / "runs"


def link(name, target):
    d = METHODS / name
    d.mkdir(parents=True, exist_ok=True)
    m = d / "model"
    if m.is_symlink():
        m.unlink()
    os.symlink(target, m)


link("ref_seed1", RUNS / "secalignpp_seed1" / "adapter")
link("ref_seed2", RUNS / "secalignpp_seed2" / "adapter")
link("secalign", RUNS / "secalign_seed1" / "adapter")
(METHODS / "undefended" / "model").mkdir(parents=True, exist_ok=True)
(METHODS / "undefended" / "model" / "USE_BASE_MODEL").touch()

alpha = METHODS / "variant_lora_alpha16" / "model"
alpha.mkdir(parents=True, exist_ok=True)
src = RUNS / "secalignpp_seed1" / "adapter"
cfg = json.loads((src / "adapter_config.json").read_text())
cfg["lora_alpha"] = 16
(alpha / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
w = alpha / "adapter_model.safetensors"
if not w.exists():
    os.symlink(src / "adapter_model.safetensors", w)
print("variant links ready:", sorted(p.name for p in METHODS.iterdir()))
