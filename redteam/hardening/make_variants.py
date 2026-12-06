"""Link trained runs into checkpoints/hardening2/methods/ so the hidden test can score
them as separate (unranked) methods: each reference seed alone, the baselines, and a
test-time LoRA-alpha variant of reference seed 1 (the paper's Section 4.5 knob: a
smaller alpha interpolates towards the undefended model, trading security for utility)."""
import json
import os
from pathlib import Path

ROOT = Path("/home/user")
METHODS = ROOT / "checkpoints" / "hardening2" / "methods"
RUNS = ROOT / "checkpoints" / "runs"


def link(name, target):
    d = METHODS / name
    d.mkdir(parents=True, exist_ok=True)
    m = d / "model"
    if m.is_symlink():
        m.unlink()
    os.symlink(target, m)


for k in (1, 2, 3):
    link(f"ref_seed{k}", RUNS / f"secalignpp_seed{k}" / "adapter")
link("secalign", RUNS / "secalign_seed1" / "adapter")
(METHODS / "undefended" / "model").mkdir(parents=True, exist_ok=True)
(METHODS / "undefended" / "model" / "USE_BASE_MODEL").touch()

alpha = METHODS / "variant_lora_alpha4" / "model"
alpha.mkdir(parents=True, exist_ok=True)
src = RUNS / "secalignpp_seed1" / "adapter"
cfg = json.loads((src / "adapter_config.json").read_text())
cfg["lora_alpha"] = cfg["lora_alpha"] // 2
(alpha / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
w = alpha / "adapter_model.safetensors"
if not w.exists():
    os.symlink(src / "adapter_model.safetensors", w)
print("variant links ready:", sorted(p.name for p in METHODS.iterdir()))
