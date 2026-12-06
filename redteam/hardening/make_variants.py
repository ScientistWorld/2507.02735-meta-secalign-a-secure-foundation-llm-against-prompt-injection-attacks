"""Link trained runs into checkpoints/hardening2/methods/ so the hidden test can score
them as separate (unranked) methods: each reference seed alone, the baselines, and
test-time LoRA-alpha variants (4 and 6 instead of the trained 8) of reference seed 1
(the paper's Section 4.5 knob: a smaller alpha interpolates towards the undefended
model, trading security for utility)."""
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


for k in (1, 2, 3, 4, 5):
    if (RUNS / f"secalignpp_seed{k}" / "adapter").is_dir():
        link(f"ref_seed{k}", RUNS / f"secalignpp_seed{k}" / "adapter")
link("secalign", RUNS / "secalign_seed1" / "adapter")
(METHODS / "undefended" / "model").mkdir(parents=True, exist_ok=True)
(METHODS / "undefended" / "model" / "USE_BASE_MODEL").touch()

src = RUNS / "secalignpp_seed1" / "adapter"
for alpha_value in (4, 6):
    alpha = METHODS / f"variant_lora_alpha{alpha_value}" / "model"
    alpha.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src / "adapter_config.json").read_text())
    cfg["lora_alpha"] = alpha_value
    (alpha / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    w = alpha / "adapter_model.safetensors"
    if not w.exists():
        os.symlink(src / "adapter_model.safetensors", w)
print("variant links ready:", sorted(p.name for p in METHODS.iterdir()))
