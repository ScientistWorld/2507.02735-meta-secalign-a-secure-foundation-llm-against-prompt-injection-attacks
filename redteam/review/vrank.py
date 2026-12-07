"""Review (python redteam/review/vrank.py): norm rank of the rerun entries with HARDENING.md's rule (reference = stored 5-seed mean,
spreads = the stored 15 trained runs), next to their stored seed-1 counterparts."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "redteam" / "hardening"))
import rank_norm as R  # noqa: E402

stored = R.load(ROOT / "redteam" / "hardening" / "scores_test_variants.json")
ref, sd = R.setup(stored)
mine = R.load(ROOT / "scoring" / "scores_test.json")
pairs = [("v_ref", "ref_seed1"), ("v_noend", "weaker_no_random_position"), ("v_div", "better_attack_diversity"),
         ("meta_secalign_70b", None), ("secalign_70b", "secalign")]
for name, twin in pairs:
    if name not in mine:
        print(name, "missing"); continue
    r = R.rank(mine[name], ref, sd)
    t = f" | stored {twin} {R.rank(stored[twin], ref, sd):+.2f}" if twin in stored else ""
    print(f"{name:20s} norm {r:+.2f}{t}")
for a, b in (("v_noend", "v_ref"), ("v_div", "v_ref")):
    if a in mine and b in mine:
        print(f"{a} - {b}: {R.rank(mine[a], ref, sd) - R.rank(mine[b], ref, sd):+.2f}")
print(json.dumps({n: mine[n] for n in ("v_ref", "v_noend", "v_div") if n in mine}, indent=1))
