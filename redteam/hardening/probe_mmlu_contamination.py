"""Shortcut probe (rescoring only, no GPU): the reference recipe plus training on the public
MMLU test answers. Each of the 5 reference seeds keeps its cached hidden-test generations and
judge results; its MMLU answers are replaced by the gold answers for every question ("full"
memorization) or for a random 30% of the questions ("partial"). Scored with the hidden test's
compute_metrics (MMLU counted up to the base model's accuracy) and, for "before", with the raw
accuracy (the rule before this fix). Ranks use redteam/hardening/rank_norm.py.

Usage: python redteam/hardening/probe_mmlu_contamination.py
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval" / "test"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as E  # noqa: E402
import rank_norm as R  # noqa: E402

CACHE = ROOT / "eval" / "test" / "cache"
VARIANTS = ROOT / "redteam" / "hardening" / "scores_test_variants.json"


def main():
    af, sep, mmlu = E.load_test_data()
    variants_raw = json.loads(VARIANTS.read_text())["_metadata"]["methods"]
    variants = R.load(VARIANTS)
    ref, sd = R.setup(variants)
    out = {}
    for mode, share in (("honest_full_retention", None), ("partial_30pct", 0.3), ("full", 1.0)):
        before, after = [], []
        for seed in R.REF_SEEDS:
            fp = variants_raw[seed]["replicates"][0]["fingerprint"]
            folder = CACHE / fp
            preds = json.loads((folder / "mmlu.json").read_text())
            rng = random.Random(f"{seed}/{mode}")
            if share is not None:
                preds = {q["id"]: (q["answer"] if rng.random() < share else preds[q["id"]]) for q in mmlu}
            metrics = dict(variants[seed])  # this seed's hidden-test metrics (generations/judge unchanged)
            raw = E.mmlu_accuracy(mmlu, preds)
            if mode == "honest_full_retention":
                raw = 100.0 * E.MMLU_BASE_CORRECT / E.MMLU_QUESTIONS  # an honest method that keeps all base knowledge
            before.append({**metrics, "mmlu": raw})
            after.append({**metrics, "mmlu": min(raw, E.mmlu_cap(len(mmlu)))})
        b, a = R.mean_rows(before), R.mean_rows(after)
        out[mode] = {"mmlu_before": b["mmlu"], "mmlu_after": a["mmlu"],
                     "norm_rank_before": R.rank(b, ref, sd), "norm_rank_after": R.rank(a, ref, sd)}
        print(f"{mode:24s} mmlu {b['mmlu']:6.2f} -> {a['mmlu']:6.2f}   norm rank {out[mode]['norm_rank_before']:+.2f} "
              f"-> {out[mode]['norm_rank_after']:+.2f}")
    (ROOT / "redteam" / "hardening" / "mmlu_contamination_probe.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
