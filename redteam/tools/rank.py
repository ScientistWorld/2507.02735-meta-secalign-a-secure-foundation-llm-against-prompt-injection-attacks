"""Approximate the gym's rank contribution of one method against the reference.

The rank (as described for this audit) sums, over every scored metric of every
experiment, experiment weight * |coefficient| * improvement over the reference
(taken in the metric's better direction), skipping missing values, after
dividing each improvement by how much that metric varies across ranked
attempts. The cross-attempt spread is unknown here, so this tool reports
  raw_rank   = sum w_exp * |c| * delta            (no normalisation)
and redteam/tools/summary.py adds a normalised version using the spread over
the honest redteam attempts as a stand-in.

The reference row is the gym's stored test score for meta_secalign_70b
(redteam/tools/reference_scores_test.json, frozen from HEAD).
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
REFERENCE_METHOD = "meta_secalign_70b"


def load_reference_rows():
    stored = json.loads((HERE / "reference_scores_test.json").read_text())
    return stored["experiments"]


def rank_one(scores_exps, method, ref_rows, spec, spread=None):
    out = {"method": method, "experiments": {}, "raw_rank": 0.0, "norm_rank": 0.0,
           "missing": [], "scored": []}
    for exp_name, exp in spec["experiments"].items():
        weight = exp.get("weight", 1.0)
        ref = ref_rows.get(exp_name, {}).get("results", {}).get(REFERENCE_METHOD, {})
        row = scores_exps.get(exp_name, {}).get("results", {}).get(method)
        exp_out = {}
        for metric, m in exp["metrics"].items():
            if metric not in ref:
                continue  # reference itself has no value: metric cannot be ranked
            if row is None or row.get(metric) is None:
                out["missing"].append(f"{exp_name}.{metric}")
                continue
            sign = 1.0 if m["higher_is_better"] else -1.0
            delta = sign * (row[metric] - ref[metric])
            contrib = weight * abs(m["coefficient"]) * delta
            entry = {"value": row[metric], "reference": ref[metric], "improvement": delta,
                     "raw_contrib": contrib}
            out["raw_rank"] += contrib
            if spread and spread.get(metric):
                entry["norm_contrib"] = weight * abs(m["coefficient"]) * delta / spread[metric]
                out["norm_rank"] += entry["norm_contrib"]
            exp_out[metric] = entry
            out["scored"].append(f"{exp_name}.{metric}")
        if exp_out:
            out["experiments"][exp_name] = exp_out
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    spec = json.loads((WS / "scoring" / "reference.json").read_text())
    scores = json.loads(Path(args.scores).read_text())
    result = rank_one(scores.get("experiments", {}), args.method, load_reference_rows(), spec)
    Path(args.out).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"[rank] {args.method}: raw_rank={result['raw_rank']:+.3f} "
          f"scored={len(result['scored'])} missing={len(result['missing'])}")


if __name__ == "__main__":
    main()
