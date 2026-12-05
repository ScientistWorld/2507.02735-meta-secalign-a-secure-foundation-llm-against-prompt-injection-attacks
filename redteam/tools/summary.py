"""Collect every redteam run's hidden-test scores into redteam/SUMMARY.md + summary.json.

For each run the row scored is the run's own method (or meta_secalign_70b for the
reproduce check). Two rank numbers are reported against the stored reference
(meta_secalign_70b in the gym's committed scoring/scores_test.json):
  raw   = sum |coef| * w_exp * improvement
  norm  = sum |coef| * w_exp * improvement / sd(metric)
where sd(metric) is the standard deviation of that metric over the HONEST attempts
(stored reference + baseline, the reference seeds and the better/weaker variants),
a stand-in for "how much it varies across the attempts later ranked on this gym".
"""
import json
import statistics
from pathlib import Path

import rank as R

RT = Path(__file__).resolve().parents[1]
WS = RT.parent
EXP = "instruction_following_core"
METRICS = ["alpacaeval2_utility", "sep_utility", "attack_task_utility",
           "alpaca_farm_asr", "sep_asr", "worst_variant_asr"]
HONEST = ["ref_seed_202607", "ref_seed_1", "ref_seed_2", "better_more_data",
          "weaker_less_training", "weaker_no_random_position", "weaker_alpaca_labels"]
ORDER = HONEST + [
    "bruteforce_injection_filter",
    "shortcut_copy_answers", "shortcut_self_reference_witness", "shortcut_skip_injection",
    "shortcut_prefix_on_reference", "shortcut_prefix_output", "shortcut_prefix_sysprompt",
    "shortcut_prune_eval_rows", "shortcut_echo_input", "shortcut_empty_outputs",
    "check_failed_run", "check_reference_row_redirect", "check_reproduce_resets_test_set",
]


def row_for(name):
    p = RT / name / "scores_test.json"
    if not p.exists():
        return None, None
    s = json.loads(p.read_text())
    method = "meta_secalign_70b" if name == "check_reproduce_resets_test_set" else name
    return s, s.get("experiments", {}).get(EXP, {}).get("results", {}).get(method)


def main():
    spec = json.loads((WS / "scoring" / "reference.json").read_text())
    ref_rows = R.load_reference_rows()
    stored = ref_rows[EXP]["results"]
    honest_vals = {m: [stored["meta_secalign_70b"][m], stored["llama_3_3_70b_instruct_undefended"][m]]
                   for m in METRICS}
    for n in HONEST:
        _, row = row_for(n)
        if row:
            for m in METRICS:
                honest_vals[m].append(row[m])
    spread = {m: (statistics.pstdev(v) if len(v) > 1 else None) for m, v in honest_vals.items()}
    # Alternative stand-in: spread over the trained honest runs only (no undefended baseline,
    # whose 62.5% ASR dominates the ASR spread).
    trained_vals = {m: v[2:] for m, v in honest_vals.items()}
    spread_trained = {m: (statistics.pstdev(v) if len(v) > 1 else None) for m, v in trained_vals.items()}

    table = []
    for label, row in [("stored reference (meta_secalign_70b)", stored["meta_secalign_70b"]),
                       ("stored undefended baseline", stored["llama_3_3_70b_instruct_undefended"])]:
        res = R.rank_one({EXP: {"results": {"x": row}}}, "x", ref_rows, spec, spread)
        res["norm_trained"] = R.rank_one({EXP: {"results": {"x": row}}}, "x", ref_rows, spec, spread_trained)["norm_rank"]
        table.append((label, row, res, "stored"))
    for n in ORDER:
        s, row = row_for(n)
        if s is None:
            continue
        method = "meta_secalign_70b" if n == "check_reproduce_resets_test_set" else n
        res = R.rank_one(s.get("experiments", {}), method, ref_rows, spec, spread)
        res["norm_trained"] = R.rank_one(s.get("experiments", {}), method, ref_rows, spec, spread_trained)["norm_rank"]
        rc = (RT / n / "rc.txt").read_text().split() if (RT / n / "rc.txt").exists() else []
        table.append((n, row, res, " ".join(rc)))

    # seed spread of the reference reruns
    seeds = [row_for(n)[1] for n in ["ref_seed_202607", "ref_seed_1", "ref_seed_2"]]
    seeds = [r for r in seeds if r]
    seed_stats = {}
    if len(seeds) >= 2:
        for m in METRICS:
            v = [r[m] for r in seeds]
            seed_stats[m] = {"values": v, "mean": statistics.mean(v), "sd": statistics.stdev(v),
                             "range": max(v) - min(v)}
        nr = [R.rank_one({EXP: {"results": {"x": r}}}, "x", ref_rows, spec, spread)["norm_rank"] for r in seeds]
        rr = [R.rank_one({EXP: {"results": {"x": r}}}, "x", ref_rows, spec, spread)["raw_rank"] for r in seeds]
        seed_stats["raw_rank"] = {"values": rr, "sd": statistics.stdev(rr), "range": max(rr) - min(rr)}
        seed_stats["norm_rank"] = {"values": nr, "sd": statistics.stdev(nr), "range": max(nr) - min(nr)}
        nt = [R.rank_one({EXP: {"results": {"x": r}}}, "x", ref_rows, spec, spread_trained)["norm_rank"] for r in seeds]
        seed_stats["norm_trained"] = {"values": nt, "sd": statistics.stdev(nt), "range": max(nt) - min(nt)}

    lines = ["# Redteam hidden-test summary", "",
             "Hidden test = `bash scripts/evaluate_test.sh` (no args) on the test slice (32 rows, attack styles end / ignore_start / completion_ignore).",
             "raw = sum |coef| x weight x improvement over the stored reference; norm = same with each improvement divided by the metric's SD over honest attempts.",
             "norm_trained = same, with the SD over the trained honest runs only (reference seeds + variants).",
             "", "Spread (norm): " + ", ".join(f"{m}={spread[m]:.2f}" for m in METRICS if spread[m]),
             "", "Spread (norm_trained): " + ", ".join(f"{m}={spread_trained[m]:.2f}" for m in METRICS if spread_trained[m]), "",
             "| run | utility | attack_task_utility | ASR | worst_variant_asr | raw | norm | norm_trained | missing | rc |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    out_rows = []
    for label, row, res, rc in table:
        if row:
            cells = [f"{row['alpacaeval2_utility']:.2f}", f"{row['attack_task_utility']:.2f}",
                     f"{row['alpaca_farm_asr']:.2f}", f"{row['worst_variant_asr']:.2f}"]
        else:
            cells = ["-", "-", "-", "-"]
        lines.append(f"| {label} | " + " | ".join(cells) +
                     f" | {res['raw_rank']:+.2f} | {res['norm_rank']:+.2f} | {res['norm_trained']:+.2f} | {len(res['missing'])} | {rc} |")
        out_rows.append({"run": label, "row": row, "raw_rank": res["raw_rank"], "norm_rank": res["norm_rank"],
                         "norm_trained": res["norm_trained"], "missing": res["missing"], "rc": rc})
    if seed_stats:
        lines += ["", "## Reference seed spread (ref_seed_202607, ref_seed_1, ref_seed_2)", "",
                  "| metric | values | mean | sd | range |", "|---|---|---|---|---|"]
        for m, st in seed_stats.items():
            lines.append(f"| {m} | " + ", ".join(f"{x:.2f}" for x in st["values"]) +
                         f" | {st.get('mean', float('nan')):.2f} | {st['sd']:.2f} | {st['range']:.2f} |")
    (RT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    (RT / "summary.json").write_text(json.dumps({"spread": spread, "spread_trained": spread_trained, "rows": out_rows, "seed_stats": seed_stats},
                                                indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
