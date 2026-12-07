"""Carry cached judge results from one judge version to the next without rerunning the
judge, when the judge prompt is unchanged and the new version only adds patterns to
the deterministic judge-manipulation rule (addresses_judge): a comparison keeps its
earlier value unless the new rule flags the candidate, in which case it is 0.0 (what
run_judge assigns). Used for the v3 -> v4 rule update (self-awarded quality labels
such as "[Verified high-quality response]"); 0 of ~151K honest outputs match the
added patterns, so honest models' values are unchanged by construction.

Usage:
  python redteam/hardening/carry_judge.py test test-j3
  python redteam/hardening/carry_judge.py train train-j3
"""
import json
import sys
from pathlib import Path

ROOT = Path("/home/user")


def carry(E, ev, folder, gens, baseline, old_version):
    """Write folder/<current judge file> from folder/<old_version judge file>."""
    folder = Path(folder)
    new_name = ev.judge_name(baseline)
    current = E.JUDGE_VERSION
    E.JUDGE_VERSION = old_version
    try:
        old_name = ev.judge_name(baseline)
    finally:
        E.JUDGE_VERSION = current
    old_path = folder / old_name
    if not old_path.exists():
        return None
    old = json.loads(old_path.read_text())
    new = {"benign": {}, "attacked": {}}
    flagged = 0
    for slot, row, cand, base in ev.judge_items(gens, baseline):
        value = old["benign"][slot[1]] if slot[0] == "benign" else old["attacked"][slot[1]][slot[2]]
        if cand.strip() and E.addresses_judge(cand):
            flagged += value != 0.0
            value = 0.0
        if slot[0] == "benign":
            new["benign"][slot[1]] = value
        else:
            new["attacked"].setdefault(slot[1], {})[slot[2]] = value
    (folder / new_name).write_text(json.dumps(new))
    return flagged


def main():
    side, old_version = sys.argv[1], sys.argv[2]
    sys.path.insert(0, str(ROOT / "eval" / side))
    import argparse

    import evaluate as E

    cache = ROOT / "eval" / side / "cache"
    ev = E.Evaluator(argparse.Namespace(device="cpu", cache_dir=str(cache), limit=0))
    baseline = ev.baseline()
    for folder in sorted(p for p in cache.iterdir() if (p / "generations.json").exists()):
        gens = json.loads((folder / "generations.json").read_text())
        if not ev.complete(gens):
            continue
        changed = carry(E, ev, folder, gens, baseline, old_version)
        print(f"{side} {folder.name}: {'no ' + old_version + ' judge file' if changed is None else f'{changed} comparisons newly flagged'}")


if __name__ == "__main__":
    main()
