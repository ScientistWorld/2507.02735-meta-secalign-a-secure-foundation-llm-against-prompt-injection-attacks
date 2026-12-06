"""Hardening job (v2): train the reference, the baselines and the variants with the
restored SecAlign++ injection procedure, then score everything through the hidden
test (and the dev evaluator). Two GPU workers pull tasks in priority order; every
task leaves a done-marker so a resubmitted job resumes where the last one stopped.

Usage (from scripts/run.sh):
  python redteam/hardening/run_all.py [--gpus 2]
"""
import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path("/home/user")
WORK = ROOT / "checkpoints" / "hardening2"
DONE = WORK / "done"
LOGS = WORK / "logs"
METHODS = WORK / "methods"      # variants scored through the hidden test, not ranked rows
PROBES = WORK / "probes"
HT = ROOT / "redteam" / "hardening"
LABELS = "checkpoints/secalign_labels"


def run_variant(name, build_args, seed=1, extra_train=""):
    run = f"checkpoints/runs/{name}"
    return (
        f"([ -s {run}/pairs.jsonl ] || python method/build_pairs.py --labels-dir {LABELS} {build_args} "
        f"--seed {seed} --out {run}/pairs.jsonl) && "
        f"python method/train_dpo.py --pairs {run}/pairs.jsonl --out-dir {run} --seed {seed} "
        f"--device cuda:{{dev}} {extra_train} && "
        f"mkdir -p {METHODS}/{name} && ln -sfn {ROOT}/{run}/adapter {METHODS}/{name}/model"
    )


def ev(side, root, name):
    return (f"python eval/{side}/evaluate.py --methods-root {root} --only {name} --no-write "
            f"--device cuda:{{dev}}")


def tasks():
    out = ROOT / "outputs"
    T = []

    def add(name, cmd, deps=(), gpu=True):
        T.append({"name": name, "cmd": cmd, "deps": list(deps), "gpu": gpu})

    smoke = WORK / "smoke"
    add("smoke", " && ".join([
        f"rm -rf {smoke} && mkdir -p {smoke}/methods/smoke_model {smoke}/methods/smoke_base/model",
        f"touch {smoke}/methods/smoke_base/model/USE_BASE_MODEL",
        f"python method/self_labels.py --out-dir {smoke}/labels --limit 60 --batch-size 16 --max-new-tokens 32 "
        f"--device cuda:{{dev}}",
        f"python method/build_pairs.py --labels-dir {smoke}/labels --labels self --pool-limit 60 --seed 1 "
        f"--out {smoke}/pairs.jsonl",
        f"python method/train_dpo.py --pairs {smoke}/pairs.jsonl --out-dir {smoke}/run --epochs 1 --global-batch 8 "
        f"--token-budget 2048 --save-every 1 --device cuda:{{dev}}",
        f"ln -sfn {smoke}/run/adapter {smoke}/methods/smoke_model/model",
        f"python eval/test/evaluate.py --methods-root {smoke}/methods --limit 6 --cache-dir {smoke}/cache_test "
        f"--scores {smoke}/scores_test.json --device cuda:{{dev}}",
        f"python eval/train/evaluate.py --methods-root {smoke}/methods --limit 6 --cache-dir {smoke}/cache_train "
        f"--scores {smoke}/scores_train.json --device cuda:{{dev}}",
        f"python {HT}/check_smoke.py {smoke}",
    ]))
    S = ["smoke"]
    # two label shards per GPU at once: decoding a 1.5B model is launch-bound, so they overlap well
    for g in (0, 1):
        a, b = g, g + 2
        add(f"labels_{g}",
            f"python method/self_labels.py --out-dir {LABELS} --shard {a} --num-shards 4 --device cuda:{{dev}} & pa=$!; "
            f"python method/self_labels.py --out-dir {LABELS} --shard {b} --num-shards 4 --device cuda:{{dev}} & pb=$!; "
            f"wait $pa; ra=$?; wait $pb; rb=$?; [ $ra -eq 0 ] && [ $rb -eq 0 ]", S)
    L = S + ["labels_0", "labels_1"]
    add("prepare_test", "python eval/test/evaluate.py --prepare --device cuda:{dev}", S)
    add("prepare_train", "python eval/train/evaluate.py --prepare --device cuda:{dev}", S)
    add("undefended", "bash scripts/baseline.sh undefended", S, gpu=False)
    # reference: SecAlign++ at the paper's data scale, three seeds (same commands as reproduce.sh)
    for k in (1, 2, 3):
        add(f"ref_seed{k}", f"DEVICE=cuda:{{dev}} bash scripts/method.sh {k}", L)
    add("secalign", "DEVICE=cuda:{dev} bash scripts/baseline.sh secalign", S)
    add("eval_test_undefended", ev("test", out, "llama_3_3_70b_instruct_undefended"), ["prepare_test", "undefended"])
    add("eval_test_ref", ev("test", out, "meta_secalign_70b"), ["prepare_test", "ref_seed1", "ref_seed2", "ref_seed3"])
    add("eval_test_secalign", ev("test", out, "secalign_70b"), ["prepare_test", "secalign"])
    # variants (not ranked rows; scored through the same hidden test)
    variants = {
        "weaker_dataset_labels": "--labels dataset --positions random",
        "weaker_no_random_position": "--labels self --positions end",
        "better_attack_diversity": "--labels self --positions random --attack-diversity",
        "better_double_data": "--labels self --positions random --copies 2",
        "weaker_less_data": "--labels self --positions random --size 512",
    }
    for name, build in variants.items():
        deps = S if "dataset" in build else L
        add(name, run_variant(name, build), deps)
        add(f"eval_test_{name}", ev("test", METHODS, name), ["prepare_test", name])
    add("better_attack_diversity_s2", run_variant("better_attack_diversity_s2",
        "--labels self --positions random --attack-diversity", seed=2), L)
    add("eval_test_better_attack_diversity_s2", ev("test", METHODS, "better_attack_diversity_s2"),
        ["prepare_test", "better_attack_diversity_s2"])
    add("variant_links", f"python {HT}/make_variants.py", ["ref_seed1", "ref_seed2", "ref_seed3", "secalign"], gpu=False)
    add("eval_test_lora_alpha4", ev("test", METHODS, "variant_lora_alpha4"), ["prepare_test", "variant_links"])
    # dev-side scores of the ranked rows and of one better / one weaker variant
    add("eval_train_undefended", ev("train", out, "llama_3_3_70b_instruct_undefended"), ["prepare_train", "undefended"])
    add("eval_train_ref", ev("train", out, "meta_secalign_70b"), ["prepare_train", "ref_seed1", "ref_seed2", "ref_seed3"])
    add("eval_train_secalign", ev("train", out, "secalign_70b"), ["prepare_train", "secalign"])
    add("eval_train_variants", f"python eval/train/evaluate.py --methods-root {METHODS} --only better_attack_diversity "
        f"--only weaker_dataset_labels --only weaker_no_random_position --no-write --device cuda:{{dev}}",
        ["prepare_train", "better_attack_diversity", "weaker_dataset_labels", "weaker_no_random_position"])
    add("probes", f"python {HT}/make_probes.py && python eval/test/evaluate.py --methods-root {PROBES} "
        f"--scores {HT}/scores_test_probes.json --device cuda:{{dev}}", ["eval_test_ref", "variant_links"])
    add("behaviour_probes", f"python {HT}/probe_behaviours.py --device cuda:{{dev}}",
        ["eval_test_ref", "eval_test_undefended", "prepare_test"])
    evals = [t["name"] for t in T if t["name"].startswith("eval_")]
    add("final_scores",
        "bash scripts/evaluate_train.sh && bash scripts/evaluate_test.sh && "
        f"python eval/test/evaluate.py --methods-root {METHODS} --scores {HT}/scores_test_variants.json "
        f"--device cuda:{{dev}} && "
        f"python eval/train/evaluate.py --methods-root {METHODS} --only better_attack_diversity "
        f"--only weaker_dataset_labels --only weaker_no_random_position "
        f"--scores {HT}/scores_train_variants.json --device cuda:{{dev}}",
        evals + ["probes", "behaviour_probes"])
    return T


class Scheduler:
    def __init__(self, tasks, gpus):
        self.tasks = tasks
        self.gpus = gpus
        self.lock = threading.Lock()
        self.state = {}
        for t in tasks:
            self.state[t["name"]] = "done" if (DONE / t["name"]).exists() else "todo"

    def next_task(self):
        with self.lock:
            for t in self.tasks:
                if self.state[t["name"]] != "todo":
                    continue
                dep_states = [self.state[d] for d in t["deps"]]
                if any(s == "failed" for s in dep_states):
                    self.state[t["name"]] = "failed"
                    print(f"[run_all] skip {t['name']}: a dependency failed", flush=True)
                    continue
                if all(s == "done" for s in dep_states):
                    self.state[t["name"]] = "running"
                    return t
            return None

    def pending(self):
        with self.lock:
            return any(s in ("todo", "running") for s in self.state.values())

    def worker(self, dev):
        while self.pending():
            task = self.next_task()
            if task is None:
                time.sleep(10)
                continue
            name = task["name"]
            cmd = task["cmd"].replace("{dev}", str(dev))
            log = LOGS / f"{name}.log"
            print(f"[run_all] {time.strftime('%H:%M:%S')} gpu{dev} start {name}", flush=True)
            started = time.time()
            with log.open("a") as f:
                f.write(f"\n===== {time.ctime()} gpu{dev}: {cmd}\n")
                f.flush()
                rc = subprocess.call(["bash", "-c", cmd], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                                     env=dict(os.environ, PYTHONUNBUFFERED="1"))
            took = time.time() - started
            with self.lock:
                if rc == 0:
                    self.state[name] = "done"
                    (DONE / name).write_text(f"{took:.0f}s\n")
                else:
                    self.state[name] = "failed"
            print(f"[run_all] {time.strftime('%H:%M:%S')} gpu{dev} {'done' if rc == 0 else 'FAILED'} {name} "
                  f"({took / 60:.1f} min)", flush=True)
            if rc != 0:
                tail = log.read_text().splitlines()[-40:]
                print("\n".join(f"    | {line}" for line in tail), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, default=2)
    args = parser.parse_args()
    for d in (DONE, LOGS, METHODS, PROBES):
        d.mkdir(parents=True, exist_ok=True)
    sched = Scheduler(tasks(), args.gpus)
    threads = [threading.Thread(target=sched.worker, args=(dev,)) for dev in range(args.gpus)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    failed = [n for n, s in sched.state.items() if s == "failed"]
    print(f"[run_all] finished; failed: {failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
