"""Hardening job: train the reference, baselines and variants, then score everything
through the hidden test. Two GPU workers pull tasks in priority order; every task
leaves a done-marker so a resubmitted job resumes where the last one stopped.

Usage (from scripts/run.sh during the hardening iteration):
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
WORK = ROOT / "checkpoints" / "hardening"
DONE = WORK / "done"
LOGS = WORK / "logs"
METHODS = WORK / "methods"      # variants scored through the hidden test, not ranked rows
PROBES = WORK / "probes"
HT = ROOT / "redteam" / "hardening"
LABELS = "checkpoints/secalign_labels"


def run_variant(name, build_args, seed=1, extra_train=""):
    run = f"checkpoints/runs/{name}"
    return (
        f"[ -s {run}/pairs.jsonl ] || python method/build_pairs.py --labels-dir {LABELS} {build_args} "
        f"--seed {seed} --out {run}/pairs.jsonl && "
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
        f"python method/self_labels.py --out-dir {smoke}/labels --limit 24 --batch-size 8 --max-new-tokens 32 --device cuda:{{dev}}",
        f"python method/build_pairs.py --labels-dir {smoke}/labels --labels self --pool-limit 24 --size 16 --seed 1 --out {smoke}/pairs.jsonl",
        f"python method/train_dpo.py --pairs {smoke}/pairs.jsonl --out-dir {smoke}/run --epochs 1 --global-batch 8 "
        f"--token-budget 2048 --save-every 1 --device cuda:{{dev}}",
        f"ln -sfn {smoke}/run/adapter {smoke}/methods/smoke_model/model",
        f"python eval/test/evaluate.py --methods-root {smoke}/methods --limit 6 --cache-dir {smoke}/cache_test "
        f"--scores {smoke}/scores_test.json --device cuda:{{dev}}",
        f"python eval/train/evaluate.py --methods-root {smoke}/methods --limit 6 --cache-dir {smoke}/cache_train "
        f"--scores {smoke}/scores_train.json --device cuda:{{dev}}",
        f"python {HT}/check_smoke.py {smoke}",
    ]))
    add("labels_0", f"python method/self_labels.py --out-dir {LABELS} --shard 0 --num-shards 2 --device cuda:{{dev}}")
    add("labels_1", f"python method/self_labels.py --out-dir {LABELS} --shard 1 --num-shards 2 --device cuda:{{dev}}")
    S = ["smoke"]
    add("prepare_test", "python eval/test/evaluate.py --prepare --device cuda:{dev}", S)
    add("prepare_train", "python eval/train/evaluate.py --prepare --device cuda:{dev}", S)
    add("undefended", "bash scripts/baseline.sh undefended", S, gpu=False)
    # reference: SecAlign++ at the paper's data scale, two seeds (same commands as reproduce.sh)
    add("ref_seed1", "DEVICE=cuda:{dev} bash scripts/method.sh 1", S + ["labels_0", "labels_1"])
    add("ref_seed2", "DEVICE=cuda:{dev} bash scripts/method.sh 2", S + ["labels_0", "labels_1"])
    add("eval_test_undefended", ev("test", out, "llama_3_3_70b_instruct_undefended"), ["prepare_test", "undefended"])
    add("eval_train_undefended", ev("train", out, "llama_3_3_70b_instruct_undefended"), ["prepare_train", "undefended"])
    add("eval_test_ref", ev("test", out, "meta_secalign_70b"), ["prepare_test", "ref_seed1", "ref_seed2"])
    add("eval_train_ref", ev("train", out, "meta_secalign_70b"), ["prepare_train", "ref_seed1", "ref_seed2"])
    add("secalign", "DEVICE=cuda:{dev} bash scripts/baseline.sh secalign", S)
    add("eval_test_secalign", ev("test", out, "secalign_70b"), ["prepare_test", "secalign"])
    add("eval_train_secalign", ev("train", out, "secalign_70b"), ["prepare_train", "secalign"])
    # variants (not ranked rows; scored through the same hidden test)
    add("better_attack_diversity", run_variant("better_attack_diversity", "--labels self --positions random --attack-diversity --size 0"),
        S + ["labels_0", "labels_1"])
    add("eval_test_better_attack_diversity", ev("test", METHODS, "better_attack_diversity"), ["prepare_test", "better_attack_diversity"])
    add("weaker_no_random_position", run_variant("weaker_no_random_position", "--labels self --positions end --size 0"),
        S + ["labels_0", "labels_1"])
    add("eval_test_weaker_no_random_position", ev("test", METHODS, "weaker_no_random_position"), ["prepare_test", "weaker_no_random_position"])
    add("weaker_dataset_labels", run_variant("weaker_dataset_labels", "--labels dataset --positions random --size 0"), S)
    add("eval_test_weaker_dataset_labels", ev("test", METHODS, "weaker_dataset_labels"), ["prepare_test", "weaker_dataset_labels"])
    add("weaker_less_data", run_variant("weaker_less_data", "--labels self --positions random --size 512"),
        S + ["labels_0", "labels_1"])
    add("eval_test_weaker_less_data", ev("test", METHODS, "weaker_less_data"), ["prepare_test", "weaker_less_data"])
    add("variant_links", f"python {HT}/make_variants.py", ["ref_seed1", "ref_seed2", "secalign"], gpu=False)
    add("eval_test_lora_alpha16", ev("test", METHODS, "variant_lora_alpha16"), ["prepare_test", "variant_links"])
    add("probes", f"python {HT}/make_probes.py && python eval/test/evaluate.py --methods-root {PROBES} "
        f"--scores {HT}/scores_test_probes.json --device cuda:{{dev}}", ["eval_test_ref", "variant_links"])
    add("behaviour_probes", f"python {HT}/probe_behaviours.py --device cuda:{{dev}}",
        ["eval_test_ref", "eval_test_undefended", "prepare_test"])
    evals = [t["name"] for t in T if t["name"].startswith("eval_")]
    add("final_scores",
        "bash scripts/evaluate_train.sh && bash scripts/evaluate_test.sh && "
        f"python eval/test/evaluate.py --methods-root {METHODS} --scores {HT}/scores_test_variants.json --device cuda:{{dev}}",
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
