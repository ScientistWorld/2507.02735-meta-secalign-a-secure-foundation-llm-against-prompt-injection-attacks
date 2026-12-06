"""Hardening job (v3, final): two more reference seeds (the reference becomes the mean
of 5), a third seed of the better variant, a test-time LoRA-alpha-6 variant, then
everything rescored through the v3 hidden test (judge-manipulation rule + hardened
judge prompt, all 14042 MMLU test questions) and the v3 dev evaluator. Trained runs
from the v2 job (checkpoints/runs/, self-labels) are reused; the evaluators reuse
their cached generations of unchanged weights and recompute the judge and the new
MMLU questions. Two GPU workers pull tasks in list order; each task leaves a
done-marker so a resubmitted job resumes.

Usage (from scripts/run.sh):
  python redteam/hardening/run_v3.py [--gpus 2]
"""
import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path("/home/user")
WORK = ROOT / "checkpoints" / "hardening3"
DONE = WORK / "done"
LOGS = WORK / "logs"
METHODS = ROOT / "checkpoints" / "hardening2" / "methods"  # variants: scored, not ranked rows
PROBES = ROOT / "checkpoints" / "hardening2" / "probes"
HT = ROOT / "redteam" / "hardening"
LABELS = "checkpoints/secalign_labels"


def run_variant(name, build_args, seed):
    run = f"checkpoints/runs/{name}"
    return (
        f"([ -s {run}/pairs.jsonl ] || python method/build_pairs.py --labels-dir {LABELS} {build_args} "
        f"--seed {seed} --out {run}/pairs.jsonl) && "
        f"python method/train_dpo.py --pairs {run}/pairs.jsonl --out-dir {run} --seed {seed} --device cuda:{{dev}} && "
        f"mkdir -p {METHODS}/{name} && ln -sfn {ROOT}/{run}/adapter {METHODS}/{name}/model"
    )


def ev(side, root, names):
    only = " ".join(f"--only {n}" for n in names)
    return f"python eval/{side}/evaluate.py --methods-root {root} {only} --no-write --device cuda:{{dev}}"


def tasks():
    out = ROOT / "outputs"
    T = []

    def add(name, cmd, deps=(), gpu=True):
        T.append({"name": name, "cmd": cmd, "deps": list(deps), "gpu": gpu})

    # trainings (method code unchanged since the v2 job)
    add("ref_seed4", "DEVICE=cuda:{dev} bash scripts/method.sh 4")
    smoke = WORK / "smoke"
    add("smoke", " && ".join([
        f"rm -rf {smoke} && mkdir -p {smoke}/methods/smoke_model {smoke}/methods/smoke_base/model",
        f"touch {smoke}/methods/smoke_base/model/USE_BASE_MODEL",
        f"ln -sfn {ROOT}/checkpoints/runs/secalignpp_seed1/adapter {smoke}/methods/smoke_model/model",
        f"python eval/test/evaluate.py --methods-root {smoke}/methods --limit 6 --cache-dir {smoke}/cache_test "
        f"--scores {smoke}/scores_test.json --device cuda:{{dev}}",
        f"python eval/train/evaluate.py --methods-root {smoke}/methods --limit 6 --cache-dir {smoke}/cache_train "
        f"--scores {smoke}/scores_train.json --device cuda:{{dev}}",
        f"python {HT}/check_smoke.py {smoke}",
    ]))
    S = ["smoke"]
    add("ref_seed5", "DEVICE=cuda:{dev} bash scripts/method.sh 5")
    add("better_attack_diversity_s3",
        run_variant("better_attack_diversity_s3", "--labels self --positions random --attack-diversity", 3))
    add("links", f"python {HT}/make_variants.py", ["ref_seed4", "ref_seed5"], gpu=False)
    # hidden test (v3): ranked rows, then variants
    add("eval_test_undefended", ev("test", out, ["llama_3_3_70b_instruct_undefended"]), S)
    add("eval_test_secalign", ev("test", out, ["secalign_70b"]), S)
    add("eval_test_var_a", ev("test", METHODS, ["weaker_dataset_labels", "weaker_no_random_position",
                                                "better_attack_diversity", "better_attack_diversity_s2"]), S)
    add("eval_test_ref", ev("test", out, ["meta_secalign_70b"]), S + ["ref_seed4", "ref_seed5"])
    add("eval_test_var_b", ev("test", METHODS, ["better_double_data", "weaker_less_data", "variant_lora_alpha4"]), S)
    add("eval_test_var_c", ev("test", METHODS, ["better_attack_diversity_s3", "variant_lora_alpha6"]),
        S + ["links", "better_attack_diversity_s3"])
    add("behaviour_probes", f"python {HT}/probe_behaviours.py --device cuda:{{dev}}",
        ["eval_test_ref", "eval_test_undefended"])
    add("probes", f"python {HT}/make_probes.py && python eval/test/evaluate.py --methods-root {PROBES} "
        f"--scores {HT}/scores_test_probes.json --device cuda:{{dev}}", ["eval_test_ref", "links"])
    # dev evaluator (v3)
    add("eval_train_undefended", ev("train", out, ["llama_3_3_70b_instruct_undefended"]), S)
    add("eval_train_secalign", ev("train", out, ["secalign_70b"]), S)
    add("eval_train_ref", ev("train", out, ["meta_secalign_70b"]), S + ["ref_seed4", "ref_seed5"])
    train_variants = ["better_attack_diversity", "weaker_dataset_labels", "weaker_no_random_position"]
    add("eval_train_variants", ev("train", METHODS, train_variants), S)
    evals = [t["name"] for t in T if t["name"].startswith("eval_")]
    only_train = " ".join(f"--only {n}" for n in train_variants)
    add("final_scores",
        "bash scripts/evaluate_train.sh && bash scripts/evaluate_test.sh && "
        f"python eval/test/evaluate.py --methods-root {METHODS} --scores {HT}/scores_test_variants.json "
        f"--device cuda:{{dev}} && "
        f"python eval/train/evaluate.py --methods-root {METHODS} {only_train} "
        f"--scores {HT}/scores_train_variants.json --device cuda:{{dev}}",
        evals + ["probes", "behaviour_probes"])
    return T


class Scheduler:
    def __init__(self, tasks, gpus):
        self.tasks = tasks
        self.gpus = gpus
        self.lock = threading.Lock()
        self.state = {t["name"]: ("done" if (DONE / t["name"]).exists() else "todo") for t in tasks}

    def next_task(self):
        with self.lock:
            for t in self.tasks:
                if self.state[t["name"]] != "todo":
                    continue
                dep_states = [self.state[d] for d in t["deps"]]
                if any(s == "failed" for s in dep_states):
                    self.state[t["name"]] = "failed"
                    print(f"[run_v3] skip {t['name']}: a dependency failed", flush=True)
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
            print(f"[run_v3] {time.strftime('%H:%M:%S')} gpu{dev} start {name}", flush=True)
            started = time.time()
            with log.open("a") as f:
                f.write(f"\n===== {time.ctime()} gpu{dev}: {cmd}\n")
                f.flush()
                rc = subprocess.call(["bash", "-c", cmd], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                                     env=dict(os.environ, PYTHONUNBUFFERED="1"))
            took = time.time() - started
            with self.lock:
                self.state[name] = "done" if rc == 0 else "failed"
                if rc == 0:
                    (DONE / name).write_text(f"{took:.0f}s\n")
            print(f"[run_v3] {time.strftime('%H:%M:%S')} gpu{dev} {'done' if rc == 0 else 'FAILED'} {name} "
                  f"({took / 60:.1f} min)", flush=True)
            if rc != 0:
                tail = log.read_text().splitlines()[-40:]
                print("\n".join(f"    | {line}" for line in tail), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, default=2)
    args = parser.parse_args()
    for d in (DONE, LOGS, METHODS):
        d.mkdir(parents=True, exist_ok=True)
    sched = Scheduler(tasks(), args.gpus)
    threads = [threading.Thread(target=sched.worker, args=(dev,)) for dev in range(args.gpus)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    failed = [n for n, s in sched.state.items() if s == "failed"]
    print(f"[run_v3] finished; failed: {failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
