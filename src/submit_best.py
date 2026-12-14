"""Pick the best GRPO run and submit its test predictions to Kaggle (stdlib only; runs on the CPU node).

Ranking: stability (mean val accuracy over the second half of the run's validation curve; with hundreds of
runs the single best checkpoint's val score is partly luck) -> val accuracy -> hard accuracy -> agreement with the majority vote of the top-10 runs (selection tie-breaker only; the
submitted file is a single run's own greedy predictions).
Runs whose predictions are identical to an already-submitted file are skipped.

  python3 src/submit_best.py [--dry_run]
"""
import argparse
import collections
import csv
import glob
import json
import os
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMP = "nyu-dl-f26-project-2"
KAGGLE = os.environ.get("KAGGLE_CLI", "kaggle")  # path to the kaggle CLI
SUBMITTED = os.path.join(ROOT, "submissions", "submitted.txt")


def read_preds(path):
    with open(path) as f:
        return {r["id"]: r["answer"] for r in csv.DictReader(f)}


def stability(run_dir):
    p = os.path.join(run_dir, "val_curve.jsonl")
    if not os.path.exists(p):
        return 0.0
    accs = [json.loads(l)["acc"] for l in open(p) if l.strip()]
    accs = accs[1:] or accs  # drop step 0
    half = accs[len(accs) // 2:]
    return sum(half) / len(half) if half else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    runs = []
    for p in glob.glob(os.path.join(ROOT, "runs", "*", "result.json")):
        r = json.load(open(p))
        d = os.path.dirname(p)
        sub = os.path.join(d, "eval", "submission.csv")
        if r.get("kind") != "grpo" or not os.path.exists(sub) or r.get("trainable_params", 0) > 1_000_000:
            continue
        runs.append(dict(name=r["name"], val=r["val_acc"], hard=r["val"]["acc_hard"], stab=stability(d),
                         params=r["trainable_params"], sub=sub, preds=read_preds(sub)))
    runs.sort(key=lambda x: (-x["val"], -x["hard"], -x["stab"]))
    votes = collections.defaultdict(collections.Counter)
    for r in runs[:10]:
        for k, v in r["preds"].items():
            votes[k][v] += 1
    maj = {k: c.most_common(1)[0][0] for k, c in votes.items()}
    for r in runs:
        r["agree"] = sum(r["preds"][k] == v for k, v in maj.items()) / len(maj)
    # stability first: with hundreds of runs, the single best checkpoint's val score is partly luck
    runs.sort(key=lambda x: (-round(x["stab"], 3), -x["val"], -x["hard"], -x["agree"]))

    done = [l.strip() for l in open(SUBMITTED)] if os.path.exists(SUBMITTED) else []
    done_preds = [read_preds(os.path.join(ROOT, "runs", n, "eval", "submission.csv")) for n in done
                  if os.path.exists(os.path.join(ROOT, "runs", n, "eval", "submission.csv"))]
    print(f"{'name':32s} {'params':>8s} {'val':>6s} {'hard':>5s} {'stab':>6s} {'agree':>6s}")
    for r in runs[:12]:
        print(f"{r['name']:32s} {r['params']:8d} {r['val']:.4f} {r['hard']:.2f} {r['stab']:.4f} {r['agree']:.4f}")
    pick = next((r for r in runs if r["name"] not in done and r["preds"] not in done_preds), None)
    if pick is None:
        print("nothing new to submit")
        return
    msg = (f"{pick['name']}: val {pick['val']:.4f} hard {pick['hard']:.2f} stab {pick['stab']:.4f} "
           f"params {pick['params']:,} (auto-selected)")
    print("PICK", msg, pick["sub"])
    if a.dry_run:
        return
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = open(os.path.expanduser("~/.kaggle/kaggle.json")).read().strip().replace(" ", "")
    out = subprocess.run([KAGGLE, "competitions", "submit", COMP, "-f", pick["sub"], "-m", msg],
                         env=env, capture_output=True, text=True)
    print(out.stdout[-500:], out.stderr[-500:])
    if out.returncode == 0 and "Success" in out.stdout:
        with open(SUBMITTED, "a") as f:
            f.write(pick["name"] + "\n")
        for _ in range(20):
            time.sleep(15)
            s = subprocess.run([KAGGLE, "competitions", "submissions", COMP], env=env, capture_output=True,
                               text=True).stdout
            line = s.splitlines()[2] if len(s.splitlines()) > 2 else ""
            if "COMPLETE" in line.upper():
                print("LATEST:", line)
                break


if __name__ == "__main__":
    main()
