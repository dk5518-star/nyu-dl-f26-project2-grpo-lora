"""Experiment worker: claims configs from exp/queue and runs them on one GPU until the queue is drained.

Started by scripts/worker.sbatch (one or more workers per GPU). Stdlib only.

Queue protocol (all on the shared filesystem):
  exp/queue/<name>.json    pending; optional keys: kind (grpo|sft|eval), priority (low first), after [names]
  exp/running/<name>.json  claimed via atomic rename; <name>.hb heartbeat touched every 60 s
  exp/done/, exp/failed/   finished
"""
import json
import os
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "exp")
PY = sys.executable
SCRIPTS = {"grpo": "src/train_grpo.py", "sft": "src/sft.py"}


def deadline():
    end = os.environ.get("JOB_END_EPOCH")
    return float(end) if end else time.time() + 10 * 86400


def deps_ok(cfg):
    for d in cfg.get("after", []):
        if not os.path.exists(os.path.join(ROOT, "runs", d, "result.json")):
            return False
    return True


def claim(min_left_min):
    q = os.path.join(EXP, "queue")
    items = []
    for fn in os.listdir(q):
        if not fn.endswith(".json"):
            continue
        try:
            cfg = json.load(open(os.path.join(q, fn)))
        except Exception:
            continue
        items.append((cfg.get("priority", 50), fn, cfg))
    items.sort(key=lambda x: (x[0], x[1]))
    left = (deadline() - time.time()) / 60
    for _, fn, cfg in items:
        if not deps_ok(cfg):
            continue
        if cfg.get("est_minutes", 60) + 10 > left or left < min_left_min:
            continue
        try:
            os.rename(os.path.join(q, fn), os.path.join(EXP, "running", fn))
        except FileNotFoundError:
            continue  # someone else got it
        return fn, cfg
    return None, None


def heartbeat(path, stop):
    while not stop.is_set():
        with open(path, "w") as f:
            f.write(f"{os.environ.get('SLURM_JOB_ID')} gpu={os.environ.get('CUDA_VISIBLE_DEVICES')} "
                    f"{time.time()}\n")
        stop.wait(60)


def run_one(fn, cfg):
    name = fn[:-5]
    kind = cfg.get("kind", "grpo")
    run_cfg = os.path.join(EXP, "running", fn)
    log = os.path.join(ROOT, "logs", "exp", f"{name}.log")
    hb = os.path.join(EXP, "running", name + ".hb")
    stop = threading.Event()
    th = threading.Thread(target=heartbeat, args=(hb, stop), daemon=True)
    th.start()
    if kind == "eval":
        cmd = [PY, "src/evaluate.py", "--prompt", cfg.get("prompt", "steps"),
               "--out", os.path.join("runs", name)]
        if cfg.get("adapter"):
            cmd += ["--adapter", cfg["adapter"]]
    else:
        cmd = [PY, SCRIPTS[kind], "--config", run_cfg]
    t0 = time.time()
    timeout = max(60, deadline() - time.time() - 120)
    with open(log, "a") as lf:
        lf.write(f"=== {time.ctime()} job={os.environ.get('SLURM_JOB_ID')} host={os.uname().nodename} "
                 f"gpu={os.environ.get('CUDA_VISIBLE_DEVICES')} cmd={' '.join(cmd)}\n")
        lf.flush()
        try:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout)
        except subprocess.TimeoutExpired:
            rc = -999
    stop.set()
    th.join()
    if kind == "eval" and rc == 0:
        # wrap evaluate.py output into the common result.json format
        ev = json.load(open(os.path.join(ROOT, "runs", name, "eval.json")))
        res = {"name": name, "kind": "eval", "val": ev["val"], "val_acc": ev["val"]["acc"],
               "trainable_params": 0, "train_minutes": 0, "config": cfg}
        json.dump(res, open(os.path.join(ROOT, "runs", name, "result.json"), "w"), indent=2)
    ok = rc == 0 and os.path.exists(os.path.join(ROOT, "runs", name, "result.json"))
    if not ok and rc == -999 and cfg.get("attempts", 0) < 2:
        cfg["attempts"] = cfg.get("attempts", 0) + 1
        json.dump(cfg, open(run_cfg, "w"), indent=2)
        dest = "queue"  # ran out of job time: retry in a later job
    else:
        dest = "done" if ok else "failed"
    os.rename(run_cfg, os.path.join(EXP, dest, fn))
    if os.path.exists(hb):
        os.remove(hb)
    print(f"[worker] {name}: rc={rc} -> {dest} ({(time.time() - t0) / 60:.1f} min)", flush=True)


def main():
    for d in ["queue", "running", "done", "failed"]:
        os.makedirs(os.path.join(EXP, d), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "logs", "exp"), exist_ok=True)
    idle_since = None
    while True:
        if os.path.exists(os.path.join(EXP, "STOP")):
            break
        fn, cfg = claim(min_left_min=15)
        if fn is None:
            idle_since = idle_since or time.time()
            # wait for dependencies / new experiments from the controller, but not forever
            if time.time() - idle_since > 180 * 60 or (deadline() - time.time()) < 20 * 60:
                break
            time.sleep(60)
            continue
        idle_since = None
        run_one(fn, cfg)
    print("[worker] exiting", flush=True)


if __name__ == "__main__":
    main()
