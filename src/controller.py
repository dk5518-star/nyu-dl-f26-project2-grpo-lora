"""Autonomous experiment controller (stdlib only; runs every ~20 min via scripts/controller.sbatch).

Each tick:
  1. requeue experiments whose worker died (stale heartbeat); fail ones whose dependencies failed
  2. rebuild leaderboard.csv / STATUS.md from runs/*/result.json; copy the best-val run's test
     predictions to submissions/best_submission.csv (plus top-5 copies)
  3. if the queue is nearly empty, generate new GRPO experiments by mutating the top configs
  4. keep worker jobs alive (mix of 1-GPU RTX jobs and multi-GPU H100/H200 jobs)
Create exp/STOP to stop generating/working; exp/NO_AUTO to stop auto-generation only.
"""
import csv
import glob
import json
import os
import random
import shutil
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "exp")
RUNS = os.path.join(ROOT, "runs")
MAX_AUTO = 5000           # cap on auto-generated experiments
MIN_QUEUE = 40            # generate when fewer than this are waiting (~32 worker slots)
MAX_WORKER_JOBS = 8
# (gpus, workers-per-gpu, hours). 1 GPU -> RTX PRO 6000 pool; >=2 GPUs -> H100/H200.
WORKER_TYPES = [(1, 2, 12), (2, 2, 12), (1, 2, 12), (4, 2, 12)]

LORA_PRESETS = {
    "qv8": dict(lora_targets=["q_proj", "v_proj"], lora_r=8, rank_pattern=None),            # 540,672
    "qv14": dict(lora_targets=["q_proj", "v_proj"], lora_r=14, rank_pattern=None),          # 946,176
    "qkvo7": dict(lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"], lora_r=7, rank_pattern=None),
    "all1": dict(lora_targets=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                 lora_r=1, rank_pattern=None),                                               # 549,888
    "mlp2": dict(lora_targets=["gate_proj", "up_proj", "down_proj"], lora_r=2, rank_pattern=None),  # 829,440
    "attn4mlp1": dict(lora_targets=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                      lora_r=1, rank_pattern={"q_proj": 4, "k_proj": 4, "v_proj": 4, "o_proj": 4}),  # 955,392
    "all1qv7": dict(lora_targets=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                    lora_r=1, rank_pattern={"q_proj": 7, "v_proj": 7}),                       # 955,392
}
# near-cap (~0.83-0.96M) presets are sampled 4x as often as the 0.55M ones
LORA_CHOICES = ["qv8", "all1"] + 4 * ["qv14", "qkvo7", "mlp2", "attn4mlp1", "all1qv7"]

SPACE = {  # noqa
    "lr": [5e-6, 1e-5, 2e-5, 3e-5, 5e-5, 1e-4, 2e-4],
    "num_generations": [4, 8, 12, 16],
    "prompts_per_step": [8, 16, 32],
    "temperature": [0.7, 0.9, 1.0, 1.1, 1.2],
    "beta": [0.0, 0.0, 0.005, 0.02, 0.04],
    "loss_type": ["dapo", "dr_grpo", "grpo"],
    "scale_rewards": ["group", "batch", "none"],
    "epochs": [1, 2, 3, 4, 6, 8],
    "num_iterations": [1, 2],
    "epsilon_high": [None, 0.28],
    "curriculum": ["none", "easy_to_hard", "hard_only", "mixed_then_hard"],
    "drop_solved": [0.0, 0.5, 0.8],
    "lora": LORA_CHOICES,
    "alpha_mult": [1, 2, 4],
    "reward.partial": [0.0, 0.2, 0.4],
    "reward.fmt": [0.0, 0.1, 0.2],
    "reward.len_penalty": [0.0, 0.1],
    "mask_truncated": [False, True],
}


def est_minutes(cfg):
    """Rough wall-clock estimate (minutes) used by workers to avoid starting runs they cannot finish."""
    # measured: ~2 s/step for 16x8 short completions on an RTX PRO 6000; long completions ~3x that
    sec_per_step = 2.0 + 0.04 * cfg.get("prompts_per_step", 16) * cfg.get("num_generations", 8) \
        * cfg.get("num_iterations", 1) * cfg.get("max_completion_length", 128) / 128
    frac = 2 / 3 if cfg.get("curriculum") == "hard_only" else 1.0
    steps = cfg.get("max_steps") or 1800 * frac * cfg.get("epochs", 1) / cfg.get("prompts_per_step", 16)
    n_evals = steps / cfg.get("eval_every", 25)
    return int(steps * sec_per_step / 60 * 1.6 + n_evals * 0.5 + 8)   # 1.6: 2 workers share a GPU


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


def load_results():
    out = []
    for p in glob.glob(os.path.join(RUNS, "*", "result.json")):
        try:
            out.append(json.load(open(p)))
        except Exception:
            pass
    return out


def requeue_stale():
    now = time.time()
    for p in glob.glob(os.path.join(EXP, "running", "*.json")):
        name = os.path.basename(p)[:-5]
        hb = os.path.join(EXP, "running", name + ".hb")
        last = os.path.getmtime(hb) if os.path.exists(hb) else os.path.getmtime(p)
        if now - last > 10 * 60:
            cfg = json.load(open(p))
            cfg["attempts"] = cfg.get("attempts", 0) + 1
            dest = "queue" if cfg["attempts"] <= 2 else "failed"
            json.dump(cfg, open(os.path.join(EXP, dest, name + ".json"), "w"), indent=2)
            os.remove(p)
            if os.path.exists(hb):
                os.remove(hb)
            print(f"stale {name} -> {dest}")
    failed = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(EXP, "failed", "*.json"))}
    for p in glob.glob(os.path.join(EXP, "queue", "*.json")):
        cfg = json.load(open(p))
        if any(d in failed for d in cfg.get("after", [])):
            shutil.move(p, os.path.join(EXP, "failed", os.path.basename(p)))
            print(f"dependency failed -> {os.path.basename(p)}")


def leaderboard(results):
    rows = []
    for r in results:
        c = r.get("config", {})
        v = r.get("val", {})
        rows.append({
            "name": r["name"], "kind": r.get("kind"), "val_acc": round(v.get("acc", 0), 4),
            "easy": round(v.get("acc_easy", 0), 3), "medium": round(v.get("acc_medium", 0), 3),
            "hard": round(v.get("acc_hard", 0), 3), "strict": round(v.get("strict_rate", 0), 3),
            "params": r.get("trainable_params"), "best_step": r.get("best_step"),
            "minutes": round(r.get("train_minutes", 0) or 0, 1), "gpu": r.get("gpu", ""),
            "prompt": c.get("prompt"), "lora": c.get("lora_preset", f"{c.get('lora_targets')}r{c.get('lora_r')}"),
            "lr": c.get("lr"), "G": c.get("num_generations"), "pps": c.get("prompts_per_step"),
            "temp": c.get("temperature"), "beta": c.get("beta"), "loss": c.get("loss_type"),
            "epochs": c.get("epochs"), "curr": c.get("curriculum"), "init": c.get("init_adapter"),
            "has_sub": os.path.exists(os.path.join(RUNS, r["name"], "eval", "submission.csv")),
        })
    rows.sort(key=lambda x: -x["val_acc"])
    if rows:
        with open(os.path.join(ROOT, "leaderboard.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    subs = [r for r in rows if r["has_sub"]]
    os.makedirs(os.path.join(ROOT, "submissions"), exist_ok=True)
    for old in glob.glob(os.path.join(ROOT, "submissions", "top*_*.csv")):
        os.remove(old)
    for i, r in enumerate(subs[:5]):
        src = os.path.join(RUNS, r["name"], "eval", "submission.csv")
        shutil.copy(src, os.path.join(ROOT, "submissions", f"top{i + 1}_{r['name']}_val{r['val_acc']:.4f}.csv"))
        if i == 0:
            shutil.copy(src, os.path.join(ROOT, "submissions", "best_submission.csv"))
    n = {d: len(glob.glob(os.path.join(EXP, d, "*.json"))) for d in ["queue", "running", "done", "failed"]}
    jobs = sh('squeue -u $USER -n c2-worker -o "%i %T %b %N %M %l"')
    with open(os.path.join(ROOT, "STATUS.md"), "w") as f:
        f.write(f"# Status ({time.ctime()})\n\nqueue={n['queue']} running={n['running']} done={n['done']} "
                f"failed={n['failed']}\n\nworker jobs:\n```\n{jobs}```\n\n")
        f.write("| rank | name | kind | val | easy | med | hard | params | gpu | min |\n|---|---|---|---|---|---|---|---|---|---|\n")
        for i, r in enumerate(rows[:30]):
            f.write(f"| {i + 1} | {r['name']} | {r['kind']} | {r['val_acc']:.4f} | {r['easy']} | {r['medium']} | "
                    f"{r['hard']} | {r['params']} | {r['gpu']} | {r['minutes']} |\n")
        if subs:
            f.write(f"\nBest submission: submissions/best_submission.csv <- {subs[0]['name']} "
                    f"(val {subs[0]['val_acc']:.4f})\n")
    return rows


def all_names():
    names = set()
    for d in ["queue", "running", "done", "failed"]:
        names |= {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(EXP, d, "*.json"))}
    return names


def signature(cfg):
    skip = {"name", "priority", "attempts", "est_minutes", "parent", "mutation", "after"}
    return json.dumps({k: v for k, v in sorted(cfg.items()) if k not in skip}, sort_keys=True)


def mutate(parent, rng):
    cfg = {k: v for k, v in parent.items() if k not in ("name", "attempts", "parent", "mutation", "after")}
    cfg["reward"] = dict(cfg.get("reward", {}))
    keys = [k for k in SPACE if not (cfg.get("init_adapter") and k in ("lora", "alpha_mult"))]
    muts = rng.sample(keys, rng.choice([1, 1, 2, 2, 3]))
    desc = []
    for k in muts:
        v = rng.choice(SPACE[k])
        if k == "lora" or k == "alpha_mult":
            preset = v if k == "lora" else cfg.get("lora_preset", "qv8")
            mult = v if k == "alpha_mult" else cfg.get("alpha_mult", 2)
            cfg.update(LORA_PRESETS[preset])
            cfg["lora_preset"], cfg["alpha_mult"] = preset, mult
            cfg["lora_alpha"] = cfg["lora_r"] * mult
            cfg["alpha_pattern"] = ({m: r * mult for m, r in cfg["rank_pattern"].items()}
                                    if cfg.get("rank_pattern") else None)
        elif k.startswith("reward."):
            cfg["reward"][k.split(".")[1]] = v
        else:
            cfg[k] = v
        desc.append(f"{k}={v}")
    return cfg, ",".join(desc)


def generate(results, rng):
    if os.path.exists(os.path.join(EXP, "NO_AUTO")):
        return
    n_queue = len(glob.glob(os.path.join(EXP, "queue", "*.json")))
    names = all_names()
    n_auto = len([n for n in names if n.startswith("auto")])
    if n_queue >= MIN_QUEUE or n_auto >= MAX_AUTO:
        return
    grpo = sorted([r for r in results if r.get("kind") == "grpo"], key=lambda r: -r["val_acc"])
    if len(grpo) < 3:
        return  # wait for the hand-designed first wave
    seen = {signature(json.load(open(p))) for d in ["queue", "running", "done", "failed"]
            for p in glob.glob(os.path.join(EXP, d, "*.json"))}
    top = grpo[:6]
    made = 0
    for _ in range(200):
        if made >= MIN_QUEUE * 2:
            break
        roll = rng.random()
        parent = top[min(int(rng.expovariate(0.7)), len(top) - 1)]
        pc = dict(parent["config"])
        if roll < 0.12:
            # seed replicate of the current best (noise estimate / robust selection)
            cfg, desc = dict(top[0]["config"]), "seed"
            cfg["seed"] = rng.randint(1, 10_000)
        elif roll < 0.24 and os.path.exists(os.path.join(RUNS, parent["name"], "best_adapter")):
            # continue training from a top adapter with a lower LR
            cfg, desc = dict(pc), "continue"
            cfg["init_adapter"] = os.path.join(RUNS, parent["name"], "best_adapter")
            cfg["lr"] = pc.get("lr", 2e-5) * rng.choice([0.25, 0.5, 1.0])
            cfg["epochs"] = rng.choice([1, 2])
            cfg["warmup_ratio"] = 0.0
            cfg["seed"] = rng.randint(1, 10_000)
        else:
            cfg, desc = mutate(pc, rng)
        cfg["max_steps"] = None
        sig = signature(cfg)
        if sig in seen:
            continue
        seen.add(sig)
        n_auto += 1
        name = f"auto{n_auto:03d}"
        while name in names:
            n_auto += 1
            name = f"auto{n_auto:03d}"
        names.add(name)
        cfg.update(name=name, kind="grpo", parent=parent["name"], mutation=desc, priority=60)
        cfg["est_minutes"] = est_minutes(cfg)
        json.dump(cfg, open(os.path.join(EXP, "queue", name + ".json"), "w"), indent=2)
        print(f"generated {name} from {parent['name']} ({parent['val_acc']:.4f}): {desc} "
              f"est={cfg['est_minutes']}m")
        made += 1


def manage_workers():
    if os.path.exists(os.path.join(EXP, "STOP")):
        return
    n_queue = len(glob.glob(os.path.join(EXP, "queue", "*.json")))
    if n_queue == 0:
        return
    jobs = sh("squeue -u $USER -n c2-worker -h -o '%i %T'").split("\n")
    jobs = [j for j in jobs if j.strip()]
    pending = [j for j in jobs if "PENDING" in j]
    state_f = os.path.join(EXP, ".worker_type_idx")
    idx = int(open(state_f).read()) if os.path.exists(state_f) else 0
    # allow at most 2 pending worker jobs at once so we do not flood the queue
    while len(jobs) < MAX_WORKER_JOBS and len(pending) < 2:
        g, wpg, hrs = WORKER_TYPES[idx % len(WORKER_TYPES)]
        out = sh(f"cd {ROOT} && WPG={wpg} sbatch --export=ALL --gres=gpu:{g} --cpus-per-task={4 * g * wpg} "
                 f"--mem={32 * g}G --time={hrs}:00:00 scripts/worker.sbatch")
        print(f"submitted worker gpus={g} wpg={wpg}: {out.strip()}")
        idx += 1
        jobs.append(out)
        pending.append(out)
    open(state_f, "w").write(str(idx))


def main():
    rng = random.Random(int(time.time()))
    for d in ["queue", "running", "done", "failed"]:
        os.makedirs(os.path.join(EXP, d), exist_ok=True)
    requeue_stale()
    results = load_results()
    leaderboard(results)
    generate(results, rng)
    manage_workers()
    print(open(os.path.join(ROOT, "STATUS.md")).read() if os.path.exists(os.path.join(ROOT, "STATUS.md")) else "")


if __name__ == "__main__":
    main()
