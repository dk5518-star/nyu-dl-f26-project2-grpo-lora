"""Wave 3: few-shot prompt (handout example questions, two-digit products split into tens/ones).

  python3 src/make_wave3.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_wave2 import HARDW, Q, ROOT, grpo, sft  # noqa: E402


def main():
    p = "fewshot"
    E = [dict(kind="eval", name=f"base_{p}", prompt=p, priority=1, est_minutes=5),
         grpo(f"w3_{p}", prompt=p, priority=14),
         grpo(f"w3_{p}_ep4_hardw", prompt=p, epochs=4, difficulty_weights=HARDW, priority=14),
         sft(f"sft_{p}_k32", p),
         sft(f"sft_{p}_k64_keep8", p, K=64, keep=8)]
    for s in [f"sft_{p}_k32", f"sft_{p}_k64_keep8"]:
        for lr in [2e-5, 5e-5]:
            E.append(grpo(f"w3_{s}_grpo_lr{lr:g}", prompt=p, init_adapter=f"runs/{s}/best_adapter", after=[s],
                          lr=lr, epochs=3, priority=13))
    E.append(grpo(f"w3_sft_{p}_k32_grpo_hardw", prompt=p, init_adapter=f"runs/sft_{p}_k32/best_adapter",
                  after=[f"sft_{p}_k32"], lr=2e-5, epochs=4, difficulty_weights=HARDW, priority=13))
    for c in E:
        if any(os.path.exists(os.path.join(ROOT, "exp", d, c["name"] + ".json")) for d in
               ["queue", "running", "done", "failed"]):
            continue
        json.dump(c, open(os.path.join(Q, c["name"] + ".json"), "w"), indent=2)
        print(c["name"], c.get("est_minutes"))


if __name__ == "__main__":
    main()
