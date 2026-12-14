"""Wave 5: the two 99.67%-val recipes (auto083: basic prompt, GRPO lr 2e-4 x 6 epochs; auto118: few-shot prompt,
SFT(RFT) -> GRPO lr 5e-5 -> GRPO lr 1.25e-5) re-run with near-1M-parameter LoRA layouts, plus seed repeats.

  python3 src/make_wave5.py
"""
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from controller import LORA_PRESETS, est_minutes  # noqa: E402
from make_wave2 import Q, ROOT, sft  # noqa: E402

BIG = ["mlp2", "attn4mlp1", "all1qv7", "qv14"]


def with_lora(c, lp, mult=2):
    c.update(LORA_PRESETS[lp])
    c["lora_preset"], c["alpha_mult"], c["lora_alpha"] = lp, mult, c["lora_r"] * mult
    c["alpha_pattern"] = {m: r * mult for m, r in c["rank_pattern"].items()} if c.get("rank_pattern") else None
    return c


def clean(c, name, prio, **kw):
    c = copy.deepcopy(c)
    for k in ["parent", "mutation", "attempts", "after"]:
        c.pop(k, None)
    c.update(kw)
    c.update(name=name, kind="grpo", priority=prio, max_steps=None)
    c["est_minutes"] = est_minutes(c)
    return c


def main():
    a083 = json.load(open(os.path.join(ROOT, "runs", "auto083", "config.json")))
    w3 = json.load(open(os.path.join(ROOT, "runs", "w3_sft_fewshot_k32_grpo_lr5e-05", "config.json")))
    a118 = json.load(open(os.path.join(ROOT, "runs", "auto118", "config.json")))
    E = []
    for s in [1, 2]:   # seed repeats of both winners (robustness of the selection)
        E.append(clean(a083, f"w5_a083_seed{s}", 8, seed=s))
    for lp in BIG:
        E.append(clean(with_lora(copy.deepcopy(a083), lp), f"w5_a083_{lp}", 8))
        for lr in [1e-4]:
            E.append(clean(with_lora(copy.deepcopy(a083), lp), f"w5_a083_{lp}_lr{lr:g}", 9, lr=lr))
        # few-shot chain at 1M: SFT -> GRPO (w3 recipe) -> GRPO (auto118 recipe)
        s = f"sft_fewshot_k32_{lp}"
        E.append(sft(s, "fewshot", lora=lp))
        E[-1]["priority"] = 7
        g1 = f"w5_fs_{lp}_g1"
        E.append(clean(w3, g1, 8, init_adapter=f"runs/{s}/best_adapter", after=[s]))
        E.append(clean(a118, f"w5_fs_{lp}_g2", 8, init_adapter=f"runs/{g1}/best_adapter", after=[g1]))
    for c in E:
        if any(os.path.exists(os.path.join(ROOT, "exp", d, c["name"] + ".json")) for d in
               ["queue", "running", "done", "failed"]):
            continue
        json.dump(c, open(os.path.join(Q, c["name"] + ".json"), "w"), indent=2)
        print(c["name"], c.get("est_minutes"), c.get("lora_preset"), c.get("init_adapter"))


if __name__ == "__main__":
    main()
