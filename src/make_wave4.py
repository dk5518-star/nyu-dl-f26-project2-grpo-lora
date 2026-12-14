"""Wave 4: use the full ~1M trainable-parameter budget with the best wave-1/2 settings.

  python3 src/make_wave4.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_wave2 import HARDW, Q, ROOT, grpo, sft  # noqa: E402

BIG = ["qv14", "qkvo7", "mlp2", "attn4mlp1", "all1qv7"]


def main():
    E = []
    for lp in BIG:
        E.append(grpo(f"w4_{lp}_kl", lora_preset=lp, beta=0.04, priority=11))
        E.append(grpo(f"w4_{lp}_kl_ep4_hardw", lora_preset=lp, beta=0.04, epochs=4, difficulty_weights=HARDW,
                      priority=11))
        E.append(grpo(f"w4_{lp}_G16", lora_preset=lp, num_generations=16, prompts_per_step=8, priority=11))
    for lp in ["mlp2", "attn4mlp1", "all1qv7"]:
        s = f"sft_basic_k32_{lp}"
        E.append(sft(s, "basic", lora=lp))
        E.append(grpo(f"w4_{s}_grpo", init_adapter=f"runs/{s}/best_adapter", after=[s], lr=2e-5, epochs=3,
                      beta=0.04, priority=11))
    for c in E:
        if any(os.path.exists(os.path.join(ROOT, "exp", d, c["name"] + ".json")) for d in
               ["queue", "running", "done", "failed"]):
            continue
        json.dump(c, open(os.path.join(Q, c["name"] + ".json"), "w"), indent=2)
        print(c["name"], c.get("est_minutes"), c.get("lora_r"), c.get("rank_pattern"), c.get("alpha_pattern"))


if __name__ == "__main__":
    main()
