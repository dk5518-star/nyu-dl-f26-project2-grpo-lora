"""Wave 2 (hand-designed after wave 1): attack the hard-question bottleneck (2-digit x 2-digit products).

Wave-1 finding: remaining errors are almost all one-shot 2-digit multiplications in 'nn * nn - nn'.
  * prompts with a fixed tens/ones splitting hint (mulsplit, mulsplit2)
  * more rejection samples (K=32) for the SFT warm start; expert iteration from the best GRPO adapter
  * up-weighting hard questions during GRPO; longer GRPO from SFT starts

  python3 src/make_wave2.py
"""
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from controller import LORA_PRESETS, est_minutes  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = os.path.join(ROOT, "exp", "queue")

REF = dict(kind="grpo", prompt="basic", lora_preset="qv8", alpha_mult=2, lora_alpha=16, **LORA_PRESETS["qv8"],
           lr=5e-5, num_generations=8, prompts_per_step=16, temperature=1.0, beta=0.0, loss_type="dapo",
           scale_rewards="group", epochs=2, max_completion_length=128, seed=0, eval_every=25,
           reward=dict(correct=1.0, fmt=0.1, partial=0.0, strict=True), curriculum="none", priority=15)
HARDW = {"easy": 0.5, "medium": 1.0, "hard": 2.5}


def grpo(name, **kw):
    c = copy.deepcopy(REF)
    for k, v in kw.items():
        if k == "lora_preset":
            c.update(LORA_PRESETS[v])
            c["lora_preset"] = v
            c["lora_alpha"] = c["lora_r"] * c["alpha_mult"]
            c["alpha_pattern"] = ({m: r * c["alpha_mult"] for m, r in c["rank_pattern"].items()}
                                  if c.get("rank_pattern") else None)
        else:
            c[k] = v
    c["name"] = name
    c["est_minutes"] = est_minutes(c)
    return c


def sft(name, prompt, K=32, keep=4, epochs=2, sample_from=None, lora="qv8", lr=1e-4, after=None):
    c = dict(kind="sft", name=name, prompt=prompt, samples_per_q=K, sample_temperature=0.8, max_keep_per_q=keep,
             lr=lr, epochs=epochs, batch_size=32, priority=12, est_minutes=40, sample_from=sample_from,
             lora_preset=lora, alpha_mult=2, **LORA_PRESETS[lora])
    c["lora_alpha"] = c["lora_r"] * 2
    c["alpha_pattern"] = {m: r * 2 for m, r in c["rank_pattern"].items()} if c.get("rank_pattern") else None
    if after:
        c["after"] = after
    return c


def main():
    E = []
    for p in ["mulsplit", "mulsplit2"]:
        E.append(dict(kind="eval", name=f"base_{p}", prompt=p, priority=1, est_minutes=5))
        E.append(grpo(f"w2_{p}", prompt=p))
        E.append(grpo(f"w2_{p}_ep4_hardw", prompt=p, epochs=4, difficulty_weights=HARDW))
        E.append(sft(f"sft_{p}_k32", p))
        E.append(grpo(f"w2_sft_{p}_grpo", prompt=p, init_adapter=f"runs/sft_{p}_k32/best_adapter",
                      after=[f"sft_{p}_k32"], lr=2e-5, epochs=3))
    # bigger SFT sample + longer GRPO from it, basic prompt
    E.append(sft("sft_basic_k32", "basic"))
    E.append(sft("sft_basic_k32_qv14", "basic", lora="qv14"))
    for lr in [1e-5, 2e-5, 5e-5]:
        E.append(grpo(f"w2_sftk32_grpo_lr{lr:g}", init_adapter="runs/sft_basic_k32/best_adapter",
                      after=["sft_basic_k32"], lr=lr, epochs=3))
    E.append(grpo("w2_sftk32_grpo_hardw", init_adapter="runs/sft_basic_k32/best_adapter", after=["sft_basic_k32"],
                  lr=2e-5, epochs=3, difficulty_weights=HARDW))
    E.append(grpo("w2_sftk32qv14_grpo", init_adapter="runs/sft_basic_k32_qv14/best_adapter",
                  after=["sft_basic_k32_qv14"], lr=2e-5, epochs=3))
    # expert iteration: resample traces from the best wave-1 GRPO adapter, SFT fresh adapter, GRPO again
    E.append(sft("sft_ei_ref", "basic", sample_from="runs/w1_ref/best_adapter"))
    E.append(grpo("w2_ei_ref_grpo", init_adapter="runs/sft_ei_ref/best_adapter", after=["sft_ei_ref"],
                  lr=2e-5, epochs=3))
    # direct GRPO, longer and hard-weighted
    E.append(grpo("w2_ref_ep4_hardw", epochs=4, difficulty_weights=HARDW))
    E.append(grpo("w2_ref_ep6", epochs=6))
    E.append(grpo("w2_ref_qv14_ep4", lora_preset="qv14", epochs=4))
    for c in E:
        if any(os.path.exists(os.path.join(ROOT, "exp", d, c["name"] + ".json")) for d in
               ["queue", "running", "done", "failed"]):
            continue
        json.dump(c, open(os.path.join(Q, c["name"] + ".json"), "w"), indent=2)
        print(c["name"], c.get("est_minutes"))


if __name__ == "__main__":
    main()
