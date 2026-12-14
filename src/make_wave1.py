"""Write the first, hand-designed wave of experiments into exp/queue (controlled one-factor variations
around a reference config). Later waves are generated automatically by src/controller.py.

  python3 src/make_wave1.py [--prompt steps]
"""
import argparse
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from controller import LORA_PRESETS, est_minutes  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = os.path.join(ROOT, "exp", "queue")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="basic")
    a = ap.parse_args()
    P = a.prompt
    ref = dict(kind="grpo", prompt=P, lora_preset="qv8", alpha_mult=2, lora_alpha=16, **LORA_PRESETS["qv8"],
               lr=5e-5, num_generations=8, prompts_per_step=16, temperature=1.0, beta=0.0, loss_type="dapo",
               scale_rewards="group", epochs=2, max_completion_length=128, seed=0, eval_every=25,
               reward=dict(correct=1.0, fmt=0.1, partial=0.0, strict=True), curriculum="none", priority=20)
    exps = {}

    def add(name, prio=None, **kw):
        c = copy.deepcopy(ref)
        for k, v in kw.items():
            if k == "reward":
                c["reward"].update(v)
            elif k == "lora_preset":
                c.update(LORA_PRESETS[v])
                c["lora_preset"] = v
                c["lora_alpha"] = c["lora_r"] * c["alpha_mult"]
                if c.get("rank_pattern"):
                    c["alpha_pattern"] = {m: r * c["alpha_mult"] for m, r in c["rank_pattern"].items()}
            else:
                c[k] = v
        c["name"] = name
        if prio is not None:
            c["priority"] = prio
        exps[name] = c

    # frozen base model, several prompt templates
    for p in ["steps", "decomp", "basic", "bare", "lines", "cot"]:
        exps[f"base_{p}"] = dict(kind="eval", name=f"base_{p}", prompt=p, priority=0, est_minutes=5)
    # reconstruction of the supplied starter baseline (rank-8 q/v LoRA, G=4, 64 tokens, small KL)
    add("baseline_repl", prio=5, prompt="basic", num_generations=4, max_completion_length=64, beta=0.04,
        loss_type="grpo", lr=1e-5, epochs=1)
    add("w1_ref", prio=5)
    add("w1_seed1", seed=1)
    for lr in [1e-5, 2e-5, 1e-4, 2e-4]:
        add(f"w1_lr{lr:g}", lr=lr)
    for lp in ["qv14", "qkvo7", "all1", "mlp2", "attn4mlp1"]:
        add(f"w1_lora_{lp}", lora_preset=lp)
    add("w1_G4", num_generations=4, prompts_per_step=32)
    add("w1_G16", num_generations=16, prompts_per_step=8)
    add("w1_temp0.7", temperature=0.7)
    add("w1_temp1.2", temperature=1.2)
    add("w1_kl0.04", beta=0.04)
    add("w1_loss_drgrpo", loss_type="dr_grpo")
    add("w1_loss_grpo", loss_type="grpo")
    add("w1_rew_partial", reward=dict(partial=0.3))
    add("w1_rew_nofmt", reward=dict(fmt=0.0))
    add("w1_rew_lenpen", reward=dict(len_penalty=0.1, len_target=96))
    add("w1_cur_e2h", curriculum="easy_to_hard")
    add("w1_cur_hardonly", curriculum="hard_only")
    add("w1_dropsolved", drop_solved=0.7)
    for p in ["steps", "decomp", "basic", "bare", "lines", "cot"]:
        if p != P:
            add(f"w1_prompt_{p}", prompt=p)
    add("w1_ep4", epochs=4)
    add("w1_iter2_clip", num_iterations=2, epsilon_high=0.28)
    # SFT warm start (rejection-sampled self traces) -> GRPO; SFT-only result is reported by the sft run
    for sp in ["basic", "lines", "steps"]:
        exps[f"sft_{sp}"] = dict(kind="sft", name=f"sft_{sp}", prompt=sp, samples_per_q=16, sample_temperature=0.8,
                                 max_keep_per_q=4, lr=1e-4, epochs=2, batch_size=32, priority=4, est_minutes=30,
                                 lora_preset="qv8", alpha_mult=2, **LORA_PRESETS["qv8"], lora_alpha=16)
        add(f"w1_sft_{sp}_grpo", prio=10, prompt=sp, init_adapter=f"runs/sft_{sp}/best_adapter",
            after=[f"sft_{sp}"], lr=2e-5)

    for name, c in exps.items():
        if c["kind"] == "grpo":
            c["est_minutes"] = est_minutes(c)
        path = os.path.join(Q, name + ".json")
        if any(os.path.exists(os.path.join(ROOT, "exp", d, name + ".json")) for d in
               ["queue", "running", "done", "failed"]):
            continue
        json.dump(c, open(path, "w"), indent=2)
        print(name, c.get("est_minutes"))
    print(len(exps), "experiments")


if __name__ == "__main__":
    main()
