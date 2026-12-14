"""GRPO training of a LoRA adapter on Qwen2.5-0.5B-Instruct (TRL GRPOTrainer).

  python src/train_grpo.py --config exp/done/<name>.json

The config is a JSON dict; see DEFAULTS below. Outputs go to runs/<name>/:
  best_adapter/        adapter with best validation accuracy (model selection on val only)
  final_adapter/       adapter at the end of training
  train_log.jsonl      TRL log history (reward, kl, completion length, ...)
  val_curve.jsonl      validation accuracy every `eval_every` steps
  eval/                val/test generations + submission.csv from best_adapter
  result.json          summary
"""
import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (MODEL_ID, PARAM_CAP, RUNS, build_prompt, count_trainable, load_split,  # noqa: E402
                    make_reward_fn)
from evaluate import evaluate_df, write_submission  # noqa: E402

DEFAULTS = dict(
    name="grpo_default",
    seed=0,
    prompt="steps",
    # LoRA
    lora_r=8, lora_alpha=16, lora_dropout=0.0, lora_targets=["q_proj", "v_proj"], rank_pattern=None,
    alpha_pattern=None,
    init_adapter=None,          # path to an SFT / previous adapter to continue from
    # optimisation
    lr=2e-5, weight_decay=0.0, warmup_ratio=0.03, scheduler="cosine", max_grad_norm=1.0,
    epochs=1.0, max_steps=None, max_minutes=600,
    prompts_per_step=16, num_generations=8, micro_batch=32,
    # GRPO
    temperature=1.0, top_p=1.0, beta=0.0, loss_type="dapo", scale_rewards="group",
    epsilon=0.2, epsilon_high=None, num_iterations=1, max_completion_length=128,
    mask_truncated=False,
    # reward
    reward=dict(correct=1.0, fmt=0.1, partial=0.0, strict=True, len_penalty=0.0, len_target=96,
                overrun_penalty=0.0),
    # data
    curriculum="none",          # none | easy_to_hard | hard_only | mixed_then_hard
    difficulty_weights=None,    # e.g. {"easy":0.5,"medium":1,"hard":2} -> resampling weights
    drop_solved=0.0,            # drop this fraction of train questions the start model solves greedily
    eval_every=25,
)


def build_train_list(cfg, tok, model):
    df = load_split("train")
    rng = random.Random(cfg["seed"])
    rows = df.to_dict("records")
    if cfg["drop_solved"] > 0:
        summ, recs = evaluate_df(model, tok, df, cfg["prompt"])
        solved = {r["id"] for r in recs if r["correct"]}
        print(f"start model solves {len(solved)}/{len(rows)} train questions greedily; dropping "
              f"{cfg['drop_solved']:.0%} of them", flush=True)
        rows = [r for r in rows if r["id"] not in solved or rng.random() >= cfg["drop_solved"]]
    if cfg["curriculum"] == "hard_only":
        rows = [r for r in rows if r["difficulty"] != "easy"]
    w = cfg["difficulty_weights"]
    n_total = int(round(cfg["epochs"] * len(rows)))
    order = {"easy": 0, "medium": 1, "hard": 2}
    seq = []
    if w:
        weights = [w[r["difficulty"]] for r in rows]
        seq = rng.choices(rows, weights=weights, k=n_total)
    else:
        while len(seq) < n_total:
            ep = rows[:]
            rng.shuffle(ep)
            seq += ep
        seq = seq[:n_total]
    if cfg["curriculum"] == "easy_to_hard":
        # sort within the first half by difficulty; second half stays mixed (avoids forgetting)
        half = len(seq) // 2
        first = sorted(seq[:half], key=lambda r: order[r["difficulty"]])
        seq = first + seq[half:]
    elif cfg["curriculum"] == "mixed_then_hard":
        half = len(seq) // 2
        seq = seq[:half] + [r for r in seq[half:] if r["difficulty"] != "easy"] * 1
    return [{"prompt": build_prompt(tok, r["expression"], cfg["prompt"]), "answer": int(r["answer"]),
             "difficulty": r["difficulty"]} for r in seq]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = dict(DEFAULTS)
    with open(args.config) as f:
        user = json.load(f)
    rew = dict(DEFAULTS["reward"])
    rew.update(user.pop("reward", {}) or {})
    cfg.update(user)
    cfg["reward"] = rew
    out = os.path.join(RUNS, cfg["name"])
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer

    set_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16).cuda()
    if cfg["init_adapter"]:
        model = PeftModel.from_pretrained(base, cfg["init_adapter"], is_trainable=True)
    else:
        lcfg = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                          target_modules=cfg["lora_targets"], rank_pattern=cfg["rank_pattern"] or {},
                          alpha_pattern=cfg["alpha_pattern"] or {}, task_type="CAUSAL_LM")
        model = get_peft_model(base, lcfg)
    for p in model.parameters():           # adapters in fp32 for stable optimisation
        if p.requires_grad:
            p.data = p.data.float()
    n_train = count_trainable(model)
    print(f"trainable params: {n_train:,}", flush=True)
    assert n_train <= PARAM_CAP, f"{n_train} > {PARAM_CAP}"

    val_df = load_split("val")
    t_start = time.time()
    s0, _ = evaluate_df(model, tok, val_df, cfg["prompt"])
    print("step 0 val:", json.dumps(s0), flush=True)
    curve = [{"step": 0, **s0}]

    train_list = build_train_list(cfg, tok, model)
    ds = Dataset.from_list(train_list)
    pps, G = cfg["prompts_per_step"], cfg["num_generations"]
    total = pps * G
    micro = min(cfg["micro_batch"], total)
    while total % micro or micro % G:
        micro -= 1
    steps = cfg["max_steps"] or max(1, len(train_list) // pps)

    gargs = GRPOConfig(
        output_dir=os.path.join(out, "trainer"), seed=cfg["seed"],
        learning_rate=cfg["lr"], weight_decay=cfg["weight_decay"], warmup_ratio=cfg["warmup_ratio"],
        lr_scheduler_type=cfg["scheduler"], max_grad_norm=cfg["max_grad_norm"],
        per_device_train_batch_size=micro, gradient_accumulation_steps=total // micro,
        max_steps=steps, num_generations=G, max_completion_length=cfg["max_completion_length"],
        temperature=cfg["temperature"], top_p=cfg["top_p"], beta=cfg["beta"], loss_type=cfg["loss_type"],
        scale_rewards=cfg["scale_rewards"], epsilon=cfg["epsilon"], epsilon_high=cfg["epsilon_high"],
        num_iterations=cfg["num_iterations"], mask_truncated_completions=cfg["mask_truncated"],
        shuffle_dataset=False, bf16=True, logging_steps=1, save_strategy="no", report_to="none",
        gradient_checkpointing=False, disable_dropout=True, log_completions=False,
    )

    best = {"acc": s0["acc"], "step": 0}
    best_dir = os.path.join(out, "best_adapter")
    model.save_pretrained(best_dir)   # step-0 fallback
    log_f = open(os.path.join(out, "train_log.jsonl"), "w")
    curve_f = open(os.path.join(out, "val_curve.jsonl"), "w")
    curve_f.write(json.dumps(curve[0]) + "\n")
    curve_f.flush()

    class EvalCB(TrainerCallback):
        def on_log(self, a, state, control, logs=None, **kw):
            if logs:
                log_f.write(json.dumps({"step": state.global_step, **logs}) + "\n")
                log_f.flush()

        def on_step_end(self, a, state, control, model=None, **kw):
            st = state.global_step
            if st % cfg["eval_every"] == 0 or st == state.max_steps:
                s, _ = evaluate_df(model, tok, val_df, cfg["prompt"])
                s["step"] = st
                s["minutes"] = (time.time() - t_start) / 60
                curve_f.write(json.dumps(s) + "\n")
                curve_f.flush()
                print(f"step {st} val:", json.dumps(s), flush=True)
                if s["acc"] > best["acc"]:
                    best.update(acc=s["acc"], step=st)
                    model.save_pretrained(best_dir)
            job_end = float(os.environ.get("JOB_END_EPOCH", 1e12))
            if (time.time() - t_start) / 60 > cfg["max_minutes"] or time.time() > job_end - 15 * 60:
                print("time budget reached, stopping", flush=True)
                control.should_training_stop = True
            return control

    trainer = GRPOTrainer(model=model, reward_funcs=[make_reward_fn(**cfg["reward"])], args=gargs,
                          train_dataset=ds, processing_class=tok, callbacks=[EvalCB()])
    trainer.train()
    train_min = (time.time() - t_start) / 60
    model.save_pretrained(os.path.join(out, "final_adapter"))

    # Final: reload best adapter cleanly and produce val + test predictions.
    del trainer, model, base
    torch.cuda.empty_cache()
    from evaluate import load_model
    m, tok2 = load_model(best_dir)
    ev_dir = os.path.join(out, "eval")
    os.makedirs(ev_dir, exist_ok=True)
    res = {"name": cfg["name"], "kind": "grpo", "trainable_params": n_train, "best_step": best["step"],
           "train_minutes": train_min, "gpu": torch.cuda.get_device_name(0), "config": cfg}
    for split in ["val", "test"]:
        summ, recs = evaluate_df(m, tok2, load_split(split), cfg["prompt"])
        res[split] = summ
        with open(os.path.join(ev_dir, f"{split}_generations.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        if split == "test":
            write_submission(recs, os.path.join(ev_dir, "submission.csv"))
    res["val_acc"] = res["val"]["acc"]
    print("FINAL", json.dumps({k: v for k, v in res.items() if k != "config"}), flush=True)
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
