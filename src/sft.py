"""Optional SFT warm start by rejection sampling (RFT / STaR-style), using only the provided train set.

1. Sample K completions per *training* question from the start model (base or a given adapter).
2. Keep completions whose final answer (strict 'FINAL: n' last line) matches the training label.
3. Fine-tune a fresh LoRA adapter on those self-generated traces (loss on completion tokens only).

No reasoning traces are written by hand or by code: the traces are the model's own outputs, filtered
by the training labels (same signal GRPO's reward uses).

  python src/sft.py --config exp/done/<name>.json
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODEL_ID, PARAM_CAP, RUNS, build_prompt, count_trainable, load_split, parse_strict  # noqa
from evaluate import evaluate_df, load_model, write_submission  # noqa: E402

DEFAULTS = dict(
    name="sft_default", seed=0, prompt="steps",
    sample_from=None,          # adapter path used to sample traces (None = frozen base model)
    samples_per_q=16, sample_temperature=0.8, max_keep_per_q=4, prefer_short=True,
    lora_r=8, lora_alpha=16, lora_targets=["q_proj", "v_proj"], rank_pattern=None, lora_dropout=0.0,
    lr=1e-4, epochs=2, batch_size=32, warmup_ratio=0.05,
)


@torch.no_grad()
def sample_traces(cfg, out):
    model, tok = load_model(cfg["sample_from"])
    tok.padding_side = "left"
    df = load_split("train")
    K = cfg["samples_per_q"]
    rows = df.to_dict("records")
    kept, stats = [], {"easy": [0, 0], "medium": [0, 0], "hard": [0, 0]}
    bs = max(1, 512 // K)
    for s in range(0, len(rows), bs):
        chunk = rows[s:s + bs]
        prompts = [build_prompt(tok, r["expression"], cfg["prompt"]) for r in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        gen = model.generate(**enc, max_new_tokens=128, do_sample=True, temperature=cfg["sample_temperature"],
                             top_p=1.0, top_k=0, repetition_penalty=1.0, num_return_sequences=K, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for j, r in enumerate(chunk):
            cands = texts[j * K:(j + 1) * K]
            good = sorted({t.strip() for t in cands if parse_strict(t) == int(r["answer"])}, key=len)
            stats[r["difficulty"]][0] += 1
            stats[r["difficulty"]][1] += bool(good)
            if not cfg["prefer_short"]:
                random.Random(cfg["seed"] + s + j).shuffle(good)
            for t in good[:cfg["max_keep_per_q"]]:
                kept.append({"prompt": prompts[j], "completion": t, "difficulty": r["difficulty"]})
    cover = {d: v[1] / max(v[0], 1) for d, v in stats.items()}
    print("questions with >=1 correct sample:", cover, "traces kept:", len(kept), flush=True)
    with open(os.path.join(out, "rft_traces.jsonl"), "w") as f:
        for k in kept:
            f.write(json.dumps(k) + "\n")
    del model
    torch.cuda.empty_cache()
    return kept, cover


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = dict(DEFAULTS)
    cfg.update(json.load(open(a.config)))
    out = os.path.join(RUNS, cfg["name"])
    os.makedirs(out, exist_ok=True)
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    t0 = time.time()
    kept, cover = sample_traces(cfg, out)

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16).cuda()
    model = get_peft_model(base, LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
                                            lora_dropout=cfg["lora_dropout"], target_modules=cfg["lora_targets"],
                                            rank_pattern=cfg["rank_pattern"] or {},
                                            alpha_pattern=cfg.get("alpha_pattern") or {}, task_type="CAUSAL_LM"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    n_train = count_trainable(model)
    assert n_train <= PARAM_CAP
    print(f"trainable params: {n_train:,}", flush=True)

    end = tok.convert_tokens_to_ids("<|im_end|>")
    data = []
    for k in kept:
        p = tok(k["prompt"], add_special_tokens=False)["input_ids"]
        c = tok(k["completion"], add_special_tokens=False)["input_ids"] + [end]
        data.append((p + c, [-100] * len(p) + c))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    steps = math.ceil(len(data) / cfg["batch_size"]) * cfg["epochs"]
    sch = get_cosine_schedule_with_warmup(opt, int(cfg["warmup_ratio"] * steps), steps)
    model.train()
    log = open(os.path.join(out, "train_log.jsonl"), "w")
    step = 0
    for ep in range(cfg["epochs"]):
        random.shuffle(data)
        for s in range(0, len(data), cfg["batch_size"]):
            b = data[s:s + cfg["batch_size"]]
            L = max(len(x[0]) for x in b)
            ids = torch.full((len(b), L), tok.pad_token_id)
            lab = torch.full((len(b), L), -100)
            att = torch.zeros((len(b), L), dtype=torch.long)
            for i, (x, y) in enumerate(b):
                ids[i, :len(x)] = torch.tensor(x)
                lab[i, :len(y)] = torch.tensor(y)
                att[i, :len(x)] = 1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda()).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sch.step()
            opt.zero_grad()
            step += 1
            if step % 10 == 0:
                log.write(json.dumps({"step": step, "epoch": ep, "loss": loss.item()}) + "\n")
                log.flush()
    ad = os.path.join(out, "best_adapter")
    model.save_pretrained(ad)
    train_min = (time.time() - t0) / 60
    del model, base, opt
    torch.cuda.empty_cache()

    m, tok2 = load_model(ad)
    ev = os.path.join(out, "eval")
    os.makedirs(ev, exist_ok=True)
    res = {"name": cfg["name"], "kind": "sft", "trainable_params": n_train, "train_minutes": train_min,
           "gpu": torch.cuda.get_device_name(0), "n_traces": len(kept), "coverage": cover, "config": cfg}
    for split in ["val", "test"]:
        summ, recs = evaluate_df(m, tok2, load_split(split), cfg["prompt"])
        res[split] = summ
        with open(os.path.join(ev, f"{split}_generations.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        if split == "test":
            write_submission(recs, os.path.join(ev, "submission.csv"))
    res["val_acc"] = res["val"]["acc"]
    print("FINAL", json.dumps({k: v for k, v in res.items() if k != "config"}), flush=True)
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
