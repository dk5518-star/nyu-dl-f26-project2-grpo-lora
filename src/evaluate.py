"""Greedy evaluation / test prediction (the exact inference script used for submissions).

  python src/evaluate.py --adapter adapters/final_a --prompt basic --out runs/final_a_eval   # final model
  python src/evaluate.py --prompt basic --out runs/base_basic                            # frozen base model

Single greedy completion per question, max 128 new tokens, fixed prompt and parser.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MAX_NEW_TOKENS, MODEL_ID, build_prompt, load_split, parse_answer, parse_strict  # noqa: E402


@torch.no_grad()
def generate_greedy(model, tokenizer, prompts, batch_size=128, max_new_tokens=MAX_NEW_TOKENS):
    tokenizer.padding_side = "left"
    outs = [None] * len(prompts)
    # sort by length to minimise padding
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True,
                        add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None,
                             repetition_penalty=1.0, pad_token_id=tokenizer.pad_token_id)
        texts = tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, t in zip(idx, texts):
            outs[i] = t
    return outs


def evaluate_df(model, tokenizer, df, prompt_variant, batch_size=128):
    """Returns (summary dict, per-row records). df needs 'expression' (+ 'answer' to score)."""
    was_training = model.training
    model.eval()
    prompts = [build_prompt(tokenizer, e, prompt_variant) for e in df.expression]
    texts = generate_greedy(model, tokenizer, prompts, batch_size)
    if was_training:
        model.train()
    recs = []
    for (_, row), t in zip(df.iterrows(), texts):
        p = parse_answer(t)
        rec = {"id": row["id"], "expression": row["expression"], "difficulty": row["difficulty"],
               "pred": p, "strict_ok": parse_strict(t) is not None, "completion": t}
        if "answer" in row:
            rec["answer"] = int(row["answer"])
            rec["correct"] = p is not None and p == int(row["answer"])
        recs.append(rec)
    summ = {}
    if "answer" in df.columns:
        summ["acc"] = sum(r["correct"] for r in recs) / len(recs)
        for d in ["easy", "medium", "hard"]:
            sub = [r for r in recs if r["difficulty"] == d]
            summ[f"acc_{d}"] = sum(r["correct"] for r in sub) / max(len(sub), 1)
    summ["parsed_rate"] = sum(r["pred"] is not None for r in recs) / len(recs)
    summ["strict_rate"] = sum(r["strict_ok"] for r in recs) / len(recs)
    return summ, recs


def write_submission(recs, path):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for r in recs:
            # unparseable -> a placeholder integer (scored incorrect either way)
            w.writerow([r["id"], r["pred"] if r["pred"] is not None else -999999])


def load_model(adapter=None, dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype).cuda()
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--prompt", default="steps")
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--batch_size", type=int, default=128)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    model, tok = load_model(a.adapter)
    res = {"adapter": a.adapter, "prompt": a.prompt}
    for split in a.splits.split(","):
        t0 = time.time()
        summ, recs = evaluate_df(model, tok, load_split(split), a.prompt, a.batch_size)
        summ["seconds"] = time.time() - t0
        res[split] = summ
        with open(os.path.join(a.out, f"{split}_generations.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        if split == "test":
            write_submission(recs, os.path.join(a.out, "submission.csv"))
        print(split, json.dumps(summ), flush=True)
    with open(os.path.join(a.out, "eval.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
