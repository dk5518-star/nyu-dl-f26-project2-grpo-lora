"""Pick the most promising run for submission.

Candidates: GRPO runs (GRPO is required) with at least --min_params trainable parameters.
Ranking: validation accuracy, then hard-question accuracy, then agreement of the run's test predictions with
the majority vote of the top-10 runs' predictions (a tie-breaker for model selection only; the submitted
file is one run's own greedy predictions, not an ensemble).

  ~/venv/bin/python src/pick_best.py --min_params 800000
"""
import argparse
import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min_params", type=int, default=800_000)
    ap.add_argument("--prefix", default="", help="only consider runs whose name starts with this")
    a = ap.parse_args()
    res = []
    for p in glob.glob(os.path.join(ROOT, "runs", "*", "result.json")):
        r = json.load(open(p))
        sub = os.path.join(os.path.dirname(p), "eval", "submission.csv")
        if r.get("kind") == "grpo" and os.path.exists(sub):
            res.append((r, sub))
    res.sort(key=lambda x: (-x[0]["val_acc"], -x[0]["val"]["acc_hard"]))
    top = res[:10]
    preds = pd.DataFrame({r["name"]: pd.read_csv(s).set_index("id").answer for r, s in top})
    maj = preds.mode(axis=1)[0]
    rows = []
    for r, s in res:
        if r["trainable_params"] < a.min_params or not r["name"].startswith(a.prefix):
            continue
        p = pd.read_csv(s).set_index("id").answer
        rows.append(dict(name=r["name"], params=r["trainable_params"], val=round(r["val_acc"], 4),
                         hard=r["val"]["acc_hard"], agree=round((p == maj).mean(), 4),
                         lora=r["config"].get("lora_preset"), sub=s))
    df = pd.DataFrame(rows).sort_values(["val", "hard", "agree"], ascending=False)
    print(df.drop(columns="sub").head(15).to_string(index=False))
    if len(df):
        print("BEST", df.iloc[0]["name"], df.iloc[0]["sub"])


if __name__ == "__main__":
    main()
