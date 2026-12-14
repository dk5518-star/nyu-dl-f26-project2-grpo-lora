"""Make the training-curve figure used in the report.

Usage: python src/report_plots.py OUT_DIR
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")

CURVES = [
    ("w5_a083_all1qv7", "Final A (all1qv7)", "#1f77b4", "-"),
    ("auto480", "Final B (attn4mlp1)", "#d62728", "-"),
    ("w5_a083_seed1", "Same recipe, q/v r8, seed 1", "#7f7f7f", "--"),
    ("baseline_repl", "Supplied baseline", "#2ca02c", ":"),
]


def read(name, fname):
    # Prefer a local training run; fall back to the copies shipped in results/runs/.
    path = os.path.join(RUNS, name, fname)
    if not os.path.exists(path):
        path = os.path.join(ROOT, "results", "runs", name, fname)
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def smooth(xs, k=15):
    out = []
    for i in range(len(xs)):
        w = xs[max(0, i - k + 1): i + 1]
        out.append(sum(w) / len(w))
    return out


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
    for name, label, color, ls in CURVES:
        log = [x for x in read(name, "train_log.jsonl") if "reward" in x]
        steps = [x["step"] for x in log]
        axes[0].plot(steps, smooth([x["reward"] for x in log]), color=color, ls=ls, lw=1.3, label=label)
        axes[2].plot(steps, smooth([x["completions/mean_length"] for x in log]), color=color, ls=ls, lw=1.3)
        val = read(name, "val_curve.jsonl")
        axes[1].plot([v["step"] for v in val], [100 * v["acc_hard"] for v in val], color=color, ls=ls, lw=1.3,
                     marker="o", ms=1.8)
    axes[0].set_title("(a) Training reward")
    axes[1].set_title("(b) Val. acc., hard (%)")
    axes[2].set_title("(c) Mean length (tokens)")
    axes[1].set_ylim(75, 100.5)
    for ax in axes:
        ax.set_xlabel("GRPO step")
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout(pad=0.4, w_pad=1.0)
    fig.savefig(os.path.join(out_dir, "training_curves.pdf"))
    print("wrote", os.path.join(out_dir, "training_curves.pdf"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "figures"))
