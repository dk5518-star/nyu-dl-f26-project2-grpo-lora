"""Shared pieces: paths, prompt templates, answer parser, reward functions, LoRA helpers.

Inference rules this code respects (see rules.txt):
  * one greedy completion per question, <= 128 new tokens
  * fixed prompt template (chosen by name, never conditioned on id/difficulty)
  * fixed answer parser (`parse_answer`)
"""
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RUNS = os.path.join(ROOT, "runs")
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 128
PARAM_CAP = 1_000_000

# --------------------------------------------------------------------------------------
# Prompt templates. Each is a (system, user-template) pair; the user template gets {expr}.
# --------------------------------------------------------------------------------------
_FMT = "End your response with a separate final line of the form 'FINAL: <integer>'."

PROMPTS = {
    # Minimal instruction.
    "basic": (
        "You are a helpful assistant.",
        "Compute: {expr}\nShow brief steps, then " + _FMT[0].lower() + _FMT[1:],
    ),
    # Step-by-step with the handout's own worked example as a format demonstration.
    "steps": (
        "You are a careful arithmetic assistant. Solve the expression step by step, one operation per line, "
        "respecting order of operations (parentheses first, then multiplication, then addition/subtraction). "
        + _FMT
        + "\nExample:\nQuestion: (43 - 17) * 6\n43 - 17 = 26\n26 * 6 = 156\nFINAL: 156",
        "Question: {expr}",
    ),
    # Like "steps" but also shows how to split a two-digit multiplication into easy parts.
    "decomp": (
        "You are a careful arithmetic assistant. Solve the expression step by step, one operation per line, "
        "respecting order of operations (parentheses first, then multiplication, then addition/subtraction). "
        "Multiply a multi-digit number by splitting it into tens and ones. "
        + _FMT
        + "\nExample:\nQuestion: (43 - 17) * 6\n43 - 17 = 26\n26 * 6 = 20 * 6 + 6 * 6 = 120 + 36 = 156\nFINAL: 156",
        "Question: {expr}",
    ),
    # Ask for one intermediate calculation per line (no worked example, so no copying of a short form).
    "lines": (
        "You are a helpful assistant.",
        "Calculate {expr}.\nWork it out step by step, writing each intermediate calculation on its own line "
        "(follow the order of operations), then " + _FMT[0].lower() + _FMT[1:],
    ),
    # Qwen default system prompt + brief chain of thought.
    "cot": (
        "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
        "Solve {expr}. Think step by step in a few short lines, then " + _FMT[0].lower() + _FMT[1:],
    ),
    # "basic" + a fixed hint on splitting a two-digit multiplier into tens and ones.
    "mulsplit": (
        "You are a helpful assistant.",
        "Compute: {expr}\nShow brief steps. To multiply two two-digit numbers, split the second one into tens "
        "and ones, e.g. 47 * 36 = 47 * 30 + 47 * 6 = 1410 + 282 = 1692. Then " + _FMT[0].lower() + _FMT[1:],
    ),
    # Same idea, splitting the first factor.
    "mulsplit2": (
        "You are a helpful assistant.",
        "Compute: {expr}\nShow brief steps. To multiply two two-digit numbers, split the first one into tens "
        "and ones, e.g. 47 * 36 = 40 * 36 + 7 * 36 = 1440 + 252 = 1692. Then " + _FMT[0].lower() + _FMT[1:],
    ),
    # Few-shot with the handout's own example questions; two-digit products are split into tens and ones.
    "fewshot": (
        "You are a careful arithmetic assistant. Compute the expression one operation at a time, following the "
        "order of operations. Split a multiplication of two two-digit numbers into tens and ones. "
        + _FMT
        + "\n\nExamples:\nQuestion: 47 + 38\n47 + 38 = 85\nFINAL: 85"
        "\n\nQuestion: 36 + 7 * 8\n7 * 8 = 56\n36 + 56 = 92\nFINAL: 92"
        "\n\nQuestion: 23 * 14 - 37\n23 * 14 = 23 * 10 + 23 * 4 = 230 + 92 = 322\n322 - 37 = 285\nFINAL: 285",
        "Question: {expr}",
    ),
    # Bare: the model has to learn the format from reward alone.
    "bare": (
        None,
        "{expr}\n" + _FMT,
    ),
}


def build_prompt(tokenizer, expr, variant="steps"):
    system, user = PROMPTS[variant]
    msgs = []
    if system is not None:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user.format(expr=expr)})
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


# --------------------------------------------------------------------------------------
# Answer parsing.
# --------------------------------------------------------------------------------------
_FINAL_RE = re.compile(r"FINAL:\s*(-?\d+)")
_STRICT_LAST_LINE = re.compile(r"^\s*FINAL:\s*(-?\d+)\s*$")


def parse_answer(text):
    """Fixed parser used for all predictions: integer after the LAST 'FINAL:' marker, else None."""
    m = _FINAL_RE.findall(text or "")
    return int(m[-1]) if m else None


def parse_strict(text):
    """Integer only if the last non-empty line is exactly 'FINAL: <int>' (the handout's format)."""
    lines = [l for l in (text or "").strip().splitlines() if l.strip()]
    if not lines:
        return None
    m = _STRICT_LAST_LINE.match(lines[-1])
    return int(m.group(1)) if m else None


# --------------------------------------------------------------------------------------
# Data.
# --------------------------------------------------------------------------------------
def load_split(split):
    name = {"val": "validation", "validation": "validation", "train": "train", "test": "test"}[split]
    return pd.read_csv(os.path.join(DATA, f"{name}.csv"))


# --------------------------------------------------------------------------------------
# Rewards. All take TRL's (completions, answer=..., **kw) signature and return list[float].
# --------------------------------------------------------------------------------------
def _text(c):
    # TRL passes str for text prompts, list[dict] for conversational ones.
    return c if isinstance(c, str) else c[-1]["content"]


def make_reward_fn(correct=1.0, fmt=0.1, partial=0.0, strict=True, len_penalty=0.0, len_target=96,
                   overrun_penalty=0.0):
    """Build a reward function.

    correct     reward for a correct final answer
    fmt         reward for a well-formed but wrong answer
    partial     extra credit in [0, partial] for wrong answers close to the target
                (partial * exp(-|rel err| * 10))
    strict      if True, only the handout format (last line 'FINAL: n') counts as an answer
    len_penalty subtracted * max(0, ntokens - len_target)/len_target for long completions
    overrun_penalty  subtracted when the completion hits the generation budget without a final answer
    """
    import math

    parser = parse_strict if strict else parse_answer

    def reward(completions, answer, completion_ids=None, **kw):
        out = []
        for i, (c, a) in enumerate(zip(completions, answer)):
            t = _text(c)
            p = parser(t)
            a = int(a)
            if p is None:
                r = -overrun_penalty if overrun_penalty else 0.0
            elif p == a:
                r = correct
            else:
                r = fmt
                if partial:
                    rel = abs(p - a) / max(abs(a), 1)
                    r += partial * math.exp(-10 * rel)
            if len_penalty and completion_ids is not None:
                n = len(completion_ids[i])
                r -= len_penalty * max(0, n - len_target) / len_target
            out.append(float(r))
        return out

    reward.__name__ = "arith_reward"
    return reward


# --------------------------------------------------------------------------------------
# LoRA helpers (Qwen2.5-0.5B: hidden 896, kv dim 128, mlp 4864, 24 layers).
# --------------------------------------------------------------------------------------
_SHAPES = {
    "q_proj": (896, 896), "k_proj": (896, 128), "v_proj": (896, 128), "o_proj": (896, 896),
    "gate_proj": (896, 4864), "up_proj": (896, 4864), "down_proj": (4864, 896),
}


def lora_param_count(targets, r, rank_pattern=None, n_layers=24):
    rank_pattern = rank_pattern or {}
    tot = 0
    for t in targets:
        rr = rank_pattern.get(t, r)
        din, dout = _SHAPES[t]
        tot += rr * (din + dout) * n_layers
    return tot


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
