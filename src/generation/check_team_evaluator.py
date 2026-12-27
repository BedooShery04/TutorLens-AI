"""Acceptance check for the integration of Member 4's evaluator.

Their notebook saved `val_logits.csv` (logits for every val reply). This script re-computes those logits through
OUR adapter and compares. If they match, the integration (tokenizer, encoding, weights, task order) is correct.

    python check_team_evaluator.py --team-dir /kaggle/input/.../member4 --data-dir DATA --n 64
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from src.generation.common import DIMS, load_split


def compare_logits(ours, theirs):
    """ours/theirs: lists of [l0, l1, l2]. Returns (max_abs_diff, argmax_agreement)."""
    assert len(ours) == len(theirs) and ours, "empty or unequal inputs"
    diff = max(abs(a - b) for o, t in zip(ours, theirs) for a, b in zip(o, t))
    am = lambda v: max(range(3), key=lambda i: v[i])
    agree = sum(am(o) == am(t) for o, t in zip(ours, theirs)) / len(ours)
    return diff, agree


def read_their_logits(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    task_col = "task" if "task" in rows[0] else "model"  # their notebook names this column "model" (typo)
    out = {}
    for r in rows:
        out[(r["id"], r[task_col])] = [float(r["logit_0"]), float(r["logit_1"]), float(r["logit_2"])]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--n", type=int, default=64)
    a = ap.parse_args()

    from src.generation.team_evaluator import TeamEvaluator
    ev = TeamEvaluator(a.team_dir)
    print("their run.json:", ev.meta)
    theirs = read_their_logits(Path(a.team_dir) / "val_logits.csv")
    val = load_split(a.data_dir, "val")[: a.n]  # same order as their val_rows
    logits = ev.predict_batch([r["history"] for r in val], [r["reply"] for r in val]).tolist()
    ours_all, theirs_all = [], []
    for r, l in zip(val, logits):
        for j, d in enumerate(DIMS):
            ours_all.append(l[j]); theirs_all.append(theirs[(r["id"], d)])
    diff, agree = compare_logits(ours_all, theirs_all)
    print(f"checked {len(val)} replies x 4 tasks | max |logit diff| = {diff:.5f} | argmax agreement = {agree:.2%}")
    ok = diff < 1e-2 and agree >= 0.99
    print("RESULT:", "PASS - integration reproduces Member 4's own validation logits" if ok else
          "FAIL - do not use this evaluator until the difference is explained")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
