"""Candidate ranking for Member 6.

Selection rule (guide, step 5): pick the candidate that raises the WEAK dimensions
without hurting the strong ones, using the FROZEN evaluator from Member 4/5.
If no candidate qualifies -> review flag instead of claiming an improvement.

Evaluator contract (to confirm with Member 4):
    predict_batch(histories: list[str], replies: list[str]) -> raw logits, shape (B, 4, 3),
    dimension order = identification, location, guidance, actionability.
"""
import math
import sys
from pathlib import Path

from src.generation.common import DIMS

HARD_REJECT = {"possible_answer_leak", "third_person"}
SOFT_WEIGHTS = {"truncated": 1.0, "too_long": 1.0, "computes_result": 0.75,
                "answer_value_leak": 0.75, "restates_corrected_values": 0.5}


def expected_scores(logits_4x3):
    """Softmax per head -> expected class value in [0, 2] (No=0, Some=1, Yes=2)."""
    out = {}
    for dim, row in zip(DIMS, logits_4x3):
        m = max(row)
        ex = [math.exp(x - m) for x in row]
        z = sum(ex)
        p = [e / z for e in ex]
        out[dim] = p[1] + 2 * p[2]
    return out


class EvaluatorAdapter:
    """Wraps Member 4's predict_batch so ranking does not depend on its internals."""

    def __init__(self, predict_batch):
        self.predict_batch = predict_batch

    def _logits(self, history, replies):
        logits = self.predict_batch([history] * len(replies), list(replies))
        return logits.tolist() if hasattr(logits, "tolist") else logits

    def score(self, history, replies):
        return [expected_scores(l) for l in self._logits(history, replies)]

    def classes(self, history, reply):
        l = self._logits(history, [reply])[0]
        return {d: max(range(3), key=lambda i: row[i]) for d, row in zip(DIMS, l)}


def flag_penalty(flags, weak):
    p = sum(SOFT_WEIGHTS.get(f, 0.0) for f in flags)
    if "praise_check" in flags:
        p += 0.6 if "identification" in weak else 0.15  # praise is suspicious when the mistake was not identified
    return p


def split_dims(ratings_before):
    weak = [d for d in DIMS if ratings_before.get(d) is not None and ratings_before[d] < 2]
    strong = [d for d in DIMS if ratings_before.get(d) == 2]
    return weak, strong


def rank_candidates(candidates, history, ratings_before, evaluator=None, verify=None, min_gain=0.25, max_drop=0.5,
                    original=None, max_weak_drop=0.0, min_per_weak_gain=None):
    """candidates: list of {"text", "flags"}. Returns dict with chosen candidate (or None), status, details.

    min_per_weak_gain=None keeps the v4 sum-based rule; >0 additionally requires every weak dimension
    to gain at least that much (optional stricter policy for the team to A/B test, errors.md item 8).
    """
    weak, strong = split_dims(ratings_before)
    rows = []
    for c in candidates:
        row = {"text": c["text"], "flags": list(c["flags"]), "rejected": None}
        if not c["text"]:
            row["rejected"] = "empty"
        elif HARD_REJECT & set(c["flags"]):
            row["rejected"] = "hard_flag:" + ",".join(sorted(HARD_REJECT & set(c["flags"])))
        elif verify is not None:
            v = verify(c["text"])  # Member 7 hook: {"ok": bool, "reason": str, "flags"?: [..]}
            if not v.get("ok", False):
                row["rejected"] = "verify:" + str(v.get("reason", "failed"))
            else:  # contextual soft flags (e.g. restated corrected operands) affect the penalty, not eligibility
                for f in v.get("flags", []):
                    if f not in row["flags"]:
                        row["flags"].append(f)
        row["penalty"] = flag_penalty(row["flags"], weak)  # includes contextual soft flags from verify()
        rows.append(row)

    alive = [r for r in rows if not r["rejected"]]
    if not alive:
        return {"chosen": None, "status": "review_required", "reason": "all_candidates_rejected", "ranked": rows}

    if evaluator is None:  # no frozen evaluator yet -> cannot claim improvement
        best = min(alive, key=lambda r: (r["penalty"], abs(len(r["text"].split()) - 25)))
        return {"chosen": best, "status": "review_required", "reason": "no_evaluator", "ranked": rows}

    # IMPORTANT: gains are measured on ONE scale. The baseline is the evaluator's own score of the ORIGINAL
    # reply (not the gold 0/1/2 labels), otherwise gold integers vs evaluator expectations bias every decision.
    if original is None:
        raise ValueError("rank_candidates needs the original reply text when an evaluator is used.")
    both = evaluator.score(history, [original] + [r["text"] for r in alive])  # one batch: original + candidates
    base, scores = both[0], both[1:]
    for r, after in zip(alive, scores):
        r["after"] = after
        r["gain_weak"] = sum(after[d] - base[d] for d in weak)
        r["drop_strong"] = sum(max(0.0, base[d] - after[d]) for d in strong)
        r["weak_drop"] = max([0.0] + [base[d] - after[d] for d in weak])  # worst regression on any weak dimension
        r["score"] = r["gain_weak"] - 2.0 * r["drop_strong"] - r["penalty"]
        r["per_weak_gain_ok"] = (min_per_weak_gain is None) or all(after[d] - base[d] >= min_per_weak_gain for d in weak)
        r["eligible"] = (r["gain_weak"] >= min_gain and r["drop_strong"] <= max_drop
                         and r["weak_drop"] <= max_weak_drop and r["per_weak_gain_ok"])
    # v3: eligibility is checked BEFORE ranking, so a high-score candidate that fails a rule can never
    # hide a lower-score candidate that passes every rule. A weak dimension may not get worse (max_weak_drop).
    eligible = [r for r in alive if r["eligible"]]
    if not eligible:
        return {"chosen": None, "status": "review_required", "reason": "no_candidate_improved", "ranked": rows, "baseline": base}
    best = max(eligible, key=lambda r: r["score"])
    return {"chosen": best, "status": "pass", "reason": "evaluator_improved", "ranked": rows, "baseline": base}
