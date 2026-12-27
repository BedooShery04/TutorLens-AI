"""Re-decide the logged candidates with the v3 rules, WITHOUT a GPU and without re-generating anything.

v3 rules = (1) verify.py v3 (negatives, chains, division by zero, unit grounding), (2) 45-word cap flag,
(3) eligibility before ranking, (4) a weak dimension may not get worse (max_weak_drop = 0).
Candidate scores come from the logged evaluator run, so this is exact for every candidate that was scored.
A candidate that the OLD verifier rejected has no logged score; if the new verifier would accept it, it is
counted as 'unscored' (not used).

    python rerank_offline.py --data-dir DATA --logs candidate_logs.jsonl --out candidate_logs_v3.jsonl
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from src.generation.common import DIMS, load_split
from src.generation.postprocess import clean_original
from src.generation.rank_candidates import HARD_REJECT, flag_penalty, split_dims
from src.generation.verify import make_verifier


def decide(rec, hist, orig, min_gain=0.25, max_drop=0.5, max_weak_drop=0.0):
    weak, strong = split_dims(rec["ratings_before"])
    base = rec.get("evaluator_baseline")
    verify = make_verifier(hist, orig)
    rows, unscored = [], 0
    for x in rec["G2"]["ranked"]:
        flags = list(x["flags"])
        if len(x["text"].split()) > 45 and "too_long" not in flags:
            flags.append("too_long")
        rej = None
        if HARD_REJECT & set(flags):
            rej = "hard_flag"
        else:
            v = verify(x["text"])
            if not v["ok"]:
                rej = "verify:" + v["reason"]
        row = dict(text=x["text"], flags=flags, rejected=rej, old_rejected=x.get("rejected"))
        if not rej:
            if not x.get("after") or not base:
                unscored += 1
            else:
                after = x["after"]
                row["after"] = after
                row["gain_weak"] = sum(after[d] - base[d] for d in weak)
                row["drop_strong"] = sum(max(0.0, base[d] - after[d]) for d in strong)
                row["weak_drop"] = max([0.0] + [base[d] - after[d] for d in weak])
                row["penalty"] = flag_penalty(flags, weak)
                row["score"] = row["gain_weak"] - 2.0 * row["drop_strong"] - row["penalty"]
                row["eligible"] = (row["gain_weak"] >= min_gain and row["drop_strong"] <= max_drop and row["weak_drop"] <= max_weak_drop)
        rows.append(row)
    scored = [r for r in rows if "score" in r]
    elig = [r for r in scored if r["eligible"]]
    if elig:
        return max(elig, key=lambda r: r["score"]), "evaluator_improved", rows, unscored
    alive = [r for r in rows if not r["rejected"]]
    return None, ("no_candidate_improved" if scored else "all_candidates_rejected"), rows, unscored


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-gain", type=float, default=0.25)
    ap.add_argument("--max-weak-drop", type=float, default=0.0)
    a = ap.parse_args()
    val = {r["id"]: r for r in load_split(a.data_dir, "val")}
    recs = [json.loads(l) for l in open(a.logs, encoding="utf-8") if l.strip()]
    out, old_pass, new_pass, changed, unscored_total = [], 0, 0, [], 0
    gains, reasons, by_weak = [], {}, {}
    for r in recs:
        row = val[r["id"]]
        hist, orig = row["history"], clean_original(row["reply"])
        best, reason, rows, uns = decide(r, hist, orig, a.min_gain, max_weak_drop=a.max_weak_drop)
        unscored_total += uns
        new = dict(r)
        new.update(improved=best["text"] if best else None, review_required=best is None,
                   verification_status="pass" if best else "review_required", reason=reason,
                   ratings_after=best["after"] if best else None, ranking_version="v3_offline_rerank")
        new["G2"] = dict(r["G2"], ranked=rows)
        out.append(new)
        was = not r["review_required"]
        old_pass += was
        new_pass += best is not None
        if was != (best is not None) or (was and best and r["improved"] != best["text"]):
            changed.append((r["id"], "pass" if was else "review", "pass" if best else "review"))
        reasons[reason] = reasons.get(reason, 0) + 1
        k = len(split_dims(r["ratings_before"])[0]); by_weak.setdefault(k, [0, 0]); by_weak[k][1] += 1; by_weak[k][0] += best is not None
        gains.append(best["gain_weak"] if best else 0.0)  # a review flag outputs the ORIGINAL reply: gain 0
    n = len(recs)
    print(f"old rules: pass {old_pass}/{n} ({old_pass/n:.0%}) | v3 rules: pass {new_pass}/{n} ({new_pass/n:.0%}) | review {n-new_pass}")
    print("v3 reasons:", reasons, "| by #weak dims:", {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_weak.items())})
    acc = [g for g in gains if g > 0]
    print(f"system-level mean gain over ALL {n} dialogues (review = original, gain 0): {sum(gains)/n:.3f} | over accepted only: {statistics.mean(acc):.3f}" if acc else "")
    print("decisions that changed vs the log:", len(changed))
    for c in changed: print("  ", c)
    print("candidates needing a score that the old verifier had rejected (not usable offline):", unscored_total)
    secs = [r["seconds"] for r in recs if r.get("seconds")]
    if secs:
        print(f"latency: mean {statistics.mean(secs):.2f}s | median {statistics.median(secs):.2f}s | first (warm-up) {secs[0]:.2f}s | mean without first {statistics.mean(secs[1:]):.2f}s")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            for r in out: f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
        print("saved", a.out)


if __name__ == "__main__":
    main()
