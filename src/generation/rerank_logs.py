"""Re-rank candidates stored in candidate_logs.jsonl WITHOUT regenerating (no GPU needed).

Use it to (a) apply a ranking fix to old logs, (b) tune --min-gain on VAL and see the pass rate / sensitivity.
    python rerank_logs.py --data-dir DATA --logs candidate_logs.jsonl --out candidate_logs_v2.jsonl [--min-gain 0.25]
    python rerank_logs.py --data-dir DATA --logs candidate_logs.jsonl --sweep
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from src.generation.common import load_split
from src.generation.postprocess import clean_original
from src.generation.proxy_evaluator import load_or_train
from src.generation.rank_candidates import EvaluatorAdapter, rank_candidates, split_dims
from src.generation.verify import make_verifier


def rerank(rec, val, ev, min_gain):
    row = val[rec["id"]]
    orig = clean_original(row["reply"])
    cands = [{"text": x["text"], "flags": x["flags"]} for x in rec["G2"]["ranked"]]
    ranked = rank_candidates(cands, row["history"], rec["ratings_before"], ev, make_verifier(row["history"], orig),
                             min_gain=min_gain, original=orig)
    chosen, ok = ranked["chosen"], ranked["status"] == "pass"
    rec = dict(rec)
    rec.update(improved=chosen["text"] if chosen and ok else None,
               suggestion_unverified=chosen["text"] if chosen and not ok else None,
               ratings_after=chosen.get("after") if chosen else None, evaluator_baseline=ranked.get("baseline"),
               verification_status=ranked["status"], review_required=not ok, reason=ranked["reason"],
               ranking_version="v2_baseline_is_evaluator_score_of_original", min_gain=min_gain)
    rec["G2"] = dict(rec["G2"], ranked=ranked["ranked"])
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-gain", type=float, default=0.25)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--proxy-path", default=None)
    ap.add_argument("--evaluator", choices=["proxy", "team"], default="proxy")
    ap.add_argument("--team-dir", default=None)
    a = ap.parse_args()
    val = {r["id"]: r for r in load_split(a.data_dir, "val")}
    from src.generation.evaluators import get_evaluator
    ev = get_evaluator(a.evaluator, a.data_dir, Path(a.logs).parent, a.team_dir, a.proxy_path)
    recs = [json.loads(l) for l in open(a.logs, encoding="utf-8") if l.strip()]
    if a.sweep:
        for g in (0.0, 0.1, 0.25, 0.4, 0.6, 0.8, 1.0):
            n = sum(1 for r in recs if not rerank(r, val, ev, g)["review_required"])
            print(f"min_gain={g:<4} pass={n}/{len(recs)} ({n/len(recs):.0%})")
        return
    out = [rerank(r, val, ev, a.min_gain) for r in recs]
    n = sum(1 for r in out if not r["review_required"])
    by_weak = {}
    for r in out:
        k = len(split_dims(r["ratings_before"])[0]); by_weak.setdefault(k, [0, 0]); by_weak[k][1] += 1; by_weak[k][0] += (not r["review_required"])
    print(f"pass={n}/{len(out)} ({n/len(out):.0%}) | by #weak dims:", {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_weak.items())})
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
        print("saved:", a.out)


if __name__ == "__main__":
    main()
