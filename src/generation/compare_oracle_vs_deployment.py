"""Oracle (gold ratings) vs deployment (evaluator-predicted ratings) experiment.

Run generate.py twice on the same 60 dialogues:
    python generate.py ... --evaluator team --team-dir T --ratings-source gold      --out oracle/candidate_logs.jsonl
    python generate.py ... --evaluator team --team-dir T --ratings-source evaluator --out deploy/candidate_logs.jsonl
then:
    python compare_oracle_vs_deployment.py --oracle oracle/candidate_logs.jsonl --deploy deploy/candidate_logs.jsonl
"""
import argparse
import json
import statistics

DIMS = ["identification", "location", "guidance", "actionability"]


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def stats(rs):
    n = len(rs)
    ps = [r for r in rs if not r["review_required"] and r["reason"] == "evaluator_improved"]
    unneeded = [r for r in rs if r["reason"] == "all_dimensions_yes"]
    gains = []
    for r in rs:
        if r in ps and r.get("scores_after") and r.get("scores_before"):
            weak = [d for d in DIMS if r["ratings_before"][d] is not None and r["ratings_before"][d] < 2]
            gains.append(sum(r["scores_after"][d] - r["scores_before"][d] for d in weak))
        else:
            gains.append(0.0)
    secs = [r["seconds"] for r in rs if r.get("seconds")]
    return dict(n=n, accepted=len(ps), accept_rate=len(ps) / n, no_change_needed=len(unneeded), review=n - len(ps) - len(unneeded),
                system_gain=sum(gains) / n, mean_s=statistics.mean(secs) if secs else float("nan"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--oracle", required=True); ap.add_argument("--deploy", required=True)
    o = ap.parse_args()
    O, D = load(o.oracle), load(o.deploy)
    for name, rs in (("oracle (gold)", O), ("deployment (predicted)", D)):
        s = stats(rs)
        print(f"{name:24s} accepted {s['accepted']}/{s['n']} ({s['accept_rate']:.0%}) | already-all-Yes {s['no_change_needed']} | review {s['review']} | mean gain over all dialogues {s['system_gain']:.3f} | {s['mean_s']:.1f}s")
    by_id = {r["id"]: r for r in O}
    agree = tot = weak_agree = 0
    for r in D:
        g = by_id.get(r["id"])
        if not g: continue
        for d in DIMS:
            tot += 1; agree += r["ratings_before"][d] == g["ratings_before"][d]
        weak_agree += ({d for d in DIMS if r["ratings_before"][d] < 2} == {d for d in DIMS if g["ratings_before"][d] < 2})
    print(f"predicted vs gold rating of the ORIGINAL reply: exact class agreement {agree/tot:.0%} | identical weak-dimension set in {weak_agree}/{len(D)} dialogues")


if __name__ == "__main__":
    main()
