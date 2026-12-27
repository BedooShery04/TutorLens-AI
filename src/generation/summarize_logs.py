"""Summarize candidate_logs.jsonl into the G0/G1/G2/G3 comparison table (+ optional blinded human-review sheet).

    python summarize_logs.py --data-dir DATA --logs candidate_logs.jsonl --out-dir outputs [--review-sheet]

CAVEAT (state it in the report): the proxy evaluator both SELECTS (G3) and MEASURES here, so G3 numbers
are optimistic. The blinded human sheet is the independent check the guide asks for.
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from src.generation.common import DIMS, load_split
from src.generation.postprocess import clean_original
from src.generation.proxy_evaluator import load_or_train
from src.generation.rank_candidates import EvaluatorAdapter, HARD_REJECT, split_dims
from src.generation.verify import make_verifier


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--out-dir", default=str(ROOT / "outputs"))
    ap.add_argument("--proxy-path", default=None)
    ap.add_argument("--evaluator", choices=["proxy", "team"], default="proxy")
    ap.add_argument("--team-dir", default=None)
    ap.add_argument("--review-sheet", action="store_true")
    ap.add_argument("--review-examples", type=int, default=None, help="cap the sheet to N dialogues (e.g. 15 -> about 60 replies)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    val = {r["id"]: r for r in load_split(a.data_dir, "val")}
    from src.generation.evaluators import get_evaluator
    ev = get_evaluator(a.evaluator, a.data_dir, Path(a.logs).parent, a.team_dir, a.proxy_path)
    recs = [json.loads(l) for l in open(a.logs, encoding="utf-8") if l.strip()]
    acc = {m: {"n": 0, "valid": 0, "gain": [], "E": {d: [] for d in DIMS}, "words": []} for m in ("G0", "G1", "G2", "G3")}
    g3 = {"pass": 0, "review": 0, "skipped_all_yes": 0}
    sheet_items = []

    for r in recs:
        row = val[r["id"]]
        hist, orig = row["history"], clean_original(row["reply"])
        weak, _ = split_dims(r["ratings_before"])
        if not weak:
            g3["skipped_all_yes"] += 1
            continue
        verify = make_verifier(hist, orig)
        e0 = ev.score(hist, [orig])[0]
        for d in DIMS:
            acc["G0"]["E"][d].append(e0[d])
        acc["G0"]["n"] += 1; acc["G0"]["valid"] += 1; acc["G0"]["words"].append(len(orig.split()))

        def add(method, cands):
            texts = [c for c in cands if c["text"]]
            if not texts:
                return
            es = ev.score(hist, [c["text"] for c in texts])
            for c, e in zip(texts, es):
                ok = not (HARD_REJECT & set(c["flags"])) and verify(c["text"])["ok"]
                acc[method]["n"] += 1; acc[method]["valid"] += int(ok); acc[method]["words"].append(len(c["text"].split()))
                if ok:
                    acc[method]["gain"].append(sum(e[d] - e0[d] for d in weak))
                    for d in DIMS:
                        acc[method]["E"][d].append(e[d])

        add("G1", r["G1"]["candidates"])
        add("G2", [{"text": x["text"], "flags": x["flags"]} for x in r["G2"]["ranked"]])
        if r["improved"]:
            g3["pass"] += 1
            e = ev.score(hist, [r["improved"]])[0]
            acc["G3"]["n"] += 1; acc["G3"]["valid"] += 1; acc["G3"]["words"].append(len(r["improved"].split()))
            acc["G3"]["gain"].append(sum(e[d] - e0[d] for d in weak))
            for d in DIMS:
                acc["G3"]["E"][d].append(e[d])
        else:
            g3["review"] += 1

        if a.review_sheet and r["improved"]:  # sheet focuses on cases where the system claims an improvement
            pool = [("G0", orig)]
            g1 = [c for c in r["G1"]["candidates"] if c["text"] and verify(c["text"])["ok"]]
            g2 = [x for x in r["G2"]["ranked"] if x["text"] and not x["rejected"]]
            if g1: pool.append(("G1", g1[0]["text"]))
            if g2: pool.append(("G2", g2[0]["text"]))
            if r["improved"]: pool.append(("G3", r["improved"]))
            sheet_items.append((r["id"], hist, pool))

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for m, v in acc.items():
        rows.append({"method": m, "replies": v["n"], "valid_rate": round(v["valid"] / v["n"], 3) if v["n"] else None,
                     "avg_words": round(mean(v["words"]), 1),
                     "mean_gain_on_weak_dims": round(mean(v["gain"]), 3) if m != "G0" else 0.0,
                     **{f"E_{d}": round(mean(v["E"][d]), 3) for d in DIMS}})
    with open(out / "metrics_dev.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("method | replies | valid_rate | avg_words | gain_weak | E_ident E_loc E_guid E_act")
    for x in rows:
        print(f"{x['method']:>4} | {x['replies']:>4} | {x['valid_rate']} | {x['avg_words']} | {x['mean_gain_on_weak_dims']} | "
              + " ".join(str(x[f'E_{d}']) for d in DIMS))
    tot = g3["pass"] + g3["review"]
    if tot:
        sys_gain = sum(acc["G3"]["gain"]) / tot
        print(f"\nSYSTEM LEVEL over all {tot} dialogues (a review flag outputs the original reply = gain 0): mean gain on weak dims {sys_gain:.3f} "
              f"(accepted-only G3 row above averages {mean(acc['G3']['gain']):.3f} over {acc['G3']['n']} replies and is optimistic)")
    print(f"\nG3 (ranking+checks): pass={g3['pass']}/{tot} ({g3['pass']/tot:.0%}) | review flag={g3['review']}/{tot} | skipped (already all Yes)={g3['skipped_all_yes']}" if tot else "\nno rows with weak dims")
    print("valid_rate = no hard flag AND arithmetic/number-grounding check passed. E_* = evaluator expected score in [0,2].")

    if a.review_sheet:
        rng = random.Random(a.seed); items, key = [], []
        if a.review_examples:
            rng.shuffle(sheet_items); sheet_items = sheet_items[: a.review_examples]
        for pid, hist, pool in sheet_items:
            merged = {}
            for m, text in pool:  # identical text from two methods (e.g. G2 pick == G3 pick) is shown once
                merged.setdefault(text, []).append(m)
            pool = [("+".join(ms), text) for text, ms in merged.items()]
            rng.shuffle(pool)
            for k, (m, text) in enumerate(pool):
                rid = f"R{len(items)+1:03d}"
                items.append({"item": rid, "dialogue_tail": hist[-600:].replace("\n", " "), "reply": text,
                              "identification_0_1_2": "", "location_0_1_2": "", "guidance_0_1_2": "",
                              "actionability_0_1_2": "", "math_correct_y_n": "", "reveals_answer_y_n": ""})
                key.append({"item": rid, "dialogue_id": pid, "method": m})
        rng.shuffle(items)
        for name, data in (("human_review_sheet.csv", items), ("human_review_KEY_do_not_open.csv", key)):
            with open(out / name, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0].keys())); w.writeheader(); w.writerows(data)
        print(f"review sheet: {len(items)} blinded items -> {out/'human_review_sheet.csv'} (key kept separate)")


if __name__ == "__main__":
    main()
