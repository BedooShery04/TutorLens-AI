"""Blinded human-review sheets from the FINAL logs (v3), for two independent raters.

Per dialogue the sheet holds up to three replies: G0 original, G1 (first rewrite candidate), and the SYSTEM output
(the accepted reply, or - when the system raised a review flag - the best candidate it would have suggested,
so that rejected cases are rated too). Identical texts are merged. The rater sees the FULL dialogue, never the
method, the status or the tutor model. Two files with different random order are written, plus a KEY file.

    python build_review_sheet.py --data-dir DATA --logs candidate_logs_v3.jsonl --out-dir review --n-dialogues 20
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from src.generation.common import load_split
from src.generation.postprocess import clean_original

COLS = ["item_id", "dialogue", "tutor_reply", "identification_0_1_2", "location_0_1_2", "guidance_0_1_2",
        "actionability_0_1_2", "math_correct_y_n_unsure", "reveals_final_answer_y_n", "notes"]


def system_output(r):
    if r.get("improved"):
        return r["improved"], "system_accepted"
    scored = [x for x in r["G2"]["ranked"] if not x.get("rejected") and "score" in x]
    if scored:
        return max(scored, key=lambda x: x["score"])["text"], "system_review_best_candidate"
    alive = [x for x in r["G2"]["ranked"] if x["text"]]
    return (alive[0]["text"], "system_review_unscored") if alive else (None, "system_none")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--out-dir", default="review")
    ap.add_argument("--n-dialogues", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    val = {r["id"]: r for r in load_split(a.data_dir, "val")}
    recs = [json.loads(l) for l in open(a.logs, encoding="utf-8") if l.strip()]
    rng = random.Random(a.seed)
    acc = [r for r in recs if not r["review_required"]]; rev = [r for r in recs if r["review_required"]]
    rng.shuffle(acc); rng.shuffle(rev)
    k_rev = min(len(rev), max(1, round(a.n_dialogues * len(rev) / len(recs))))  # keep the accepted/review proportion
    chosen = acc[: a.n_dialogues - k_rev] + rev[:k_rev]
    items = []
    for r in chosen:
        hist = val[r["id"]]["history"].strip()
        texts = {}
        orig = clean_original(val[r["id"]]["reply"])
        texts.setdefault(orig, []).append("G0_original")
        g1 = (r.get("G1", {}).get("candidates") or [{}])[0].get("text")
        if g1: texts.setdefault(g1, []).append("G1_generic_rewrite")
        s, tag = system_output(r)
        if s: texts.setdefault(s, []).append(tag)
        for t, methods in texts.items():
            items.append(dict(dialogue=hist, tutor_reply=t, dialogue_id=r["id"], methods="+".join(methods)))
    for i, it in enumerate(items): it["item_id"] = f"R{i+1:03d}"
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    for rater in ("A", "B"):
        order = items[:]; random.Random(a.seed + ord(rater)).shuffle(order)
        with open(out / f"review_sheet_rater_{rater}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore"); w.writeheader()
            for it in order: w.writerow({**it, **{c: "" for c in COLS[3:]}})
    with open(out / "review_KEY_do_not_open_until_rated.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "dialogue_id", "methods"], extrasaction="ignore"); w.writeheader()
        for it in items: w.writerow(it)
    print(f"{len(chosen)} dialogues ({len(chosen)-k_rev} accepted, {k_rev} review-flag) -> {len(items)} blinded items -> {out}")


if __name__ == "__main__":
    main()
