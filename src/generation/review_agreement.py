"""Inter-rater agreement + results by method from two FILLED sheets and the KEY.

    python review_agreement.py --a review_sheet_rater_A.csv --b review_sheet_rater_B.csv --key review_KEY_do_not_open_until_rated.csv
Ratings: 0/1/2 per dimension -> quadratic weighted kappa; y/n columns -> Cohen's kappa. Plus % exact agreement.
"""
import argparse
import csv
import statistics

DIM_COLS = ["identification_0_1_2", "location_0_1_2", "guidance_0_1_2", "actionability_0_1_2"]
YN_COLS = ["math_correct_y_n_unsure", "reveals_final_answer_y_n"]


def kappa(x, y, labels, weighted):
    n = len(x)
    if n == 0: return float("nan")
    k = len(labels); idx = {l: i for i, l in enumerate(labels)}
    obs = [[0.0] * k for _ in range(k)]
    for a, b in zip(x, y): obs[idx[a]][idx[b]] += 1
    rows = [sum(r) for r in obs]; cols = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    w = lambda i, j: ((i - j) ** 2 / (k - 1) ** 2) if weighted else (0.0 if i == j else 1.0)
    num = sum(w(i, j) * obs[i][j] for i in range(k) for j in range(k))
    den = sum(w(i, j) * rows[i] * cols[j] / n for i in range(k) for j in range(k))
    return 1.0 - num / den if den else float("nan")


def load(path):
    return {r["item_id"]: r for r in csv.DictReader(open(path, encoding="utf-8-sig"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); ap.add_argument("--key", required=True)
    o = ap.parse_args()
    A, B = load(o.a), load(o.b)
    key = {r["item_id"]: r for r in csv.DictReader(open(o.key, encoding="utf-8-sig"))}
    ids = [i for i in A if i in B and all(A[i][c].strip() and B[i][c].strip() for c in DIM_COLS + YN_COLS)]
    print(f"items rated by both: {len(ids)} of {len(A)}")
    for c in DIM_COLS:
        x = [A[i][c].strip() for i in ids]; y = [B[i][c].strip() for i in ids]
        print(f"{c:24s} exact agreement {sum(a==b for a,b in zip(x,y))/len(ids):.0%} | quadratic weighted kappa {kappa(x,y,['0','1','2'],True):.2f}")
    for c in YN_COLS:
        x = [A[i][c].strip().lower() for i in ids]; y = [B[i][c].strip().lower() for i in ids]
        labels = sorted(set(x) | set(y))
        print(f"{c:24s} exact agreement {sum(a==b for a,b in zip(x,y))/len(ids):.0%} | Cohen kappa {kappa(x,y,labels,False):.2f}")
    print("\nmean rating (average of both raters) by method; reveals-answer rate")
    by = {}
    for i in ids:
        for m in key[i]["methods"].split("+"):
            by.setdefault(m, []).append(i)
    for m, lst in sorted(by.items()):
        means = [statistics.mean(int(A[i][c]) + int(B[i][c]) for i in lst) / 2 for c in DIM_COLS]
        leak = statistics.mean((A[i]["reveals_final_answer_y_n"].lower() == "y") + (B[i]["reveals_final_answer_y_n"].lower() == "y") for i in lst) / 2
        print(f"{m:30s} n={len(lst):3d} " + " ".join(f"{c.split('_')[0][:5]}={v:.2f}" for c, v in zip(DIM_COLS, means)) + f" reveals={leak:.0%}")


if __name__ == "__main__":
    main()
