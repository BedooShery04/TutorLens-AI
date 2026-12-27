"""Stand-in frozen evaluator for Member 6 (TF-IDF + Logistic Regression, 4 independent heads).

WHY: Member 6 must rank/verify generated candidates with a frozen evaluator. This one is trained by
Member 6 on TRAIN only, tuned on VAL only (test is never loaded), so the pipeline is self-contained.
It is a PROXY: it reads the reply text only, so it is weaker than the context-aware DeBERTa evaluator.
Same interface as the team evaluator: predict_batch(histories, replies) -> (B, 4, 3) log-probabilities.

Train:  python proxy_evaluator.py --data-dir DATA --out checkpoints/proxy_evaluator.joblib
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent
from src.generation.common import DIMS, load_split
from src.generation.postprocess import clean_original


class ProxyEvaluator:
    def __init__(self, word_vec, char_vec, heads, meta):
        self.word_vec, self.char_vec, self.heads, self.meta = word_vec, char_vec, heads, meta

    def _x(self, replies):
        replies = [clean_original(r) for r in replies]
        return hstack([self.word_vec.transform(replies), self.char_vec.transform(replies)]).tocsr()

    def predict_batch(self, histories, replies):
        x = self._x(replies)
        out = np.zeros((len(replies), 4, 3))
        for j, d in enumerate(DIMS):
            out[:, j, :] = np.log(np.clip(self.heads[d].predict_proba(x), 1e-9, 1.0))
        return out

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


def load_or_train(path, data_dir):
    """Load a cached evaluator; if it is missing or was pickled by another scikit-learn version, retrain
    from train/val (takes seconds) and cache it again. Keeps the pipeline reproducible on any machine."""
    path = Path(path)
    if path.exists():
        try:
            ev = ProxyEvaluator.load(path)
            ev.predict_batch([""], ["Check step two."])  # smoke test: fails on version mismatch
            return ev
        except Exception as e:
            print(f"[proxy evaluator] cached file unusable ({type(e).__name__}); retraining from train/val ...")
    import src.generation.proxy_evaluator as _m  # keep the pickle class path stable
    _m.train(data_dir, path)
    return ProxyEvaluator.load(path)


def _xy(rows, dim):
    keep = [r for r in rows if r["labels"].get(dim) is not None]  # missing labels are ignored, never "No"
    return [r["reply"] for r in keep], np.array([r["labels"][dim] for r in keep])


def train(data_dir, out_path, seed=42):
    tr, va = load_split(data_dir, "train"), load_split(data_dir, "val")  # test is never touched
    word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)
    clean = lambda rows: [clean_original(r["reply"]) for r in rows]
    word_vec.fit(clean(tr))  # vocabulary from train only
    char_vec.fit(clean(tr))
    feats = lambda rows: hstack([word_vec.transform(clean(rows)), char_vec.transform(clean(rows))]).tocsr()
    xtr_all, xva_all = feats(tr), feats(va)

    heads, report = {}, {}
    for d in DIMS:
        itr = [i for i, r in enumerate(tr) if r["labels"].get(d) is not None]  # missing labels are skipped, never "No"
        iva = [i for i, r in enumerate(va) if r["labels"].get(d) is not None]
        ytr = np.array([tr[i]["labels"][d] for i in itr]); yva = np.array([va[i]["labels"][d] for i in iva])
        xtr, xva = xtr_all[itr], xva_all[iva]
        base = DummyClassifier(strategy="most_frequent").fit(xtr, ytr)
        best = None
        for C in (0.1, 1, 10):
            for cw in (None, "balanced"):
                m = LogisticRegression(C=C, class_weight=cw, max_iter=2000, random_state=seed).fit(xtr, ytr)
                f1 = f1_score(yva, m.predict(xva), average="macro")
                if best is None or f1 > best[0]:
                    best = (f1, C, cw, m)
        f1, C, cw, m = best
        heads[d] = m
        report[d] = {"val_macro_f1": round(f1, 4), "val_acc": round(accuracy_score(yva, m.predict(xva)), 4),
                     "majority_macro_f1": round(f1_score(yva, base.predict(xva), average="macro"), 4),
                     "C": C, "class_weight": cw}
    ev = ProxyEvaluator(word_vec, char_vec, heads, {"seed": seed, "trained_on": "train", "tuned_on": "val", "report": report})
    ev.save(out_path)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default=str(ROOT / "checkpoints" / "proxy_evaluator.joblib"))
    a = ap.parse_args()
    import src.generation.proxy_evaluator as _self  # re-import so the pickle refers to 'proxy_evaluator.ProxyEvaluator', not '__main__'
    rep = _self.train(a.data_dir, a.out)
    print(json.dumps(rep, indent=2))
    print("macro-F1 average:", round(sum(v["val_macro_f1"] for v in rep.values()) / 4, 4), "| saved:", a.out)
