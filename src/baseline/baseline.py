import json, csv, warnings
from pathlib import Path
from io import StringIO
import numpy as np
import joblib
import sklearn
from threadpoolctl import threadpool_limits

TASKS = ('identification', 'location', 'guidance', 'actionability')
CLASSES = (0, 1, 2)
CLASS_NAMES = ('No', 'To some extent', 'Yes')

def load_rows(payload, path, *, labeled=False, split=None):
    rows = []
    with StringIO(payload.decode("utf-8")) as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row.get("id"), str) or not row["id"]:
                raise ValueError(f"{path}:{line_no}: invalid id")
            for key in ("history", "reply"):
                if not isinstance(row.get(key), str):
                    raise ValueError(f"{path}:{line_no}: {key} must be a string")
            if not row["reply"].strip():
                raise ValueError(f"{path}:{line_no}: empty reply")
            if split is not None:
                if row.get("split") != split:
                    raise ValueError(f"{path}:{line_no}: expected split={split}")
                if not isinstance(row.get("conversation_id"), str) or not row["conversation_id"]:
                    raise ValueError(f"{path}:{line_no}: invalid conversation_id")
            if labeled:
                labels = row.get("labels")
                if not isinstance(labels, dict):
                    raise ValueError(f"{path}:{line_no}: labels must be a dictionary")
                for task in TASKS:
                    y = labels.get(task)
                    if y is not None and (type(y) is not int or y not in CLASSES):
                        raise ValueError(f"{path}:{line_no}: invalid {task} label {y}")
            rows.append(row)
    if not rows:
        raise ValueError(f"Empty data: {path}")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate IDs: {path}")
    return rows


def text_input(history, reply, mode):
    if not isinstance(history, str) or not isinstance(reply, str):
        raise TypeError("history and reply must be strings")
    if mode == "context":
        # Explicit separator; do not concatenate metadata or other labels.
        return f"[HISTORY]\n{history}\n[REPLY]\n{reply}"
    if mode == "reply":
        return reply
    raise ValueError(f"Unknown text mode: {mode}")


def align_proba(raw, classes):
    """Map model classes to the fixed [0, 1, 2] order; absent classes get zero."""
    raw = np.asarray(raw, dtype=float)
    result = np.zeros((len(raw), 3), dtype=float)
    for j, c in enumerate(classes):
        if int(c) not in CLASSES:
            raise ValueError(f"Unexpected model class: {c}")
        result[:, int(c)] = raw[:, j]
    return result


def prediction_rows(rows, probs, *, with_gold=False):
    if probs.shape != (len(rows), len(TASKS), 3):
        raise ValueError(f"Unexpected probability shape: {probs.shape}")
    results = []
    for i, row in enumerate(rows):
        rec = {"id": row["id"]}
        for t, task in enumerate(TASKS):
            p = probs[i, t]
            rec[f"{task}_pred"] = int(p.argmax())
            if with_gold:
                rec[f"{task}_true"] = row.get("labels", {}).get(task)
            for c in CLASSES:
                rec[f"{task}_prob{c}"] = float(p[c])
        results.append(rec)
    return results


def write_csv(path, records):
    if not records:
        raise ValueError(f"No rows for {path}")
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def load_baseline(path):
    """Only load a trusted local joblib file."""
    bundle = joblib.load(path)
    if tuple(bundle["tasks"]) != TASKS or tuple(bundle["classes"]) != CLASSES:
        raise ValueError("Incompatible model bundle contract")
    if bundle["sklearn_version"] != sklearn.__version__:
        warnings.warn(f"Trained with scikit-learn {bundle['sklearn_version']}; "
                      f"running {sklearn.__version__}. Use pinned requirements.")
    return bundle


def predict_batch(bundle, histories, replies):
    """Return class probabilities with shape (N, 4, 3), in contract order."""
    if isinstance(histories, str) or isinstance(replies, str):
        raise TypeError("Use sequences of strings, not a single string")
    histories, replies = list(histories), list(replies)
    if len(histories) != len(replies):
        raise ValueError("histories and replies must have equal length")
    if not histories:
        return np.empty((0, 4, 3), dtype=float)
    if any(not isinstance(h, str) or not isinstance(r, str) or not r.strip()
           for h, r in zip(histories, replies)):
        raise ValueError("Each history and nonempty reply must be strings")
    probs = []
    for task in TASKS:
        entry = bundle["heads"][task]
        if entry["family"] == "majority":
            X = np.zeros((len(replies), 1))
        else:
            X = [text_input(h, r, entry["mode"]) for h, r in zip(histories, replies)]
        model = entry["pipeline"]
        probs.append(align_proba(model.predict_proba(X), entry["classes"]))
    return np.stack(probs, axis=1)


def evaluate_reply(bundle, history, reply):
    p = predict_batch(bundle, [history], [reply])[0]
    return {
        "ratings": {task: {
            "class_id": int(p[i].argmax()),
            "label": CLASS_NAMES[int(p[i].argmax())],
            "confidence": float(p[i].max()),
            "probabilities": p[i].tolist(),
        } for i, task in enumerate(TASKS)},
        "model_version": bundle["version"], "calibrated": False, "truncated": False,
    }


class BaselineEvaluator:
    def __init__(self, model_path):
        self.bundle = load_baseline(model_path)

    def predict_batch(self, histories, replies):
        return predict_batch(self.bundle, histories, replies)

    def predict_logits(self, histories, replies):
        return np.log(np.clip(self.predict_batch(histories, replies), 1e-15, 1.0))

    def evaluate(self, history, reply):
        return evaluate_reply(self.bundle, history, reply)


def inference_cli():
    import argparse
    p = argparse.ArgumentParser(description="TutorLens Member 2 inference")
    p.add_argument("command", choices=["predict", "demo"])
    p.add_argument("--model", default="outputs/baseline.joblib")
    p.add_argument("--input")
    p.add_argument("--output")
    p.add_argument("--history")
    p.add_argument("--reply")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        evaluator = BaselineEvaluator(args.model)
        if args.command == "predict":
            if not args.input or not args.output:
                p.error("predict requires --input and --output")
            rows = load_rows(Path(args.input).read_bytes(), args.input)
            probs = evaluator.predict_batch([r["history"] for r in rows], [r["reply"] for r in rows])
            write_csv(args.output, prediction_rows(rows, probs))
        else:
            if args.history is None or args.reply is None:
                p.error("demo requires --history and --reply")
            print(json.dumps(evaluator.evaluate(args.history, args.reply), indent=2))

if __name__ == "__main__":
    inference_cli()
