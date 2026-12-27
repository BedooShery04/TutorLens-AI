"""Member 1: build deterministic, group-safe train/val/test splits from the BEA MRBench dev set."""
import json, hashlib, re, collections, sys, argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

DIMS = ["identification", "location", "guidance", "actionability"]
RAW_KEYS = {"identification": "Mistake_Identification", "location": "Mistake_Location",
            "guidance": "Providing_Guidance", "actionability": "Actionability"}
LABEL_MAP = {"No": 0, "To some extent": 1, "Yes": 2}
SEED = 42

def norm(t):  # whitespace/NBSP normalisation only: keeps math symbols and negations
    return re.sub(r"[ \t\u00a0]+", " ", t.replace("\r", "")).strip()

def rows_from(path, labelled=True):
    data = json.load(open(path, encoding="utf-8")); rows = []
    for d in data:
        for tid, r in d["tutor_responses"].items():
            row = {"id": f'{d["conversation_id"]}__{tid}', "conversation_id": d["conversation_id"],
                   "tutor_id": tid,  # analysis only, never a model input
                   "history": norm(d["conversation_history"]), "reply": norm(r["response"])}
            ann = r.get("annotation") or {}
            row["labels"] = {k: LABEL_MAP.get(ann.get(RAW_KEYS[k])) for k in DIMS} if labelled else {k: None for k in DIMS}
            rows.append(row)
    return rows

def group_ids(rows):
    """Conversations sharing an identical history text are merged into one group."""
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    by_hist = {}
    for r in rows:
        find(r["conversation_id"])
        h = r["history"]
        if h in by_hist: parent[find(r["conversation_id"])] = find(by_hist[h])
        else: by_hist[h] = r["conversation_id"]
    return [find(r["conversation_id"]) for r in rows]

def main(raw, out, test_raw):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rows = rows_from(raw); groups = group_ids(rows)
    df = pd.DataFrame({"i": range(len(rows)), "g": groups})
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    tr, rest = next(gss.split(df, groups=df.g))
    sub = df.iloc[rest].reset_index(drop=True)
    v, t = next(GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED).split(sub, groups=sub.g))
    split = {}
    for i in tr: split[i] = "train"
    for i in sub.iloc[v].i: split[i] = "val"
    for i in sub.iloc[t].i: split[i] = "test"
    for i, r in enumerate(rows): r["split"] = split[i]
    for s in ["train", "val", "test"]:
        with open(out / f"{s}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                if r["split"] == s: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    pd.DataFrame([{"id": r["id"], "conversation_id": r["conversation_id"], "split": r["split"]} for r in rows]).to_csv(out / "splits.csv", index=False)
    json.dump({"order": DIMS, "classes": {"0": "No", "1": "To some extent", "2": "Yes"}, "missing": None}, open(out / "label_map.json", "w"), indent=2)
    json.dump({"fields": {"id": "str", "conversation_id": "str", "tutor_id": "str (analysis only)", "history": "str",
               "reply": "str", "labels": {k: "int 0/1/2 or null" for k in DIMS}, "split": "train|val|test"}}, open(out / "schema.json", "w"), indent=2)
    if test_raw and Path(test_raw).exists():
        ext = rows_from(test_raw, labelled=False)
        with open(out / "external_test_unlabeled.jsonl", "w", encoding="utf-8") as f:
            for r in ext: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest = {"seed": SEED, "source_sha256": hashlib.sha256(open(raw, "rb").read()).hexdigest(),
                "n_dialogues": len({r["conversation_id"] for r in rows}), "n_rows": len(rows)}
    json.dump(manifest, open(out / "manifest.json", "w"), indent=2)
    audit(rows, out, manifest)

def audit(rows, out, manifest):
    df = pd.DataFrame([{**{k: r["labels"][k] for k in DIMS}, "split": r["split"], "tutor": r["tutor_id"], "cid": r["conversation_id"],
                        "reply": r["reply"], "history": r["history"]} for r in rows])
    L = ["# Data audit", f"\nSource SHA-256: `{manifest['source_sha256']}`  \nSeed: {SEED}  \nDialogues: {manifest['n_dialogues']}, rows: {manifest['n_rows']}\n",
         "## Split sizes (rows / dialogues)\n", "| split | rows | dialogues |\n|---|---|---|"]
    for s, g in df.groupby("split"): L.append(f"| {s} | {len(g)} | {g.cid.nunique()} |")
    L += ["", "## Class distribution per dimension and split (No/Some/Yes)\n", "| dimension | split | 0 | 1 | 2 |", "|---|---|---|---|---|"]
    for d in DIMS:
        for s in ["train", "val", "test"]:
            vc = df[df.split == s][d].value_counts()
            L.append(f"| {d} | {s} | {vc.get(0,0)} | {vc.get(1,0)} | {vc.get(2,0)} |")
    ov = set(df[df.split == "train"].cid) & (set(df[df.split == "val"].cid) | set(df[df.split == "test"].cid)) | (set(df[df.split == "val"].cid) & set(df[df.split == "test"].cid))
    dup = df.duplicated(["history", "reply"]).sum()
    L += ["", "## Checks", f"- Dialogues in more than one split: **{len(ov)}**", f"- Duplicate (history, reply) pairs: **{dup}**",
          f"- Empty replies: **{(df.reply.str.len()==0).sum()}**", f"- Missing labels: **{int(df[DIMS].isna().sum().sum())}** (none are converted to 'No')",
          f"- Rows per tutor: { {k:int(v) for k,v in df.tutor.value_counts().items()} }", "- No documented removals: every raw row is kept.",
          "- `external_test_unlabeled.jsonl` (official test) has **no gold labels** so no metric can be computed on it."]
    open(out / "data_audit.md", "w", encoding="utf-8").write("\n".join(L))

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--raw", default="data/raw/mrbench_v3_devset.json")
    a.add_argument("--out", default="private_data/processed"); a.add_argument("--test_raw", default="data/raw/mrbench_v3_testset.json")
    x = a.parse_args(); main(x.raw, x.out, x.test_raw)
