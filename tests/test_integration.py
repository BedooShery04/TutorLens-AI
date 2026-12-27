"""Offline smoke and actual Run A replay; no neural mocks presented as trained output."""
import csv,json
from pathlib import Path
import numpy as np
from src.inference.evaluator import ROOT,TASKS,checked_logits,load_evaluator,probabilities
from src.generation.rank_candidates import EvaluatorAdapter
from src.generation.common import load_split

def main():
    data=ROOT/"data/processed"
    train=load_split(data,"train"); val=load_split(data,"val")
    assert not ({r["conversation_id"] for r in train}&{r["conversation_id"] for r in val})
    assert not ({r["history"] for r in train}&{r["history"] for r in val})
    assert not (data/"test.jsonl").exists()
    pred=load_evaluator("A")
    logits=checked_logits(pred,[r["history"] for r in val],[r["reply"] for r in val])
    p=probabilities(logits); np.testing.assert_allclose(p.sum(-1),1)
    rows=list(csv.DictReader((ROOT/"results/run_A/val_logits.csv").open()))
    lookup={(r["id"],r["model"]):[float(r[f"logit_{i}"]) for i in range(3)] for r in rows}
    expected=np.array([[lookup[(r["id"],t)] for t in TASKS] for r in val])
    np.testing.assert_allclose(logits,expected,atol=1e-8,rtol=1e-7)
    adapter=EvaluatorAdapter(pred)
    assert tuple(adapter.classes(val[0]["history"],val[0]["reply"]))==TASKS
    for run in "BCDE":
        try: load_evaluator(run)
        except FileNotFoundError: pass
        else: raise AssertionError("Missing checkpoint should fail closed: "+run)
    print(f"PASS: split isolation, Run A replay of {len(val)} rows × 4 tasks, adapter contract, missing checkpoint handling")
    print("Max saved-logit difference:",float(np.max(np.abs(logits-expected))))
if __name__=="__main__":main()
