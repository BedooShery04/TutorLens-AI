"""Independent split scoring. Explicit path required; no bundled test data."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score,accuracy_score,confusion_matrix
from src.inference.evaluator import TASKS,load_evaluator,checked_logits

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",choices=list("ABCDE"),required=True)
    p.add_argument("--data-file",type=Path,required=True)
    p.add_argument("--split",choices=["val","test"],required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    data=[json.loads(line) for line in a.data_file.read_text().splitlines() if line.strip()]
    if not data or any(r["split"]!=a.split for r in data): raise ValueError("Split mismatch")
    if len({r["id"] for r in data})!=len(data): raise ValueError("Duplicate sample IDs")
    pred=load_evaluator(a.run)
    logits=np.concatenate([checked_logits(pred,[r["history"] for r in b],[r["reply"] for r in b]) for b in (data[i:i+16] for i in range(0,len(data),16))])
    results=[]
    for j,t in enumerate(TASKS):
        y=np.array([r["labels"].get(t) if r["labels"].get(t) is not None else -100 for r in data])
        valid=y!=-100; gold=y[valid]; guess=logits[valid,j].argmax(-1)
        if not len(gold): raise ValueError("No valid labels for "+t)
        results.append(dict(model=a.run,task=t,n=int(valid.sum()),macro_f1=f1_score(gold,guess,average="macro",labels=[0,1,2],zero_division=0),accuracy=accuracy_score(gold,guess),lenient_macro_f1=f1_score(gold>0,guess>0,average="macro",labels=[False,True],zero_division=0)))
    a.output.mkdir(parents=True,exist_ok=False)
    with (a.output/"metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
    print(json.dumps(results,indent=2))
if __name__=="__main__": main()
