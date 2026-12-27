"""Common raw-logit interface. Run A uses log probabilities, not raw classifier scores."""
from pathlib import Path
import numpy as np
TASKS=("identification","location","guidance","actionability")
LABELS=("No","To some extent","Yes")
ROOT=Path(__file__).resolve().parents[2]

def load_evaluator(run="A", root=ROOT):
    folder=Path(root)/"checkpoints"/f"run_{run}"
    if run=="A":
        from src.baseline.baseline import BaselineEvaluator
        return BaselineEvaluator(folder/"baseline.joblib").predict_logits
    if run=="B":
        from src.single_task.predict import SingleTaskEvaluator
        return SingleTaskEvaluator(folder).predict_batch
    if run in ("C","D","E"):
        from src.generation.team_evaluator import TeamEvaluator
        return TeamEvaluator(folder).predict_batch
    raise ValueError(f"Unknown run {run}")

def checked_logits(predict, histories, replies):
    if len(histories)!=len(replies): raise ValueError("Length mismatch")
    a=np.asarray(predict(histories,replies),dtype=float)
    if a.shape!=(len(replies),4,3) or not np.isfinite(a).all():
        raise ValueError(f"Invalid logits: {a.shape}")
    return a

def probabilities(logits):
    z=logits-logits.max(axis=-1,keepdims=True)
    e=np.exp(z)
    return e/e.sum(axis=-1,keepdims=True)

def evaluate(predict, histories, replies):
    p=probabilities(checked_logits(predict,histories,replies))
    return [{t:dict(label=LABELS[int(v.argmax())],class_id=int(v.argmax()),confidence=float(v.max()),
                    expected_score=float(v[1]+2*v[2]),probabilities=v.tolist())
             for t,v in zip(TASKS,row)} for row in p]
