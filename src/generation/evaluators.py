"""One place to choose the frozen evaluator used for ranking and measurement.

    none  -> no evaluator (suggestions are never marked verified)
    proxy -> Member 6's stand-in (TF-IDF + LR, auto-trained)
    team  -> Member 4's RoBERTa evaluator (needs --team-dir pointing at their `member4/` folder)
"""
from pathlib import Path

from src.generation.rank_candidates import EvaluatorAdapter


def get_evaluator(kind, data_dir=None, cache_dir=None, team_dir=None, proxy_path=None):
    if kind == "none":
        return None
    if kind == "proxy":
        from src.generation.proxy_evaluator import load_or_train
        path = proxy_path or str(Path(cache_dir or ".") / "proxy_evaluator.joblib")
        return EvaluatorAdapter(load_or_train(path, data_dir).predict_batch)
    if kind == "team":
        if not team_dir:
            raise ValueError("--evaluator team needs --team-dir (the folder produced by Member 4's notebook)")
        from src.generation.team_evaluator import TeamEvaluator
        return EvaluatorAdapter(TeamEvaluator(team_dir).predict_batch)
    raise ValueError(f"unknown evaluator kind: {kind}")
