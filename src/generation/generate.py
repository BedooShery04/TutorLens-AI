"""Member 6 - evaluator-guided feedback generation.

Library entry point (for Member 8's POST /improve):
    generate_improved_feedback(history, reply, ratings=None, evaluator=None, generator=None, verify=None)

CLI (development, val only; --evaluator team uses Member 4's frozen evaluator):
    python generate.py --data-dir DATA --n 20 --out candidate_logs.jsonl [--model Qwen/Qwen2.5-3B-Instruct]

Single-reply demo (no data-dir needed, great for reviewing a concrete case with the team):
    python generate.py --history "..." --reply "..." --ratings '{"identification":0,...}' --evaluator none
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from src.generation.common import DIMS, generate, load_config, load_model, load_split, norm_history, pick_dev_subset
from src.generation.postprocess import clean_candidate, clean_original, dedupe
from src.generation.prompts import build_g1, build_g2, load_templates, pick_examples
from src.generation.rank_candidates import EvaluatorAdapter, rank_candidates, split_dims
from src.generation.verify import make_verifier


def resolve_revision(model, model_name):
    """Commit hash of the weights actually loaded. Newer transformers no longer fill config._commit_hash,
    so fall back to the local HF cache snapshot folder, then to the Hub API. Returns None only if all fail."""
    h = getattr(getattr(model, "config", None), "_commit_hash", None)
    if h:
        return h
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        snaps = Path(HF_HUB_CACHE) / ("models--" + model_name.replace("/", "--")) / "snapshots"
        ref = snaps.parent / "refs" / "main"
        if ref.exists():
            return ref.read_text().strip()
        dirs = sorted(snaps.iterdir(), key=lambda q: q.stat().st_mtime) if snaps.exists() else []
        if dirs:
            return dirs[-1].name
    except Exception:
        pass
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(model_name).sha
    except Exception:
        return None


class Generator:
    """Lazy-loading wrapper around the instruction-tuned LLM."""

    def __init__(self, config_path=None, model_name=None, train_rows=None):
        self.cfg = load_config(config_path or ROOT.parents[1] / "configs" / "generation" / "generation_config.json")
        if model_name:
            self.cfg["model_name"] = model_name
        self.tpl = load_templates()
        self.examples = pick_examples(train_rows, self.cfg["fewshot_k"], self.cfg["seed"]) if train_rows else []
        self.tok = self.model = None
        self.resolved_revision = None

    def raw_candidates(self, messages, seed):
        if self.model is None:
            self.tok, self.model = load_model(self.cfg)
            # pin what was actually used: the resolved HF commit hash is written to every log record
            self.resolved_revision = resolve_revision(self.model, self.cfg["model_name"])
        raw, _ = generate(self.tok, self.model, messages, self.cfg, seed, self.cfg["num_candidates"])
        return raw

    def candidates(self, history, reply, ratings, mode, seed):
        orig = clean_original(reply)
        msgs = build_g1(history, orig, self.tpl, self.examples) if mode == "G1" \
            else build_g2(history, orig, ratings, self.tpl, self.examples)
        raw = self.raw_candidates(msgs, seed)
        return raw, dedupe([clean_candidate(x) for x in raw])

    def candidates_retry(self, history, reply, ratings, rejections, seed):
        """Second G2 round: tell the model what went wrong in round 1 (opt-in, see config.retry_on_reject)."""
        from src.generation.prompts import build_g2_retry
        orig = clean_original(reply)
        msgs = build_g2_retry(history, orig, ratings, self.tpl, self.examples, rejections)
        raw = self.raw_candidates(msgs, seed)
        return raw, dedupe([clean_candidate(x) for x in raw])


def collect_rejections(ranked_rows, max_items=4):
    """Short, human-readable reasons from the first round, for the retry prompt and the log."""
    out = []
    for r in ranked_rows:
        if r.get("rejected") and r["rejected"] not in out:
            out.append(r["rejected"])
        if len(out) >= max_items:
            break
    return out


def generate_improved_feedback(history, reply, ratings=None, evaluator=None, generator=None,
                               verify=None, seed=42, with_g1=False, min_gain=0.25,
                               min_per_weak_gain=0.0, retry=None):
    """Returns the /improve contract: original, improved, ratings_before, ratings_after,
    verification_status, review_required (+ debugging details).

    min_per_weak_gain > 0 adds a stricter rule: EVERY weak dimension must gain at least that much (default 0 = v4 rule).
    retry=True runs one extra G2 round when round 1 has no eligible candidate (default from generator.cfg).
    """
    if ratings is None:
        if evaluator is None:
            raise ValueError("Provide ratings (4 dims) or an evaluator to rate the original reply.")
        ratings = evaluator.classes(history, reply)
    weak, _ = split_dims(ratings)
    missing = [d for d in DIMS if ratings.get(d) is None]
    verify = verify or make_verifier(history, reply)  # independent arithmetic + number-grounding check
    # Every /improve response must expose the same keys, including early returns, so the GUI never
    # has to special-case a missing score field.
    result = {"original": reply, "ratings_before": ratings, "model": generator.cfg["model_name"] if generator else None,
              "model_revision": getattr(generator, "resolved_revision", None) if generator else None,
              "scores_before": None, "scores_after": None, "evaluator_baseline": None,
              "checks_done": [], "checks_not_done": [], "seconds": 0.0, "attempts": 0, "retry_used": False}
    if not weak and missing:  # unrated dimensions are NOT "Yes": we cannot claim the reply is already strong
        result.update(improved=None, ratings_after=None, verification_status="review_required", review_required=True,
                      reason="ratings_missing:" + ",".join(missing))
        return result
    if not weak:  # nothing to fix: never rewrite a reply that is already strong
        result.update(improved=reply, ratings_after=ratings, verification_status="no_improvement_needed",
                      review_required=False, reason="all_dimensions_yes")
        return result

    if retry is None:
        retry = bool(generator.cfg.get("retry_on_reject", False)) if generator else False
    t0 = time.time()
    raw2, cands2 = generator.candidates(history, reply, ratings, "G2", seed)
    orig = clean_original(reply)
    strict_per_weak = float(min_per_weak_gain) if min_per_weak_gain and float(min_per_weak_gain) > 0 else None
    rank_kw = dict(min_gain=min_gain, min_per_weak_gain=strict_per_weak, original=orig)
    ranked = rank_candidates(cands2, history, ratings, evaluator, verify, **rank_kw)
    attempts = 1
    retry_reasons = []
    if retry and ranked["status"] != "pass":
        retry_reasons = collect_rejections(ranked["ranked"]) or [ranked["reason"]]
        raw_r, cands_r = generator.candidates_retry(history, reply, ratings, retry_reasons, seed + 1000)
        combined = dedupe(cands2 + cands_r)
        ranked_retry = rank_candidates(combined, history, ratings, evaluator, verify, **rank_kw)
        raw2 = raw2 + raw_r
        ranked = ranked_retry
        attempts = 2
    chosen = ranked["chosen"]
    result.update(
        improved=chosen["text"] if chosen and ranked["status"] == "pass" else None,
        suggestion_unverified=chosen["text"] if chosen and ranked["status"] != "pass" else None,
        ratings_after=chosen.get("after") if chosen else None, evaluator_baseline=ranked.get("baseline"),
        scores_before=ranked.get("baseline"), scores_after=chosen.get("after") if chosen else None,  # same values, explicit names:
        # ratings_before = classes 0/1/2; scores_* = evaluator expected score in [0,2] (ratings_after kept for compatibility)
        verification_status=ranked["status"], review_required=ranked["status"] != "pass",
        reason=ranked["reason"], seconds=round(time.time() - t0, 2), attempts=attempts,
        retry_used=attempts == 2, retry_reasons=retry_reasons,
        checks_done=["arithmetic", "number_grounding", "unit_grounding", "answer_leak_patterns",
                     "corrected_value_hint", "evaluator_gain_no_weak_regression"],
        checks_not_done=["mathematical_logic", "pedagogical_quality", "hint_restates_corrected_value"],  # -> human review
        G2={"raw": raw2, "ranked": ranked["ranked"]},
    )
    if with_g1:
        raw1, cands1 = generator.candidates(history, reply, ratings, "G1", seed)
        result["G1"] = {"raw": raw1, "candidates": cands1}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--config", default=None, help="override configs/generation_config.json")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "candidate_logs.jsonl"))
    ap.add_argument("--evaluator", choices=["none", "proxy", "team"], default="proxy")
    ap.add_argument("--team-dir", default=None, help="Member 4 output folder (weights.safetensors, model.py, tokenizer/, encoder/, config.json)")
    ap.add_argument("--proxy-path", default=None, help="default: <out dir>/proxy_evaluator.joblib (auto-trained if missing)")
    ap.add_argument("--ratings-source", choices=["gold", "evaluator"], default="gold",
                    help="gold = oracle experiment (val labels rate the original). evaluator = deployment experiment "
                         "(the frozen evaluator rates the original; no gold labels are used by the system)")
    ap.add_argument("--clean-subset", action="store_true",
                    help="leakage control: skip val dialogues whose (normalised) history also occurs in train; "
                         "changes the 60-dialogue subset, so results are not comparable with earlier logs")
    ap.add_argument("--retry", action="store_true", help="enable the adaptive second G2 round (default from config)")
    ap.add_argument("--min-per-weak-gain", type=float, default=None,
                    help="optional stricter rule: every weak dim must gain >= this (default from config, 0 = off)")
    ap.add_argument("--resume", action="store_true",
                    help="append to --out and skip dialogue ids already logged (protects long GPU runs from timeouts)")
    ap.add_argument("--history", default=None, help="demo mode: single dialogue history (no data-dir needed)")
    ap.add_argument("--reply", default=None, help="demo mode: single original tutor reply")
    ap.add_argument("--ratings", default=None, help='demo mode: JSON dict e.g. \'{"identification":0,...}\'')
    args = ap.parse_args()
    demo = bool(args.history or args.reply or args.ratings)
    if demo and not (args.history is not None and args.reply is not None):
        ap.error("demo mode needs both --history and --reply")
    if not demo and not args.data_dir:
        ap.error("--data-dir is required unless --history and --reply are given for a single-reply demo")
    if args.ratings_source == "evaluator" and args.evaluator == "none":
        ap.error("--ratings-source evaluator needs --evaluator proxy|team")

    out_path = Path(args.out)
    if not demo:
        out_path.parent.mkdir(parents=True, exist_ok=True)  # before the proxy evaluator caches into the same folder
    from src.generation.evaluators import get_evaluator
    evaluator = get_evaluator(args.evaluator, args.data_dir, out_path.parent if args.out else Path("."),
                              args.team_dir, args.proxy_path)

    cfg = load_config(args.config or ROOT.parents[1] / "configs" / "generation" / "generation_config.json")
    if args.model:
        cfg["model_name"] = args.model
    train_rows = load_split(args.data_dir, "train") if args.data_dir and (Path(args.data_dir) / "train.jsonl").exists() else None
    gen = Generator(config_path=args.config, model_name=args.model, train_rows=train_rows)
    min_per_weak = args.min_per_weak_gain if args.min_per_weak_gain is not None else cfg.get("min_per_weak_gain", 0.0)
    retry = True if args.retry else cfg.get("retry_on_reject", False)

    if demo:
        ratings = json.loads(args.ratings) if args.ratings else None
        res = generate_improved_feedback(args.history, args.reply, ratings=ratings, evaluator=evaluator,
                                         generator=gen, seed=cfg["seed"], with_g1=True,
                                         min_per_weak_gain=min_per_weak, retry=retry)
        print(json.dumps(res, indent=2, ensure_ascii=False, default=float))
        return

    excl = {norm_history(r["history"]) for r in train_rows} if (args.clean_subset and train_rows) else None
    subset = pick_dev_subset(load_split(args.data_dir, "val"), gen.cfg["dev_subset_size"], gen.cfg["seed"], excl)[: args.n]
    done = set()
    resume = args.resume and out_path.exists()
    if resume:
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line).get("id"))
                except Exception:
                    pass  # a truncated final line from an interrupted run must not crash resume
        print(f"[resume] {len(done)} dialogue(s) already logged in {out_path}")
    counts = {}
    with open(out_path, "a" if resume else "w", encoding="utf-8") as f:
        for i, r in enumerate(subset):
            if r["id"] in done:
                continue  # keep the original subset index so seeds stay identical across resumes
            ratings = r["labels"] if args.ratings_source == "gold" else None  # None -> the evaluator rates the original

            res = generate_improved_feedback(r["history"], r["reply"], ratings=ratings, evaluator=evaluator, generator=gen,
                                             seed=gen.cfg["seed"] + i, with_g1=True,
                                             min_per_weak_gain=min_per_weak, retry=retry)
            res.update(id=r["id"], templates_version=gen.tpl["version"], seed=gen.cfg["seed"] + i,
                       dialogue_split="val", ratings_source=args.ratings_source, ratings_gold=r["labels"])
            f.write(json.dumps(res, ensure_ascii=False, default=float) + "\n")
            counts[res["reason"]] = counts.get(res["reason"], 0) + 1
            print(f"[{i+1}/{len(subset)}] {r['id']}  {res['verification_status']} ({res['reason']})"
                  + (" [retry]" if res.get("retry_used") else ""))
    print("\nOutcome counts:", counts)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
