"""Step 2 - smoke test: load Qwen, generate for a few real val examples, log everything.

Usage (Kaggle/Colab GPU):
    python step2_smoke_test.py --data-dir /path/to/data/processed --n 5
Usage (no GPU, checks data + prompts only):
    python step2_smoke_test.py --data-dir /path/to/data/processed --n 5 --dry-run
"""
import argparse
import json
import sys
import time
from pathlib import Path

from src.generation.common import build_messages, generate, load_config, load_model, load_split, pick_dev_subset, weak_dims


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[2] / "configs" / "generation" / "generation_config.json"))
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=str(Path(__file__).parent / "outputs" / "step2_smoke.jsonl"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    val = load_split(args.data_dir, "val")
    subset = pick_dev_subset(val, cfg["dev_subset_size"], cfg["seed"])[: args.n]
    print(f"val rows: {len(val)} | dev subset used: {len(subset)} | seed: {cfg['seed']}")

    tok = model = None
    meta = {"config": cfg}
    if not args.dry_run:
        import torch, transformers
        tok, model = load_model(cfg)
        meta.update(torch=torch.__version__, transformers=transformers.__version__,
                    device=str(model.device), cuda=torch.cuda.is_available())

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for i, r in enumerate(subset):
            messages = build_messages(r["history"], r["reply"])
            rec = {"id": r["id"], "original_reply": r["reply"], "gold_labels": r["labels"],
                   "weak_dims": weak_dims(r["labels"]), "meta": meta if i == 0 else None}
            if args.dry_run:
                rec["prompt_preview"] = messages[1]["content"][-300:]
            else:
                t0 = time.time()
                cands, n_in = generate(tok, model, messages, cfg, cfg["seed"] + i, cfg["num_candidates"])
                rec.update(candidates=cands, input_tokens=n_in, seconds=round(time.time() - t0, 2))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"\n[{i+1}] {r['id']}\n  weak: {rec['weak_dims']}\n  original: {r['reply']}")
            for c in rec.get("candidates", []):
                print(f"  -> {c}")
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
