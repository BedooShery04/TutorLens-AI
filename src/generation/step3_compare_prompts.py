"""Step 3 - compare G1 (generic prompt) vs G2 (evaluator-guided prompt) on a few val examples.

Ratings for G2 are the GOLD labels from val for now (stand-in for Member 4's evaluator).
Usage (GPU):     python step3_compare_prompts.py --data-dir DATA --n 5 --out /kaggle/working/outputs/step3.jsonl
Usage (no GPU):  add --dry-run to only print the prompts.
"""
import argparse
import json
import sys
from pathlib import Path

from src.generation.common import generate, load_config, load_model, load_split, pick_dev_subset, weak_dims
from src.generation.postprocess import clean_candidate, clean_original, dedupe
from src.generation.prompts import build_g1, build_g2, load_templates, pick_examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[2] / "configs" / "generation" / "generation_config.json"))
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model", default=None, help="override model_name from the config (e.g. Qwen/Qwen2.5-3B-Instruct)")
    ap.add_argument("--out", default=str(Path(__file__).parent / "outputs" / "step3_prompts.jsonl"))
    args = ap.parse_args()

    cfg, tpl = load_config(args.config), load_templates()
    if args.model:
        cfg["model_name"] = args.model
    print("MODEL:", cfg["model_name"])
    stats = {"G1": [], "G2": []}
    subset = pick_dev_subset(load_split(args.data_dir, "val"), cfg["dev_subset_size"], cfg["seed"])[: args.n]
    examples = pick_examples(load_split(args.data_dir, "train"), cfg["fewshot_k"], cfg["seed"])
    print("style examples (from train):", json.dumps(examples, ensure_ascii=False))
    tok = model = None
    if not args.dry_run:
        tok, model = load_model(cfg)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for i, r in enumerate(subset):
            rec = {"id": r["id"], "model": cfg["model_name"], "original_reply": r["reply"], "weak_dims": weak_dims(r["labels"]),
                   "templates_version": tpl["version"]}
            orig = clean_original(r["reply"])
            for name, msgs in (("G1", build_g1(r["history"], orig, tpl, examples)),
                               ("G2", build_g2(r["history"], orig, r["labels"], tpl, examples))):
                if args.dry_run:
                    rec[name] = {"prompt": msgs[1]["content"][-700:]}
                    continue
                raw, n_in = generate(tok, model, msgs, cfg, cfg["seed"] + i, cfg["num_candidates"])
                cleaned = dedupe([clean_candidate(x) for x in raw])
                rec[name] = {"raw": raw, "candidates": cleaned, "input_tokens": n_in}
                stats[name] += cleaned
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"\n[{i+1}] {r['id']}\n  weak: {rec['weak_dims']}\n  ORIGINAL: {r['reply'][:200]}")
            for name in ("G1", "G2"):
                if args.dry_run:
                    print(f"  --- {name} prompt (tail) ---\n{rec[name]['prompt']}")
                    continue
                for c in rec[name]["candidates"]:
                    print(f"  {name}: {c['text'] or '[EMPTY]'}   {c['flags'] or ''}")
    if not args.dry_run:
        print("\n===== SUMMARY (" + cfg["model_name"] + ") =====")
        for name, cs in stats.items():
            n = max(len(cs), 1)
            clean = sum(1 for c in cs if not c["flags"])
            soft = sum(1 for c in cs if not ({"truncated", "too_long", "possible_answer_leak", "third_person", "computes_result", "praise_check"} & set(c["flags"])))
            words = sum(len(c["text"].split()) for c in cs) / n
            print(f"{name}: candidates={len(cs)} | no flags={clean/n:.0%} | usable (no serious flag)={soft/n:.0%} | avg words={words:.0f}")
            for fl in ("truncated", "too_long", "possible_answer_leak", "computes_result", "praise_check", "third_person"):
                print(f"   {fl}: {sum(1 for c in cs if fl in c['flags'])/n:.0%}", end="")
            print()
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
