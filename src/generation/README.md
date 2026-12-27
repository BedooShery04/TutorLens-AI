# Member 6 - Generative AI & Feedback Improvement (TutorLens AI)

Pipeline: dialogue + original reply + 4 ratings -> G2 prompt (weak dims -> instructions) -> 3 candidates (Qwen2.5-3B-Instruct)
-> cleaning/flags -> independent checks (arithmetic + number grounding) -> frozen evaluator ranking -> chosen reply or REVIEW FLAG.

| File | Role |
|---|---|
| `generate.py` | `generate_improved_feedback()` (used by Member 8 / POST /improve) + dev CLI that writes `candidate_logs.jsonl` |
| `rank_candidates.py` | selection rule + `EvaluatorAdapter(predict_batch)` (swap in Member 4's evaluator here) |
| `configs/prompt_templates.json`, `configs/generation_config.json` | prompts (G1/G2), model, seed, sampling settings |
| `verify.py` | arithmetic + number-grounding check (no LLM) |
| `proxy_evaluator.py` | stand-in frozen evaluator (TF-IDF + LR, trained on train, tuned on val; test never loaded) |
| `rerank_logs.py` | re-rank stored candidates without regenerating; `--sweep` shows the min_gain sensitivity |
| `summarize_logs.py` | G0/G1/G2/G3 table + blinded human-review sheet |
| `tests/` | `python tests/test_postprocess.py`, `test_pipeline.py`, `test_verify.py`, `test_v3.py`, `test_member8_improvements.py` |

Rules kept: only train/val are loaded; tutor_id is never in a prompt; missing labels are never turned into "No";
no claim of improvement without evaluator support (otherwise `review_required=True`).

Run (GPU): `python generate.py --data-dir DATA --n 20 --out outputs/candidate_logs.jsonl`
Then: `python summarize_logs.py --data-dir DATA --logs outputs/candidate_logs.jsonl --review-sheet`
Retrain proxy evaluator: `python proxy_evaluator.py --data-dir DATA`

Results, limitations and the blinded human-review sheet are in `../results/` (`results.md`, `errors.md`, `RATING_GUIDE.md`).
Evaluator note: `rank_candidates.py` measures gains against the evaluator's own score of the ORIGINAL reply (never against gold labels).

## Using Member 4's real evaluator (step 6)
Files: `team_evaluator.py` (adapter, loads their model.py + weights), `evaluators.py` (factory none/proxy/team),
`check_team_evaluator.py` (must PASS before use: reproduces their `val_logits.csv`).

    python check_team_evaluator.py --team-dir <member4 folder> --data-dir <processed> --n 64
    python generate.py --data-dir <processed> --n 60 --evaluator team --team-dir <member4 folder> --out <out>/candidate_logs.jsonl
    python summarize_logs.py --data-dir <processed> --logs <out>/candidate_logs.jsonl --evaluator team --team-dir <member4 folder> --out-dir <out>


## v3 (after the external review)
- `rerank_offline.py`: re-decide logged candidates with the v3 rules, no GPU (`--logs candidate_logs_v2_rules.jsonl --out candidate_logs.jsonl`).
- `generate.py --ratings-source evaluator` + `compare_oracle_vs_deployment.py`: oracle (gold ratings) vs deployment (predicted ratings).
- `build_review_sheet.py` -> `review/`; fill by two raters; `review_agreement.py` computes agreement and per-method means.
- `tests/test_v3.py`; `requirements.txt`.
- /improve output keys: `ratings_before` (classes 0/1/2), `scores_before`/`scores_after` (evaluator expected scores, [0,2]), `ratings_after` (same as `scores_after`, kept for compatibility), `verification_status`, `review_required`, `reason`.
- `generate.py --clean-subset`: leakage control (skip val dialogues whose history also occurs in train).

## Final run (reference commands, Kaggle T4)
```
python generate.py --data-dir <processed> --n 60 --evaluator team --team-dir <member4> --clean-subset --ratings-source gold --out outputs/oracle/candidate_logs.jsonl
python generate.py --data-dir <processed> --n 60 --evaluator team --team-dir <member4> --clean-subset --ratings-source evaluator --out outputs/deploy/candidate_logs.jsonl
python summarize_logs.py --data-dir <processed> --logs outputs/oracle/candidate_logs.jsonl --evaluator team --team-dir <member4> --out-dir outputs/oracle
python compare_oracle_vs_deployment.py --oracle outputs/oracle/candidate_logs.jsonl --deploy outputs/deploy/candidate_logs.jsonl
python build_review_sheet.py --data-dir <processed> --logs outputs/oracle/candidate_logs.jsonl --out-dir outputs/review --n-dialogues 20
```
Results: `results/results.md`. Known issues: `results/errors.md`. Human review (optional): fill `review/review_sheet_rater_A/B.csv`, then `python review_agreement.py` and open the KEY file.

## Member 8 improvements (part 6 only, OFF by default where behaviour could change)
Discussion document: `../results/PROPOSALS_FOR_MEMBER6.md`; exact diff list: `../WHO_CHANGED_WHAT.md`.
- `verify.py`: "second step" no longer mistaken for a time unit; soft flag `restates_corrected_values`
  (new operand pair not present in the dialogue). `postprocess.py`: soft flag `answer_value_leak`.
  Both feed `SOFT_WEIGHTS` in `rank_candidates.py` (and `verify()` flags now actually count toward the penalty).
- `generate.py`: `--retry` (adaptive second G2 round with the round-1 rejection reasons),
  `--min-per-weak-gain 0.1` (stricter acceptance rule), `--resume` (append + skip already logged ids),
  `--config`, and a single-reply demo (`--history ... --reply ... --ratings ... --evaluator none`).
  All `/improve` return paths now expose the same keys (`scores_before`, `scores_after`, `checks_done`,
  `checks_not_done`, `attempts`, `retry_used`).
- `configs/generation_config.json`: `retry_on_reject: false`, `min_per_weak_gain: 0.0` -> v4 numbers stay reproducible.
- `src/prompts.py`: `pick_examples` prefers distinct dialogues/student turns; `build_g2_retry` for the retry round.
- Run all tests (stdlib only, no GPU): `python tests/test_member8_improvements.py` etc.
