# Member 6 - Generative AI & Feedback Improvement: results (validation dev subset, final run)

## Setup (all values logged in `candidate_logs.jsonl`)
- Generator: `Qwen/Qwen2.5-3B-Instruct` (fp16, chat template), 3 candidates, temperature 0.7, top_p 0.9, `max_new_tokens=128`, seed 42 + example index. Prompts: `prompt_templates.json` v2. 1.5B was tried first and replaced (see "Model choice").
- Evaluator for ranking AND measurement: **Member 4's trained evaluator** (multi-task `roberta-base`, logits (B,4,3)), loaded through `team_evaluator.py`. Integration check `check_team_evaluator.py`: 64 replies x 4 tasks, max |logit difference| 0.00002, argmax agreement 100% against Member 4's own `val_logits.csv`.
- Member 4 validation macro-F1 (best epoch 9): identification 0.664, location 0.539, guidance 0.510, actionability 0.644, mean 0.589.
- Checks before ranking: cleaning flags (incl. the 45-word cap), arithmetic check, number grounding, unit grounding, answer-leak patterns. A candidate is eligible only if the total gain on weak dimensions is >= 0.25, no strong dimension drops by more than 0.5, and **no weak dimension gets worse**. No eligible candidate -> review flag (the original reply is kept, no improvement is claimed). Eligibility is checked before ranking.
- Data: **`--clean-subset`**: 60 validation replies with at least one weak (gold) dimension, from 33 distinct dialogues, **0 of them with a history that also occurs in train** (checked after normalising case/punctuation). Test split never loaded. `tutor_id` never in prompts. Missing labels never become "No"/"Yes".
- This run replaces the earlier 60-reply subset, which contained 3 histories duplicated in train; those numbers are kept only as `*_old_subset_v3_offline` files and are not comparable.

## Experiment 1 - oracle ratings (primary result)
The weak/strong dimensions of the ORIGINAL reply come from the gold labels. Evaluator expected score E in [0,2], higher is better.

| Method | Replies | Valid rate | Avg words | Gain on weak dims | E ident. | E loc. | E guid. | E act. |
|---|---|---|---|---|---|---|---|---|
| G0 original | 60 | 1.00 | 25.1 | 0 | 1.454 | 1.164 | 1.195 | 0.856 |
| G1 generic rewrite | 179 | 0.83 | 26.3 | 1.35 | 1.700 | 1.357 | 1.384 | 1.435 |
| G2 evaluator-guided | 180 | 0.79 | 31.7 | 2.14 | 1.779 | 1.479 | 1.578 | 1.873 |
| G3 accepted only | 35 | 1.00 | 32.9 | 3.83* | 1.965 | 1.783 | 1.820 | 1.965 |
| **G3 system level (all 60, review flag = original, gain 0)** | 60 | - | - | **2.23** | - | - | - | - |

`Gain on weak dims` = sum over weak dimensions of (candidate E - evaluator E of the original). G1/G2 average over all candidates (no selection). *The accepted-only row is chosen by the same evaluator that measures it, so it is optimistic; the system-level row is the fair one to put next to G1/G2.

- Accepted **35/60 (58%)**; review flag **25/60** (20 "no candidate eligible", 5 "all candidates rejected by checks").
- Accepted by number of weak dimensions: 1 weak 3/12, 2 weak 9/17, 3 weak 5/10, 4 weak 18/21. Replies with only one weak dimension are accepted least often, because the strong dimensions are already near 2.0 and the gain threshold is hard to reach without hurting them.
- `min_gain` sensitivity (re-decided from the logged candidates): 0 -> 37, 0.25 (default) -> 35, 0.4 -> 35, 0.6 -> 31, 0.8 -> 30, 1.0 -> 29 of 60.
- Rejections among the 180 G2 candidates: ungrounded numbers 35, ungrounded unit 1, hard answer-leak flag 1. Flags on all G2 candidates: praise check 49, too long 28, computes result 18, possible answer leak 1. Flags on the 35 chosen replies: praise check 6, too long 5.
- Latency per dialogue (3 G2 candidates + scoring, T4): mean 4.76 s, median 4.09 s; the first call took 43 s (model loading/warm-up), mean without it 4.12 s.

## Experiment 2 - deployment (ratings predicted by Member 4's evaluator, no gold labels)
Same 60 replies, same seeds. Files: `candidate_logs_deployment.jsonl`, `metrics_dev_deployment.csv`.

| | oracle (gold) | deployment (predicted) |
|---|---|---|
| Accepted | 35/60 | 35/60 |
| Treated as "already all Yes" and left untouched | 0 | 14 |
| Review flag | 25 | 11 |
| Mean gain over all 60 dialogues | 2.23 | 2.43 (not comparable, see below) |
| Latency mean | 4.8 s | 4.2 s |

How well the evaluator reproduces the gold ratings of the original reply (all 60 x 4): exact agreement identification 73%, location 63%, guidance 47%, actionability 65%; overall 62%; the identical set of weak dimensions in only 26/60 dialogues. The predicted rating is often too high (gold 0 predicted 2: 30 cases; gold 1 predicted 2: 26).

What this means:
- **All 14 dialogues that the evaluator called "all Yes" have at least one weak dimension in the gold labels.** In deployment the system would leave them untouched. This is the main cost of using the predicted ratings and it comes from the evaluator's limits, not from the generation step.
- Among the 46 dialogues that were processed, 35 (76%) were accepted. 31 dialogues are accepted in both experiments; the accepted text is identical in 19.
- The deployment gain (2.43) is computed against the evaluator's own score of the original reply and by the same evaluator that selects the reply, and the baseline is different in each experiment (46 vs 60 dialogues in the summary table), so it must not be read as "deployment is better than oracle". Use it as evidence that the pipeline runs without gold labels and still produces accepted rewrites.

## What the numbers support
- Rewriting raises the evaluator scores (G1 and G2 above G0 on all four dimensions), and evaluator-guided prompting (G2) adds a further gain over the generic rewrite (2.14 vs 1.35 on weak dimensions), mostly in actionability (1.87 vs 1.44) and guidance (1.58 vs 1.38).
- The system refuses to claim an improvement in 42% of the cases (25/60) rather than output an unverified reply.
- The pipeline works end to end with predicted ratings (Experiment 2).

## What they do NOT show (must be said in the report)
- The evaluator reads text and may reward surface cues ("Next, try..."). Gains are evidence about the evaluator, not proof of better teaching. Its guidance head is the weakest (F1 0.51) and agrees with the gold rating of the original only 47% of the time.
- Member 4 used the validation split for early stopping and a small hyperparameter search, and our subset comes from that split, so scores are slightly optimistic.
- 60 replies = 33 distinct dialogues (several tutor models answer the same dialogue). One run, one seed, no confidence intervals: differences are indicative.
- Mathematical and pedagogical correctness are only partly checked automatically. The blinded human review is prepared in `review/` (two rater sheets, 20 dialogues, 60 items, full dialogue shown, accepted and review-flagged cases, plus a KEY file) but **no human ratings have been collected**.
- Some tutor replies in the data are noisy: 4 of the 60 originals still contain generation artifacts (`### Assistant:` / `Tutor response`), and a few originals do not match their dialogue at all (e.g. a rectangle-area explanation for a juggling problem). The rewrite then follows the dialogue, not the original.

## Model choice (documented deviation from the 1.5B starting point)
On 8 validation dialogues the 1.5B model ignored the length and no-calculation rules, produced truncated or LaTeX replies, invented numbers and often revealed the final answer. The 3B model followed the rules on the same prompts. 7B was not tested.

## History of the numbers
Proxy evaluator (temporary, 58%), first real-evaluator run with the original rules (70%), v3 rules re-applied offline to the old subset (60%), and this final clean-subset run (58%) are all kept in this folder for transparency. Only the files without a suffix belong to the final run.
