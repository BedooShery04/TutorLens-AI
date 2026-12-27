> ARCHIVED: first full run with the temporary proxy evaluator. The final results are in `results.md` (Member 4 evaluator).

# Member 6 - Generative AI & Feedback Improvement: results (validation dev subset)

## Setup (all values logged in `candidate_logs.jsonl`)
- Generator: `Qwen/Qwen2.5-3B-Instruct` (fp16, chat template). Baseline `Qwen2.5-1.5B-Instruct` was tried first and replaced (see "Model choice").
- Sampling: 3 candidates, temperature 0.7, top_p 0.9, `max_new_tokens=128`, seed 42 + example index. Prompts: `prompt_templates.json` v2.
- Prompt context: dialogue + cleaned original reply + the 4 ratings (gold labels of val stand in for the evaluator's ratings of the ORIGINAL reply). G1 and G2 share the same system message, rules and 2 style examples taken from TRAIN replies rated Yes on all four dimensions. Only G2 receives the weak/strong dimensions.
- Data: 60 validation replies with at least one weak dimension (fixed by seed). The closed test set was never loaded.
- Evaluator for ranking/measurement: a **proxy** frozen evaluator (TF-IDF + Logistic Regression, 4 heads, reads the reply only, trained on train, tuned on val). Validation macro-F1: identification 0.632, location 0.506, guidance 0.542, actionability 0.569 (mean 0.562; majority baseline about 0.25).
- Independent checks: cleaning flags, arithmetic check, number-grounding check (numbers must come from the dialogue), then evaluator ranking. No candidate that qualifies -> review flag (no claimed improvement).

## Main table (evaluator expected score E in [0,2]; higher is better)
| Method | Replies | Valid rate | Avg words | Gain on weak dims | E identification | E location | E guidance | E actionability |
|---|---|---|---|---|---|---|---|---|
| G0 original | 60 | 1.00 | 23.8 | 0 | 1.301 | 0.996 | 0.997 | 0.853 |
| G1 generic rewrite | 180 | 0.78 | 25.3 | 0.84 | 1.357 | 1.070 | 1.118 | 1.200 |
| G2 evaluator-guided | 180 | 0.75 | 30.2 | 1.23 | 1.380 | 1.090 | 1.168 | 1.325 |
| G3 G2 + ranking/checks | 35 | 1.00 | 29.4 | 2.33* | 1.498 | 1.429 | 1.291 | 1.513 |

`valid rate` = no hard flag and the arithmetic/number-grounding check passed. `Gain on weak dims` = sum over the weak dimensions of (candidate E - evaluator E of the original). Rows for G1/G2 average over all valid candidates (no selection); G3 is one selected reply per accepted dialogue.
*G3 is a best-of-3 selection chosen by the same evaluator that measures it, over accepted dialogues only, so it is optimistic and not comparable to G1/G2 averages. The blinded human sheet is the independent check.

## Outcome of the full system (G3)
- Accepted (evaluator improved, checks passed): **35 / 60 (58%)**. Review flag: **25 / 60** (17 "no candidate improved enough", 8 "all candidates rejected by checks").
- Accepted by number of weak dimensions: 1 weak: 7/20, 2 weak: 5/12, 3 weak: 7/10, 4 weak: 16/18 (little room to gain when only one dimension is weak, and a strong dimension must not drop).
- Candidate rejections among 180 G2 candidates: ungrounded numbers 40, hard flags (answer leak / third person) 4, arithmetic error 1.
- Flag counts among G2 candidates: praise check 56, too long 22, computed result 5, possible answer leak 4.
- Latency: mean 4.9 s per dialogue (3 candidates + ranking, 3B model, Kaggle T4); G1 generation not timed.
- Threshold sensitivity (`min_gain`, chosen a priori as 0.25, not tuned): 0.0 -> 63%, 0.1 -> 60%, 0.25 -> 58%, 0.4 -> 53%, 0.6 -> 45%, 0.8 -> 40%.

## What the numbers support
- Rewriting helps the evaluator score (G1 and G2 above G0), and evaluator-guided prompting (G2) adds a further gain over the generic rewrite (1.23 vs 0.84), mostly in actionability (1.33 vs 1.20).
- The system refuses to claim an improvement in 42% of the cases rather than output an unverified reply.

## What they do NOT show (must be said in the report)
- The proxy evaluator reads the reply only and may reward surface cues (e.g. "Next, try..."). Gains are evidence about the proxy, not proof of better teaching.
- Mathematical and pedagogical correctness is only partly checked automatically; the blinded human review (`human_review_sheet.csv`, 4 pedagogical dimensions + math correct + reveals answer) is required before claiming quality. Human results are not available yet.
- One run, one seed, 60 dialogues: differences are indicative, with no confidence intervals.

## Model choice (documented deviation from the 1.5B starting point)
On 8 validation dialogues the 1.5B model ignored the length and no-calculation rules, produced truncated or LaTeX replies, invented numbers and often revealed the final answer. The 3B model followed the rules (0% truncated, 0% third person) on the same prompts. 7B was not tested.
