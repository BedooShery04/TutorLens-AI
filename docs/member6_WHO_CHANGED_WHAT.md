# Member 8's part-6 changes (vs Member 6's `member6_final_package_v4.zip`)

Base: **`D:\NLP\member6_final_package_v4.zip`** — Member 6's original, untouched.
This folder: **`D:\NLP\member6_v4_member8_improvements\`** — original + Member 8's part-6 improvements for discussion.
Shareable archive: **`D:\NLP\member6_v4_member8_improvements.zip`**.

**No evaluation additions** (no new metrics, scoring or evaluation scripts). All changes that could alter
Member 6's published v4 numbers are **OFF by default** (`retry_on_reject: false`, `min_per_weak_gain: 0.0`).
See `results/PROPOSALS_FOR_MEMBER6.md` for the critical review, rationale and discussion questions.

## Changed files (7)
| File | What changed |
|---|---|
| `code/verify.py` | Fixed false unit-grounding rejection on ordinals ("second step"); added `operand_pairs()` and soft `restates_corrected_values` flag |
| `code/src/postprocess.py` | Added `_LEAK_VALUES` → soft `answer_value_leak` flag |
| `code/rank_candidates.py` | Weighted the two new soft flags; `verify()` soft flags now actually affect the penalty; optional `min_per_weak_gain` (default `None` = v4 rule) |
| `code/src/prompts.py` | `pick_examples()` prefers distinct dialogues / student turns; added `retry_instructions()` + `build_g2_retry()` |
| `code/generate.py` | Adaptive retry (`--retry`), stricter gain (`--min-per-weak-gain`), `--resume`, `--config`, single-reply demo (`--history/--reply/--ratings`), uniform `/improve` keys on all return paths, creates `--out` parent before proxy load |
| `code/configs/generation_config.json` | `retry_on_reject: false`, `min_per_weak_gain: 0.0` + note explaining they are opt-in |
| `code/README.md` | Documented new CLI flags, tests and the discussion document |

## New files (3)
| File | What it is |
|---|---|
| `code/tests/test_member8_improvements.py` | 14 stdlib-only tests covering all new behaviour and v4 compatibility |
| `results/PROPOSALS_FOR_MEMBER6.md` | Critical review of v4 + rationale / risks / questions for Member 6 (Arabic + English) |
| `WHO_CHANGED_WHAT.md` | This file |

## Removed files (0)
Nothing from Member 6's original package was deleted; `results/` logs and `review/` sheets are untouched.

## Verification
- All 23 `.py` files compile (0 errors).
- All 5 test files pass: `test_postprocess.py`, `test_pipeline.py`, `test_verify.py`, `test_v3.py`, `test_member8_improvements.py`.
- `python generate.py --help` lists the new flags.
