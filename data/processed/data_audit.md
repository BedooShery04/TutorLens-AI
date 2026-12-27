# Data audit

Source SHA-256: `a395feab801de50d44b73e1e9b88f84824a1f1d92e15ae86842d90c2b6dbf33c`  
Seed: 42  
Dialogues: 300, rows: 2476

## Split sizes (rows / dialogues)

| split | rows | dialogues |
|---|---|---|
| test | 388 | 47 |
| train | 1734 | 210 |
| val | 354 | 43 |

## Class distribution per dimension and split (No/Some/Yes)

| dimension | split | 0 | 1 | 2 |
|---|---|---|---|---|
| identification | train | 256 | 123 | 1355 |
| identification | val | 60 | 25 | 269 |
| identification | test | 54 | 26 | 308 |
| location | train | 497 | 163 | 1074 |
| location | val | 113 | 25 | 216 |
| location | test | 103 | 32 | 253 |
| guidance | train | 393 | 343 | 998 |
| guidance | val | 83 | 78 | 193 |
| guidance | test | 90 | 82 | 216 |
| actionability | train | 547 | 262 | 925 |
| actionability | val | 128 | 44 | 182 |
| actionability | test | 122 | 63 | 203 |

## Checks
- Dialogues in more than one split: **0**
- Duplicate (history, reply) pairs: **16**
- Empty replies: **0**
- Missing labels: **0** (none are converted to 'No')
- Rows per tutor: {'Sonnet': 300, 'Llama318B': 300, 'Llama31405B': 300, 'GPT4': 300, 'Mistral': 300, 'Expert': 300, 'Gemini': 300, 'Phi3': 300, 'Novice': 76}
- No documented removals: every raw row is kept.
- `external_test_unlabeled.jsonl` (official test) has **no gold labels** so no metric can be computed on it.