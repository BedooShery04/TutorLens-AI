# Member 1 - Data preparation

Source: official BEA 2025 MRBench files from https://github.com/kaushal0494/UnifyingAITutorEvaluation (CC BY-SA 4.0 per repo README).
The raw files are not included (guide: raw data is git-ignored). To rebuild:

```bash
mkdir -p data/raw && cd data/raw
for f in devset testset; do curl -sO https://raw.githubusercontent.com/kaushal0494/UnifyingAITutorEvaluation/main/BEA_Shared_Task_2025_Datasets/mrbench_v3_$f.json; done
cd ../.. && pip install pandas scikit-learn
python src/prepare.py          # identical splits every run (seed 42)
```
Expected source SHA-256 of the dev set: see data/processed/manifest.json.

## Files
- `src/prepare.py` - cleaning (whitespace/NBSP only, math symbols kept), group-safe 70/15/15 split by dialogue, audit
- `data/processed/{train,val,test}.jsonl` - 1,734 / 354 / 388 rows, labels 0=No, 1=To some extent, 2=Yes
- `data/processed/external_test_unlabeled.jsonl` - official test (191 dialogues, 1,547 rows), NO gold labels
- `splits.csv`, `label_map.json`, `schema.json`, `manifest.json`, `data_audit.md`

## Rules applied
Split by dialogue (identical history texts merged into one group, 0 dialogues cross splits); missing labels stay null (none exist in dev); no rows removed;
`tutor_id` kept for analysis only and must never be a model input; no external answers or solutions added.
