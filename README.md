# TutorLens AI — integrated team workspace
Streamlit only; no FastAPI, REST backend, or separate frontend. This is a **partial integration**, not a finished all-model release. Original supplied Run A weights and results are retained. B/C/D/E exports were not attached, and Qwen weights were not supplied.

## Quick start (Run A)
Use Python 3.12 (the baseline's exact library versions require a compatible interpreter). From the project root:
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Default Evaluate and Compare use the real trained Run A model, not mock predictions. Confidence is uncalibrated. The main app offers A/C/D/E; B is intentionally separate due to TensorFlow dependencies. Existing Member 8 chat interface is preserved at src/inference/chat_app.py (optional legacy mode, not the G3 pipeline). Run it from project root with PYTHONPATH pointing to the project root and neural dependencies installed. Its default configuration references a missing trained checkpoint and must be supplied first.

## Neural evaluation and improvement
Install `pip install -r requirements/torch.txt` into the main environment. Copy the actual model package to checkpoints/run_C (or D/E). Required: weights.safetensors, encoder/config.json, tokenizer/, config.json, label_map.json. Preserve the original val_logits.csv for parity testing. The adapter uses the exact per-pair encoding from the supplied Member 4 notebook, wrapped in batch padding. Before release, check parity:
```bash
python -m src.generation.check_team_evaluator --team-dir checkpoints/run_C --data-dir data/processed --n 354
```
For D/E run the corresponding parity check using their original validation logits. The main app's Improve invokes Member 6's real generate_improved_feedback, with the selected frozen evaluator and configured Qwen2.5-3B-Instruct (download/cache required). The UI reports the heuristic verification status, not guaranteed correctness. On rejection it flags Review Required. Do not deploy until model parity and independent human review are complete.
Generation CLI (after artifacts available): `python -m src.generation.generate --help`. Original generation tool scripts are available via `python -m src.generation.<script>`; old README examples using direct script filenames refer to the original delivery.

## Research environments
Run B: use a separate Python 3.11 environment with requirements/single_task.txt (proposed pins, not installed/tested here). Copy full Output.zip contents into checkpoints/run_B. The adapter reproduces notebook encoding; compare against original validation logits before use.
Member 5: GPU L4/BF16 requirement retained from original config. Training-only command (requires Run C and PyTorch):
```bash
python -m src.robustness.roberta_ablation --data data/processed --checkpoint checkpoints/run_C --pairs experiments/robustness/manual_pairs_train.json --config configs/robustness.json --output results/ablation_new
```
This continues Run C and trains matched continuation baseline + augmentation + augmentation/JS; it does not overwrite original results. Private evaluation flags are reserved for Member 7. Do not share private outputs.
Training notebooks 02–04 retain their original Colab/Kaggle input conventions; supply a training-only dataset archive with train/val/label_map (and schema as needed), never the closed test ZIP. Notebook 07 path lookup was extended for results/evaluation. Its fallback figures are reported, not recomputed.

## Independent validation
```bash
python scripts/run_offline_tests.py
python -m src.evaluation.evaluate --run A --data-file data/processed/val.jsonl --split val --output results/new_A_validation
```
The new evaluator CLI provides classification metrics; it does not replace Member 7's missing full calibration/robustness/human evaluation runner. Use a separate private output location for --split test and only after selection is frozen. The official external unlabeled test is not suitable for supervised metrics without gold labels.

## Layout
src/preprocessing, baseline, single_task, multi_task, robustness, generation, evaluation, inference; checkpoints/run_A–E; configs; notebooks; results; experiments; tests; docs; app.py. See docs/MISSING_ARTIFACTS.md and docs/INTEGRATION_REPORT.md.

## Privacy
The team ZIP excludes the internal closed-test records, external unlabeled test, original split membership list, held-out robustness pairs and blind review keys/sheets. Those are in the separate Member 7 private ZIP. Share only with authorized evaluator(s). Aggregate data audit/metrics remain in the shared workspace. Original source uploads remain unchanged. Never commit private data or test prediction files to Git.
