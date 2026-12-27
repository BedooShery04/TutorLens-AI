# Member 2 — team handoff

Run the notebook to reproduce training; baseline.py is the inference adapter.
Load outputs/baseline.joblib through BaselineEvaluator.
Use predict_logits for log-probability scores in [N,4,3], or predict_batch for probabilities.
Use outputs/val_logits.csv for Member 4's long-format schema or outputs/validation_logits.csv for the original wide format.
The predict CLI accepts --input JSONL and --output CSV. No raw data or test set is included.
