# Handoff blockers
| Member | Missing delivery | Destination |
|---|---|---|
| 3 | Original Output.zip (four task model directories with tf_model.h5/config.json; tokenizer, settings.json, label_map.json, original logits/results; optional reply-only fifth checkpoint for research) | Extract into checkpoints/run_B keeping checkpoints/single/<task>/ intact. |
| 4 | Full trained RoBERTa package from screenshot: weights.safetensors, encoder/config.json, tokenizer/, config.json, label_map.json, run.json, original model.py, validation logits/history/comparison/search, actual training scripts if separate | checkpoints/run_C; original CSVs in results/run_C (keep val_logits.csv in checkpoint folder for parity check too). |
| 5 | Original augmentation/augmentation_js weights plus configs, tokenizers, encoder config, training history, validation logits, robustness/ablation results. Include matched continuation baseline (not equivalent to original Run C). | checkpoints/run_D, run_E and results/run_D, run_E. |
| 7 | Original evaluation runner, measured CSV/JSON metrics, prediction files (private for closed test), calibration temperatures, independent human review & agreement, full A–E and G0–G3 comparisons | results/evaluation for approved aggregates; private storage for row-level details. |
| 6 | Actual pretrained Qwen model cache or network access + pinned HF revision (not a project checkpoint). Current supplied config uses 3B, not the earlier planned 1.5B. | downloaded by Generator only when called |
No missing checkpoint has been created. Placeholder folders contain README files only.
