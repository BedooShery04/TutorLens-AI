# Integration report
## Changes
- Member 1: train/validation shared, closed test/external test/full splits kept separate, shared splits.csv contains train/val only. Default prepare output moved to private_data/processed to prevent accidental shared test writing.
- Member 2: exact joblib weights, original baseline code and original outputs retained. Adapter uses its log probabilities, consistent task/label ordering.
- Member 3: supplied notebook retained; new TF inference adapter (not executed, no TF weights). Notebook encoding reproduced rather than silently changing training preprocessing.
- Member 4: class and pair encode extracted from notebook; added batch padding and masked weighted cross entropy for Member 5. Original training weights are not present. No training was executed.
- Member 5: fixed imports, batch-encoding mismatch, absent weighted config key (default false matches notebook), made test/robustness evaluation explicit opt-in, separated pairs, exports now copy model metadata/tokenizer. Original method and L4/BF16 constraint retained. Not run.
- Member 6: original code, config and results retained; imports converted to package paths, config paths updated. TeamEvaluator corrected to match notebook's single-pair encode; uses strict safetensors load and refuses missing files/label mismatch. CPU generator dtype float32 instead of float16; GPU config unchanged. Generation scripts remain callable as modules.
- Member 7: report notebook preserved with path lookup extended, including original reported aggregates. New minimal independent evaluator CLI added; no test executed. Original final metrics/calibration/human ratings absent.
- Member 8: portable paths, original chat/runtime/css preserved; missing checkpoints now error instead of creating random heads. Main app is a direct Streamlit wrapper for the real baseline and Member 6 pipeline. Original chat is a separate optional Streamlit entry point, not a second server or frontend directory.
- Dependencies split by framework. Baseline installed versions match supplied exact pins. Neural/Streamlit dependencies not installed in this environment and their proposed compatibility has not been executed.
## Tests actually run
- Five original Member 6 assertion scripts: passed (rule-based checks, synthetic evaluator fixtures; not LLM generation).
- Offline integration script: actual trained Run A loaded; 354 validation replies × 4 tasks, saved logits reproduced within 8.88e-16; checks for split isolation and missing checkpoint refusal passed.
- Python compileall: passed for project source/tests.
- New validation runner recomputed Run A on all 354 original validation rows: see results/integration_run_A_validation/metrics.csv. Mean strict macro-F1 0.573214; original Member 7 notebook reports different aggregate (0.5678), which needs reconciliation with sample/filtering and evaluator protocol. Do not replace original reported figures.
- Not executed: Streamlit UI launch (not installed), neural model inference, GPU ablation, real Qwen generation, end-to-end neural pipeline, closed test, calibration, independent human review. Do not label these passed.
## Privacy & provenance
Exact closed-test ID scan of shared text files found no hits before final packaging. Separate private companion archive contains original closed-test/external data, original splits, full pair JSON and blind human review sheets/key. Do not give it to the entire team. Original checkpoints and generation results are not regenerated. The M7 report may show historical aggregate results; they are not a new verification.
