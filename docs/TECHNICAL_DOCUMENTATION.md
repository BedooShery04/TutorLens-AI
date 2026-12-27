# TutorLens AI | Technical Documentation

**Intelligent Evaluation and Generative Improvement of AI Tutor Feedback**

**Document version:** 1.2 | **Date:** 27 December 2026 | **Repository snapshot:** `102cb0b`

**Release status:** Integrated research workspace; baseline verified offline, neural end-to-end release pending.

[GitHub repository](https://github.com/BedooShery04/TutorLens-AI) · [Project README](../README.md) · [Download PDF](TutorLens_AI_Technical_Documentation.pdf)

**About this guide:** This is a practical technical reference for the TutorLens AI team. It explains the design choices, how the implementation fits together, what the experiments tell us, and what still needs verification. The underlying code snapshot and recorded results are unchanged.

## 01 | Executive summary and scope

Imagine a student who expands 3(x+2) as 3x+2. A tutor could simply give the correct answer, but that would miss the chance to help the student understand the mistake. TutorLens AI is built around this distinction. It evaluates a tutor's feedback in the context of the conversation, identifies what could be improved, and can suggest a more useful explanation when the required trained models are available. If no proposed revision meets the checks, the system asks for review instead of automatically replacing the original reply.

### Problem statement
A correct or encouraging reply is not always a helpful one. A response might recognize an error without locating it, offer a hint that is too vague, or solve the exercise for the student. We therefore evaluate four complementary aspects of tutoring rather than relying on a single quality score.

### Functional requirements

| Requirement | Behavior | Implementation state |
|---|---|---|
| Evaluate | Return four ratings, confidence and probabilities | Run A adapter verified offline; UI launch pending |
| Compare | Evaluate two replies against the same history | Implemented; UI launch pending |
| Improve | Use weak dimensions, generate and rank feedback | Code integrated; checkpoints and live rerun pending |
| Independent assessment | Compare models and verify revisions | Validation CLI implemented; final evaluator delivery pending |

TutorLens is a research prototype, not a validated autonomous tutor. Its scores do not establish that students learn more, and its checks cannot guarantee mathematical correctness or the absence of answer leakage. That is why reproducible evidence, privacy of held-out data and honest handling of missing model files are essential to the project.

### Research basis
The three papers listed in the references informed different parts of the project: the first gives us a taxonomy and MRBench, the second defines the shared evaluation task, and the third explores transformer modeling strategies. Our research extensions investigate consistency under stylistic changes and evaluator-guided generation. These are hypotheses to test, not claims of novelty or superiority.

## 02 | Pedagogical task and data contract

In practice, a prediction starts with two pieces of text: the dialogue so far (H) and the tutor's reply (R). We assess the reply through four separate three-class ratings. Their order is consistent throughout training, inference, generation and evaluation.

| Task | Interpretation | Example signal |
|---|---|---|
| Identification (MI) | Recognizes a student's mistake | “There is an error.” |
| Location (ML) | Identifies where the mistake happened | “Check the bracket expansion.” |
| Guidance (PG) | Provides a relevant instructional hint | “Use the distributive property.” |
| Actionability (ACT) | Gives a next action | “Multiply 3 by both terms.” |

Label mapping: 0 = No; 1 = To some extent; 2 = Yes. Null labels indicate unavailable annotations; neural training represents missing labels as -100 and excludes them from supervised loss. A missing annotation is not class 0.

Illustrative input (not a dataset record):

```json
{
  "id": "example_001",
  "conversation_id": "example",
  "tutor_id": "illustrative",
  "history": "Student: 3(x+2)=3x+2",
  "reply": "Check the expansion.",
  "labels": {
    "identification": 2, "location": 1,
    "guidance": 1, "actionability": 1
  },
  "split": "train"
}
```

The `id` identifies a specific response, `conversation_id` links alternatives within a dialogue, and `tutor_id` is analysis-only and must not become a predictive feature or generation prompt. The schema and label order are defined in `data/processed/schema.json` and `label_map.json`.

The example labels above are illustrative only; real labels are assigned by the dataset annotation process. At inference time only history and reply are required.

## 03 | Dataset preparation and leakage prevention

The BEA development dataset supplied to the team contains 300 dialogues and 2,476 tutor responses. The preparation script `src/preprocessing/prepare.py` flattens tutor responses into JSONL, normalizes whitespace and preserves mathematical symbols, negations and dialogue structure. It maps annotations, merges identical history groups and uses GroupShuffleSplit (seed 42) for a nominal 70/15/15 split by group.

| Split | Dialogues | Responses | Access |
|---|---:|---:|---|
| Train | 210 | 1,734 | Team |
| Validation | 43 | 354 | Team |
| Internal closed test | 47 | 388 | Member 7 only |
| Total | 300 | 2,476 | |

### Training label distribution

| Task | No | Partial | Yes |
|---|---:|---:|---:|
| Identification | 256 | 123 | 1,355 |
| Location | 497 | 163 | 1,074 |
| Guidance | 393 | 343 | 998 |
| Actionability | 547 | 262 | 925 |

The table shows why accuracy alone is not enough: the Yes class is much more common for several dimensions. Macro-F1 gives each class equal weight. The source audit reports no overlapping dialogue IDs, 16 duplicated (history, reply) pairs within the overall dataset, no empty replies and no missing labels in the development split. The original data remains unchanged.

For Run A, the baseline team also checked normalized dialogue content. Two complete training groups (18 responses) overlapped validation and were removed before fitting. That left 1,716 training responses across 208 dialogues, while keeping all 354 validation responses. After quarantine, normalized history and history/reply overlap were zero; reply-only repetitions across distinct conversations remained. Other runs must state whether they used the same effective training set before a fair comparison.

The official external test has no gold annotations in the supplied package; do not calculate supervised scores on it. Full split membership, private test rows and held-out robustness pairs are excluded from the shared repository. See `data/processed/data_audit.md` and `results/run_A/run_metadata.json`.

## 04 | System architecture and interfaces

The application is deliberately simple to run. Streamlit handles the interface and calls ordinary Python modules for evaluation and generation. Training happens separately from the live application, so there is no need to maintain a REST API, FastAPI server or a separate frontend.

```mermaid
flowchart TD
    A[Dialogue and tutor response] --> B[Streamlit input]
    B --> C[Unified evaluator A/C/D/E]
    C --> D[Four predictions and confidence]
    D --> E[Evaluate or Compare]
    D --> F[Weakness-aware prompt]
    F --> G[Qwen candidate generation]
    G --> H[Verification and frozen-evaluator ranking]
    H --> I{Eligible candidate?}
    I -->|Yes| J[Improved feedback]
    I -->|No| K[Review required]
```

### Unified evaluator contract

`load_evaluator(run)` returns a callable `predict(histories, replies)` accepting equal-length lists of strings. `checked_logits` validates a finite array of shape (B, 4, 3), with the fixed task and label order. Run A exposes log probabilities, neural runs expose raw logits. `evaluate` returns a dictionary per response containing label, class_id, confidence, probabilities and expected_score for each task.

For a task's logits z, stable softmax uses:
```text
p[c] = exp(z[c] - max(z)) / sum_j exp(z[j] - max(z))
prediction = argmax_c p[c]
confidence = max_c p[c]
expected score E = p[1] + 2*p[2]    (range 0 to 2)
```

These numbers serve different purposes. Confidence tells us how strongly the model favors its predicted class, but it is not calibrated in this version. The expected score is a convenient value for ranking candidates; it is not a teaching grade established by an independent evaluator. Batching lets us score several candidate replies consistently and efficiently.

Runtime source: `app.py`, `src/inference/evaluator.py`, `src/generation/team_evaluator.py`. The legacy chat entry point remains optional and is not the principal G3 workflow.

## 05 | Member 2: Classical NLP baseline (Run A)

Before investing in transformers, we need to know how far simpler NLP techniques can take us. Run A compares majority prediction, word and character TF-IDF (with reply-only and dialogue-plus-reply input), and style-only features. Each task has its own selected pipeline in the saved bundle. Vocabulary fitting uses only the cleaned training partition described in Section 03.

TF-IDF transforms sparse text into vectors. With sublinear term frequency, the weight of term t in document d is proportional to (1 + ln(count(t,d))) times inverse document frequency. The logistic regression classifier learns linear class scores z = Wx + b; softmax converts multiclass scores to probabilities. Training balances classes and tunes regularization parameter C on validation macro-F1.

### Selected configurations

| Task | Feature family | C | Features |
|---|---|---:|---:|
| Identification | Word reply | 1.0 | 8,791 |
| Location | Character context | 10.0 | 50,000 |
| Guidance | Word reply | 0.1 | 8,791 |
| Actionability | Word reply | 10.0 | 8,791 |

All four selected heads use balanced class weights. Feature policy: min_df=2, max_features=50,000, lowercase=False and sublinear_tf=True. The original grid performed 124 fits with zero recorded nonconvergence. Style-only comparisons include nine surface metrics such as length, punctuation, encouragement counts and ratios; those comparisons investigate style shortcuts, not causal understanding.

`src/baseline/baseline.py` loads the trusted local joblib model, checks task and class order and returns aligned class probabilities. `predict_logits` returns log(clipped probabilities), which the shared softmax recovers up to numerical precision. The checkpoint is 1,975,762 bytes and its original 354-row logits were reproduced by the integrated adapter.

Training notebook: `notebooks/02_Classical_Baseline.ipynb`. Deliverable: `checkpoints/run_A/baseline.joblib`. Original configurations, confusion matrices, predictions, logits and provenance are retained in `results/run_A/`. See selected_models.csv and run_metadata.json.

## 06 | Members 3 and 4: Transformer evaluators

Runs B and C explore two different ways to move beyond the baseline. Run B trains a separate DeBERTa-v3-small model for each dimension. Run C shares one RoBERTa-base encoder across four classification heads. Although the initial plan mentioned DeBERTa for Run C, the implementation actually uses RoBERTa.

| Setting | Run B (notebook) | Run C (notebook) |
|---|---|---|
| Framework | TensorFlow / tf-keras | PyTorch |
| Backbone | microsoft/deberta-v3-small | FacebookAI/roberta-base |
| Token limit | 384 | 384 |
| Batch size | 8 GPU / 4 CPU | 8 |
| Max epochs | 10 | 10 |
| Learning rate | 2e-5 | 3.66195e-5 |
| Selection | Validation macro-F1 | Mean validation macro-F1 |

Run B uses balanced sample weighting, patience 2 and LR reduction factor 0.5. Its separate Python environment avoids TensorFlow/PyTorch dependency conflicts. Its adapter preserves the notebook's exact encoding.

For Run C, the pair encoder makes room for special tokens and up to 64 history tokens where available. It prioritizes recent dialogue turns and keeps the beginning and end of a reply if truncation is necessary. Batches pad to 384 tokens. The first contextual token embedding is passed through dropout and four linear heads. For head t, z_t = W_t h + b_t, with three outputs. Stacking the heads yields (B, 4, 3).

Masked weighted cross-entropy is computed only for valid labels:
```text
L_t = -mean_valid log p_t[y]
L = sum_t w_t * L_t
weights = [0.15032, 0.11987, 0.36587, 0.36394]
```
Weights follow the original notebook, not an unweighted mean. Optional class weights are supported in the shared loss. The source model uses dropout approximately 0.1012 and freezes embeddings and six initial encoder layers. Multi-task sharing reduces encoder duplication but does not guarantee higher F1. Negative transfer and different training choices require empirical evaluation.

Sources: notebooks 03/04, `src/single_task/predict.py`, `src/multi_task/model.py`. Trained exports for B/C are pending in the integrated repository; neural parity must be established before release.

## 07 | Member 5: Research extension and ablation protocol

Suppose two tutor replies give the same hint, but one sounds friendlier or uses different punctuation. Ideally, the evaluator should score them similarly. If the hint itself changes, however, its prediction should respond to that change. This is the idea behind the robustness experiment. Verified training-only pairs are stored in `experiments/robustness/manual_pairs_train.json`. Held-out style and content pairs are private.

For original and style-edited feedback, let P and Q be the classifier distributions over three labels for a valid task. The Jensen-Shannon divergence uses:
```text
M = (P + Q) / 2
KL(P || M) = sum_c P[c] * log(P[c] / M[c])
JS(P,Q) = 0.5*KL(P || M) + 0.5*KL(Q || M)
L_total = L_supervised + lambda * mean_valid(JS)
```
The implementation computes the midpoint with logaddexp for stability, evaluates paired samples and masks unavailable labels. The supplied configuration sets lambda=0.2, batch size 8, weight decay 0.01 and an L4/BF16 GPU requirement.

| Experiment | Controlled change |
|---|---|
| C | Original trained shared encoder |
| Matched continuation baseline | Continue C with duplicated original views |
| D | Matched schedule with verified augmented views |
| E | D plus Jensen-Shannon loss |

To make the comparison fair, the matched continuation baseline is important. Comparing E directly with C would make it difficult to tell whether a difference came from extra training or from the consistency loss itself. Each continuation starts from the same exported checkpoint and follows a matched sampling schedule. The training code saves validation-selected checkpoints and configurations; private test/robustness evaluation is explicit opt-in for the independent evaluator only.

Success must be measured on both classification and robustness: maintain or improve strict macro-F1, reduce label flips on verified equivalent style edits, and retain sensitivity to changed-content pairs. No D/E results are claimed because the trained artifacts are not present. Source: `src/robustness/roberta_ablation.py` and `configs/robustness.json`.

## 08 | Member 6: Evaluator-guided generation

Once we know which parts of a reply are weak, the next question is whether we can improve them without losing what already works. The generator is currently configured to use Qwen2.5-3B-Instruct (the original 1.5B starting point was changed following recorded pilot observations). The supplied development configuration uses seed 42, temperature 0.7, top_p 0.9, max_new_tokens 128, three candidates and a 60-reply development subset. Its model revision must be pinned before a reproducible final release.

| Run | Description |
|---|---|
| G0 | Original tutor response |
| G1 | Generic rewrite |
| G2 | Prompt conditioned on weak ratings |
| G3 | G2 candidates with ranking and rule checks |

At deployment, predicted classes less than 2 are weak; class 2 is strong. An all-Yes response is left unchanged. An optional oracle experiment derives the weak dimensions from gold labels rather than predictions; gold labels must never enter live deployment. The generator proposes concise feedback with hints and actionable next steps, avoiding direct final answers.

The frozen evaluator scores both the original and all eligible candidates in one batch. Let Delta_t = E_after,t - E_before,t. The ranking code computes:
```text
gain_weak = sum_{weak} Delta_t
drop_strong = sum_{strong} max(0, -Delta_t)
weak_drop = max(0, max_{weak}(-Delta_t))
score = gain_weak - 2*drop_strong - flag_penalty
```
Default eligibility: gain_weak >= 0.25, total strong drop <= 0.5, worst weak drop <= 0; then rank eligible candidates by score. A stricter per-weak gain and adaptive retry are configurable but off by default. Empty candidates, hard answer-leak and third-person flags, arithmetic or grounding failures are rejected before ranking. Other flags can add penalties.

A candidate passing these checks is not necessarily mathematically correct or pedagogically better. If no candidate is eligible, the application returns Review Required and preserves the original reply. It is better to leave a response unchanged than to claim an unsupported improvement. Files: `src/generation/generate.py`, `prompts.py`, `rank_candidates.py`, `verify.py`, `postprocess.py`, and `configs/generation/`.

## 09 | Experimental results and interpretation

### Independently replayed integration result: Run A

| Task | Strict Macro-F1 | Lenient Macro-F1 | Accuracy |
|---|---:|---:|---:|
| Identification | 65.34% | 82.25% | 83.33% |
| Location | 50.94% | 71.54% | 65.54% |
| Guidance | 55.16% | 74.62% | 58.19% |
| Actionability | 57.84% | 76.24% | 67.80% |
| Mean | 57.32% | 76.16% | 68.71% |

The strongest evidence we currently have is the Run A replay: all 354 validation replies (1,416 task predictions) matched the saved logits with a maximum absolute difference of 8.88e-16. Original training metadata reports CPU median warm single-reply latency 4.01 ms, p95 6.08 ms over 30 calls (not remeasured during integration). The reported Member 7 notebook aggregate 56.78% differs from the 57.32% replay and must be reconciled before a final report.

### Member 6 supplied development report (not rerun here)

| Condition | Original replies | Accepted | Unchanged | Review |
|---|---:|---:|---:|---:|
| Oracle weak ratings | 60 | 35 | 0 | 25 |
| Predicted weak ratings | 60 | 35 | 14 | 11 |

The report uses 60 validation replies from 33 dialogues. Oracle G1/G2 weak-dimension gains were 1.35/2.14 over candidates; G3 system-level gain was 2.23 with review cases assigned zero gain. The accepted-only score is optimistic because the same evaluator selects and scores revisions. Deployment left 14 gold-weak responses unchanged due to all-Yes predictions. That highlights a practical evaluator limitation. Oracle and deployment gains use different weakness definitions and must not be interpreted as direct comparative effectiveness.

The report also records Run C validation macro-F1 0.589 and a parity check against its original logits. These are supplied historical claims, not independent integration verification. Do not compare validation scores directly to official test leaderboard figures. Native source: `results/integration_run_A_validation/metrics.csv` and `results/generation/results.md`.

## 10 | Member 7: Independent evaluation framework

The evaluation CLI reads an explicit JSONL path and checks its split field, unique IDs, finite shapes and valid labels. It loads one model at a time, batches by 16 and writes task metrics to a new output directory. Test data is not bundled into shared source.

```text
Precision = TP / (TP + FP)
Recall = TP / (TP + FN)
F1 = 2*Precision*Recall / (Precision + Recall)
Strict Macro-F1 = mean(F1_No, F1_Partial, F1_Yes)
Lenient Macro-F1 = binary macro-F1 after merging 1 and 2
Accuracy = correct predictions / valid samples
```
The supplied CLI computes the strict and lenient macro-F1 and accuracy per task. The original baseline additionally retains confusion matrices, per-class scores and predictions. A fair final comparison requires consistent split, labels, effective training policy and test protocol; selection and thresholds must be frozen before private test access.

### Planned evaluation extensions (not yet verified)
- Confidence calibration: fit temperature T > 0 on validation by minimizing negative log-likelihood; probabilities are softmax(z/T). Report calibration error and reliability by confidence bins. Positive T preserves the argmax.
- Robustness: measure style flip rate on equivalent edit pairs and directional/content sensitivity on meaning-changing pairs; compare the matched baseline, D and E.
- Human verification: blinded raters assess pedagogical quality, math correctness and answer leakage. Keep rater sheets and key separate until rating is complete. Report agreement, rejection rate and system-level outcomes, including unmodified replies.
- Deployment profiling: record device, model revision, batch size, warm-up, latency distribution and memory; compare like-for-like.

A higher evaluator score is not automatically a better lesson. Independent scoring matters because the generator can learn to satisfy the classifier's preferences without improving the underlying instruction. No human ratings, final calibration or full A–E private test are verified in this package. See `src/evaluation/evaluate.py` and notebook 07.

## 11 | Member 8: Application and deployment guide

When a user opens TutorLens, the Streamlit application loads the evaluator with `st.cache_resource` so a model is not reloaded on every interaction; the generator is loaded only when Improve is requested. The sidebar offers run A/C/D/E and Evaluate, Compare or Improve. Inputs are checked for nonempty text; Improve is disabled for A. Missing trained checkpoint files or invalid mappings raise errors rather than producing simulated predictions.

### Quick start (baseline)

```bash
git clone https://github.com/BedooShery04/TutorLens-AI.git
cd TutorLens-AI
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Use Python 3.12 for the integrated baseline environment; the original training metadata records Python 3.13.18. Required versions include scikit-learn 1.8.0, NumPy 2.3.5, SciPy 1.17.0 and Streamlit >=1.41,<2. Navigate to http://localhost:8501; choose Run A and enter a dialogue and tutor reply. The UI is implemented but has not been launched in the verified offline environment.

For neural inference install `requirements/torch.txt`, then place original C/D/E checkpoint exports into the appropriate directory. Required: weights.safetensors, config.json, label_map.json, encoder/config.json and tokenizer/; preserve original val_logits.csv for parity testing. Before selecting the model in the application:
```bash
python -m src.generation.check_team_evaluator --team-dir checkpoints/run_C --data-dir data/processed --n 354
```
Use a separate Python 3.11 environment with requirements/single_task.txt for Run B. Qwen generation requires available model weights and an appropriate CPU/GPU environment. The original Member 8 chat application is preserved at `src/inference/chat_app.py` but is not the primary improve pipeline.

## 12 | Repository and team integration

| Directory | Purpose |
|---|---|
| app.py / theme.css / assets/ | Streamlit entry point, styling and brand |
| data/processed/ | Shared training/validation and metadata |
| src/preprocessing / baseline | Preparing data and Run A |
| src/single_task / multi_task | Run B/C modeling interfaces |
| src/robustness / generation | Continuation experiments and feedback generation |
| src/evaluation / inference | Independent scoring and unified runtime |
| checkpoints/ / results/ | Model artifacts and recorded/replayed outputs |
| configs/ / notebooks/ | Settings and original training workflows |
| tests/ / scripts/ / docs/ | Verification, utilities and documentation |

### Meet the team

| Member | GitHub | Area |
|---|---|---|
| 01 | MahmudTala3t | Data preparation |
| 02 | BedooShery04 | Classical NLP |
| 03 | M-Daib | Single-task DeBERTa |
| 04 | HodaMahmoud111 | Multi-task RoBERTa |
| 05 | SaidAyad73 | Robustness research |
| 06 | nadabassemn666 | Generative improvement |
| 07 | ahmedhelmy321 | Independent evaluation |
| 08 | engaiabdallh | Streamlit integration |

The project now uses a single shared branch, `main`. Coordinate changes with the team before publishing, keep each contribution and its evidence traceable, and avoid overwriting another person's artifacts. All eight contributors are listed in the repository README with links to their GitHub profiles.

## 13 | Testing, artifact tracking and release gates

Run available tests and independently score validation:
```bash
python scripts/run_offline_tests.py
python -m src.evaluation.evaluate --run A --data-file data/processed/val.jsonl --split val --output results/new_A_validation
```

| Check | Status |
|---|---|
| Five generation rule/assertion scripts | Passed offline; no real LLM call |
| Integration replay, shape/order and split isolation | Passed |
| Missing model handling | Passed offline |
| Source compilation | Passed |
| Streamlit launch and full GUI | Not run |
| B/C/D/E inference and D/E GPU training | Not run; weights pending |
| Live Qwen generation and human evaluation | Not run in integrated environment |
| Internal closed test and confidence calibration | Not run |

All six available test scripts passed during the prior integration, including the real checkpoint replay. The supplied reports are retained and are not substituted with fabricated performance.

### Release checklist

| Deliverable | Required next action |
|---|---|
| Run B | Export 4 TF task weights, tokenizer, settings, logits |
| Run C | Original strict safetensors, configs, tokenizer, validation results |
| Runs D/E | Matched continuation/augmentation/JS weights and metrics |
| Qwen | Pretrained model access, pinned revision, generation rerun |
| Member 7 | Original metrics, calibration, private robustness and human review |
| Member 8 | Streamlit smoke test, real end-to-end acceptance and profiling |

Confirm model parity with source logits, reconcile Run A discrepancy, freeze selection rules, perform independent closed-test assessment and blinded review, then release a versioned application. Do not commit test samples, test prediction IDs, blind keys, raw reviewer sheets, credentials or private pairs. Model artifact hashes and exact versions should accompany any external weight storage.

## 14 | Limitations, future work and references

### Current limitations

The research results are on validation data and historical development subsets. The development dataset is imbalanced and responses from the same dialogue are correlated. Confidence values displayed by the current application are not calibrated. Heuristic verification cannot establish that a hint is mathematically sound or that students learn better. The neural models have differing backbones, frameworks, training settings and effective data policies; an architectural comparison must identify those confounders.

Our immediate priority is to collect the missing model exports and compare the models on consistent splits. After that, we can run paired ablations, estimate confidence intervals by dialogue and investigate ordinal modeling. Blinded human ratings will help us assess revisions, while pinned model versions and runtime logs will make experiments easier to reproduce. A separate learning-outcomes study would be needed before claiming educational effectiveness.

### Research papers (provided project references)

1. Maurya et al. (2025). Unifying AI Tutor Evaluation. NAACL. https://aclanthology.org/2025.naacl-long.57/
2. Kochmar et al. (2025). Findings of the BEA 2025 Shared Task on AI Tutor Evaluation. https://aclanthology.org/2025.bea-1.77/
3. Saha, Ganguli and Desarkar (2025). NLIP at BEA 2025 Shared Task. https://aclanthology.org/2025.bea-1.99/

### Repository evidence and reproducibility index
- `docs/INTEGRATION_REPORT.md` - verified changes and completed tests.
- `docs/MISSING_ARTIFACTS.md` - handoff checklist.
- `docs/SOURCE_SHA256.json` - input provenance hashes.
- `data/processed/data_audit.md` - counts, split checks and labels.
- `results/run_A/run_metadata.json` - training provenance and original runtime.
- `results/integration_run_A_validation/metrics.csv` - recomputed validation scores.
- `results/generation/results.md` - supplied oracle/deployment development experiment.
- `results/offline_test_log.txt` - actual executed test output.

All source code and recorded evidence are available in the private project repository. This documentation describes the specified snapshot, not a claimed completed production system.
