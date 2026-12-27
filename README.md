<div align="center">

<img src="assets/tutorlens-logo.png" alt="TutorLens AI — book, feedback lens and checkmark" width="180">

# TutorLens AI

### Evaluate the feedback. Improve the teaching.

A research-driven NLP system for assessing and improving feedback from AI mathematics tutors.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![PyTorch](https://img.shields.io/badge/ML-PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Status](https://img.shields.io/badge/Status-Research%20%26%20Development-64748B)

[Documentation](#documentation) · [Overview](#overview) · [Architecture](#system-architecture) · [Experiments](#research-experiments) · [Results](#verified-results) · [Quick start](#quick-start) · [Team](#team-contributors) · [Contributing](#team-workflow)


[![Download Technical Documentation (PDF)](https://img.shields.io/badge/Download%20Technical%20Documentation-PDF%20%C2%B7%20v1.1-087F75?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](https://github.com/BedooShery04/TutorLens-AI/raw/refs/heads/main/docs/TutorLens_AI_Technical_Documentation.pdf)

</div>

---

## Documentation

| Resource | Description |
| :--- | :--- |
| **[Technical Documentation — PDF](docs/TutorLens_AI_Technical_Documentation.pdf)** | Version 1.1 · 16 pages · illustrated architecture, data, models, experiments, evaluation, deployment and team handoff. **[Download PDF](https://github.com/BedooShery04/TutorLens-AI/raw/refs/heads/main/docs/TutorLens_AI_Technical_Documentation.pdf)** |
| [Technical Documentation — Markdown](docs/TECHNICAL_DOCUMENTATION.md) | Source documentation, readable directly on GitHub. |
| [Integration Report](docs/INTEGRATION_REPORT.md) | Integration work and completed verification checks. |
| [Missing Artifacts Checklist](docs/MISSING_ARTIFACTS.md) | Pending model exports, validation and release requirements. |

> The documentation distinguishes verified results from supplied historical experiments and work still pending. The repository is private; sign in with authorized access to view or download its files.

## Overview

A mathematically correct response is not necessarily a pedagogically effective response. An AI tutor may reveal the final answer too early, fail to identify a student's mistake, or offer encouragement without a useful next step.

**TutorLens AI** takes a student–tutor dialogue and a tutor response, evaluates its pedagogical quality, and uses the identified weaknesses to guide the generation of improved feedback.

The project combines classical NLP baselines, transformer-based classification, multi-task learning, style-robustness research and evaluator-guided generative AI in a single Streamlit application.

| Capability | Description |
| :--- | :--- |
| **Evaluate** | Predict four pedagogical ratings and their confidence scores for a tutor response. |
| **Compare** | Assess two responses to the same dialogue side by side. |
| **Improve** | Generate and rank revised feedback using the selected trained evaluator; flag unsuitable candidates for review. |

The current repository is a **development release**. Run A is available and has been independently replayed on validation data. Neural inference and live generation require the remaining checkpoint exports and verification.

### Pedagogical dimensions

| Dimension | Evaluation question |
| :--- | :--- |
| Mistake Identification (MI) | Does the tutor recognize the student's mistake? |
| Mistake Location (ML) | Does the tutor locate where the mistake occurred? |
| Providing Guidance (PG) | Does the tutor provide meaningful guidance? |
| Actionability (ACT) | Does the tutor give the student an executable next step? |

Each dimension is a three-class classification task: **0 = No**, **1 = To some extent**, **2 = Yes**.

<details>
<summary><b>Example: what makes feedback helpful?</b></summary>

**Student:** I expanded `3(x + 2) = 15` as `3x + 2 = 15`.

**Original tutor response:** Your answer is incorrect. The answer is x = 3.

**Pedagogically improved response:** Remember that 3 must multiply both terms inside the brackets. Try calculating 3 × 2, then rewrite the expression.

The improved response explains the source of the mistake and gives the student a concrete next step without revealing the final solution. This is an illustrative example, not a recorded model inference.

</details>

## System Architecture

```mermaid
flowchart TD
    U["Student–tutor dialogue + tutor response"] --> S["Streamlit application"]
    S --> E["Selected evaluator • Run A / C / D / E"]
    E --> H["Four pedagogical predictions"]
    H --> V["Evaluate / Compare"]
    H -->|Improve: trained C / D / E| P["Weakness-aware prompt"]
    P --> Q["Qwen2.5-3B-Instruct"]
    Q --> K["Candidate generation"]
    K --> R["Re-evaluation and ranking"]
    E -. Frozen evaluator .-> R
    R --> C{"Verification checks"}
    C -->|Eligible improvement| I["Improved feedback"]
    C -->|No eligible candidate| F["Review required"]
    I --> S
    F --> S
```

The multi-task evaluator uses one shared RoBERTa encoder with four independent classification heads, rather than performing four separate encoder passes. All evaluator adapters expose logits in the standardized shape **`(batch_size, 4, 3)`** in MI → ML → PG → ACT order. Run A exposes log probabilities in this interface.

The application invokes Python model modules directly through Streamlit. It does not require a separate frontend or FastAPI server. Automatic generation checks are heuristic and do not establish mathematical correctness or actual learning gains.

## Dataset

The evaluation benchmark is based on the BEA 2025 AI tutor evaluation shared task and MRBench. The project's development dataset contains **300 dialogues and 2,476 tutor responses**.

| Split | Dialogues | Responses | Access |
| :--- | ---: | ---: | :--- |
| Training | 210 | 1,734 | Team |
| Validation | 43 | 354 | Team |
| Internal held-out test | 47 | 388 | Independent evaluator only |
| **Total** | **300** | **2,476** | |

Splitting is dialogue-based to prevent replies from the same conversation appearing across different splits. The [data audit](data/processed/data_audit.md) records zero overlapping dialogue IDs, class distributions and duplicate-pair counts. The official external unlabeled test is separate from the internal held-out test; supervised scores cannot be computed without its gold labels.

## Research Experiments

The evaluator experiments compare classical methods, independently trained transformers and shared-encoder learning. The robustness extensions investigate whether pedagogically equivalent changes in writing style produce stable predictions.

| Run | Approach | Artifact status |
| :--- | :--- | :--- |
| **A** | TF-IDF + logistic regression | Trained checkpoint included; validation replay verified |
| **B** | Four DeBERTa-v3-small models (single-task, TensorFlow) | Notebook and adapter; weights pending |
| **C** | RoBERTa-base shared encoder + four heads (PyTorch) | Model definition and notebook; weights pending |
| **D** | Matched continued training with verified style augmentation | Training code; weights/results pending |
| **E** | Augmentation + Jensen–Shannon consistency regularization | Training code; weights/results pending |

The D/E training protocol includes a matched continuation baseline. This is important when isolating the effect of augmentation and consistency loss from additional training.

The generation study contrasts the following conditions:

| Run | Feedback strategy |
| :--- | :--- |
| G0 | Original tutor response |
| G1 | Generic rewriting prompt |
| G2 | Evaluator-guided generation |
| G3 | Guided generation with candidate ranking and verification |

The supplied Member 6 code and recorded development experiments are retained in [results/generation](results/generation/). The active configuration uses Qwen2.5-3B-Instruct. Live neural generation has not yet been independently rerun in the integrated environment.

## Verified Results

**Run A · Internal validation · 354 replies per task**

| Pedagogical dimension | Strict Macro-F1 | Lenient Macro-F1 | Accuracy |
| :--- | ---: | ---: | ---: |
| Identification | 65.34% | 82.25% | 83.33% |
| Location | 50.94% | 71.54% | 65.54% |
| Guidance | 55.16% | 74.62% | 58.19% |
| Actionability | 57.84% | 76.24% | 67.80% |
| **Mean across tasks** | **57.32%** | **76.16%** | **68.71%** |

Strict Macro-F1 treats all three classes separately. Lenient evaluation combines the two positive classes. These figures were recomputed from the supplied trained baseline, **not** from the closed test or the official BEA leaderboard.

- **6/6** offline test scripts passed, including generation-rule tests and a real checkpoint replay.
- **1,416** task predictions replayed from the original validation data.
- **8.88 × 10⁻¹⁶** maximum absolute difference from saved Run A logits.

Source: [recomputed metrics](results/integration_run_A_validation/metrics.csv) · [test log](results/offline_test_log.txt) · [integration report](docs/INTEGRATION_REPORT.md).

The original Member 7 notebook reports a different Run A aggregate (56.78% Macro-F1); this discrepancy is open for reconciliation. No final A–E comparison or neural end-to-end performance is claimed until the corresponding artifacts and independent evaluations are available.

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/BedooShery04/TutorLens-AI.git
cd TutorLens-AI
```

Repository access is required.

### 2. Install dependencies

Use **Python 3.12** for the provided baseline and pinned dependencies.

```bash
python -m venv .venv
```

Activate the environment:

| Windows (PowerShell) | Linux / macOS |
| :--- | :--- |
| `.venv\Scripts\Activate.ps1` | `source .venv/bin/activate` |

```bash
python -m pip install -r requirements.txt
```

### 3. Launch TutorLens

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501), select **Run A**, enter the dialogue and feedback, and choose Evaluate or Compare. The shipped checkpoint is real; displayed confidence is uncalibrated. Streamlit launch is not part of the completed offline verification.

<details>
<summary><b>Enable RoBERTa evaluation and Qwen feedback generation</b></summary>

Install the neural dependencies:

```bash
python -m pip install -r requirements/torch.txt
```

Place the original C/D/E model exports into their respective checkpoint directories. A trained RoBERTa export must contain `weights.safetensors`, `encoder/config.json`, `tokenizer/`, `config.json` and `label_map.json`. Preserve the corresponding validation logits.

Before selecting Run C in the app, verify inference parity:

```bash
python -m src.generation.check_team_evaluator --team-dir checkpoints/run_C --data-dir data/processed --n 354
```

Repeat for D/E using their original saved logits. The Improve operation also needs access to the configured Qwen model weights. See [missing artifacts](docs/MISSING_ARTIFACTS.md) and [generation config](configs/generation/generation_config.json).

Run B is intentionally evaluated in a separate Python 3.11/TensorFlow environment with `requirements/single_task.txt`; those dependency pins still require testing.

</details>

<details>
<summary><b>Run the robustness ablation or optional chat interface</b></summary>

With the original Run C checkpoint and a supported GPU/BF16 environment:

```bash
python -m src.robustness.roberta_ablation --data data/processed --checkpoint checkpoints/run_C --pairs experiments/robustness/manual_pairs_train.json --config configs/robustness.json --output results/ablation_new
```

This runs the matched continuation baseline and augmentation/JS variants without overwriting original results. It is a training-only workflow. Member 7 owns private robustness evaluation.

The optional legacy Member 8 chat interface is preserved in `src/inference/chat_app.py`. Run it from the project root with the root on PYTHONPATH and the required neural checkpoint configured.

</details>

## Reproducibility

Run the available offline test suite and generate a fresh validation report:

```bash
python scripts/run_offline_tests.py
python -m src.evaluation.evaluate --run A --data-file data/processed/val.jsonl --split val --output results/new_A_validation
```

Training notebooks retain their Colab/Kaggle input conventions. Use training/validation data and label metadata only. Model selection, hyperparameter tuning and calibration must be performed without access to the held-out test.

## Repository Structure

```text
TutorLens-AI/
├── app.py                   # Streamlit entry point
├── theme.css                # Shared application styling
├── assets/                  # Project brand assets
├── data/processed/          # Training, validation and label metadata
├── src/
│   ├── preprocessing/       # Data preparation
│   ├── baseline/            # Classical NLP
│   ├── single_task/         # Single-task DeBERTa
│   ├── multi_task/          # Shared-encoder RoBERTa
│   ├── robustness/          # Augmentation and consistency loss
│   ├── generation/          # Qwen, ranking and verification
│   ├── evaluation/          # Independent scoring
│   └── inference/           # Unified runtime
├── checkpoints/             # Run A–E model artifact directories
├── configs/                 # Model and experiment settings
├── notebooks/               # Original training/evaluation workflows
├── experiments/             # Training-only research resources
├── results/                 # Recorded and independently replayed outputs
├── tests/                   # Offline and integration assertions
├── scripts/                 # Test utilities
├── requirements/            # Framework-specific environments
└── docs/                    # Integration, provenance and missing artifacts
```

## Team Contributors

An eight-member research and development team, organized by responsibility.

<table align="center">
  <tr>
    <td align="center" width="25%"><a href="https://github.com/MahmudTala3t"><img src="https://github.com/MahmudTala3t.png?size=160" width="88" height="88" alt="MahmudTala3t's GitHub avatar"><br><b>@MahmudTala3t</b></a><br><sub>Member 01 · Data Preparation</sub></td>
    <td align="center" width="25%"><a href="https://github.com/BedooShery04"><img src="https://github.com/BedooShery04.png?size=160" width="88" height="88" alt="BedooShery04's GitHub avatar"><br><b>@BedooShery04</b></a><br><sub>Member 02 · Classical NLP</sub></td>
    <td align="center" width="25%"><br><b>Member 03</b><br><sub>Single-task Learning</sub><br><sub>GitHub profile pending</sub><br><br></td>
    <td align="center" width="25%"><a href="https://github.com/HodaMahmoud111"><img src="https://github.com/HodaMahmoud111.png?size=160" width="88" height="88" alt="HodaMahmoud111's GitHub avatar"><br><b>@HodaMahmoud111</b></a><br><sub>Member 04 · Multi-task Learning</sub></td>
  </tr>
  <tr>
    <td align="center" width="25%"><a href="https://github.com/SaidAyad73"><img src="https://github.com/SaidAyad73.png?size=160" width="88" height="88" alt="SaidAyad73's GitHub avatar"><br><b>@SaidAyad73</b></a><br><sub>Member 05 · Robustness Research</sub></td>
    <td align="center" width="25%"><a href="https://github.com/nadabassemn666"><img src="https://github.com/nadabassemn666.png?size=160" width="88" height="88" alt="nadabassemn666's GitHub avatar"><br><b>@nadabassemn666</b></a><br><sub>Member 06 · Generative AI</sub></td>
    <td align="center" width="25%"><br><b>Member 07</b><br><sub>Independent Evaluation</sub><br><sub>GitHub profile pending</sub><br><br></td>
    <td align="center" width="25%"><a href="https://github.com/engaiabdallh"><img src="https://github.com/engaiabdallh.png?size=160" width="88" height="88" alt="engaiabdallh's GitHub avatar"><br><b>@engaiabdallh</b></a><br><sub>Member 08 · System Integration</sub></td>
  </tr>
</table>

The two pending profiles will be linked when their GitHub usernames are available.

## Team Workflow

| Member | Responsibility | Branch |
| :--- | :--- | :--- |
| 01 | Data preparation | [feature/member-01-data](https://github.com/BedooShery04/TutorLens-AI/tree/feature/member-01-data) |
| 02 | Classical NLP | [feature/member-02-baseline](https://github.com/BedooShery04/TutorLens-AI/tree/feature/member-02-baseline) |
| 03 | Single-task learning | [feature/member-03-single-task](https://github.com/BedooShery04/TutorLens-AI/tree/feature/member-03-single-task) |
| 04 | Multi-task learning | [feature/member-04-multi-task](https://github.com/BedooShery04/TutorLens-AI/tree/feature/member-04-multi-task) |
| 05 | Robustness research | [feature/member-05-robustness](https://github.com/BedooShery04/TutorLens-AI/tree/feature/member-05-robustness) |
| 06 | Generative improvement | [feature/member-06-generation](https://github.com/BedooShery04/TutorLens-AI/tree/feature/member-06-generation) |
| 07 | Independent evaluation | [feature/member-07-evaluation](https://github.com/BedooShery04/TutorLens-AI/tree/feature/member-07-evaluation) |
| 08 | System integration | [feature/member-08-integration](https://github.com/BedooShery04/TutorLens-AI/tree/feature/member-08-integration) |

```mermaid
flowchart LR
    F["Member feature branches"] -->|Pull request| D["develop"]
    D -->|Integration review and tests| M["main"]
```

Each member works in their assigned branch, opens a pull request into `develop`, and includes test evidence and artifact changes in the review. Changes reach `main` after integration review. This is the intended team workflow, not an enforced branch-protection rule.

**Data policy:** do not commit credentials, the closed-test records, held-out robustness pairs, blind review sheets/keys or per-sample private test predictions. Those materials are distributed separately to authorized evaluators. Keep large neural weights outside Git and reference their exact versions.

## Research Foundations

This project is inspired by the following 2025 publications. Its robustness and generative extensions are proposed research contributions; no novelty or superiority is claimed without further evaluation.

1. [Unifying AI Tutor Evaluation — NAACL 2025](https://aclanthology.org/2025.naacl-long.57/) — pedagogical evaluation dimensions and MRBench.
2. [BEA 2025 Shared Task on AI Tutor Evaluation](https://aclanthology.org/2025.bea-1.77/) — benchmark tracks, classification and evaluation protocol.
3. [NLIP at the BEA 2025 Shared Task](https://aclanthology.org/2025.bea-1.99/) — transformer fine-tuning, multi-task and alternative modeling approaches.

---

<div align="center">

**TutorLens AI** · Research project · NLP for educational feedback

[Download documentation (PDF)](https://github.com/BedooShery04/TutorLens-AI/raw/refs/heads/main/docs/TutorLens_AI_Technical_Documentation.pdf) · [Technical documentation (Markdown)](docs/TECHNICAL_DOCUMENTATION.md) · [Integration report](docs/INTEGRATION_REPORT.md) · [Artifact checklist](docs/MISSING_ARTIFACTS.md) · [Data audit](data/processed/data_audit.md)

</div>
