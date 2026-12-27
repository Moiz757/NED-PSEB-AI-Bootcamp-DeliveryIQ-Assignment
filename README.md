# DeliveryIQ — End-to-End Tabular ML App (Track A)

A checkout-time binary classifier that estimates late-delivery risk and supports single-order and batch CSV predictions.

> **Dataset note:** This repository includes a deterministic synthetic 300-row dataset matching the DeliveryIQ starter schema so the project runs out of the box. For exact starter-track reproduction, replace `data/delivery_orders.csv` with the instructor's original file from the [starter repository](https://github.com/ZafarAli110/ned-ai-bootcamp/tree/main/week3/day2/08_deliveryiq_starter/data).

## Problem framing and leakage check
- Target: `is_late` (1 = delivery exceeds 30 minutes).
- Safe features: distance, item count, estimated prep time, rain, peak-hour flag, and derived estimated total minutes.
- Excluded: `delivery_mins` and `actual_prep_mins` (post-checkout/future information); `order_id` (identifier, not a predictive feature).

## Latest evaluation (updated dataset)
The included dataset has 300 rows (263 on-time and 37 late orders). With the stratified 60/20/20 split and a 0.35 warning threshold, **Random Forest (200 trees)** was selected by validation F1. On the sealed test split it achieved:

| Metric | Result |
|---|---:|
| Accuracy | 81.67% |
| Precision | 35.71% |
| Recall | 71.43% |
| F1-score | 47.62% |
| ROC-AUC | 85.18% |

The sealed test confusion matrix is TN=44, FP=9, FN=2, TP=5. These metrics describe this small educational dataset only; they should not be interpreted as expected real-world delivery performance. The full validation comparison and error analysis are in `reports/`.

## Project structure
```text
DeliveryIQ_Assignment/
├── app.py
├── pipeline.py
├── train.py
├── predict.py
├── MODEL_CARD.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── delivery_orders.csv
│   └── new_orders.csv
├── reports/                 # generated evaluation reports
└── artifacts/               # generated model (ignored by git)
```

## Setup
Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Train and evaluate
```bash
python train.py
```
This creates `artifacts/deliveryiq_v1.joblib` and writes:
- `reports/validation_model_comparison.csv`
- `reports/validation_errors.csv`
- `reports/test_metrics.json`

The data is split 60/20/20 with stratification and `random_state=42` before fitting preprocessing. A DummyClassifier and three real models are compared on one fixed validation set. The winning non-dummy model is selected by validation F1 at cutoff 0.35, refit on train+validation, and evaluated once on the sealed test set.

## Run inference
```bash
python predict.py
```
Invalid inputs are rejected by Pydantic before `predict_proba()` is called.

## Launch Streamlit
```bash
streamlit run app.py
```
Use the Single order tab for interactive prediction or Batch CSV to upload a CSV, review accepted/rejected rows and download scored results.

## GitHub submission checklist
- Push this folder to a **public** GitHub repository.
- Keep `.venv/`, `__pycache__/`, `artifacts/`, and `*.joblib` out of Git.
- Include `README.md` and `MODEL_CARD.md`.
- Add your name and student ID to the submission text file; do not commit private identifiers to a public repository.
