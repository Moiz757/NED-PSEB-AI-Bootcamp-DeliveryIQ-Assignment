"""Train, compare, evaluate and save the selected DeliveryIQ pipeline."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, accuracy_score, roc_auc_score,
                             classification_report)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from pipeline import SAFE_FEATURES, TARGET_COL, add_domain_features, build_pipeline

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "delivery_orders.csv"
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"
THRESHOLD = 0.35

def train_and_save():
    raw = pd.read_csv(DATA_PATH)
    # Explicit leakage/PII exclusion: order_id is an identifier; actual_prep_mins and
    # delivery_mins are only known after checkout. None enters X.
    data = add_domain_features(raw)
    X, y = data[SAFE_FEATURES], data[TARGET_COL].astype(int)
    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
      
        X_pool, y_pool, test_size=0.25, random_state=42, stratify=y_pool)

    candidates = [
      
      ("Dummy (most frequent)", DummyClassifier(strategy="most_frequent")),
      
      ("Logistic Regression", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42)),
      
      ("Decision Tree (depth=3)", DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=42, class_weight="balanced")),
      
      ("Random Forest (200)", RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=4, class_weight="balanced", random_state=42)),
    ]
    records, fitted = [], {}
    for name, estimator in candidates:
        pipe = build_pipeline(estimator)
      
        pipe.fit(X_train, y_train)
      
      probs = pipe.predict_proba(X_val)[:, 1]
        pred = (probs >= THRESHOLD).astype(int)
      
records.append({
            "model": name,
            "accuracy": accuracy_score(y_val, pred),
            "precision": precision_score(y_val, pred, zero_division=0),
            "recall": recall_score(y_val, pred, zero_division=0),
            "f1": f1_score(y_val, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_val, probs) if y_val.nunique() == 2 else float("nan")
        })
        fitted[name] = pipe

    scoreboard = pd.DataFrame(records).sort_values(["f1", "recall"], ascending=False)
    non_dummy = scoreboard[scoreboard.model != "Dummy (most frequent)"]
    winner_name = non_dummy.iloc[0]["model"]
    winner = fitted[winner_name]

    # Validation-only diagnostics at the predeclared operating cutoff.
    val_probs = winner.predict_proba(X_val)[:, 1]
    val_pred = (val_probs >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, val_pred, labels=[0, 1]).ravel()
    mistakes = X_val.copy()
    mistakes["actual_is_late"] = y_val
    mistakes["predicted_is_late"] = val_pred
    mistakes["prob_late"] = val_probs
    mistakes["error_type"] = np.where((y_val == 0) & (val_pred == 1), "FP",
                               np.where((y_val == 1) & (val_pred == 0), "FN", ""))
    mistakes = mistakes[mistakes.error_type != ""]

    # Lock model choice using validation, then refit on train+validation only.
    X_dev = pd.concat([X_train, X_val])
    y_dev = pd.concat([y_train, y_val])
    final_model = build_pipeline(candidates[[c[0] for c in candidates].index(winner_name)][1])
    final_model.fit(X_dev, y_dev)
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, ARTIFACT_PATH)

    # Sealed test is touched only once after model selection.
    test_probs = final_model.predict_proba(X_test)[:, 1]
    test_pred = (test_probs >= THRESHOLD).astype(int)
    t_tn, t_fp, t_fn, t_tp = confusion_matrix(y_test, test_pred, labels=[0, 1]).ravel()
    test_metrics = {
        "cutoff": THRESHOLD, "tn": int(t_tn), "fp": int(t_fp), "fn": int(t_fn), "tp": int(t_tp),
        "precision": float(precision_score(y_test, test_pred, zero_division=0)),
        "recall": float(recall_score(y_test, test_pred, zero_division=0)),
        "f1": float(f1_score(y_test, test_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_test, test_pred)),
        "roc_auc": float(roc_auc_score(y_test, test_probs)) if y_test.nunique() == 2 else None
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    scoreboard.to_csv(ROOT / "reports" / "validation_model_comparison.csv", index=False)
    mistakes.to_csv(ROOT / "reports" / "validation_errors.csv", index=True)
    with open(ROOT / "reports" / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)
    print("\nValidation model comparison:\n", scoreboard.to_string(index=False))
    print(f"\nWinner: {winner_name} (selected by validation F1)")
    print(f"Validation confusion matrix TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print("\nSealed test metrics:", json.dumps(test_metrics, indent=2))
    if not mistakes.empty:
        print("\nExample validation mistakes:\n", mistakes.head(2).to_string())
    print(f"\nSaved pipeline: {ARTIFACT_PATH}")
    return scoreboard, test_metrics, winner_name

if __name__ == "__main__":
    train_and_save()
