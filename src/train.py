import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix
)
from xgboost import XGBClassifier
import joblib
import os
import json

from preprocess import run_preprocessing

# ── Constants ──────────────────────────────────────────────────────────────────
ARTIFACTS_PATH = "artifacts/"
TEST_SIZE      = 0.2
RANDOM_STATE   = 42


# ── Split by engine, not by row ───────────────────────────────────────────────
def split_data(df, feature_cols):
    units = df['unit'].unique()
    train_units, val_units = train_test_split(
        units,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )
    train_df = df[df['unit'].isin(train_units)]
    val_df   = df[df['unit'].isin(val_units)]

    X_train = train_df[feature_cols]
    y_train = train_df['label']
    X_val   = val_df[feature_cols]
    y_val   = val_df['label']

    print(f"[split]  train engines={len(train_units)}  val engines={len(val_units)}")
    print(f"         train rows={len(X_train)}  val rows={len(X_val)}")
    return X_train, y_train, X_val, y_val


# ── Train XGBoost ─────────────────────────────────────────────────────────────
def train_model(X_train, y_train, X_val, y_val):
    # how many healthy rows per near-failure row — tells XGBoost to pay
    # more attention to the minority class (near-failure)
    ratio = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"[train]  class imbalance ratio = {ratio:.1f}x  (used as scale_pos_weight)")

    model = XGBClassifier(
        n_estimators     = 300,
        max_depth        = 6,
        learning_rate    = 0.05,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        scale_pos_weight = ratio,
        random_state     = RANDOM_STATE,
        eval_metric      = 'logloss',
        verbosity        = 0
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    print(f"[train]  training complete — {model.n_estimators} trees built")
    return model


# ── Evaluate ──────────────────────────────────────────────────────────────────
def evaluate_model(model, X_val, y_val):
    y_pred  = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]

    print("\n─── Classification Report ───────────────────────────────────────")
    print(classification_report(y_val, y_pred,
                                target_names=['Healthy', 'Near-Failure']))

    auc = roc_auc_score(y_val, y_proba)
    print(f"ROC-AUC : {auc:.4f}")

    cm = confusion_matrix(y_val, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"\nConfusion Matrix:")
    print(f"  True Negatives  (healthy,      correctly safe)  : {tn}")
    print(f"  False Positives (healthy,      wrongly alarmed) : {fp}")
    print(f"  False Negatives (near-failure, MISSED!)         : {fn}  ← most dangerous")
    print(f"  True Positives  (near-failure, caught)          : {tp}")

    # save metrics as JSON so the dashboard can display them later
    metrics = {
        "roc_auc"          : round(auc, 4),
        "true_negatives"   : int(tn),
        "false_positives"  : int(fp),
        "false_negatives"  : int(fn),
        "true_positives"   : int(tp),
        "recall_near_failure": round(tp / (tp + fn), 4),
        "precision_near_failure": round(tp / (tp + fp), 4),
    }
    os.makedirs(ARTIFACTS_PATH, exist_ok=True)
    with open(ARTIFACTS_PATH + "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[eval]   metrics saved to {ARTIFACTS_PATH}metrics.json")
    return metrics


# ── Feature importance ────────────────────────────────────────────────────────
def show_feature_importance(model, feature_cols, top_n=10):
    fi = pd.Series(model.feature_importances_,
                   index=feature_cols).sort_values(ascending=False)
    print(f"\n─── Top {top_n} Most Important Features ─────────────────────────────")
    for feat, score in fi.head(top_n).items():
        bar = "█" * int(score * 200)
        print(f"  {feat:<20} {score:.4f}  {bar}")
    return fi


# ── Save model ────────────────────────────────────────────────────────────────
def save_model(model):
    os.makedirs(ARTIFACTS_PATH, exist_ok=True)
    joblib.dump(model, ARTIFACTS_PATH + "model.pkl")
    print(f"\n[save]   model saved to {ARTIFACTS_PATH}model.pkl")


# ── Master pipeline ───────────────────────────────────────────────────────────
def run_training():
    print("=" * 60)
    print("PHASE 1 — Preprocessing")
    print("=" * 60)
    df, feature_cols = run_preprocessing()

    print("\n" + "=" * 60)
    print("PHASE 2 — Training")
    print("=" * 60)
    X_train, y_train, X_val, y_val = split_data(df, feature_cols)
    model = train_model(X_train, y_train, X_val, y_val)

    print("\n" + "=" * 60)
    print("PHASE 2 — Evaluation")
    print("=" * 60)
    metrics = evaluate_model(model, X_val, y_val)
    show_feature_importance(model, feature_cols)
    save_model(model)

    print("\n✓ All artifacts saved. Ready for Phase 3 (FastAPI).")
    return model, metrics


# ── Run directly ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_training()