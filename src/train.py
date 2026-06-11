"""
train.py
────────
Model definitions, training loop, hyperparameter tuning, and evaluation helpers.
"""

import json
import warnings
import numpy as np
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import (
    roc_auc_score, f1_score, average_precision_score,
    classification_report, confusion_matrix,
)

import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")


# ── Model catalogue ────────────────────────────────────────────────────────────

def get_base_models() -> dict:
    """Return a dict of {name: unfitted_model}."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=0.5, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=5,
            random_state=42, n_jobs=-1
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", random_state=42, n_jobs=-1
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, n_jobs=-1, verbose=-1
        ),
    }


# ── Training helpers ───────────────────────────────────────────────────────────

def train_and_evaluate(
    models: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> dict:
    """
    Fit all models and compute validation metrics.
    Returns {name: {model, ROC-AUC, F1, Avg Precision, y_proba, y_pred}}.
    """
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred  = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]

        results[name] = {
            "model":         model,
            "ROC-AUC":       roc_auc_score(y_val, y_proba),
            "F1":            f1_score(y_val, y_pred),
            "Avg Precision": average_precision_score(y_val, y_proba),
            "y_proba":       y_proba,
            "y_pred":        y_pred,
        }

        print(
            f"{name:<22} | ROC-AUC: {results[name]['ROC-AUC']:.4f} "
            f"| F1: {results[name]['F1']:.4f} "
            f"| AvgPrec: {results[name]['Avg Precision']:.4f}"
        )

    return results


def tune_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_iter: int = 30,
    cv: int = 5,
    random_state: int = 42,
) -> xgb.XGBClassifier:
    """
    RandomizedSearchCV over XGBoost hyperparameters.
    Returns the best fitted estimator.
    """
    param_grid = {
        "n_estimators":     [200, 300, 400],
        "max_depth":        [4, 5, 6],
        "learning_rate":    [0.03, 0.05, 0.08],
        "subsample":        [0.7, 0.8, 0.9],
        "colsample_bytree": [0.7, 0.8],
        "min_child_weight": [1, 3, 5],
    }

    base = xgb.XGBClassifier(
        eval_metric="logloss", random_state=random_state, n_jobs=-1
    )
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

    search = RandomizedSearchCV(
        base, param_grid,
        n_iter=n_iter, cv=skf, scoring="roc_auc",
        random_state=random_state, n_jobs=-1, verbose=0,
    )
    search.fit(X_train, y_train)

    print(f"Best CV ROC-AUC: {search.best_score_:.4f}")
    print(f"Best params:     {search.best_params_}")

    return search.best_estimator_, search.best_params_


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_on_test(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """
    Full evaluation on the held-out test set.
    Returns a metrics dict.
    """
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred  = (y_proba >= threshold).astype(int)

    metrics = {
        "ROC-AUC":       roc_auc_score(y_test, y_proba),
        "F1":            f1_score(y_test, y_pred),
        "Avg Precision": average_precision_score(y_test, y_proba),
    }

    print("\n=== Test Set Results ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    print()
    print(classification_report(
        y_test, y_pred, target_names=["Not Converted", "Converted"]
    ))

    return metrics, y_pred, y_proba


def find_best_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Return the threshold that maximises F1 on the given set."""
    thresholds = np.linspace(0.1, 0.9, 200)
    f1s = [f1_score(y_true, (y_proba >= t).astype(int), zero_division=0)
           for t in thresholds]
    best_t = float(thresholds[np.argmax(f1s)])
    print(f"Best F1 threshold: {best_t:.4f}  (F1 = {max(f1s):.4f})")
    return best_t


# ── Persistence ───────────────────────────────────────────────────────────────

def save_artifacts(
    model,
    scaler,
    le_dict: dict,
    feature_names: list,
    metrics: dict,
    best_params: dict,
    best_threshold: float,
    y_test: np.ndarray,
    model_dir: str = "models",
) -> None:
    """Persist model, scaler, encoders, and metadata JSON."""
    joblib.dump(model,    f"{model_dir}/best_model_xgb.pkl")
    joblib.dump(scaler,   f"{model_dir}/scaler.pkl")
    joblib.dump(le_dict,  f"{model_dir}/label_encoders.pkl")

    metadata = {
        "model":           "XGBoost (tuned)",
        "features":        feature_names,
        "target":          "Conversion",
        "test_roc_auc":    float(metrics["ROC-AUC"]),
        "test_f1":         float(metrics["F1"]),
        "test_avg_prec":   float(metrics["Avg Precision"]),
        "best_threshold":  float(best_threshold),
        "best_params":     best_params,
        "class_balance": {
            "0": int(np.sum(y_test == 0)),
            "1": int(np.sum(y_test == 1)),
        },
    }

    with open(f"{model_dir}/model_metadata.json", "w") as fh:
        json.dump(metadata, fh, indent=2)

    print(f"Artifacts saved to {model_dir}/")
    for fname in ["best_model_xgb.pkl", "scaler.pkl",
                  "label_encoders.pkl", "model_metadata.json"]:
        print(f"  ✅ {fname}")
