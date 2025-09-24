import os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, RocCurveDisplay, ConfusionMatrixDisplay
from joblib import dump

from features import FEATURE_COLS  # reuse list

def load_dataset():
    frames = []
    for f in os.listdir("data/processed"):
        if f.startswith("features_") and f.endswith(".csv"):
            frames.append(pd.read_csv(f"data/processed/{f}"))
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["symbol","date"]).reset_index(drop=True)
    return df

def evaluate_and_plots(y_true, y_proba, outputs="outputs"):
    os.makedirs(outputs, exist_ok=True)
    y_pred = (y_proba >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_up": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_up": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_up": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba))
    }
    with open(os.path.join(outputs, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("[METRICS]", metrics)

    # ROC
    RocCurveDisplay.from_predictions(y_true, y_proba)
    plt.title("ROC Curve")
    plt.savefig(os.path.join(outputs, "roc_curve.png")); plt.close()

    # Confusion Matrix
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred)
    plt.title("Confusion Matrix")
    plt.savefig(os.path.join(outputs, "confusion_matrix.png")); plt.close()

def train_main():
    df = load_dataset()
    X = df[FEATURE_COLS].values
    y = df["target_up"].values

    # Time-aware CV: last fold acts as final "test-like" view
    tscv = TimeSeriesSplit(n_splits=5)
    oof_proba = np.zeros(len(df))
    model = LogisticRegression(max_iter=200, n_jobs=None)  # simple & fast

    for tr_idx, te_idx in tscv.split(X):
        Xtr, Xte = X[tr_idx], X[te_idx]
        ytr = y[tr_idx]
        model.fit(Xtr, ytr)
        oof_proba[te_idx] = model.predict_proba(Xte)[:,1]

    evaluate_and_plots(df["target_up"].values, oof_proba)

    # Fit on full data & save model
    model.fit(X, y)
    os.makedirs("models", exist_ok=True)
    dump(model, "models/model.pkl")
    with open("models/metadata.json","w") as f:
        json.dump({"model":"LogisticRegression","features":FEATURE_COLS}, f, indent=2)
    print("[OK] Saved model to models/model.pkl")

if __name__ == "__main__":
    train_main()
