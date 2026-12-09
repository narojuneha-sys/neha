"""Train and evaluate every model, then save artefacts used by the web app.

Run from the project root:   python -m ml.train
"""
import json
import os
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, classification_report)
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras

from .dataset import CLASS_NAMES, load_dataset, handcrafted_features, model_inputs
from .model import build_cnn_lstm, build_cnn, build_lstm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "saved_models")
PLOT_DIR = os.path.join(ROOT, "static", "results")
EPOCHS = 50


def scores(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro")),
        "recall": float(recall_score(y_true, y_pred, average="macro")),
        "f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def latency_ms(predict_one, sample, runs=50):
    predict_one(sample)  # warm-up
    t = time.perf_counter()
    for _ in range(runs):
        predict_one(sample)
    return (time.perf_counter() - t) * 1000 / runs


def plot_confusion(cm, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cm, cmap="Blues")
    labels = ["Normal", "Left", "Right"]
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("CNN-LSTM confusion matrix")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_history(hist, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    a1.plot(hist["diagnosis_accuracy"], label="train")
    a1.plot(hist["val_diagnosis_accuracy"], label="validation")
    a1.set_title("Diagnosis accuracy")
    a1.set_xlabel("epoch")
    a1.legend()
    a2.plot(hist["loss"], label="train")
    a2.plot(hist["val_loss"], label="validation")
    a2.set_title("Total loss")
    a2.set_xlabel("epoch")
    a2.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)
    tf.random.set_seed(42)

    X, y, sev, source = load_dataset()
    print(f"Dataset: {source}, {len(y)} samples, shape {X.shape}")
    X_tr, X_te, y_tr, y_te, s_tr, s_te = train_test_split(
        X, y, sev, test_size=0.2, stratify=y, random_state=42)

    results, cnn_lstm_history = {}, None
    for name, builder in [("CNN-LSTM (proposed)", build_cnn_lstm),
                          ("CNN only", build_cnn), ("LSTM only", build_lstm)]:
        print(f"\n=== Training {name} ===")
        model = builder()
        hist = model.fit(
            model_inputs(X_tr), {"diagnosis": y_tr, "severity": s_tr},
            validation_split=0.15, epochs=EPOCHS, batch_size=64, verbose=2,
            callbacks=[keras.callbacks.EarlyStopping(
                monitor="val_diagnosis_accuracy", mode="max", patience=10, restore_best_weights=True),
                       keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)],
        )
        probs, sev_pred = model.predict(model_inputs(X_te), verbose=0)
        pred = probs.argmax(1)
        r = scores(y_te, pred)
        r["severity_mae"] = float(np.abs(sev_pred.ravel() - s_te).mean())
        r["latency_ms"] = latency_ms(lambda s: model(model_inputs(s), training=False), X_te[:1])
        r["params"] = int(model.count_params())
        results[name] = r
        print(json.dumps(r, indent=2))
        if builder is build_cnn_lstm:
            model.save(os.path.join(MODEL_DIR, "cnn_lstm.keras"))
            cm = confusion_matrix(y_te, pred)
            plot_confusion(cm, os.path.join(PLOT_DIR, "confusion_matrix.png"))
            cnn_lstm_history = hist.history
            report = classification_report(y_te, pred, target_names=CLASS_NAMES, output_dict=True)

    print("\n=== Training Random Forest baseline (hand-crafted features) ===")
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(handcrafted_features(X_tr), y_tr)
    pred = rf.predict(handcrafted_features(X_te))
    r = scores(y_te, pred)
    r["severity_mae"] = None
    r["latency_ms"] = latency_ms(lambda s: rf.predict(handcrafted_features(s)), X_te[:1])
    r["params"] = None
    results["Random Forest baseline"] = r
    joblib.dump(rf, os.path.join(MODEL_DIR, "rf_baseline.joblib"))

    plot_history(cnn_lstm_history, os.path.join(PLOT_DIR, "training_history.png"))

    # a few held-out recordings per class, used by the "sample recording" demo
    demo = {c: X_te[y_te == c][:20] for c in range(len(CLASS_NAMES))}
    np.savez(os.path.join(MODEL_DIR, "demo_samples.npz"),
             **{f"class_{c}": v for c, v in demo.items()},
             **{f"sev_{c}": s_te[y_te == c][:20] for c in range(len(CLASS_NAMES))})

    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump({
            "dataset": source, "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
            "models": results, "per_class": {k: report[k] for k in CLASS_NAMES},
            "confusion_matrix": cm.tolist(),
            "trained_at": time.strftime("%Y-%m-%d %H:%M"),
        }, f, indent=2)
    print("\nSaved models and metrics to", MODEL_DIR)


if __name__ == "__main__":
    main()
