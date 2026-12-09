"""Loads the trained CNN-LSTM once and serves predictions to the web app."""
import json
import os
import threading
import time

import numpy as np

from .dataset import CLASS_NAMES, SEQ_LEN, N_FEATURES, model_inputs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "saved_models", "cnn_lstm.keras")
DEMO_PATH = os.path.join(ROOT, "saved_models", "demo_samples.npz")
METRICS_PATH = os.path.join(ROOT, "saved_models", "metrics.json")


def severity_level(sev):
    if sev < 0.2:
        return "None / borderline"
    if sev < 0.45:
        return "Mild"
    if sev < 0.7:
        return "Moderate"
    return "Severe"


class Predictor:
    _lock = threading.Lock()

    def __init__(self):
        self.model = None

    def ready(self):
        return os.path.exists(MODEL_PATH)

    def _load(self):
        with self._lock:
            if self.model is None:
                from tensorflow import keras
                self.model = keras.models.load_model(MODEL_PATH)
                self.model(model_inputs(np.zeros((1, SEQ_LEN, N_FEATURES))), training=False)
        return self.model

    def predict(self, seq):
        model = self._load()
        t = time.perf_counter()
        x = model_inputs(np.asarray(seq, dtype=np.float32).reshape(1, SEQ_LEN, N_FEATURES))
        probs, sev = model(x, training=False)
        latency = (time.perf_counter() - t) * 1000
        probs = np.asarray(probs)[0]
        cls = int(probs.argmax())
        severity = float(np.asarray(sev)[0, 0]) if cls != 0 else 0.0
        return {
            "class_id": cls,
            "label": CLASS_NAMES[cls],
            "affected_eye": {0: "none", 1: "left", 2: "right"}[cls],
            "confidence": float(probs[cls]),
            "probabilities": {CLASS_NAMES[i]: float(p) for i, p in enumerate(probs)},
            "severity": round(severity, 3),
            "severity_level": severity_level(severity) if cls else "None",
            "latency_ms": round(latency, 2),
        }


def demo_sample(class_id, rng=None):
    """A held-out test recording of the requested class (not seen in training)."""
    rng = rng or np.random.default_rng()
    d = np.load(DEMO_PATH)
    arr = d[f"class_{class_id}"]
    i = int(rng.integers(len(arr)))
    return arr[i], float(d[f"sev_{class_id}"][i])


def load_metrics(path=METRICS_PATH):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


predictor = Predictor()


# ----------------------------------------------------------------- eye-photo model
STRAB_MODEL_PATH = os.path.join(ROOT, "saved_models", "strabismus_fusion.keras")
STRAB_METRICS_PATH = os.path.join(ROOT, "saved_models", "strabismus_metrics.json")


class StrabismusPredictor:
    """Eye-alignment classifier trained on real photos (ml/train_strabismus.py)."""
    _lock = threading.Lock()

    def __init__(self):
        self.model = None

    def ready(self):
        return os.path.exists(STRAB_MODEL_PATH)

    def _load(self):
        with self._lock:
            if self.model is None:
                from tensorflow import keras
                self.model = keras.models.load_model(STRAB_MODEL_PATH)
        return self.model

    def predict(self, img):
        """img: BGR photo showing both eyes (a two-eye strip or a full face)."""
        from .eye_tracker import encode_jpeg
        from .strabismus import STRAB_CLASSES, analyse, annotate, network_image
        import cv2
        model = self._load()
        t = time.perf_counter()
        found = analyse(img)
        probs = model([network_image(found["strip"])[None].astype(np.float32), found["coords"][None]],
                      training=False)
        latency = (time.perf_counter() - t) * 1000
        probs = np.asarray(probs)[0]
        cls = int(probs.argmax())
        preview = annotate(img, found)
        if preview.shape[1] > 900:
            preview = cv2.resize(preview, (900, round(preview.shape[0] * 900 / preview.shape[1])))
        return {
            "class_id": cls,
            "label": STRAB_CLASSES[cls],
            "confidence": float(probs[cls]),
            "probabilities": {STRAB_CLASSES[i]: float(p) for i, p in enumerate(probs)},
            "strabismus_probability": float(1 - probs[0]),
            "latency_ms": round(latency, 2),
            "eyes": found["eyes"],
            "xml_used": found["xml_used"],
            "both_detected": found["both_detected"],
            "image_size": [int(img.shape[1]), int(img.shape[0])],
            "preview": encode_jpeg(preview),
        }


def strabismus_sample(class_id, rng=None):
    """Path of a held-out test photo of the requested class (not seen in training)."""
    from .strabismus import STRAB_DIR
    rng = rng or np.random.default_rng()
    files = [f for f, c in load_metrics(STRAB_METRICS_PATH)["test_files"] if c == class_id]
    return os.path.join(STRAB_DIR, files[int(rng.integers(len(files)))])


strabismus_predictor = StrabismusPredictor()
