"""Train and evaluate the eye-photo (strabismus) model on the real dataset.

Run from the project root, after `python -m ml.download_data`:

    python -m ml.train_strabismus

Steps
  1. Every face/eye Haar cascade XML locates the eyes and pupils in each photo;
     the coordinates are written to data/strabismus/eye_coordinates.csv.
  2. A frozen ImageNet MobileNetV2 turns each two-eye strip into an embedding.
  3. Three models are compared with 5-fold cross-validation:
       coordinates only (Random Forest), image only (CNN), CNN + coordinates.
     Near-duplicate photos of the same person are kept in the same fold.
  4. The fusion model trained on folds 2-5 is saved (full model + weights);
     fold 1 is its held-out test set and feeds the web app's demo.
"""
import csv
import json
import os
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from tensorflow import keras

from .model import build_backbone, build_strabismus_full, build_strabismus_head
from .strabismus import (COORD_FEATURES, EYE_XML, FACE_XML, SIDES, STRAB_CLASSES, STRAB_DIR,
                         analyse, annotate, list_images, network_image)
from .train import MODEL_DIR, PLOT_DIR, latency_ms, scores

EPOCHS = 40
N_FOLDS = 5
DUPLICATE_SIM = 0.86      # embedding cosine similarity above which two photos show the same person
N = len(STRAB_CLASSES)


def extract(items):
    """Haar coordinates + network image for every photo and its mirror image."""
    out = {k: [] for k in ("img", "coords", "img_flip", "coords_flip", "rows")}
    xml_hits = {n: 0 for n in EYE_XML + FACE_XML}
    both = 0
    for path, cid in items:
        img = cv2.imread(path)
        r = analyse(img)
        out["img"].append(network_image(r["strip"]))
        out["coords"].append(r["coords"])
        f = analyse(cv2.flip(img, 1))
        out["img_flip"].append(network_image(f["strip"]))
        out["coords_flip"].append(f["coords"])
        for n in r["xml_used"]:
            xml_hits[n] += 1
        both += r["both_detected"]
        row = [os.path.relpath(path, STRAB_DIR).replace(os.sep, "/"), STRAB_CLASSES[cid]]
        for side in SIDES:
            e = r["eyes"][side]
            row += e["box"] + e["pupil"] + [e["pupil_diameter"], "|".join(c[12:-4] for c in e["cascades"])]
        out["rows"].append(row + [int(r["both_detected"])] + [round(float(v), 4) for v in r["coords"]])
    arrays = {k: np.stack(v) for k, v in out.items() if k != "rows"}
    return arrays, out["rows"], xml_hits, both


def write_coordinates(rows):
    header = ["file", "class"]
    for side in SIDES:
        header += [f"{side}_box_x", f"{side}_box_y", f"{side}_box_w", f"{side}_box_h",
                   f"{side}_pupil_px_x", f"{side}_pupil_px_y", f"{side}_pupil_px_diameter", f"{side}_xml"]
    path = os.path.join(STRAB_DIR, "eye_coordinates.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header + ["both_eyes_detected"] + [f"feat_{n}" for n in COORD_FEATURES])
        w.writerows(rows)
    return path


def same_person_groups(emb, emb_flip):
    """Union near-duplicate photos so one person never spans train and test."""
    a = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    b = emb_flip / np.linalg.norm(emb_flip, axis=1, keepdims=True)
    sim = np.maximum(a @ a.T, a @ b.T)
    parent = list(range(len(emb)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.where(np.triu(sim, 1) > DUPLICATE_SIM)):
        parent[find(i)] = find(j)
    return np.array([find(i) for i in range(len(emb))])


def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(N), STRAB_CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(N), STRAB_CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for i in range(N):
        for j in range(N):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_history(hist, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, title in ((a1, "accuracy", "Alignment-class accuracy"), (a2, "loss", "Loss")):
        ax.plot(hist[key], label="train")
        ax.plot(hist["val_" + key], label="held-out fold")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def coordinates_figure(items, test_idx, y, path):
    """One held-out photo per class with the detected boxes and pupils drawn."""
    tiles = []
    for c in range(N):
        i = next(i for i in test_idx if y[i] == c)
        img = cv2.imread(items[i][0])
        tile = cv2.resize(annotate(img, analyse(img)), (420, 150))
        cv2.putText(tile, STRAB_CLASSES[c], (6, 142), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 3)
        cv2.putText(tile, STRAB_CLASSES[c], (6, 142), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1)
        tiles.append(tile)
    cv2.imwrite(path, np.vstack(tiles))


def screening_scores(y_true, y_pred):
    """Binary screening view: any strabismus (positive) vs normal alignment."""
    t, p = y_true > 0, y_pred > 0
    tp, tn = int((t & p).sum()), int((~t & ~p).sum())
    fp, fn = int((~t & p).sum()), int((t & ~p).sum())
    return {"accuracy": (tp + tn) / len(t), "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            "precision": tp / (tp + fp), "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)
    items = list_images()
    if not items:
        raise SystemExit("No photos in data/strabismus. Run: python -m ml.download_data")
    y = np.array([c for _, c in items])
    print(f"Dataset: {len(y)} real eye photos, " +
          ", ".join(f"{n} {int((y == i).sum())}" for i, n in enumerate(STRAB_CLASSES)))

    print("Locating eyes and pupils with the Haar cascade XML files...")
    A, rows, xml_hits, both = extract(items)
    csv_path = write_coordinates(rows)
    print(f"  both eyes found by a cascade in {both}/{len(y)} photos; coordinates -> {csv_path}")

    print("Computing MobileNetV2 embeddings...")
    backbone = build_backbone()
    embed = lambda x: backbone.predict(x.astype(np.float32) / 127.5 - 1, batch_size=32, verbose=0)
    E, EF = embed(A["img"]), embed(A["img_flip"])
    C, CF = A["coords"], A["coords_flip"]
    groups = same_person_groups(E, EF)
    print(f"  {len(set(groups))} distinct subjects after grouping near-duplicate photos")

    # mirror images double the training set; left/right flips keep every class label
    def train_set(idx):
        return np.vstack([E[idx], EF[idx]]), np.vstack([C[idx], CF[idx]]), np.r_[y[idx], y[idx]]

    def fit_head(idx, fusion, val=None):
        keras.utils.set_random_seed(42)
        e, c, t = train_set(idx)
        head = build_strabismus_head(N, c if fusion else None)
        x = [e, c] if fusion else e
        v = None if val is None else (([E[val], C[val]] if fusion else E[val]), y[val])
        hist = head.fit(x, t, epochs=EPOCHS, batch_size=32, verbose=0, validation_data=v)
        return head, hist.history

    models = {
        "CNN + eye coordinates (proposed)": lambda tr, te: fit_head(tr, True)[0].predict([E[te], C[te]], verbose=0).argmax(1),
        "CNN image only": lambda tr, te: fit_head(tr, False)[0].predict(E[te], verbose=0).argmax(1),
        "Eye coordinates only (Random Forest)": lambda tr, te: RandomForestClassifier(
            n_estimators=300, random_state=42, n_jobs=-1).fit(*train_set(tr)[1:]).predict(C[te]),
    }
    folds = list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=42).split(E, y, groups))
    results, oof = {}, {}
    for name, fit_predict in models.items():
        print(f"\n=== {N_FOLDS}-fold cross-validation: {name} ===")
        oof[name] = np.zeros(len(y), int)
        per_fold = []
        for k, (tr, te) in enumerate(folds):
            oof[name][te] = fit_predict(tr, te)
            per_fold.append(scores(y[te], oof[name][te]))
            print(f"  fold {k + 1}: accuracy {per_fold[-1]['accuracy']:.4f}  f1 {per_fold[-1]['f1']:.4f}")
        r = {m: float(np.mean([f[m] for f in per_fold])) for m in per_fold[0]}
        r.update({m + "_std": float(np.std([f[m] for f in per_fold])) for m in per_fold[0]})
        r["folds"] = per_fold
        r["screening"] = screening_scores(y, oof[name])
        results[name] = r
        print(json.dumps({k: round(v, 4) for k, v in r.items() if isinstance(v, float)}))

    proposed = "CNN + eye coordinates (proposed)"
    cm = confusion_matrix(y, oof[proposed])
    plot_confusion(cm, f"CNN + eye coordinates, {N_FOLDS}-fold cross-validation",
                   os.path.join(PLOT_DIR, "strabismus_confusion.png"))
    report = classification_report(y, oof[proposed], target_names=STRAB_CLASSES, output_dict=True)

    print("\n=== Final model: train on folds 2-5, test on held-out fold 1 ===")
    tr, te = folds[0]
    head, history = fit_head(tr, True, val=te)
    full = build_strabismus_full(backbone, head)
    probs = full.predict([A["img"][te].astype(np.float32), C[te]], batch_size=32, verbose=0)
    pred = probs.argmax(1)
    assert (pred == oof[proposed][te]).mean() > 0.97, "saved model disagrees with its cross-validation fold"
    test = scores(y[te], pred)
    test["screening"] = screening_scores(y[te], pred)
    test["confusion_matrix"] = confusion_matrix(y[te], pred, labels=range(N)).tolist()
    print(json.dumps({k: v for k, v in test.items() if k != "confusion_matrix"}, indent=2))

    full.save(os.path.join(MODEL_DIR, "strabismus_fusion.keras"))
    full.save_weights(os.path.join(MODEL_DIR, "strabismus_fusion.weights.h5"))
    plot_history(history, os.path.join(PLOT_DIR, "strabismus_history.png"))
    coordinates_figure(items, te, y, os.path.join(PLOT_DIR, "strabismus_coordinates.jpg"))

    sample = cv2.imread(items[te[0]][0])

    def pipeline(img):
        r = analyse(img)
        return full([network_image(r["strip"])[None].astype(np.float32), r["coords"][None]], training=False)

    with open(os.path.join(MODEL_DIR, "strabismus_metrics.json"), "w") as f:
        json.dump({
            "dataset": "Kaggle ananthamoorthya/strabismus (real eye photographs)",
            "n_images": int(len(y)), "n_subjects": int(len(set(groups))),
            "class_counts": {n: int((y == i).sum()) for i, n in enumerate(STRAB_CLASSES)},
            "classes": STRAB_CLASSES, "n_folds": N_FOLDS, "epochs": EPOCHS,
            "both_eyes_detected": int(both), "xml_hits": xml_hits, "n_coord_features": len(COORD_FEATURES),
            "models": results, "per_class": {k: report[k] for k in STRAB_CLASSES},
            "confusion_matrix": cm.tolist(),
            "test": test, "n_train": int(len(tr)), "n_test": int(len(te)),
            "latency_ms": {"haar_coordinates": latency_ms(analyse, sample, runs=20),
                           "full_pipeline": latency_ms(pipeline, sample, runs=20)},
            "params": {"total": int(full.count_params()), "trainable_head": int(head.count_params())},
            "test_files": [[rows[i][0], int(y[i])] for i in te],
            "trained_at": time.strftime("%Y-%m-%d %H:%M"),
        }, f, indent=2)
    print("\nSaved strabismus_fusion.keras, strabismus_fusion.weights.h5 and strabismus_metrics.json to", MODEL_DIR)


if __name__ == "__main__":
    main()
