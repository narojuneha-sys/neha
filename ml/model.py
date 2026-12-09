"""CNN + LSTM models for amblyopia detection from binocular gaze sequences."""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from tensorflow import keras
from tensorflow.keras import layers

from .dataset import SEQ_LEN, N_INPUTS, CLASS_NAMES


def _heads(x, inputs, name):
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    cls = layers.Dense(len(CLASS_NAMES), activation="softmax", name="diagnosis")(x)
    sev = layers.Dense(1, activation="sigmoid", name="severity")(x)
    model = keras.Model(inputs, [cls, sev], name=name)
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss={"diagnosis": "sparse_categorical_crossentropy", "severity": "mse"},
        loss_weights={"diagnosis": 1.0, "severity": 0.5},
        metrics={"diagnosis": "accuracy", "severity": "mae"},
    )
    return model


def build_cnn_lstm():
    """Proposed multi-branch model.

    Conv1D blocks learn local (spatial) gaze patterns such as fixation jitter
    and saccade shape. Their feature maps then feed two branches whose outputs
    are fused:
      * an LSTM branch modelling temporal evolution (pursuit lag, drift),
      * a global pooling branch summarising whole-recording statistics
        (mean fixation error, peak misalignment).
    """
    inputs = keras.Input((SEQ_LEN, N_INPUTS))
    x = layers.Conv1D(64, 5, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.SpatialDropout1D(0.1)(x)

    temporal = layers.LSTM(64, return_sequences=True, dropout=0.1)(x)
    temporal = layers.LSTM(32, dropout=0.1)(temporal)
    avg = layers.GlobalAveragePooling1D()(x)
    peak = layers.GlobalMaxPooling1D()(x)
    fused = layers.Concatenate()([temporal, avg, peak])
    return _heads(fused, inputs, "cnn_lstm")


def build_cnn():
    """Ablation: CNN only."""
    inputs = keras.Input((SEQ_LEN, N_INPUTS))
    x = layers.Conv1D(64, 5, padding="same", activation="relu")(inputs)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling1D()(x)
    return _heads(x, inputs, "cnn")


def build_lstm():
    """Ablation: LSTM only."""
    inputs = keras.Input((SEQ_LEN, N_INPUTS))
    x = layers.LSTM(64, return_sequences=True)(inputs)
    x = layers.LSTM(32)(x)
    return _heads(x, inputs, "lstm")


# ----------------------------------------------------------------- eye-photo model
EMBED_DIM = 1280


def build_backbone():
    """ImageNet-pretrained MobileNetV2, frozen: eye strip -> 1280-d embedding."""
    from .strabismus import IMG_H, IMG_W
    base = keras.applications.MobileNetV2(include_top=False, weights="imagenet",
                                          input_shape=(IMG_H, IMG_W, 3), pooling="avg")
    base.trainable = False
    return base


def build_strabismus_head(n_classes, coords=None):
    """Classifier on top of the CNN embedding.

    coords: training-set eye-coordinate features. If given, a second branch
    takes the Haar-cascade eye/pupil coordinates and is fused with the image
    branch (proposed model); if None the model is image-only (ablation).
    """
    emb = keras.Input((EMBED_DIM,), name="embedding")
    x = layers.Dropout(0.5)(emb)
    x = layers.Dense(128, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-3))(x)
    inputs = [emb]
    if coords is not None:
        crd = keras.Input((coords.shape[1],), name="coords")
        norm = layers.Normalization()
        norm.adapt(coords)
        g = layers.Dense(32, activation="relu")(norm(crd))
        x = layers.Concatenate()([x, g])
        inputs.append(crd)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax", name="alignment")(x)
    model = keras.Model(inputs, out, name="strabismus_head")
    model.compile(optimizer=keras.optimizers.Adam(5e-4),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_strabismus_full(backbone, head):
    """End-to-end model saved for the web app: (RGB strip, coords) -> class probabilities."""
    from .strabismus import IMG_H, IMG_W
    img = keras.Input((IMG_H, IMG_W, 3), name="image")
    crd = keras.Input((head.inputs[1].shape[1],), name="coords")
    x = layers.Rescaling(1 / 127.5, offset=-1)(img)
    return keras.Model([img, crd], head([backbone(x), crd]), name="strabismus_fusion")
