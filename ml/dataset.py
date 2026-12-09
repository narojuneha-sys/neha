"""
Eye-movement dataset for amblyopia detection.

Every sample is a binocular gaze recording of SEQ_LEN frames captured while the
user follows an on-screen stimulus (fixation -> saccades -> smooth pursuit).
Each frame has N_FEATURES values:

    0  target_x        stimulus position, normalised to [-1, 1]
    1  target_y
    2  left_gaze_x     left-eye pupil position inside the eye region, [-1, 1]
    3  left_gaze_y
    4  right_gaze_x
    5  right_gaze_y
    6  left_pupil      pupil diameter relative to eye width
    7  right_pupil
    8  align_dx        left_gaze_x - right_gaze_x   (eye alignment)
    9  align_dy        left_gaze_y - right_gaze_y
    10 left_open       eye openness (0 = blink, 1 = open)
    11 right_open

Classes (affected-eye identification):
    0 = normal, 1 = amblyopia in the LEFT eye, 2 = amblyopia in the RIGHT eye

Public datasets named in the project abstract (GazeCapture, MPIIGaze, OpenEDS)
need registration and are several GB, so by default a physiologically
motivated synthetic generator is used. Its parameters follow patterns reported
for amblyopic eyes: unstable fixation with drift, larger fixation error,
delayed/low-gain smooth pursuit, inaccurate saccades, micro-strabismic
misalignment and weaker pupil response. If you export real recordings to
data/real_dataset.npz (arrays X: [n, SEQ_LEN, 12], y: [n], severity: [n]),
load_dataset() will use them instead.
"""
import os
import numpy as np

SEQ_LEN = 60
N_FEATURES = 12
CLASS_NAMES = ["Normal", "Amblyopia - Left eye", "Amblyopia - Right eye"]
FEATURE_NAMES = [
    "target_x", "target_y", "left_gaze_x", "left_gaze_y", "right_gaze_x",
    "right_gaze_y", "left_pupil", "right_pupil", "align_dx", "align_dy",
    "left_open", "right_open",
]

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
REAL_DATA_PATH = os.path.join(DATA_DIR, "real_dataset.npz")


def stimulus_path(n=SEQ_LEN, rng=None):
    """Target trajectory: fixation, two saccades, then a smooth pursuit arc."""
    rng = rng or np.random.default_rng()
    t = np.zeros((n, 2))
    a, b, c = n // 5, 2 * n // 5, 3 * n // 5
    p1 = rng.uniform(-0.6, 0.6, 2)
    p2 = rng.uniform(-0.6, 0.6, 2)
    t[:a] = 0.0
    t[a:b] = p1
    t[b:c] = p2
    phase = rng.uniform(0, 2 * np.pi)
    k = np.arange(n - c)
    t[c:, 0] = 0.6 * np.cos(phase + k * 0.18)
    t[c:, 1] = 0.4 * np.sin(phase + k * 0.18)
    return t


def _eye_track(target, rng, impaired=0.0, offset=(0.0, 0.0)):
    """Simulate one eye following the target.

    impaired = 0 -> healthy eye; 1 -> severe amblyopic behaviour.
    """
    n = len(target)
    gain = 0.95 - 0.35 * impaired          # pursuit/saccade gain
    lag = int(round(1 + 4 * impaired))     # response latency in frames
    noise = 0.03 + 0.12 * impaired         # fixation instability
    drift_sd = 0.004 + 0.02 * impaired     # slow drift (random walk)

    lagged = np.vstack([np.repeat(target[:1], lag, axis=0), target[:-lag]]) if lag else target
    drift = np.cumsum(rng.normal(0, drift_sd, (n, 2)), axis=0)
    # amblyopic eyes re-fixate with corrective saccades, so drift is bounded
    drift -= np.linspace(0, 1, n)[:, None] * drift[-1]
    gaze = gain * lagged + drift + rng.normal(0, noise, (n, 2)) + np.asarray(offset)
    return np.clip(gaze, -1, 1)


def _blinks(n, rng):
    open_ = np.ones(n) - np.abs(rng.normal(0, 0.03, n))
    for _ in range(rng.poisson(0.8)):
        s = rng.integers(0, n - 3)
        open_[s:s + 3] = rng.uniform(0.0, 0.25, 3)
    return np.clip(open_, 0, 1)


def generate_sample(label, severity=None, rng=None):
    """Return (sequence[SEQ_LEN, N_FEATURES], severity in [0, 1])."""
    rng = rng or np.random.default_rng()
    if label == 0:
        severity = 0.0
    elif severity is None:
        # clinical populations are skewed towards mild/moderate cases
        severity = float(np.clip(rng.beta(1.6, 2.4), 0.05, 1.0))

    target = stimulus_path(rng=rng)
    # healthy people still show small individual differences
    # and a slight natural asymmetry between the two eyes
    base = rng.uniform(0.0, 0.25)
    left_imp = base + rng.uniform(0, 0.08)
    right_imp = base + rng.uniform(0, 0.08)
    offset_l = offset_r = (0.0, 0.0)
    if label == 1:
        left_imp = min(1.0, left_imp + 0.55 * severity)
        offset_l = rng.normal(0, 0.12 * severity, 2)
    elif label == 2:
        right_imp = min(1.0, right_imp + 0.55 * severity)
        offset_r = rng.normal(0, 0.12 * severity, 2)

    lg = _eye_track(target, rng, left_imp, offset_l)
    rg = _eye_track(target, rng, right_imp, offset_r)

    pupil_base = rng.uniform(0.28, 0.42)
    luminance = -0.04 * np.abs(target[:, 0])      # light response to stimulus
    lp = pupil_base + luminance * (1 - 0.6 * left_imp) + rng.normal(0, 0.01 + 0.02 * left_imp, SEQ_LEN)
    rp = pupil_base + luminance * (1 - 0.6 * right_imp) + rng.normal(0, 0.01 + 0.02 * right_imp, SEQ_LEN)

    lo, ro = _blinks(SEQ_LEN, rng), _blinks(SEQ_LEN, rng)
    seq = np.column_stack([
        target, lg, rg, lp, rp, lg[:, 0] - rg[:, 0], lg[:, 1] - rg[:, 1], lo, ro,
    ]).astype(np.float32)
    return seq, float(severity)


def generate_dataset(n_per_class=4000, seed=42):
    rng = np.random.default_rng(seed)
    X, y, sev = [], [], []
    for label in range(len(CLASS_NAMES)):
        for _ in range(n_per_class):
            s, v = generate_sample(label, rng=rng)
            X.append(s)
            y.append(label)
            sev.append(v)
    X, y, sev = np.stack(X), np.array(y), np.array(sev, dtype=np.float32)
    idx = rng.permutation(len(y))
    return X[idx], y[idx], sev[idx]


def load_dataset(n_per_class=4000, seed=42):
    """Real recordings if present, otherwise the synthetic dataset."""
    if os.path.exists(REAL_DATA_PATH):
        d = np.load(REAL_DATA_PATH)
        return d["X"].astype(np.float32), d["y"].astype(int), d["severity"].astype(np.float32), "real"
    X, y, sev = generate_dataset(n_per_class, seed)
    return X, y, sev, "synthetic"


def handcrafted_features(X):
    """Summary statistics used by the classical (non-deep) baseline."""
    tgt = X[:, :, 0:2]
    le, re = X[:, :, 2:4], X[:, :, 4:6]
    feats = []
    for eye in (le, re):
        err = np.linalg.norm(eye - tgt, axis=2)
        vel = np.linalg.norm(np.diff(eye, axis=1), axis=2)
        feats += [err.mean(1), err.std(1), vel.mean(1), vel.std(1), eye.std(1)[:, 0], eye.std(1)[:, 1]]
    feats += [X[:, :, 6].std(1), X[:, :, 7].std(1), np.abs(X[:, :, 8]).mean(1), np.abs(X[:, :, 9]).mean(1)]
    return np.column_stack(feats)


N_INPUTS = N_FEATURES + 8


def model_inputs(X):
    """Network input = raw features + per-eye tracking error (gaze - target)
    + per-eye gaze velocity. X: [n, SEQ_LEN, 12] -> [n, SEQ_LEN, 20]."""
    X = np.asarray(X, dtype=np.float32)
    tgt = X[:, :, 0:2]
    err = np.concatenate([X[:, :, 2:4] - tgt, X[:, :, 4:6] - tgt], axis=2)
    vel = np.diff(X[:, :, 2:6], axis=1, prepend=X[:, :1, 2:6])
    return np.concatenate([X, err * 3.0, vel * 5.0], axis=2).astype(np.float32)
