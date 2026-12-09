"""
OpenCV eye tracking: converts webcam frames into the 12-feature gaze sequence
the CNN-LSTM expects.

On the smart-glasses hardware the eye images come from the infrared eye
cameras, where the pupil is the darkest blob, so the same dark-pupil method is
used here on webcam frames.
"""
import base64

import cv2
import numpy as np

from .dataset import SEQ_LEN

_face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
_eye = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")


def decode_data_url(data_url):
    raw = base64.b64decode(data_url.split(",", 1)[-1])
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def encode_jpeg(img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode() if ok else None


def _pupil(eye_gray):
    """Locate the pupil inside an eye crop.

    Returns (x, y, diameter) with x, y in [-1, 1] relative to the crop centre
    and diameter as a fraction of crop width, or None if not found.
    """
    h, w = eye_gray.shape
    # drop the eyebrow and lower lid that Haar eye boxes include
    roi = eye_gray[int(h * 0.25):int(h * 0.85), :]
    roi = cv2.GaussianBlur(cv2.equalizeHist(roi), (7, 7), 0)
    thresh_val = np.percentile(roi, 8)
    _, mask = cv2.threshold(roi, thresh_val, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    m = cv2.moments(c)
    if m["m00"] == 0:
        return None
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    rh, rw = roi.shape
    diameter = 2 * np.sqrt(cv2.contourArea(c) / np.pi) / w
    return (cx / rw) * 2 - 1, (cy / rh) * 2 - 1, float(diameter)


def analyse_frame(frame, annotate=False):
    """Detect both eyes and their pupils in one BGR frame.

    Returns a dict with 'left' and 'right' entries (the subject's own left and
    right, i.e. image right and image left for an un-mirrored camera), each
    either None or (x, y, diameter).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = _face.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
    result = {"face": False, "left": None, "right": None}
    if len(faces) == 0:
        return result, frame
    fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    result["face"] = True
    upper = gray[fy:fy + fh // 2 + fh // 10, fx:fx + fw]
    eyes = _eye.detectMultiScale(upper, 1.1, 6, minSize=(fw // 8, fw // 8))
    eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
    eyes = sorted(eyes, key=lambda e: e[0])  # image-left first

    if annotate:
        frame = frame.copy()
        cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (80, 200, 120), 2)

    for ex, ey, ew, eh in eyes:
        centre_x = ex + ew / 2
        side = "right" if centre_x < fw / 2 else "left"  # subject's side
        p = _pupil(upper[ey:ey + eh, ex:ex + ew])
        result[side] = p
        if annotate:
            ax, ay = fx + ex, fy + ey
            cv2.rectangle(frame, (ax, ay), (ax + ew, ay + eh), (255, 170, 60), 2)
            if p:
                px = int(ax + (p[0] + 1) / 2 * ew)
                py = int(ay + eh * 0.25 + (p[1] + 1) / 2 * eh * 0.6)
                cv2.circle(frame, (px, py), max(2, int(p[2] * ew / 2)), (60, 60, 255), 2)
            cv2.putText(frame, side.upper(), (ax, ay - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 170, 60), 1)
    return result, frame


def _calibrate(raw, target):
    """Per-eye affine calibration raw pupil -> screen target (least squares),
    the same procedure a commercial eye tracker runs during calibration."""
    A = np.column_stack([raw, np.ones(len(raw))])
    coef, *_ = np.linalg.lstsq(A, target, rcond=None)
    return np.clip(A @ coef, -1, 1)


def _resample(arr, n=SEQ_LEN):
    src = np.linspace(0, 1, len(arr))
    dst = np.linspace(0, 1, n)
    return np.column_stack([np.interp(dst, src, arr[:, i]) for i in range(arr.shape[1])])


def frames_to_sequence(frames, targets):
    """Build a [SEQ_LEN, 12] feature sequence from decoded frames + stimulus
    positions. Returns (sequence, quality_dict, annotated_preview_frame)."""
    targets = np.asarray(targets, dtype=np.float32)
    rows, detected, preview = [], 0, None
    last = {"left": (0.0, 0.0, 0.3), "right": (0.0, 0.0, 0.3)}
    for i, frame in enumerate(frames):
        res, ann = analyse_frame(frame, annotate=(i == len(frames) // 2))
        if i == len(frames) // 2:
            preview = ann
        row = []
        for side in ("left", "right"):
            p = res[side]
            openness = 1.0 if p else 0.0      # missing eye == blink / lost track
            p = p or last[side]
            last[side] = p
            row.append((p[0], p[1], p[2], openness))
        if res["left"] and res["right"]:
            detected += 1
        rows.append(row)

    rows = np.asarray(rows, dtype=np.float32)          # [frames, 2 eyes, 4]
    left_raw, right_raw = rows[:, 0, :2], rows[:, 1, :2]
    lg, rg = _calibrate(left_raw, targets), _calibrate(right_raw, targets)
    seq = np.column_stack([
        targets, lg, rg, rows[:, 0, 2], rows[:, 1, 2],
        lg[:, 0] - rg[:, 0], lg[:, 1] - rg[:, 1], rows[:, 0, 3], rows[:, 1, 3],
    ])
    quality = {"frames": len(frames), "both_eyes_detected": detected,
               "detection_rate": round(detected / max(1, len(frames)), 3)}
    return _resample(seq).astype(np.float32), quality, preview
