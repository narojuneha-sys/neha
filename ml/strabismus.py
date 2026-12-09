"""
Eye-alignment (strabismus) analysis of a two-eye photograph.

Strabismus, a misalignment of the eyes, is the most common cause of amblyopia,
so an eye photo gives a second, independent screening signal next to the gaze
recording. Real labelled photos come from the public Kaggle dataset
"ananthamoorthya/strabismus" (see ml/download_data.py).

Every OpenCV Haar cascade XML that detects faces or eyes is used here:

    eyes   haarcascade_eye.xml, haarcascade_eye_tree_eyeglasses.xml,
           haarcascade_lefteye_2splits.xml, haarcascade_righteye_2splits.xml
    faces  haarcascade_frontalface_default.xml, _alt.xml, _alt2.xml,
           _alt_tree.xml, haarcascade_profileface.xml

The eye cascades vote on one box per eye, the pupil is located inside each box
with the same dark-pupil method as ml/eye_tracker.py, and the resulting
coordinates become the geometry features of the fusion model. The face
cascades only matter for full-face photos, where they find the eye band.
The remaining XML files shipped with OpenCV (cat face, body, smile, licence
plate) do not describe eyes and are not used.
"""
import os

import cv2
import numpy as np

STRAB_CLASSES = ["Normal", "Esotropia", "Exotropia", "Hypertropia", "Hypotropia"]
CLASS_INFO = {
    "Normal": "Both eyes are aligned.",
    "Esotropia": "One eye turns inward, towards the nose.",
    "Exotropia": "One eye turns outward, towards the ear.",
    "Hypertropia": "One eye sits higher than the other.",
    "Hypotropia": "One eye sits lower than the other.",
}
IMG_H, IMG_W = 128, 384            # network input: a wide strip holding both eyes

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
STRAB_DIR = os.path.join(DATA_DIR, "strabismus")

EYE_XML = ["haarcascade_eye.xml", "haarcascade_eye_tree_eyeglasses.xml",
           "haarcascade_lefteye_2splits.xml", "haarcascade_righteye_2splits.xml"]
FACE_XML = ["haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt.xml",
            "haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_alt_tree.xml",
            "haarcascade_profileface.xml"]
_cascades = {n: cv2.CascadeClassifier(cv2.data.haarcascades + n) for n in EYE_XML + FACE_XML}

# "right"/"left" are the subject's own eyes: the right eye is on the image left
SIDES = ("right", "left")
_PER_EYE = ["pupil_x", "pupil_y", "pupil_diameter", "box_cx", "box_cy", "box_w", "box_h",
            "pupil_img_x", "pupil_img_y", "cascade_votes"]
_PAIR = ["convergence", "conjugate_x", "vertical_diff", "conjugate_y", "box_vertical_offset",
         "interpupil_distance", "pupil_size_diff", "pupil_line_tilt"]
COORD_FEATURES = [f"{s}_{k}" for s in SIDES for k in _PER_EYE] + _PAIR
N_COORDS = len(COORD_FEATURES)


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / float(a[2] * a[3] + b[2] * b[3] - inter)


def eye_band(img):
    """Crop a full-face photo to its eye band; two-eye strips pass through.

    Returns (strip, (x0, y0), xml_name or None).
    """
    h, w = img.shape[:2]
    if w / h >= 1.8:                       # already a strip
        return img, (0, 0), None
    gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    for name in FACE_XML:
        faces = _cascades[name].detectMultiScale(gray, 1.1, 5, minSize=(w // 4, w // 4))
        if len(faces):
            fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            x0, x1 = fx + int(.08 * fw), fx + int(.92 * fw)
            y0, y1 = fy + int(.22 * fh), fy + int(.52 * fh)
            return img[y0:y1, x0:x1], (x0, y0), name
    return img, (0, 0), None


def _vote_box(cands, half_x0, half_w, h):
    """Consensus eye box from all cascade detections in one half of the strip."""
    if not cands:
        # no cascade fired: assume the eye fills the middle of its half
        return [half_x0 + int(.1 * half_w), int(.1 * h), int(.8 * half_w), int(.8 * h)], []
    best = max(cands, key=lambda c: sum(_iou(c[0], o[0]) > .3 for o in cands))
    group = [c for c in cands if _iou(best[0], c[0]) > .3]
    box = np.median([c[0] for c in group], axis=0).astype(int).tolist()
    return box, sorted({c[1] for c in group})


def _pupil(gray, box):
    """Dark-pupil centre inside an eye box: (x, y, diameter) in strip pixels."""
    x, y, w, h = box
    top = int(.18 * h)                     # skip the eyebrow
    roi = gray[y + top:y + h, x:x + w]
    if roi.size == 0:
        return x + w / 2, y + h / 2, 0.0
    roi = cv2.GaussianBlur(cv2.equalizeHist(roi), (7, 7), 0)
    _, mask = cv2.threshold(roi, np.percentile(roi, 12), 255, cv2.THRESH_BINARY_INV)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_score = None, 0.0
    for c in contours:
        area = cv2.contourArea(c)
        m = cv2.moments(c)
        if m["m00"] == 0:
            continue
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        # the iris is a large round blob near the middle; lashes are thin and peripheral
        _, radius = cv2.minEnclosingCircle(c)
        roundness = area / (np.pi * radius ** 2 + 1e-6)
        central = 1 - min(1.0, np.hypot(cx / roi.shape[1] - .5, cy / roi.shape[0] - .5) * 1.4)
        score = area * (.3 + roundness) * (.3 + central)
        if score > best_score:
            best, best_score = (cx, cy, 2 * np.sqrt(area / np.pi)), score
    if best is None:
        return x + w / 2, y + h / 2, 0.0
    return x + best[0], y + top + best[1], float(best[2])


def analyse(img):
    """Locate both eyes and pupils in a BGR photo.

    Returns a dict with the strip crop, pixel coordinates per eye (in the
    original image), the COORD_FEATURES vector, and the XML files that fired.
    """
    strip, (ox, oy), face_xml = eye_band(img)
    h, w = strip.shape[:2]
    gray = cv2.equalizeHist(cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY))
    min_side = max(12, int(.12 * h))
    cands = []
    for name in EYE_XML:
        for b in _cascades[name].detectMultiScale(gray, 1.1, 4, minSize=(min_side, min_side)):
            if .14 * w <= b[2] <= .6 * w:
                cands.append(([int(v) for v in b], name))

    eyes, feats, used = {}, [], set([face_xml] if face_xml else [])
    for i, side in enumerate(SIDES):
        x0 = i * (w // 2)
        half = [c for c in cands if x0 <= c[0][0] + c[0][2] / 2 < x0 + w // 2]
        box, xmls = _vote_box(half, x0, w // 2, h)
        px, py, pd = _pupil(gray, box)
        bx, by, bw, bh = box
        used.update(xmls)
        eyes[side] = {
            "box": [bx + ox, by + oy, bw, bh],
            "pupil": [round(px + ox, 1), round(py + oy, 1)],
            "pupil_diameter": round(pd, 1),
            "cascades": xmls,
            "norm": [(px - bx) / bw * 2 - 1, (py - by) / bh * 2 - 1],
        }
        feats += [eyes[side]["norm"][0], eyes[side]["norm"][1], pd / bw,
                  (bx + bw / 2) / w, (by + bh / 2) / h, bw / w, bh / h,
                  px / w, py / h, len(xmls) / len(EYE_XML)]

    r, l = eyes["right"], eyes["left"]
    (rx, ry), (lx, ly) = r["norm"], l["norm"]
    dpx, dpy = l["pupil"][0] - r["pupil"][0], l["pupil"][1] - r["pupil"][1]
    feats += [
        (rx - lx) / 2,                     # > 0: both pupils towards the nose (eso)
        (rx + lx) / 2,                     # both eyes looking the same way
        ry - ly,                           # vertical misalignment (hyper / hypo)
        (ry + ly) / 2,
        (r["box"][1] + r["box"][3] / 2 - l["box"][1] - l["box"][3] / 2) / h,
        dpx / w,
        (r["pupil_diameter"] - l["pupil_diameter"]) / max(1.0, r["box"][2]),
        float(np.arctan2(dpy, max(1.0, dpx))),
    ]
    for e in eyes.values():
        e["norm"] = [round(float(v), 3) for v in e["norm"]]
    return {"strip": strip, "eyes": eyes, "coords": np.asarray(feats, dtype=np.float32),
            "xml_used": sorted(used), "both_detected": bool(r["cascades"] and l["cascades"])}


def annotate(img, result):
    """Draw eye boxes and pupil centres on a copy of the photo."""
    out = img.copy()
    t = max(1, round(out.shape[1] / 300))
    for side, colour in zip(SIDES, ((222, 111, 47), (58, 112, 224))):   # BGR: right blue, left orange
        e = result["eyes"][side]
        x, y, w, h = e["box"]
        cv2.rectangle(out, (x, y), (x + w, y + h), colour, t)
        cx, cy = int(e["pupil"][0]), int(e["pupil"][1])
        cv2.circle(out, (cx, cy), max(3, int(e["pupil_diameter"] / 2)), (60, 60, 255), t)
        cv2.drawMarker(out, (cx, cy), (60, 255, 255), cv2.MARKER_CROSS, 6 * t, t)
        cv2.putText(out, side[0].upper(), (x + 2, y + 12 * t), cv2.FONT_HERSHEY_SIMPLEX, .4 * t, colour, t)
    return out


def network_image(strip):
    """RGB uint8 [IMG_H, IMG_W, 3] strip for the CNN branch."""
    return cv2.cvtColor(cv2.resize(strip, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def list_images():
    """[(path, class_id)] for every photo in data/strabismus/<CLASS>/."""
    items = []
    for cid, name in enumerate(STRAB_CLASSES):
        folder = os.path.join(STRAB_DIR, name.upper())
        if os.path.isdir(folder):
            for f in sorted(os.listdir(folder)):
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    items.append((os.path.join(folder, f), cid))
    return items
