"""
AI-Powered Smart Therapeutic Glasses for Amblyopia - Flask web application.

    python -m ml.train     # once: trains the models (a few minutes on CPU)
    python app.py          # then open http://127.0.0.1:5000
"""
import json
import os
from datetime import datetime

import numpy as np
from flask import (Flask, abort, flash, jsonify, redirect, render_template,
                   request, url_for)
from flask_login import (LoginManager, UserMixin, current_user, login_required,
                         login_user, logout_user)
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import check_password_hash, generate_password_hash

from ml.dataset import CLASS_NAMES, FEATURE_NAMES, stimulus_path
from ml.inference import (STRAB_METRICS_PATH, demo_sample, load_metrics, predictor,
                          strabismus_predictor, strabismus_sample)
from ml.strabismus import CLASS_INFO, STRAB_CLASSES
from ml.therapy import MAX_LEVEL, ShutterController, make_plan

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get("SECRET_KEY", "change-this-secret-key"),
    SQLALCHEMY_DATABASE_URI="sqlite:///" + os.path.join(BASE_DIR, "instance", "amblyopia.db"),
    MAX_CONTENT_LENGTH=32 * 1024 * 1024,
)
db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = "login"
shutters = {}   # patient_id -> ShutterController


# --------------------------------------------------------------------------- models
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    patients = db.relationship("Patient", backref="owner", cascade="all, delete-orphan")


class Patient(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    name = db.Column(db.String(100), nullable=False)
    age = db.Column(db.Integer, nullable=False)
    gender = db.Column(db.String(20))
    notes = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.now)
    screenings = db.relationship("Screening", backref="patient", cascade="all, delete-orphan",
                                 order_by="Screening.created_at.desc()")
    sessions = db.relationship("TherapySession", backref="patient", cascade="all, delete-orphan",
                               order_by="TherapySession.created_at.desc()")

    @property
    def latest_screening(self):
        return self.screenings[0] if self.screenings else None

    @property
    def latest_gaze_screening(self):
        """Eye photos show alignment only; the affected eye and severity that
        drive therapy come from the gaze test."""
        return next((s for s in self.screenings if s.source != "image"), None)


class Screening(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey("patient.id"), nullable=False)
    source = db.Column(db.String(20))            # "live" | "sample" (gaze) | "image" (eye photo)
    label = db.Column(db.String(50))
    affected_eye = db.Column(db.String(10))
    confidence = db.Column(db.Float)
    severity = db.Column(db.Float)
    severity_level = db.Column(db.String(30))
    latency_ms = db.Column(db.Float)
    probabilities = db.Column(db.Text)           # JSON
    trace = db.Column(db.Text)                   # JSON gaze sequence
    quality = db.Column(db.Text)                 # JSON
    created_at = db.Column(db.DateTime, default=datetime.now)


class TherapySession(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey("patient.id"), nullable=False)
    duration_s = db.Column(db.Integer)
    trials = db.Column(db.Integer)
    correct = db.Column(db.Integer)
    accuracy = db.Column(db.Float)
    avg_reaction_ms = db.Column(db.Float)
    max_level = db.Column(db.Integer)
    final_level = db.Column(db.Integer)
    occluded_eye = db.Column(db.String(10))
    duty_cycle = db.Column(db.Float)
    created_at = db.Column(db.DateTime, default=datetime.now)


@login_manager.user_loader
def load_user(uid):
    return db.session.get(User, int(uid))


def own_patient(pid):
    p = db.session.get(Patient, pid)
    if p is None or p.user_id != current_user.id:
        abort(404)
    return p


def plan_for(patient):
    s = patient.latest_gaze_screening
    return make_plan(s.affected_eye if s else "none", s.severity if s else 0.0, patient.sessions)


@app.template_filter("pct")
def pct(v):
    return "-" if v is None else f"{v * 100:.1f}%"


@app.context_processor
def inject_model_state():
    return {"model_ready": predictor.ready(), "photo_model_ready": strabismus_predictor.ready()}


# --------------------------------------------------------------------------- auth
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form["name"].strip()
        email = request.form["email"].strip().lower()
        pw = request.form["password"]
        if not name or not email or len(pw) < 6:
            flash("Fill all fields; password must be at least 6 characters.", "error")
        elif User.query.filter_by(email=email).first():
            flash("An account with that email already exists.", "error")
        else:
            user = User(name=name, email=email, password_hash=generate_password_hash(pw))
            db.session.add(user)
            db.session.commit()
            login_user(user)
            return redirect(url_for("dashboard"))
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        user = User.query.filter_by(email=request.form["email"].strip().lower()).first()
        if user and check_password_hash(user.password_hash, request.form["password"]):
            login_user(user)
            return redirect(request.args.get("next") or url_for("dashboard"))
        flash("Invalid email or password.", "error")
    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("index"))


# --------------------------------------------------------------------------- pages
@app.route("/dashboard")
@login_required
def dashboard():
    patients = current_user.patients
    pids = [p.id for p in patients]
    screenings = (Screening.query.filter(Screening.patient_id.in_(pids))
                  .order_by(Screening.created_at.desc()).all()) if pids else []
    sessions = TherapySession.query.filter(TherapySession.patient_id.in_(pids)).all() if pids else []
    stats = {
        "patients": len(patients),
        "screenings": len(screenings),
        "positive": sum(1 for s in screenings if s.affected_eye != "none"
                        or (s.source == "image" and s.label != STRAB_CLASSES[0])),
        "sessions": len(sessions),
        "therapy_minutes": round(sum(s.duration_s or 0 for s in sessions) / 60),
    }
    return render_template("dashboard.html", stats=stats, recent=screenings[:8], patients=patients)


@app.route("/patients", methods=["GET", "POST"])
@login_required
def patients():
    if request.method == "POST":
        try:
            age = int(request.form["age"])
        except ValueError:
            age = -1
        name = request.form["name"].strip()
        if not name or not 1 <= age <= 120:
            flash("Enter a name and a valid age.", "error")
        else:
            p = Patient(user_id=current_user.id, name=name, age=age,
                        gender=request.form.get("gender"), notes=request.form.get("notes"))
            db.session.add(p)
            db.session.commit()
            flash(f"Patient {p.name} added.", "success")
            return redirect(url_for("patient_detail", pid=p.id))
    return render_template("patients.html", patients=current_user.patients)


@app.route("/patients/<int:pid>")
@login_required
def patient_detail(pid):
    p = own_patient(pid)
    progress = {
        "sessions": [{"date": s.created_at.strftime("%d %b %H:%M"), "accuracy": round(s.accuracy * 100, 1),
                      "level": s.max_level, "reaction": round(s.avg_reaction_ms or 0)}
                     for s in reversed(p.sessions)],
        "screenings": [{"date": s.created_at.strftime("%d %b %H:%M"), "severity": round(s.severity * 100, 1)}
                       for s in reversed(p.screenings) if s.source != "image"],
    }
    return render_template("patient_detail.html", p=p, plan=plan_for(p), progress=progress)


@app.route("/patients/<int:pid>/delete", methods=["POST"])
@login_required
def patient_delete(pid):
    p = own_patient(pid)
    db.session.delete(p)
    db.session.commit()
    flash("Patient deleted.", "success")
    return redirect(url_for("patients"))


@app.route("/patients/<int:pid>/screen")
@login_required
def screen(pid):
    return render_template("screen.html", p=own_patient(pid))


@app.route("/screenings/<int:sid>")
@login_required
def screening_result(sid):
    s = db.session.get(Screening, sid)
    if s is None:
        abort(404)
    p = own_patient(s.patient_id)
    if s.source == "image":
        return render_template("image_result.html", s=s, p=p, probs=json.loads(s.probabilities),
                               d=json.loads(s.quality), info=CLASS_INFO)
    return render_template("screening_result.html", s=s, p=p, plan=plan_for(p),
                           probs=json.loads(s.probabilities), trace=json.loads(s.trace),
                           quality=json.loads(s.quality or "{}"))


@app.route("/patients/<int:pid>/therapy")
@login_required
def therapy(pid):
    p = own_patient(pid)
    return render_template("therapy.html", p=p, plan=plan_for(p), max_level=MAX_LEVEL)


@app.route("/evaluation")
def evaluation():
    from ml.amblyopia_gaze import summary
    return render_template("evaluation.html", m=load_metrics(), sm=load_metrics(STRAB_METRICS_PATH),
                           gaze=summary())


@app.route("/about")
def about():
    return render_template("about.html", features=FEATURE_NAMES)


# --------------------------------------------------------------------------- API
@app.route("/api/stimulus")
@login_required
def api_stimulus():
    return jsonify(stimulus_path().round(4).tolist())


def _save_screening(p, seq, result, source, quality=None):
    s = Screening(patient_id=p.id, source=source, label=result["label"],
                  affected_eye=result["affected_eye"], confidence=result["confidence"],
                  severity=result["severity"], severity_level=result["severity_level"],
                  latency_ms=result["latency_ms"], probabilities=json.dumps(result["probabilities"]),
                  trace=json.dumps(np.round(seq, 4).tolist()), quality=json.dumps(quality or {}))
    db.session.add(s)
    db.session.commit()
    return s


def _require_model():
    if not predictor.ready():
        return jsonify({"error": "Model not trained yet. Run: python -m ml.train"}), 503


@app.route("/api/patients/<int:pid>/screen/live", methods=["POST"])
@login_required
def api_screen_live(pid):
    from ml.eye_tracker import decode_data_url, encode_jpeg, frames_to_sequence
    if (err := _require_model()):
        return err
    p = own_patient(pid)
    data = request.get_json(force=True)
    frames = [f for f in (decode_data_url(u) for u in data.get("frames", [])) if f is not None]
    targets = data.get("targets", [])
    if len(frames) < 20 or len(frames) != len(targets):
        return jsonify({"error": "Not enough frames captured - please retry."}), 400
    seq, quality, preview = frames_to_sequence(frames, targets)
    if quality["detection_rate"] < 0.4:
        return jsonify({"error": f"Both eyes were only detected in {quality['detection_rate']:.0%} of frames. "
                                  "Face the camera in good, even lighting and retry.",
                        "preview": encode_jpeg(preview) if preview is not None else None}), 422
    result = predictor.predict(seq)
    s = _save_screening(p, seq, result, "live", quality)
    return jsonify({"redirect": url_for("screening_result", sid=s.id)})


@app.route("/api/patients/<int:pid>/screen/sample", methods=["POST"])
@login_required
def api_screen_sample(pid):
    if (err := _require_model()):
        return err
    p = own_patient(pid)
    cls = int(request.get_json(force=True).get("class_id", 0))
    if cls not in range(len(CLASS_NAMES)):
        abort(400)
    seq, true_sev = demo_sample(cls)
    result = predictor.predict(seq)
    s = _save_screening(p, seq, result, "sample",
                        {"ground_truth": CLASS_NAMES[cls], "true_severity": round(true_sev, 3)})
    return jsonify({"redirect": url_for("screening_result", sid=s.id)})


def _screen_photo(p, img, extra=None):
    result = strabismus_predictor.predict(img)
    detail = {k: result[k] for k in ("eyes", "xml_used", "both_detected", "image_size", "preview",
                                     "strabismus_probability")}
    detail.update(extra or {})
    s = Screening(patient_id=p.id, source="image", label=result["label"], affected_eye="none",
                  confidence=result["confidence"], severity=0.0, severity_level="-",
                  latency_ms=result["latency_ms"], probabilities=json.dumps(result["probabilities"]),
                  trace="[]", quality=json.dumps(detail))
    db.session.add(s)
    db.session.commit()
    return jsonify({"redirect": url_for("screening_result", sid=s.id)})


@app.route("/api/patients/<int:pid>/screen/image", methods=["POST"])
@login_required
def api_screen_image(pid):
    """Eye-alignment analysis of an uploaded photo showing both eyes."""
    import cv2
    p = own_patient(pid)
    if not strabismus_predictor.ready():
        return jsonify({"error": "Photo model not trained yet. Run: python -m ml.train_strabismus"}), 503
    f = request.files.get("photo")
    img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR) if f else None
    if img is None or min(img.shape[:2]) < 32:
        return jsonify({"error": "Choose a JPG or PNG photo that shows both eyes."}), 400
    return _screen_photo(p, img)


@app.route("/api/patients/<int:pid>/screen/image-sample", methods=["POST"])
@login_required
def api_screen_image_sample(pid):
    """Same analysis on a held-out photo from the real dataset's test fold."""
    import cv2
    p = own_patient(pid)
    if not strabismus_predictor.ready():
        return jsonify({"error": "Photo model not trained yet. Run: python -m ml.train_strabismus"}), 503
    cls = int(request.get_json(force=True).get("class_id", 0))
    if cls not in range(len(STRAB_CLASSES)):
        abort(400)
    path = strabismus_sample(cls)
    if not os.path.exists(path):
        return jsonify({"error": "Dataset photos missing. Run: python -m ml.download_data"}), 503
    return _screen_photo(p, cv2.imread(path), {"ground_truth": STRAB_CLASSES[cls]})


@app.route("/api/patients/<int:pid>/therapy", methods=["POST"])
@login_required
def api_therapy_save(pid):
    p = own_patient(pid)
    d = request.get_json(force=True)
    trials = int(d.get("trials", 0))
    if trials == 0:
        return jsonify({"error": "No trials completed."}), 400
    correct = int(d.get("correct", 0))
    plan = plan_for(p)
    ts = TherapySession(patient_id=p.id, duration_s=int(d.get("duration_s", 0)), trials=trials,
                        correct=correct, accuracy=correct / trials,
                        avg_reaction_ms=float(d.get("avg_reaction_ms", 0)),
                        max_level=int(d.get("max_level", 1)), final_level=int(d.get("final_level", 1)),
                        occluded_eye=plan.occluded_eye, duty_cycle=plan.duty_cycle)
    db.session.add(ts)
    db.session.commit()
    return jsonify({"ok": True, "redirect": url_for("patient_detail", pid=p.id),
                    "next_plan": plan_for(p).to_dict()})


@app.route("/api/patients/<int:pid>/shutter", methods=["GET", "POST"])
@login_required
def api_shutter(pid):
    """Current LCD lens state. A hardware bridge on the glasses can poll this,
    and the therapy page posts every shutter change here."""
    own_patient(pid)
    ctrl = shutters.setdefault(pid, ShutterController(os.environ.get("SHUTTER_PORT")))
    if request.method == "POST":
        d = request.get_json(force=True)
        ctrl.set(d.get("left", 0), d.get("right", 0))
    return jsonify(ctrl.state)


with app.app_context():
    os.makedirs(os.path.join(BASE_DIR, "instance"), exist_ok=True)
    db.create_all()

if __name__ == "__main__":
    app.run(debug=True, port=5000)
