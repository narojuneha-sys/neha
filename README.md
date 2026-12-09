# AI-Powered Smart Therapeutic Glasses for Amblyopia

End-to-end Flask project for **real-time amblyopia detection, affected-eye identification, adaptive vision
training and continuous therapy monitoring**, following the Batch 12 (CSM-B) abstract and objectives.

## Features

| Module | What it does |
|---|---|
| **Eye tracking** (`ml/eye_tracker.py`) | OpenCV Haar face and eye detection plus dark-pupil localisation. It turns webcam frames into a 60-frame × 12-signal gaze sequence (gaze x/y per eye, pupil size, alignment, eye openness, stimulus position). |
| **CNN-LSTM model** (`ml/model.py`) | A multi-branch network: Conv1D feature extractor → (LSTM temporal branch ‖ global pooling branch) → fused. Two outputs: diagnosis (Normal / Left-eye / Right-eye amblyopia) and severity (0-1). |
| **Baselines** | CNN-only, LSTM-only and a Random Forest on hand-crafted features, all evaluated the same way. |
| **Eye-photo model** (`ml/strabismus.py`, `ml/train_strabismus.py`) | Trained on **real photographs**. Every OpenCV face/eye Haar cascade XML locates the eyes and pupils; those coordinates are fused with a MobileNetV2 CNN to classify eye alignment (normal / esotropia / exotropia / hypertropia / hypotropia). Strabismus is the most common cause of amblyopia. |
| **Evaluation** (`/evaluation`) | Accuracy, precision, recall, F1, response latency, severity MAE, confusion matrix, training curves, for both models, plus the real amblyopia gaze recordings. |
| **Adaptive therapy** (`ml/therapy.py`, `/patients/<id>/therapy`) | Tumbling-E acuity exercise with a 2-down/1-up staircase (size and contrast). The occlusion duty cycle, session length and start level adapt to severity and recent accuracy. |
| **LCD shutter control** | Animated shutter lenses in the UI. The state is exposed at `/api/patients/<id>/shutter` so a hardware bridge can poll it. `ShutterController` can drive a serial LCD driver (set `SHUTTER_PORT=COM3`). |
| **Monitoring** | Clinician accounts, patient records, screening history with gaze/error/alignment/pupil charts, therapy progress charts, dashboard. |

## Setup and run (Windows)

```bash
cd projectcode
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

python -m ml.download_data       # real datasets -> data/strabismus/ and data/amblyopia_gaze/ (already included)
python -m ml.train               # gaze models (~10-15 min on CPU); writes saved_models/ and static/results/
python -m ml.train_strabismus    # eye-photo model on the real photos (~5 min on CPU)
python app.py                    # open http://127.0.0.1:5000
```

Use Python 3.10-3.13 (TensorFlow has no stable build for 3.14 yet). Keep the virtual environment outside OneDrive-synced
folders if you can, for example `python -m venv %USERPROFILE%\.venvs\csm-b12`, so OneDrive does not sync thousands of package files.

Trained models and the datasets are already included, so `python app.py` works straight away. Retrain only if you change the data or the model.
The models are saved by Keras 3 (TensorFlow 2.16+) and do not load in TensorFlow 2.15 or older; the earlier TF 2.15 gaze model is kept in `saved_models/previous_tf215/`.

## Demo walkthrough

1. **Register** an account, then **add a patient**.
2. **Run screening**:
   * *Replay a recorded session*: pick Normal / Left / Right. The model analyses a held-out test recording and the result page shows the ground truth next to the prediction. It works without a camera.
   * *Live eye-tracking test*: enable the webcam and follow the yellow dot for about 6 seconds. Frames are analysed by OpenCV and classified by the CNN-LSTM.
   * *Eye photo alignment check*: upload a photo of both eyes, or pick a held-out photo from the real dataset. The result page shows the alignment class,
     strabismus probability, and the detected eye boxes and pupil coordinates drawn on the photo.
3. The **result page** shows the diagnosis, confidence, severity, model latency, class probabilities, the gaze-vs-target trace, per-eye fixation error, eye alignment, pupil diameter and the recommended LCD-shutter plan.
4. **Start therapy session**: answer which way the E points with the arrow keys. The difficulty adapts, the stronger eye's lens flickers on its duty cycle, and the session is saved. The next plan updates automatically.
5. The **patient page** charts accuracy and level over sessions. The **Model Evaluation** page shows all metrics.

## Datasets (important)

### Real data

| Dataset | What it is | Used for |
|---|---|---|
| **Strabismus eye photos**, Kaggle `ananthamoorthya/strabismus` → `data/strabismus/` | 509 real two-eye photographs: Normal 110, Esotropia 100, Exotropia 104, Hypertropia 102, Hypotropia 93 | Training and evaluating the eye-photo model |
| **Amblyopia gaze recordings**, Zenodo record 17046553 (CC-BY 4.0) → `data/amblyopia_gaze/` | Binocular gaze coordinates of 5 children with diagnosed amblyopia, plus clinical data (amblyopic eye, visual acuity) | Shown on the Evaluation page; **not** used for training |

`python -m ml.train_strabismus` runs these XML cascades on every photo and writes the eye boxes, pupil centres and 28 derived features to
`data/strabismus/eye_coordinates.csv`: `haarcascade_eye.xml`, `haarcascade_eye_tree_eyeglasses.xml`, `haarcascade_lefteye_2splits.xml`,
`haarcascade_righteye_2splits.xml`, and for full-face uploads `haarcascade_frontalface_default/alt/alt2/alt_tree.xml` and `haarcascade_profileface.xml`.
OpenCV's other XML files (cat face, body, smile, licence plate) do not describe eyes and are not used.
Trained weights are saved as `saved_models/strabismus_fusion.keras` (full model) and `strabismus_fusion.weights.h5` (weights only).

Results on the real photos, 5-fold cross-validation with near-duplicate photos of the same person kept in one fold:

| Model | 5-class accuracy | Macro F1 | Screening sensitivity | Screening specificity |
|---|---|---|---|---|
| CNN + eye coordinates (proposed) | 67.6% ± 5.2 | 66.9% | 93.5% | 84.5% |
| CNN image only | 57.4% ± 7.3 | 56.6% | 94.0% | 79.1% |
| Eye coordinates only (Random Forest) | 57.0% ± 2.7 | 56.5% | 89.0% | 64.5% |

"Screening" merges the four strabismus types into one positive class (normal vs strabismus accuracy: 91.6% for the proposed model).
Exact figures for the current run are in `saved_models/strabismus_metrics.json` and on the Evaluation page.

Limits to keep in mind: the dataset is small and web-collected; it labels the *type* of misalignment, not amblyopia or which eye is affected;
and the Haar cascades find both eyes in only 220 of the 509 photos, so many coordinates are estimates. The amblyopia gaze recordings are too few
(5 patients, 6-23 s each, all right-eye amblyopia, no controls on the same task) to train or validate the gaze model.

### Simulated gaze data

GazeCapture, MPIIGaze and OpenEDS named in the abstract need registration or licence
agreements, and they are not labelled for amblyopia, so they cannot be downloaded automatically. For the CNN-LSTM gaze model `ml/dataset.py` therefore
**generates a physiologically motivated synthetic dataset** (12,000 recordings). Amblyopic eyes are simulated with unstable
fixation and drift, larger fixation error, delayed and low-gain pursuit, micro-strabismic misalignment and weaker
pupil response, all scaled by severity. Healthy eyes get natural variability and slight asymmetry, and severity is skewed towards mild cases,
so the task is deliberately not trivial.

**The gaze model's reported metrics therefore show that the pipeline works; they are not clinical accuracy.** To use real gaze data, save
`data/real_dataset.npz` with arrays `X` `[n, 60, 12]` (feature order in `ml/dataset.py`), `y` `[n]` (0/1/2) and
`severity` `[n]`, then run `python -m ml.train`. It is used automatically.

Live webcam tracking is far noisier than the infrared eye cameras the glasses would use, and the model is trained on
the simulated data, so live results are indicative only.

## Project structure

```
projectcode/
├── app.py                  Flask app: models, auth, pages, JSON API
├── requirements.txt
├── ml/
│   ├── dataset.py          feature definition, synthetic generator, real-data loader
│   ├── model.py            CNN-LSTM (proposed), CNN, LSTM, eye-photo fusion model
│   ├── train.py            gaze models: training, evaluation, plots, metrics.json
│   ├── download_data.py    fetches the real datasets into data/
│   ├── strabismus.py       Haar cascade XML eye/pupil coordinates from a photo
│   ├── train_strabismus.py eye-photo model: coordinates CSV, cross-validation, weights
│   ├── amblyopia_gaze.py   summary of the real amblyopia gaze recordings
│   ├── inference.py        model loading + prediction + latency
│   ├── eye_tracker.py      OpenCV face/eye/pupil tracking -> gaze sequence
│   └── therapy.py          adaptive plan + LCD ShutterController
├── data/                   strabismus/ (photos + eye_coordinates.csv), amblyopia_gaze/
├── saved_models/           cnn_lstm.keras, rf_baseline.joblib, metrics.json, demo_samples.npz,
│                           strabismus_fusion.keras, strabismus_fusion.weights.h5, strabismus_metrics.json
├── static/                 css, js (screen.js, therapy.js), results/ plots
├── templates/              Jinja2 pages
└── instance/amblyopia.db   SQLite database (created on first run)
```

## Tech stack
Python 3.12 · Flask · Flask-Login · SQLAlchemy/SQLite · TensorFlow/Keras · OpenCV · scikit-learn · Matplotlib · Chart.js

> This is a research and educational prototype and a screening aid only. It is not a medical device or a diagnosis.
