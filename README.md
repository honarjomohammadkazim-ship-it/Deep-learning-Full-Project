# See your Life X-ray 3.0

One program with two parts. The start page (http://localhost:8000) shows a turning 3D anatomy and two choices:

1. **Clinical Assistant**: a clinical AI workstation that reads four kinds of real patient data, shows the result
   in a form a doctor can check, and keeps every result in a patient record with a review step.
2. **Anatomy Mirror 3.0**: a live camera mirror. A reference anatomy model is fitted to the body seen by the
   webcam; it recognises poses and exercises, scores form, counts squats with a temporal network (TCN),
   checks standing posture, and measures pulse and breathing from the camera. The camera picture never leaves
   the browser; only body points and mean skin colour go to the local Python server.

Both parts use one Python server (FastAPI) and one setup. Nothing is sent to the internet.

## Part 1: Clinical Assistant

| Module | Input | Model | Trained by us? |
|---|---|---|---|
| 12-lead ECG diagnosis | ECG file | ensemble of 4 networks we trained: SE-ResNet1D (ours: multi-scale kernels, squeeze-excitation, attention pooling), 1D CNN, ResNet1D, CNN-Transformer; members chosen on the validation fold | yes, on PTB-XL (21,799 ECGs) |
| ECG rhythm | ECG file | SE-ResNet1D, 8 rhythm classes | yes, on PTB-XL |
| ECG intervals | ECG file | 12-lead median-beat delineation (signal processing, tuned on LUDB) | tuned on LUDB 1-100 |
| Chest X-ray findings | DICOM / PNG / JPG | DenseNet-121, TorchXRayVision, 18 findings | pretrained (8 public datasets) |
| Chest X-ray anatomy | same | PSPNet ChestX-Det, 14 structures | pretrained |
| X-ray quality gate | same | ResNet-101 autoencoder, reconstruction error | pretrained, threshold calibrated by us |
| CT to 3D body | NIfTI / DICOM ZIP | TotalSegmentator v2 (nnU-Net), 117 structures | pretrained (1,559 CT scans) |
| Camera pulse | webcam / video | POS, CHROM and GREEN remote photoplethysmography | method, no training |

The 3D heart on the ECG page is a reference anatomy model (BodyParts3D). Its shape is not the
patient's heart; its contraction timing comes from the P, QRS and T waves found in the ECG.
The 3D body on the CT page is the patient's own anatomy, built from the CT outlines.

### Validation (Clinical Assistant)

All numbers are on data the models did not see during training. They are produced by the
scripts in `ml/` and collected by `python -m ml.build_validation_report` into
`reports/validation.json` (shown on the Model validation page) and `reports/figures/`.

<!-- VALIDATION_TABLE -->
| Check | Data never seen in training | Result |
|---|---|---|
| ECG diagnosis, Ensemble (4 networks, chosen on validation) (in the app) | PTB-XL test fold, 2158 ECGs | macro AUC 0.934, macro F1 0.765 |
| ECG diagnosis, 1D CNN | PTB-XL test fold, 2158 ECGs | macro AUC 0.930, macro F1 0.752 |
| ECG diagnosis, ResNet1D | PTB-XL test fold, 2158 ECGs | macro AUC 0.930, macro F1 0.750 |
| ECG diagnosis, BiLSTM | PTB-XL test fold, 2158 ECGs | macro AUC 0.929, macro F1 0.748 |
| ECG diagnosis, SE-ResNet1D (ours) | PTB-XL test fold, 2158 ECGs | macro AUC 0.929, macro F1 0.752 |
| ECG diagnosis, CNN + Transformer | PTB-XL test fold, 2158 ECGs | macro AUC 0.926, macro F1 0.743 |
| ECG diagnosis, Gradient boosting | PTB-XL test fold, 2158 ECGs | macro AUC 0.916, macro F1 0.732 |
| ECG diagnosis, Random forest | PTB-XL test fold, 2158 ECGs | macro AUC 0.902, macro F1 0.704 |
| ECG diagnosis, Logistic regression | PTB-XL test fold, 2158 ECGs | macro AUC 0.881, macro F1 0.682 |
| Ablation: Full model | PTB-XL test fold | macro AUC 0.931 |
| Ablation: No data augmentation | PTB-XL test fold | macro AUC 0.927 (-0.004) |
| Ablation: No SE attention | PTB-XL test fold | macro AUC 0.930 (-0.001) |
| Ablation: 6 limb leads only | PTB-XL test fold | macro AUC 0.897 (-0.034) |
| Ablation: Lead I only (smartwatch-like) | PTB-XL test fold | macro AUC 0.840 (-0.091) |
| ECG rhythm model: Macro AUC | PTB-XL test fold | 0.952 |
| ECG rhythm model: SR | PTB-XL test fold | AUC 0.960, sens 0.97, spec 0.76 (n=1674) |
| ECG rhythm model: AFIB | PTB-XL test fold | AUC 0.991, sens 0.91, spec 0.99 (n=152) |
| ECG rhythm model: STACH | PTB-XL test fold | AUC 0.997, sens 0.94, spec 1.00 (n=82) |
| ECG rhythm model: SARRH | PTB-XL test fold | AUC 0.934, sens 0.60, spec 0.98 (n=77) |
| ECG rhythm model: SBRAD | PTB-XL test fold | AUC 0.967, sens 0.50, spec 1.00 (n=64) |
| ECG rhythm model: PACE | PTB-XL test fold | AUC 0.959, sens 0.68, spec 1.00 (n=28) |
| ECG rhythm model: SVARR | PTB-XL test fold | AUC 0.947, sens 0.50, spec 1.00 (n=14) |
| ECG rhythm model: AFLT | PTB-XL test fold | AUC 0.862, sens 0.71, spec 1.00 (n=7) |
| ECG intervals vs cardiologists: PR interval | LUDB, 100 held-out ECGs | MAE 8.3 ms, bias -0.2 ms, 93.1% within 20 ms (NeuroKit2: MAE 49.5 ms) |
| ECG intervals vs cardiologists: QRS interval | LUDB, 100 held-out ECGs | MAE 11.5 ms, bias +3.6 ms, 92.9% within 20 ms (NeuroKit2: MAE 48.2 ms) |
| ECG intervals vs cardiologists: QT interval | LUDB, 100 held-out ECGs | MAE 19.5 ms, bias +9.7 ms, 69.7% within 20 ms (NeuroKit2: MAE 44.1 ms) |
| Chest X-ray on an outside dataset: Pneumonia vs no finding, AUC | 699 images | 0.775 (95% CI 0.636-0.888) |
| Chest X-ray on an outside dataset: Cases | 699 images | 669 pneumonia, 18 no finding |
| Chest X-ray on an outside dataset: Sensitivity / specificity at 0.70 | 699 images | 0.52 / 0.83 |
| Chest X-ray on an outside dataset: Sensitivity / specificity at 0.50 | 699 images | 0.92 / 0.44 |
| Chest X-ray on an outside dataset: Findings per normal film | 699 images | 6.6 at 0.50+, 0.4 at 0.70+ (why the app uses 0.70 for 'likely') |
| Chest X-ray on an outside dataset: Quality gate (5-fold, grouped) | 699 images | AUC 0.998; X-rays kept 99.4%, photos rejected 94%, CT slices rejected 100% |
| Chest X-ray on an outside dataset: Autoencoder error alone | 699 images | AUC 0.819 |
| Chest X-ray on an outside dataset: Heart / both lungs outlined | 699 images | 99% / 99% |
| CT organ outline vs expert: Dice, mean | MSD spleen, 41 CT scans | 0.937 |
| CT organ outline vs expert: Dice, median / lowest | MSD spleen, 41 CT scans | 0.943 / 0.843 |
| CT organ outline vs expert: Volume error, mean | MSD spleen, 41 CT scans | 4.8 mL |
| CT organ outline vs expert: Volume correlation | MSD spleen, 41 CT scans | 0.998 |
| CT organ outline vs expert: Time per scan (CPU) | MSD spleen, 41 CT scans | 58 s |
<!-- /VALIDATION_TABLE -->

## Part 2: Anatomy Mirror 3.0

| Feature | How it works | Trained by us? |
|---|---|---|
| Body tracking | MediaPipe Pose Landmarker in the browser, 33 points in 3D, One Euro then Kalman smoothing | pretrained |
| Pose / exercise recognition | classifier on joint angles and normalised points (MLP by default; 6 algorithms to choose from) | yes: yoga images and squat videos, 26 people; users can teach new poses |
| Squat phase and repetitions | temporal network on the last 1 s of body points (causal); MLP, 1D-CNN, GRU, TCN and Transformer compared | yes: Dual-View Squat videos, 20 people |
| Movement autoencoder (study only) | 1D convolutional autoencoder; reconstruction error as an unusual-movement score | yes, same videos; tested with synthetic faults, too weak to use in the app |
| Standing posture | shoulder, hip and head tilt (front); ear-shoulder angle (side) | rules, with their sources shown |
| Pulse and breathing | POS / CHROM rPPG on forehead and cheek colour; shoulder motion for breathing | method, no training |
| Session report | PDF with poses, repetitions, posture, joint angles, pulse and breathing trend | - |

<!-- MIRROR_TABLE -->
| Squat phase model | Phase macro F1 | Accuracy | Rep error per video | Exact rep count |
|---|---|---|---|---|
| Random forest (frame + speed features) | 0.761 ± 0.038 | 0.811 | 0.35 | 72% |
| Gradient boosting (frame + speed features) | 0.760 ± 0.037 | 0.815 | 0.55 | 70% |
| 1D-CNN | 0.752 ± 0.047 | 0.811 | 0.47 | 70% |
| Transformer | 0.748 ± 0.036 | 0.803 | 0.42 | 75% |
| TCN (in the app) | 0.740 ± 0.043 | 0.798 | 0.35 | 82% |
| GRU | 0.737 ± 0.068 | 0.800 | 0.50 | 72% |
| MLP | 0.724 ± 0.039 | 0.790 | 0.50 | 72% |
| Knee-angle rule (no learning) | 0.574 ± 0.047 | 0.664 | 1.31 | 55% |

20 people, 39 recordings, 17,482 frames; 5-fold cross-validation by person (mean ± sd over folds). The live model is chosen by the smallest repetition error. The deep models and the classical models are within one standard deviation of each other on this small dataset; all learned models clearly beat the knee-angle rule. The app's earlier counter (entries into the 'squat' pose) had 0.75 reps error per video on people 17-20, the phase counter 0.12. Ablations (TCN): main: 3D, 1 s window, mirror augmentation 0.740; 3D, no augmentation 0.757; 3D + One Euro smoothing, no augmentation 0.725; 2D picture points, no augmentation 0.748; 3D, 0.5 s window 0.753; 3D, 2 s window 0.755 (differences are within the fold spread). Movement autoencoder vs synthetic faults, ROC AUC: knee valgus 0.65, forward lean 0.59, heel lift 0.51, hip shift 0.54 (weak: it is not used for feedback in the app).
<!-- /MIRROR_TABLE -->

Retrain the mirror models (training only; needs `pip install mediapipe` in a separate environment for step 2):

```
python ml/mirror/download_data.py                         # yoga images + 40 squat videos (public)
python ml/mirror/temporal/extract_sequences.py            # body points of every video frame
python ml/mirror/extract_landmarks.py && python ml/mirror/train.py && python ml/mirror/evaluate.py
python ml/mirror/temporal/train_temporal.py               # temporal models, ablations, autoencoder; saves the live model
python ml/mirror/temporal/figures.py                      # figures in reports/mirror/temporal/
```

## Project layout

```
backend/            FastAPI server (both parts)
  app/main.py       app, token check, serves the built frontend
  app/routers/      Clinical Assistant REST API (/api/...)
  app/mirror/       Anatomy Mirror API (/api/mirror/...): pose classifier, coach, temporal phase model,
                    camera vitals, posture report
  app/core/         settings, database (patients, studies, audit), background CT queue
  app/services/     ecg/, xray/, ct/, vitals/, report/ (PDF)
frontend/           React + TypeScript + three.js (Vite)
  src/pages/        Landing (start page), Worklist, Patients, ECG, X-ray, CT, Vitals, Models, Audit
  public/mirror/    Anatomy Mirror web app (three.js, MediaPipe in the browser), served at /mirror/
  src/viewers/      ECG paper, beating 3D heart, 3D body viewer
ml/                 training and evaluation (not needed to run the app)
  ecg/              data preparation, 5 networks + 3 classical baselines, ablations, LUDB check
  xray/evaluate.py  outside-dataset test and quality-gate calibration
  ct/validate_spleen.py   Dice against expert outlines (MSD Task09)
  mirror/           pose classifier data and training; temporal/ for the squat phase models
weights/            our trained ECG models
samples/            public example cases for every module
reports/            validation.json and figures
tests/              pytest suite; tests/js for the mirror's browser modules (node --test tests/js/mirror.test.mjs)
```

## Run

See `GUIDE.md` for the simple steps. For developers:

```
pip install -r requirements-dev.txt
python scripts/download_models.py
cd frontend && npm install && npm run build && cd ..
cd backend && uvicorn app.main:app --port 8000      # http://localhost:8000
pytest -q                                           # from the project folder
```

Frontend development with hot reload: `cd frontend && npm run dev` (port 5173, calls the API on 8000).

Settings (environment variables): `LIFEXRAY_DATA` (database and uploads), `LIFEXRAY_WEIGHTS`,
`LIFEXRAY_TOKEN` (require a bearer token on the API), `LIFEXRAY_CT_FAST=0` (1.5 mm CT model,
slower), `LIFEXRAY_ENABLE_CT=0` etc. to switch a module off.

## Retrain the ECG models

```
# 1. download PTB-XL 1.0.3 (physionet.org/content/ptb-xl) into data/ptbxl
python -m ml.ecg.prepare_data --ptbxl data/ptbxl
# 2. train (CPU: about 5 min per epoch; GPU much faster)
python -m ml.ecg.train --model seresnet1d --task super --epochs 25
python -m ml.ecg.train --model seresnet1d --task rhythm --epochs 15
bash ml/ecg/run_experiments.sh        # all comparison models, classical ML and ablations
# 3. use the new model in the app
python -m ml.ecg.ensemble --export   # picks the best subset of networks on the validation fold
python -m ml.ecg.export_model ml/runs/rhythm_seresnet1d_all weights/ecg_rhythm
# 4. interval check against cardiologists (LUDB) and the report
python -m ml.ecg.validate_delineation --ludb data/ludb
python -m ml.build_validation_report
```

The PTB-XL split follows the dataset's own folds: folds 1-8 train, fold 9 validation
(threshold tuning, early stopping), fold 10 test. Folds keep each patient in one fold.

## Data and model licences

| Item | Licence |
|---|---|
| PTB-XL (Wagner et al. 2020) | CC BY 4.0 |
| LUDB (Kalyakulina et al. 2020) | ODC-By 1.0 |
| covid-chestxray-dataset (Cohen et al. 2020), samples | per-image, mostly CC BY / CC BY-NC-SA |
| Medical Segmentation Decathlon Task09 spleen | CC BY-SA 4.0 |
| TotalSegmentator model and example CT | Apache 2.0 |
| TorchXRayVision | Apache 2.0 |
| BodyParts3D heart model | CC BY-SA 2.1 JP (`docs/BodyParts3D-LICENSE.txt`) |
| MediaPipe face, pose and hand landmarkers | Apache 2.0 |
| Yoga pose images (TensorFlow pose classification tutorial) | Apache 2.0 |
| Dual-View Squat Movement Dataset | public GitHub repository (see its page) |

## Limits

- Decision support for testing and teaching. Not a certified medical device; every result needs a clinician's review.
- The ECG model was trained on one German dataset (PTB-XL); performance on other machines and populations must be checked before use.
- X-ray scores from TorchXRayVision cluster near 0.5 on normal films, so the app treats only 0.70+ as "likely".
- CT density checks assume a non-contrast scan; contrast changes HU values.
- The Anatomy Mirror shows a reference anatomy model fitted to the body, not the person's real organs. Joint angles from one camera have errors of several degrees.
- The squat phase model was trained on 20 adults doing bodyweight squats in one room; other exercises and settings are untested.
- Camera pulse needs still, evenly lit faces and is less reliable on darker skin in poor light, as published studies report.
