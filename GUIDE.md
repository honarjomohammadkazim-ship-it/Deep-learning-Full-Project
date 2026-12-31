# See your Life X-ray 3.0: user guide

This guide is for people who want to run and use the app. No programming is needed.

## 1. Install (once)

**Windows**

1. Install **Python 3.12 (64-bit)** from python.org (the app is tested on 3.10 to 3.13; setup.bat stops with a clear message on other versions). Tick "Add python.exe to PATH" during install.
2. Unzip the project folder, for example to `C:\LifeXray`.
3. Double-click `setup.bat`. It installs the Python packages and downloads the pretrained
   X-ray and CT models (about 600 MB, once). This takes 10-20 minutes.

**Linux / macOS**: run `./setup.sh` in a terminal.

## 2. Start

Double-click `start.bat` (or run `./start.sh`). The browser opens at http://localhost:8000.
Keep the black window open while you use the app; close it to stop the app.

The start page shows a turning 3D body and two choices:

- **1 Clinical Assistant**: patient files (ECG, chest X-ray, CT, camera vital signs), worklist, review and reports.
- **2 Anatomy Mirror**: the live camera mirror.

Each part has a link back to the start page and to the other part.

## 3. Clinical Assistant: what each page does

| Page | What you give it | What you get |
|---|---|---|
| Worklist | nothing | every analysis, newest first; red "Needs attention" studies should be read first |
| Patients | name or record number | a patient file with all their studies and a heart-rate trend |
| 12-lead ECG | WFDB (.hea + .dat), CSV or JSON ECG | diagnosis (5 groups), rhythm, PR / QRS / QT / QTc, lead quality, which leads drove the result, a heart model that beats with the ECG timing |
| Chest X-ray | DICOM, PNG or JPG frontal chest film | 18 findings with "likely" (0.70+) or "possible" (0.50-0.70), heatmaps, outlines of 14 structures, cardiothoracic ratio |
| CT 3D body | NIfTI (.nii.gz) or a ZIP of DICOM slices | 117 structures outlined, a 3D body you can rotate, cut and click, organ volumes and density checks (fatty liver, spleen size, bone density, aorta width, kidneys) |
| Camera vital signs | your webcam, or a recorded face video | pulse and breathing rate from small colour changes of the skin |
| Model validation | nothing | how accurate each model is on data it never saw |
| Audit log | nothing | who did what and when |

Every page has **sample cases** (real, public, anonymised data), so you can try the app without your own files.

## 4. Anatomy Mirror: how to use it

1. Click **Start camera** and allow camera access. Stand 2-3 m away so your whole body is in the picture, in even light.
2. **Layers** and **View** choose what you see (skin, muscles, skeleton, organs, heart, lungs) and how.
3. **Coach** tab: do a pose or exercise. You see its name, how sure the model is, a form score and hints.
   For squats, the line "Squat phase" shows standing / descending / bottom / ascending and counts full squats.
   **Standing posture check**: press *Check facing the camera* and stand still for 5 seconds; then *Check from the side* while standing sideways.
4. **Vitals** tab: stay still and face the camera at about 1 m for 15-30 seconds. Pulse and breathing appear only
   when the signal is good enough; otherwise the reason is shown. The heart and lungs of the model then move with
   your measured pulse and breathing.
5. **Fit** tab: body size and the smoothing filter; the jitter table shows how steady the tracking is in millimetres.
6. **Data** tab: **Session report (PDF)** saves a one-page summary of the session.
7. **Train** tab: teach the app a new pose (hold it for a few seconds) and train the model again.

## 5. Reading results

- Scores are between 0 and 1. For the ECG, 0.5 is the tuned decision point of each finding.
  For the X-ray, 0.70 or more is shown as "likely" and 0.50-0.70 as "possible".
- The X-ray page first checks that the picture really is a chest X-ray. A photo or another
  kind of scan is rejected and its findings are hidden.
- A clinician should confirm or correct every result with the review panel. The review is
  saved with the study and appears in the PDF report.
- **This is decision support for testing and teaching. It is not a certified medical device.**

## 6. Common problems

| Problem | Fix |
|---|---|
| `python` is not recognised | reinstall Python and tick "Add python.exe to PATH" |
| `ResolutionImpossible` or "no matching distributions" during setup | the Python version does not fit: install Python 3.12 64-bit, delete the `.venv` folder, run `setup.bat` again |
| CT takes a long time | normal on a laptop: about 30-90 s per scan on CPU; the job runs in the background, see the Worklist |
| Camera does not start | allow camera access in the browser, use Chrome or Edge, and open the app at `localhost` |
| Mirror says "Face too small" for pulse | come closer (about 1 m) and face the camera |
| Mirror pose is not recognised | step back until your feet are in the picture; the model knows the poses listed in the Train tab |
| Port 8000 is busy | edit `start.bat` and change `8000` to `8010` |
| "ECG model missing" | the `weights` folder is missing; copy it from the ZIP again |
