# Voice Deepfake / Audio Fraud Detector

A small system that takes a short audio clip and predicts whether it's a
genuine human voice or an AI-generated / cloned one (voice phishing /
audio deepfake fraud). Built as a two-month cybersecurity capstone
project: dataset pipeline → classic ML baseline → CNN → proper
evaluation (incl. cross-dataset generalization) → API → demo UI.

This README is the practical run-through. It assumes **Windows +
PowerShell** (adjust activation commands if you're on macOS/Linux) and
that you already have the three datasets downloaded somewhere on disk —
see Section 1 below for exact, verified download commands for each one
(some of these have real gotchas: ASVspoof 2021 requires registration,
WaveFake's real audio isn't bundled with its fakes, and In-The-Wild's
most reliable download is on Hugging Face, not the page you'd expect).

You are not using GitHub yet — that's fine, everything below runs
locally. `.gitignore` is already set up for when you do push this.

---

## 0. Project layout

```
voice-deepfake-detector/
  config.yaml              <- EDIT THIS: dataset paths + hyperparameters
  requirements.txt
  README.md
  REPORT_template.md       <- your write-up, fill in as you go
  src/
    utils.py                config loader
    features.py              Step 5: audio loading + MFCC + mel-spectrogram
    augment.py                Step 9: waveform + SpecAugment augmentation
    build_manifests.py        Step 4: turns each dataset's own label format
                               into unified manifests/<dataset>.csv
    model_cnn.py               Step 7: the CNN architecture
    dataset_torch.py            PyTorch Dataset wrapping a manifest CSV
    train_baseline.py           Step 6: RandomForest on MFCCs
    train_cnn.py                 Step 7: CNN on mel-spectrograms
    evaluate.py                   Step 8: accuracy/precision/recall/F1/EER
    cross_dataset_eval.py          Step 9: train-on-A, test-on-B/C
    run_all_experiments.py          Runs Experiments 1-4 end to end, one command
  api/
    main.py                Step 10: FastAPI service
  demo/
    index.html              Step 11: tiny upload-and-check web page
  manifests/                generated CSVs (filepath,label,dataset,split)
  models/                   trained model files (.joblib / .pt)
  features_cache/           cached MFCC/mel features (speeds up reruns)
  reports/                  evaluation JSON + confusion matrix PNGs
  data/                     (optional) your own real/fake recordings
```

---

## 1. Download the datasets (exact commands, verified)

Run these from anywhere with enough disk space (ASVspoof2019 alone is
~7 GB). PowerShell's `Invoke-WebRequest` works, but if you have `wget`
or `curl.exe` available those are shown below — swap as needed.

### ASVspoof 2019 (LA) — no account needed

```powershell
curl.exe -L -o LA.zip https://datashare.ed.ac.uk/bitstream/handle/10283/3336/LA.zip
# 7.1 GB - this will take a while
tar -xf LA.zip
# produces a top-level "LA" folder -> point config.yaml's
# datasets.asvspoof2019.root at the full path to that "LA" folder
```

### ASVspoof 2021 (DF track) — requires registration first

Unlike 2019, you can't just download this one directly:

1. Fill in the registration form: https://www.spsc-sig.org/form/asvspoof-2021-registration-form
   (organizers confirm by email, usually within 48 hours).
2. Download the audio from Zenodo: https://zenodo.org/record/4835108
3. Separately download the evaluation keys/labels (**not** bundled with
   the audio) from https://www.asvspoof.org/index2021.html — look for
   the "DF keys" package.
4. Extract both so that `keys/DF/CM/trial_metadata.txt` exists under
   the same root as the extracted `flac/` audio folder.

### WaveFake — fakes and real audio are two separate downloads

The fakes live on Zenodo, one sub-archive per vocoder:

```powershell
# from https://zenodo.org/record/5642694 - download the generated_audio
# sub-archives you want (ljspeech_melgan, ljspeech_hifiGAN, etc.) and
# extract them all under a single WaveFake/generated_audio/ folder
```

WaveFake's real reference speech is **not included** in that record —
it pairs its fakes with the separately-downloaded LJSpeech corpus:

```powershell
curl.exe -L -o LJSpeech-1.1.tar.bz2 https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2
tar -xjf LJSpeech-1.1.tar.bz2
# extracted LJSpeech-1.1/ folder goes next to generated_audio/ under
# the same WaveFake root
```

### In-The-Wild — Hugging Face has the reliable direct download

`deepfake-total.com` hosts a listening demo, not a bulk download — use
the Hugging Face mirror maintained by the dataset's own authors
instead:

```powershell
curl.exe -L -o release_in_the_wild.zip https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/main/release_in_the_wild.zip
tar -xf release_in_the_wild.zip
# produces a "release_in_the_wild" folder containing the audio files
# and meta.csv (columns: file, speaker, label) — no login needed
```

---

## 2. Set up your computer

```powershell
mkdir voice-deepfake-detector   # if you haven't already, then cd into it
cd voice-deepfake-detector

py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `librosa`/`soundfile` fail to install, install the free **Microsoft
C++ Build Tools** ("Desktop development with C++" workload) and re-run.

---

## 3. Point config.yaml at your datasets

Open `config.yaml` and edit the `datasets:` section — set `root:` for
each of `asvspoof2019`, `asvspoof2021`, `wavefake`, and `in_the_wild` to
wherever you extracted them. The other keys (protocol file names,
subfolder names) match each dataset's default download layout; only
change them if your extraction produced a different structure — just
open the folder and check.

---

## 4. Build manifests (Step 4)

This reads each dataset's own labeling format (protocol `.txt` files
for ASVspoof, folder-per-generator for WaveFake, `meta.csv` for
In-The-Wild) and writes a unified CSV per dataset:

```powershell
python src\build_manifests.py --dataset asvspoof2019
python src\build_manifests.py --dataset asvspoof2021
python src\build_manifests.py --dataset wavefake
python src\build_manifests.py --dataset in_the_wild
```

Each command prints how many rows it found. If a dataset comes back
with 0 rows, the paths in `config.yaml` don't match your actual folder
layout — open the dataset folder and fix the relevant path.

Result: `manifests/asvspoof2019.csv`, `manifests/wavefake.csv`,
`manifests/in_the_wild.csv`, `manifests/asvspoof2021.csv`, each with
columns `filepath,label,dataset,split`.

---

## 5. Your experimental plan

This is the actual project, structured as four experiments. Everything
after this section (baseline training, CNN, evaluation, cross-dataset
testing) is written so you can run each experiment individually — but
the fastest path is the one-command orchestrator below.

```
Experiment 1 — Baseline
  ASVspoof 2019 LA -> Random Forest -> CNN
  Evaluated on the ASVspoof 2019 dev/test split.
  This establishes your baseline (Model 1).

Experiment 2 — Generalization
  The SAME frozen Model 1 CNN, tested cold (no retraining) on:
      ASVspoof 2021 DF, WaveFake, In-The-Wild
  Records accuracy / precision / recall / F1 / AUC / EER / confusion matrix.
  This tells you how badly the baseline generalizes.

Experiment 3 — Improve it
  A second CNN (Model 2), trained the same way but WITH:
      waveform augmentation + SpecAugment (src/augment.py)
  and optionally more diverse data / different preprocessing / architecture changes.

Experiment 4 — Compare Model 1 vs Model 2
  Re-run the exact same cross-dataset test on Model 2, then compare.
  The headline result isn't "Model 2 has higher accuracy" — it's whether
  Model 2 REDUCED THE GAP between in-distribution and cross-dataset
  performance. A model that trades a little in-distribution accuracy for
  a much smaller generalization gap is the actual win here.
```

### Run all four experiments with one command

```powershell
python src\run_all_experiments.py
```

This trains the baseline RF, trains Model 1 (CNN, no augmentation),
evaluates it in-distribution, freezes it and tests it cold on all three
held-out datasets (Experiment 2), trains Model 2 (CNN with
augmentation, Experiment 3), and finally re-runs the cross-dataset test
on Model 2 and prints/saves the Model 1 vs Model 2 comparison table
plus the generalization-gap numbers (Experiment 4) — all in one run.

Useful flags:

```powershell
# reuse manifests you've already built, skip rebuilding them
python src\run_all_experiments.py --skip-manifests

# override the number of CNN training epochs
python src\run_all_experiments.py --epochs 15

# only test generalization against a subset of held-out datasets
python src\run_all_experiments.py --datasets asvspoof2019 wavefake in_the_wild
```

Outputs land in `reports/`: `cross_dataset_model1.csv`,
`cross_dataset_model2.csv`, and `model_comparison.csv` — paste all
three straight into `REPORT_template.md`.

If you'd rather run each experiment by hand (useful for debugging one
step, or for understanding what the orchestrator is doing under the
hood), the manual commands for each step are below.

---

## 6. Manual step-by-step commands (what the orchestrator runs for you)

### 6a. Baseline Random Forest (Experiment 1)

```powershell
python src\train_baseline.py --manifest manifests\asvspoof2019.csv --out models\baseline_rf.joblib
```

Prints a classification report and saves the model. This should take
seconds to a couple of minutes depending on dataset size — get this
working before touching the CNN.

---

### 6b. Train Model 1 — baseline CNN, no augmentation (Experiment 1)

```powershell
python src\train_cnn.py --manifest manifests\asvspoof2019.csv --out models\cnn_model1.pt --epochs 20
```

CPU training works fine, just slower — expect minutes to a couple of
hours depending on dataset size and your machine.

---

### 6c. Evaluate properly (in-distribution)

```powershell
python src\evaluate.py --model models\cnn_model1.pt --model-type cnn `
  --manifest manifests\asvspoof2019.csv --split test `
  --out reports\model1_asvspoof2019.json
```

Writes a JSON report (accuracy, precision, recall, F1, AUC, EER,
confusion matrix) plus a `_confusion.png` plot. Use `--threshold` to
shift the decision point — lower it to catch more fraud at the cost of
more false alarms.

---

### 6d. Cross-dataset generalization — freeze Model 1 (Experiment 2)

```powershell
python src\cross_dataset_eval.py --model models\cnn_model1.pt --model-type cnn `
  --manifests asvspoof2019:manifests\asvspoof2019.csv `
              asvspoof2021:manifests\asvspoof2021.csv `
              wavefake:manifests\wavefake.csv `
              in_the_wild:manifests\in_the_wild.csv `
  --out reports\cross_dataset_model1.csv
```

This prints and saves a side-by-side table across all four datasets,
using the *same frozen weights* for every one — no retraining between
calls. Expect a real drop on WaveFake/In-The-Wild compared to
ASVspoof2019 — **that drop is the finding**, not a failure.

---

### 6e. Train Model 2 — same CNN, with augmentation (Experiment 3)

```powershell
python src\train_cnn.py --manifest manifests\asvspoof2019.csv --out models\cnn_model2.pt `
  --epochs 20 --augment
```

`--augment` turns on the waveform + SpecAugment augmentation from
`src/augment.py` during training only. This is the starting point for
"improve it" — you can also try more diverse training data, different
preprocessing, or architecture changes in `src/model_cnn.py`.

---

### 6f. Compare Model 1 vs Model 2 (Experiment 4)

```powershell
python src\cross_dataset_eval.py --model models\cnn_model2.pt --model-type cnn `
  --manifests asvspoof2019:manifests\asvspoof2019.csv `
              asvspoof2021:manifests\asvspoof2021.csv `
              wavefake:manifests\wavefake.csv `
              in_the_wild:manifests\in_the_wild.csv `
  --out reports\cross_dataset_model2.csv
```

Now compare `reports\cross_dataset_model1.csv` against
`reports\cross_dataset_model2.csv`. The result that matters for your
report isn't "Model 2 has higher accuracy" — it's whether the **gap**
between in-distribution accuracy (ASVspoof2019) and average held-out
accuracy shrank. A model that trades a little in-distribution accuracy
for a much smaller generalization gap is a genuinely good result: it
shows you optimized for robustness, not a prettier training number.
(`run_all_experiments.py` computes this gap for you automatically.)

---

## 7. Run the API (Step 10)

```powershell
$env:VDD_API_KEY = "dev-local-key"
$env:MODEL_TYPE = "cnn"        # or "rf"
$env:CNN_MODEL_PATH = "models\cnn_model2.pt"   # serve your best/final model
uvicorn api.main:app --reload
```

Open http://127.0.0.1:8000/docs for the interactive Swagger UI, or:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/analyze" -H "x-api-key: dev-local-key" -F "file=@test_clip.wav"
```

The API already includes the Step 10.4 basics: an API key header check,
a file-size limit, extension checking, and metadata-only logging (raw
audio is never written to disk or logged).

---

## 8. Run the demo page (Step 11)

Just open `demo/index.html` in a browser while the API is running.
Set the API key field to match `VDD_API_KEY`. Record two clips of
yourself (real + a self-cloned version, see the ethics note below)
for a live demo.

---

## Ethics note (read before generating any cloned voice)

Only ever clone your own voice or a voice you have explicit consent
for. Never clone a real, identifiable person without consent, even
"just for testing," and never publish cloned audio of a real person.
Keep any self-generated clips private, local, and clearly labeled as
synthetic test data — don't upload raw audio to a public GitHub repo.
Voice is biometric data under Moroccan law 09-08 on personal data
protection — treat all real recordings as sensitive.

This tool is dual-use: anything that scores "how convincing is this
fake" can in principle help an attacker iterate on better fakes. Don't
publish trained model weights publicly, and frame the project as a
detection research exercise, not a deployable production tool — say
this explicitly in `REPORT_template.md`.

---

## Suggested 8-week timeline

| Week | Focus |
|---|---|
| 1 | Environment set up, `config.yaml` pointed at real dataset paths, one spectrogram plotted and sanity-checked |
| 2 | `build_manifests.py` working for all four manifests |
| 3 | Experiment 1: baseline RandomForest + baseline CNN (Model 1) trained and evaluated end to end |
| 4–5 | Experiment 2: cross-dataset generalization test on frozen Model 1; diagnose where it breaks |
| 6 | Experiment 3: Model 2 with augmentation (and any other targeted fix); Experiment 4: re-run cross-dataset test, compare gaps — don't skip this |
| 7 | API + demo page working end to end |
| 8 | Adversarial robustness stretch test (Step 12.2), security/ethics write-up, polish, record the demo |
