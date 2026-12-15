# Voice deepfake detection

**Cybersecurity internship project · July–September 2026**

**Can a detector recognize synthetic speech from a dataset it has never seen?** This two-person cybersecurity project compares a random forest on MFCCs with two convolutional networks on log-mel spectrograms. The second CNN uses audio augmentation during training.

On the archived WaveFake test split, both CNNs achieved **85.7% accuracy while classifying every recording as synthetic**. Six out of seven clips were synthetic. A constant prediction earned the same accuracy, and neither network ranked clips much better than chance.

[Read the results](RESULTS.md) · [Inspect the training pipeline](src/run_all_experiments.py) · [Run a local test](#quick-start)

## Cross-dataset results

We developed the project locally during the internship. The [November 12 import](https://github.com/Eyaaa23/voice-deepfake-detector/commit/7b39d38d9318b8d2c12ba8bbab119b466905a317) brought the code and evaluation reports into this repository. The [December 15 update](https://github.com/Eyaaa23/voice-deepfake-detector/commit/5d44a0ece62a384d94a6aae586a5d3fd8199d60f) added automated tests and revised the training and inference code. The table below uses the original reports.

| Evaluation set | Clips | CNN ROC AUC | Augmented CNN ROC AUC |
| --- | ---: | ---: | ---: |
| ASVspoof 2019 LA | 71,237 | 0.954 | 0.971 |
| ASVspoof 2021 DF sample | 20,000 | 0.848 | 0.840 |
| WaveFake test split | 13,755 | 0.501 | 0.503 |
| In-the-Wild test split | 4,768 | 0.406 | 0.472 |

The largest gains were on the original benchmark. On unfamiliar speech, performance varied considerably. The [archived reports](reports/) preserve the original results. No trained weights, audio, personal recordings or dataset manifests are distributed. This is a research prototype. A prediction cannot establish authenticity or identity.

## Quick start

Use Python 3.12 in a virtual environment. Run these commands from the repository root.

```sh
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# On Windows PowerShell use .\.venv\Scripts\Activate.ps1 instead
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python tests/smoke.py
```

The smoke test creates 12 tones in a temporary folder, builds a manifest, trains the random forest and both CNNs, evaluates them and checks both API backends. It removes the temporary models on exit. This tests the pipeline only. The scores on tones have no scientific meaning.

## Train with speech

1. Obtain permission to use the datasets. Start with the ASVspoof 2019 Logical Access audio and official protocols. For transfer experiments, add ASVspoof 2021 DF, WaveFake with the matching LJSpeech recordings, and In-the-Wild with its metadata.
2. Copy [config.yaml](config.yaml) to `config.local.yaml` and adjust its example paths to match the extracted folders. Paths below each dataset root are relative to that root. Use FFmpeg for local codecs that the native reader cannot decode.
3. Run the following command for the home dataset. Omit `--datasets asvspoof2019` to include all four datasets. Only ASVspoof 2019 trains the models.

```sh
python src/run_all_experiments.py --config config.local.yaml --datasets asvspoof2019
```

The runner saves three checkpoints under `models/` and per-model CSVs plus `model_comparison.csv` under `reports/runs/`. It uses the validation split for CNN checkpoint selection and reserves the test split for evaluation. Use `--skip-manifests` only when reusing verified manifests. Archive local outputs before repeating a run.

To produce a JSON report and confusion matrix for the augmented CNN, run

```sh
python src/evaluate.py --config config.local.yaml --model models/cnn_model2.pt --model-type cnn --manifest manifests/asvspoof2019.csv --out reports/runs/augmented.json
```

## Local demo

Use only checkpoints you trained or trust. Set `VDD_API_KEY` to a private ASCII value in your shell. The demo has no default key. Start the server after training.

```sh
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open [the local demo](http://127.0.0.1:8000/) and enter the same key. Use a mono or stereo WAV or FLAC clip you have permission to process, up to 15 MiB at 8–96 kHz. The model uses the first three seconds, resampled to 16 kHz and zero-padded if shorter. A synthetic score of 0.5 or higher produces the synthetic label. The score is uncalibrated.

| Model | Environment settings |
| --- | --- |
| Augmented CNN | Default, loads `models/cnn_model2.pt` |
| Baseline CNN | Set `CNN_MODEL_PATH=models/cnn_model1.pt` |
| Random forest | Set `MODEL_TYPE=rf`. The default file is `models/baseline_rf.joblib`. Set `VDD_CONFIG=config.local.yaml` if you changed the MFCC configuration. |

Restart after changing settings. Check `GET /health` for model readiness. The demo sends the clip to the local server using `POST /analyze` with the `X-API-Key` header. Keep the server on loopback. Uploaded files may use temporary storage during request processing.
