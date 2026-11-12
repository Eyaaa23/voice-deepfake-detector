# Voice Deepfake / Audio Fraud Detector — Project Report

*(Names, course, date)*

## 1. What this is and why

One paragraph: what the project does, and the fraud angle — not just
"a machine learning classification project." Mention voice-cloning
fraud against call centers / banks / family members as the real-world
motivation.

## 2. Architecture

```
Audio Input -> Preprocessing -> Feature Extraction -> Model -> Output
 (.wav/.flac)  (resample,        (MFCC / mel-         (RF /    (REAL/FAKE
               trim/pad to        spectrogram)          CNN)    + confidence)
               fixed length)
```

(Insert your own diagram here, or reuse the one from the build guide.)

- **Baseline**: RandomForest on 20 averaged MFCCs.
- **Main model**: small CNN on 128×130 log-mel-spectrograms, trained
  with [augmentation: yes/no — state which].
- **Serving**: FastAPI `/analyze` endpoint, API-key gated, no raw audio
  persisted.

## 3. Datasets used

| Dataset | Role | # real | # fake | Notes |
|---|---|---|---|---|
| ASVspoof 2019 (LA) | train/val/test (home dataset) | | | official splits used |
| ASVspoof 2021 | held-out generalization test | | | |
| WaveFake | held-out generalization test | | | multiple TTS vocoders |
| In-The-Wild | held-out generalization test | | | real-world scraped deepfakes |

## 4. Experiment 1 — Baseline

ASVspoof 2019 LA → Random Forest (MFCC) → CNN (mel-spectrogram, "Model
1"), evaluated on the ASVspoof 2019 dev/test split.

Paste the RandomForest `classification_report` output here, then
Model 1's `reports/model1_asvspoof2019.json` numbers: accuracy,
precision/recall/F1 for the "fake" class, AUC, EER, confusion matrix.
State plainly whether the CNN actually beat the baseline, and by how
much — an honest "not by much" is a fine finding to report.

## 5. Experiment 2 — Generalization

Freeze Model 1 and test it, without retraining, on ASVspoof 2021 DF,
WaveFake, and In-The-Wild (`reports/cross_dataset_model1.csv`). Paste
the table here:

| Dataset | Accuracy | Precision (fake) | Recall (fake) | F1 (fake) | AUC | EER |
|---|---|---|---|---|---|---|
| ASVspoof 2019 (home) | | | | | | |
| ASVspoof 2021 DF | | | | | | |
| WaveFake | | | | | | |
| In-The-Wild | | | | | | |

Discuss:
- How large was the drop from ASVspoof2019 to each held-out dataset?
- Which one hurt performance the most, and why might that be (audio
  compression for 2021 DF, different vocoder architectures for
  WaveFake, real-world recording conditions for In-The-Wild)?
- What does this suggest about *why* the model is failing to
  generalize — is it memorizing artifacts specific to the 19 ASVspoof
  attack systems, rather than general spoofing cues?

## 6. Experiment 3 — Improve it

Based on the diagnosis above, describe exactly what you changed to
build Model 2: waveform augmentation, SpecAugment, more diverse
training data, different preprocessing, and/or an architecture change
(`--augment` flag, `src/augment.py`, `src/model_cnn.py`). Justify the
choice — it should target the specific weakness observed in Experiment
2, not just be "more tricks at once."

## 7. Experiment 4 — Compare Model 1 vs Model 2

Re-run the same cross-dataset test on Model 2
(`reports/cross_dataset_model2.csv`) and place both side by side
(`reports/model_comparison.csv` has this pre-built if you used
`run_all_experiments.py`):

| Model | 2019 (home) | 2021 DF | WaveFake | In-The-Wild |
|---|---|---|---|---|
| Model 1 (baseline CNN) | | | | |
| Model 2 (improved CNN) | | | | |

Report the **generalization gap** for each model (home accuracy minus
average held-out accuracy) and state clearly whether Model 2 reduced
it. The headline result you want isn't "Model 2 has higher accuracy"
— it's whether the gap between in-distribution and cross-dataset
performance shrank. A model that trades a little in-distribution
accuracy for a much smaller gap is a genuinely good result: it shows
you optimized for robustness rather than a prettier training number.
If the gap didn't shrink, say so — that's still a valid finding, and
say what you'd try next.

## 8. Threshold choice and the cost of errors

Explain the false-positive vs. false-negative tradeoff for this use
case (a call-center screening tool): false negatives (missed fraud)
are usually more costly than false positives (a flagged genuine
customer). State which threshold you chose and why.

## 9. Adversarial robustness (stretch goal, Step 12.2)

If you tried it: describe what happened when you added noise or ran a
fake clip through a compression/decompression cycle before scoring it.
Did the model's confidence drop? What does that suggest about
robustness in a real deployment?

## 10. Latency

Report your API's measured response time (see `latency_ms` returned
by `/analyze`) and whether it's realistic for a live call-center use
case (roughly sub-second is the target).

## 11. Limitations & ethics

- This is a student project, not a production-grade detector — it will
  not match commercial systems trained on much larger data/compute.
- Cross-dataset generalization is imperfect and will degrade further
  against TTS tools released after this project was built.
- Dual-use risk: a detector can, in principle, be used as a feedback
  signal to improve fakes. Model weights are not published publicly.
- Voice is biometric data (Moroccan law 09-08); no real recordings of
  identifiable third parties were used without consent.

## 12. What we'd do with more time

Bullet list: more/better data, better augmentation, ensembling RF+CNN,
a proper adversarial-training pass, deploying with rate limiting, etc.
