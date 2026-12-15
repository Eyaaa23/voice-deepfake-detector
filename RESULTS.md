# What changed when the recording source changed?

The evaluation reports archived on November 12, 2026, use genuine speech as class 0 and synthetic speech as class 1. Model 1 was a CNN trained without augmentation. Model 2 used waveform transformations and spectrogram masking. The archived reports contain CNN metrics only, so the random forest is excluded from the comparison.

## Same benchmark, different errors

The ASVspoof 2019 LA test split contained 7,355 genuine and 63,882 synthetic clips. At a threshold of 0.5, augmentation reduced missed synthetic clips by 14,999. It also caused 117 more genuine clips to be flagged.

| Checkpoint | Genuine flagged | Synthetic missed | Accuracy | ROC AUC | Approx. EER |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Model 1](reports/asvspoof2019_cnn_model1_report.json) | 132 | 22,698 | 67.95% | 0.954 | 10.59% |
| [Model 2](reports/asvspoof2019_cnn_model2_report.json) | 249 | 7,699 | 88.84% | 0.971 | 7.64% |

[Model 1 confusion matrix](reports/asvspoof2019_cnn_model1_report_confusion.png) · [Model 2 confusion matrix](reports/asvspoof2019_cnn_model2_report_confusion.png)

## Transfer to unseen recordings

| Dataset | Model 1 accuracy | Model 2 accuracy | Model 1 AUC | Model 2 AUC |
| --- | ---: | ---: | ---: | ---: |
| ASVspoof 2021 DF | 74.35% | 96.02% | 0.848 | 0.840 |
| WaveFake | 85.71% | 85.71% | 0.501 | 0.503 |
| In-the-Wild | 35.72% | 37.16% | 0.406 | 0.472 |

- **ASVspoof 2021.** Accuracy rose sharply while ROC AUC fell slightly. The models made different decisions at the operating threshold. The higher accuracy alone does not establish a better ranking of genuine and synthetic clips. [Baseline sample](reports/cross_dataset_model1_asvspoof2021_final.csv) · [Augmented sample](reports/cross_dataset_model2_asvspoof2021_final.csv)
- **WaveFake.** Both models caught all 11,790 synthetic clips but also flagged all 1,965 genuine clips. Balanced accuracy was 50%. A threshold change alone is unlikely to solve the problem given the near-chance ranking.
- **In-the-Wild.** The augmented model caught 99.7% of synthetic clips, yet only 37.2% of all decisions were correct. Before making a deployment claim, verify the label mapping and inspect score distributions by speaker and recording source. [Baseline transfer results](reports/cross_dataset_model1_full.csv) · [Augmented transfer results](reports/cross_dataset_model2_full.csv)

## How to interpret the archive

The JSON and CSV files above are the sources for these tables. Other sample sizes, exploratory runs and the two original summary figures remain in the archive for context. The summary figures show the first CNN. Samples may overlap and should never be pooled.

The original manifests and trained weights are unavailable here. The saved metrics cannot establish which individual recordings appeared in every run. The current pipeline sorts file lists before seeded splitting, rejects unknown labels and requires a separate CNN validation split. Rebuilding a split may change its membership. Random clip splits also do not guarantee separation by speaker or source utterance.

A follow-up experiment should preserve split identifiers, group related recordings, tune the threshold on validation data and measure false alarms on genuine speech at a fixed detection rate. Test the chosen threshold once on held-out sources.
