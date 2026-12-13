# Robust Audio Deepfake Detection Under Unseen Datasets and Compression

Deep Learning Semester Project (AI335L) | Instructor: M. Haseeb

## Team
| Name | Roll No. | GitHub username | Role |
|---|---|---|---|
| Dawood (leader) | F2024AI032 | f2024ai032 | Team leader |
| Farhan Ahmed | F2024AI026 | f2024ai026 | Member |
| Muhammad Fariz | F2024AI029 | f2024ai029 | Member |
| Qandeel Aamir | F2024AI044 | f2024ai044 | Member |

## Problem
Deep learning detectors can tell real speech from AI-generated speech on the data they were trained on, but they often fail on unseen generators, real-world recordings and compressed audio.
This project studies whether a lightweight CNN on log-Mel spectrograms, trained with SpecAugment and compression augmentation, can reduce that gap.

## Objectives
1. Build a baseline log-Mel CNN and record EER, F1 and ROC-AUC (in-domain and cross-dataset).
2. Reduce EER on MP3/Opus-compressed audio by at least 10% relative to the baseline.
3. Deploy a web app that returns real/fake and a confidence score in under 3 seconds.

## Datasets
- ASVspoof 2019 LA (training): https://datashare.ed.ac.uk/handle/10283/3336
- In-the-Wild (testing): https://huggingface.co/datasets/mueller91/In-The-Wild
- FoR, for-norm version (testing): https://bil.eecs.yorku.ca/datasets/

Large datasets are not stored in this repository. See `data/README.md` for download steps.

## Project status (update every week)
- [x] Week 1: proposal, literature table, repository
- [x] Week 2: data preparation and baseline model (see `notebooks/01_eda_baseline.ipynb`)
- [ ] Week 3: improved model and experiments
- [ ] Week 4: deployment, report, slides

## How to run (Week 2 notebook)
1. Open `notebooks/01_eda_baseline.ipynb` in Google Colab (File > Open notebook > GitHub, or upload it).
2. Runtime > Change runtime type > T4 GPU.
3. Run all cells with `DEBUG = True` first (quick test). Then set `DEBUG = False`, restart the session, and run all cells.
4. Set `RUN_TEST = True` only once, at the very end, to produce the final test results.

The notebook downloads the three datasets inside Colab, so nothing large is stored in this repository.

## Baseline results (Week 2)
Final test results (each test set used once; threshold 0.5; seed 42). Full numbers: `reports/baseline_results.csv`.

| Model | Test set | Accuracy | Macro F1 | EER | AUC |
|---|---|---|---|---|---|
| Baseline 1: Logistic Regression | ASVspoof 2019 LA eval (unseen attacks) | 0.628 | 0.543 | 19.8% | 0.880 |
| Baseline 1: Logistic Regression | In-the-Wild | 0.325 | 0.258 | 65.7% | 0.308 |
| Baseline 1: Logistic Regression | FoR for-norm test | 0.510 | 0.338 | 96.1% | 0.008 |
| Baseline 2: Small CNN | ASVspoof 2019 LA eval (unseen attacks) | 0.935 | 0.853 | 7.2% | 0.977 |
| Baseline 2: Small CNN | In-the-Wild | 0.357 | 0.271 | 59.4% | 0.365 |
| Baseline 2: Small CNN | FoR for-norm test | 0.497 | 0.332 | 96.5% | 0.006 |

Validation (dev) set: Logistic Regression EER 6.4% (AUC 0.983); Small CNN EER 1.5% (AUC 0.9985). Training time: 2.2 s and 172 s on a Colab T4.

**How to read this.** The CNN is clearly better than Logistic Regression in-domain. On the two unseen datasets both models fail: EER above 50% and AUC below 0.5 mean the ranking of real and fake clips is reversed. The EDA (see `reports/eda_observations.md`) points to dataset-specific cues such as signal level, silence and clip length. Week 3 tests whether augmentation reduces this gap.

## Folder structure
| Folder / file | Purpose |
|---|---|
| `README.md` | Title, problem, dataset, team, how to run |
| `requirements.txt` | Libraries |
| `data/` | Download script or tiny samples (no large files) |
| `notebooks/` | Colab / Jupyter notebooks |
| `src/` | `train.py`, `model.py`, `utils.py` |
| `models/` | Saved models (or a link if large) |
| `reports/` | Proposal, literature table, final report |
| `app/` | Deployment code (Week 4) |
