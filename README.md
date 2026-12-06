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
- [ ] Week 2: data preparation and baseline model
- [ ] Week 3: improved model and experiments
- [ ] Week 4: deployment, report, slides

## How to run
```bash
git clone <repo-link>
cd <repo-folder>
pip install -r requirements.txt
```
Training and app commands will be added in Weeks 2 to 4.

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
