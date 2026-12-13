# EDA observations (Week 2)

## Data checks
- 157,874 clips in total (ASVspoof 2019 LA 121,461; In-the-Wild 31,779; FoR for-norm test 4,634).
- 0 missing files, 0 unreadable files, 0 duplicate files. All clips are 16 kHz.
- Leakage check passed: ASVspoof train, dev and eval share no files and no speakers.

## Plot 1: Class distribution (`eda1_class_distribution.png`)
ASVspoof 2019 LA is about 90% fake in every split (train 2,580 real / 22,800 fake; dev 2,548 / 22,296; eval 7,355 / 63,882). In-the-Wild has more real than fake clips (19,963 real, 11,816 fake, 37% fake). The FoR test set is almost balanced (2,264 real, 2,370 fake). Because of the 1:9 imbalance in training, accuracy is misleading, so we use class-weighted loss and report macro F1, EER, AUC and confusion matrices.

## Plot 2: Sample spectrograms (`eda2_sample_grid.png`)
In the four real and four fake training examples, real clips show long dark (silent) stretches with a low noise floor, while several fake clips are filled with speech almost from start to end. Both classes show the horizontal harmonic stripes of voiced speech, so the difference is not obvious by eye. This suggests that how much of a clip is silence, and how loud it is, may be an easy cue for the models.

## Plot 3: Clip durations (`eda3_duration_hist.png`)
In ASVspoof the real and fake duration distributions are similar (mean 3.42 s real, 3.23 s fake), so length is not a strong cue there. In In-the-Wild, fake clips are longer (mean 5.21 s vs 3.74 s for real). In FoR, fake clips are much shorter (mean 1.66 s vs 2.52 s for real). Clips shorter than 4 s are tiled, so FoR fake clips are repeated about 2.4 times and real clips about 1.6 times, which gives the two classes different repetition patterns.

## Plot 4: Attack types (`eda4_attack_types.png`)
Training and dev contain the same six attack types (A01 to A06, about 3,800 and 3,700 clips each). The eval set contains 13 attack types (A07 to A19, about 4,900 clips each) that appear in neither training nor dev. So even the in-domain test is a test on unseen attacks.

## Plot 5: Average spectrum (`eda5_mean_spectrum.png`)
In the training set, fake clips have higher average energy than real clips in almost all mel bands: about 5 to 6 dB higher in the lowest bands (roughly bands 4 to 14) and about 3 dB higher in the middle and upper bands. Signal level is therefore an easy shortcut in ASVspoof, and it may not carry over to datasets that were recorded or loudness-normalised differently (for example FoR for-norm).

## What this means for the project
The data suggest that a model trained on ASVspoof could learn level, silence and clip-length cues instead of true artifacts of synthetic speech. This is consistent with the large drop in cross-dataset results and is a point to examine in Week 3.
