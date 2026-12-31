# Guardian: on-device danger-audio detection

Recording-disjoint split files and evaluation code for the paper

> M. M. H. Bhuiyan, M. B. Maksud, S. Rahman, H. Khan, and K. N. Faisal, "Machine Learning Based On-device Acoustic Danger Detection for Women and Children," ICEEICT 2027 (paper 2943, under final review).

The public danger-audio dataset contains four versions of every second of audio (the original, two time shifts, and one pitch shift). A random split of the clips therefore puts copies of the same sound into both training and test data. The files here keep all copies of a recording on one side.

## Split files

| File | Content |
|---|---|
| `splits/recording_splits.csv` | 342 recordings; `train` or `test` for each of the ten splits |
| `splits/clips.csv` | 19,339 clips in feature-matrix order, with class, recording key, and `original` = 1 for clips that are not augmented |
| `splits/selected_features.csv` | the 40 features selected in each split, and the 40 used in the application |

The recording key is `<class>|<file name before the first underscore>`. To use a split, look up the key of each clip in `recording_splits.csv`. Split 1 is the reference split of the paper.

`python python/make_splits.py` rebuilds the ten splits and checks them against the file. They were also checked against the original MATLAB run: the test indices of split 1 and the test-clip counts per class of all ten splits are identical.

## Code

| Path | Purpose | Paper |
|---|---|---|
| `matlab/preprocess_clips.m`, `matlab/extract_features.m` | preprocessing and the 99 features | II-B |
| `matlab/rerun_common.m` | splits, grouped folds, normalization, feature ranking, metrics | II-A, II-C, III |
| `matlab/run_classifiers.m` | SVM, KNN, decision tree, and AdaBoost over the ten splits | II-D, III-A to III-C |
| `matlab/run_yamnet_baseline.m` | YAMNet embeddings with SVMs | II-E, III-C |
| `matlab/run_noise_clean_training.m`, `matlab/run_noise_multicondition.m` | white and pink noise, reference split | III-E |
| `python/nested_tuning.py` | nested hyperparameter tuning | III-D |
| `real_noise/` | babble, traffic noise, and reverberation | III-E, Table V |
| `results/` | accuracy per split, and all results of the background-sound test | |

The code of the SPWVD baseline and of the mobile application is not included.

## How to run

1. Download the dataset: A. Aziz, "Audio signal dataset for danger detection of women and children," Mendeley Data, V1, doi: [10.17632/gfvsdtnf3v.1](https://doi.org/10.17632/gfvsdtnf3v.1) (CC BY 4.0). The audio is not part of this repository.
2. Save it as `data/Danger_Audio_Dataset.mat` with `audioData` (cell array of clips), `labels` (1 = Child, 2 = Normal, 3 = Women), and `Fs` (40000). The clips must follow the row order of `splits/clips.csv`; 36 empty files of the dataset are left out.
3. In MATLAB, run `preprocess_clips`, `extract_features`, and `run_classifiers`, then the other scripts. Needed: Statistics and Machine Learning, Signal Processing, Audio, and Deep Learning Toolboxes. The paper used R2025b.
4. For Python: `pip install -r requirements.txt`, then `python python/nested_tuning.py`.

The file paths of the MATLAB scripts were adapted for this repository; the published results come from the original run.

### Background-sound test

`real_noise/` documents the test. It cannot be run as it is, because two parts are not included:

- `feat.cpp` needs the C feature extraction that MATLAB Coder generates for the application.
- `noise_test.py` needs `noise_a.npz`, `noise_b.npz`, and `noise_c.npz`, 16 kHz noise pools made from LibriSpeech test-clean (babble of eight speakers), TAU Urban Acoustic Scenes 2020 Mobile (street traffic), and RIRS_NOISES (measured room impulse responses).

Speakers, cities, and rooms differ between the training and the test pools.

## Limits

The results hold for unseen recordings of this dataset only. Each class comes from a different source, and speaker labels are not available. The system has not been validated in the field and must not be used as a safety device.
