# Brain Network Analysis: Predicting Sex from Structural Connectivity

Group 14 project for CSE 575 (Introduction to Machine Learning) at Arizona State University, Fall 2026.

We used structural brain connectivity data from 114 subjects to predict sex. We extracted graph features from 70x70 connectivity matrices and trained SVM and L1 logistic regression models using repeated nested cross-validation. The project attempts to replicate Duarte-Carvajalino et al. (2012), NeuroImage.

This is my copy of the team project. The original team repository is [namrata-335/CSE575_Brain_Network_Analysis](https://github.com/namrata-335/CSE575_Brain_Network_Analysis). My part was the statistical evaluation in `statistics/`.

## Repository layout

```
.
├── run_all.py                        runs the whole pipeline in order
├── feature_engineer.py               extracts graph features from the matrices
├── subject_ids.py                    quick look at the extracted feature arrays
├── plot_connectivity.py              connectivity figures
├── plot_feature_selection.py         feature selection figures
├── plot_model_performance.py         model performance figures
├── symmetrize.m, normalize.m         MATLAB preprocessing (reference only)
├── organized_brain_features.csv/.xlsx, extracted_features_X.npy, subject_ids.npy
│                                     extracted features
├── src/
│   ├── build_features.py             adds edge betweenness and sex labels
│   └── run_models.py                 nested cross-validation, models, permutation test
├── statistics/
│   ├── stats.py                      statistical evaluation
│   ├── output.txt                    printed results of stats.py
│   └── *.png                         statistics plots
├── data/
│   ├── normalized/                   114 normalized 70x70 connectivity matrices (.mat)
│   ├── Subject_Data.xlsx             subject IDs and sex labels
│   ├── organized_brain_features.xlsx original feature table, used to check regenerated features
│   └── full_features.csv             final feature table used for modelling
├── results/                          model results, 100-permutation test
├── results_perm1000/                 same models, 1,000-permutation test
├── results_perm10000/                same models, 10,000-permutation test
└── requirements.txt
```

Each results folder holds `metrics.csv` (summary per feature set and model), `fold_scores.csv` (score for every outer fold), `predictions.csv`, `selected_features.csv` and `permutation.csv` (null distribution from shuffled labels). The model scores are the same in all three folders; only the permutation test differs.

## Setup

The team tested the project with Python 3.12 (Python 3.11 is not supported). MATLAB is not needed.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, use `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1`.

## How to run

```bash
python run_all.py --quick   # quick check, about 3 minutes
python run_all.py           # full run, about 18 minutes
```

Times are from a 4-core laptop. The quick run saves model results in `results_quick/`. The full run reproduces the main results and overwrites `results/`, `statistics/output.txt` and the plots in `statistics/`.

`run_all.py` runs these steps in order. Each can also be run on its own:

| Command | What it does |
|---|---|
| `python feature_engineer.py` | Extracts graph features; creates `organized_brain_features.csv`, `extracted_features_X.npy` and `subject_ids.npy` |
| `python src/build_features.py --features organized_brain_features.csv` | Adds edge betweenness and sex labels; creates `data/full_features.csv` |
| `python src/run_models.py` | Trains and evaluates the models; saves results in `results/` |
| `python statistics/stats.py` | Runs the statistical tests and saves plots in `statistics/` |
| `python plot_connectivity.py` | Connectivity figures |
| `python plot_feature_selection.py` | Feature selection figures |
| `python plot_model_performance.py` | Model performance figures |

To repeat the longer permutation tests:

```bash
python src/run_models.py --n-perm 1000 --out results_perm1000
python src/run_models.py --n-perm 10000 --out results_perm10000
```

## Statistical evaluation

`statistics/stats.py` evaluates the main model (all features, SVM with SelectKBest) using its 25 outer-fold scores (5 repeats of 5-fold cross-validation). Because the folds share training data, standard errors use the Nadeau and Bengio corrected resampled t-test instead of the plain standard error.

It runs four checks:

1. **Balanced accuracy vs chance (0.50):** corrected 95% confidence interval and one-sided t-test.
2. **Permutation test:** compares the observed score with 10,000 models trained on shuffled labels, with a Monte Carlo interval for the p-value.
3. **Plain accuracy vs the paper:** compares our accuracy with the 93% reported by Duarte-Carvajalino et al. and with the majority-class baseline (64/114).
4. **SVM with feature selection vs SVM without:** paired corrected t-test on the per-fold differences.

## Results

Numbers below come from the results folders and `statistics/output.txt`.

| Check | Result |
|---|---|
| Mean balanced accuracy (main model) | 0.577 |
| Corrected 95% CI | 0.471 to 0.683 (includes 0.50) |
| Corrected t-test vs 0.50 | t = 1.49, one-sided p = 0.075 |
| Permutation test (10,000) | 360 of 10,000 shuffled scores at or above ours, p = 0.036 (95% CI 0.032 to 0.040) |
| Mean plain accuracy | 0.586, corrected 95% CI 0.482 to 0.691 |
| Gap to the paper's 93% | 0.344 below, one-sided p < 0.001 |
| Gap to majority baseline (0.561) | 0.025 above |
| SVM without selection minus SVM with selection | 0.046, corrected 95% CI -0.062 to 0.154, two-sided p = 0.39 |

In short, the permutation test says the main model does better than chance at the 0.05 level, but the corrected confidence interval still includes 0.50, so the evidence is weak. We did not come close to the paper's accuracy, and feature selection made no significant difference.

Permutation p-values for the main model at each test size:

| Permutations | p-value | Folder |
|---:|---:|---|
| 100 | 0.079 | `results/` |
| 1,000 | 0.042 | `results_perm1000/` |
| 10,000 | 0.036 | `results_perm10000/` |

Mean balanced accuracy for every feature set and model (from `metrics.csv`):

| Feature set | SVM + SelectKBest | L1 logistic regression | SVM, no selection | Dummy |
|---|---:|---:|---:|---:|
| All features (4,970) | 0.577 | 0.609 | 0.623 | 0.500 |
| No edge betweenness (2,555) | 0.579 | 0.573 | 0.623 | 0.500 |
| Edge betweenness only (2,415) | 0.614 | 0.560 | 0.634 | 0.500 |
| Node-level only (140) | 0.559 | 0.560 | 0.559 | 0.500 |

When rerunning, the `node_level` / `svm_kbest` score changes from 55.9% to 54.3% because of a later fix to a feature selection setting. The main result (57.7%) does not change.

### Figures

![Confidence interval vs corrected confidence interval](<statistics/Part 1 - CI vs Corrected CI.png>)

![Permutation test histogram](statistics/permutation_histogram.png)

![Plain accuracy interval](<statistics/Part 3 - Interval.png>)

## Data

The normalized matrices are stored in `data/normalized/`, one `.mat` file per subject (variable `fibergraph`). Only rows with `match == True` in `data/Subject_Data.xlsx` are used. The original `smallgraphs` data are not included and are not needed to run the Python code. `symmetrize.m` makes each matrix symmetric, and `normalize.m` normalizes row weights and scales the largest weight to 1.

## Team

| Team member | GitHub | Contribution |
|---|---|---|
| Kael Williams | [@KaelWilliams](https://github.com/KaelWilliams) | Data preparation (`symmetrize.m`, `normalize.m`, `data/Subject_Data.xlsx`) |
| Namrata Dhebar | [@namrata-335](https://github.com/namrata-335) | Feature engineering (`feature_engineer.py`, `organized_brain_features`) |
| Ian Mello | [@imello17](https://github.com/imello17) | Feature table, model training and evaluation, permutation testing (`src/`) |
| Fauzan Mohammed | [@fauzanamaan](https://github.com/fauzanamaan) | Statistical analysis (`statistics/`) |
| Felix Wu | [@ASU-FW](https://github.com/ASU-FW) | Plotting scripts (`plot_*.py`) and report figures |

## Reference

Duarte-Carvajalino et al. (2012), NeuroImage.
