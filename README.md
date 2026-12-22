# Brain Network Analysis: Predicting Sex from Structural Connectivity

Group 14 project for CSE 575 (Introduction to Machine Learning) at Arizona State University, Fall 2026.

We used structural brain connectivity data from 114 subjects to predict sex. Graph features were extracted from 70x70 connectivity matrices, and SVM and L1 logistic regression models were trained with repeated nested cross-validation. The project attempts to replicate Duarte-Carvajalino et al. (2012), NeuroImage.

This repository is my copy of the project, focused on my part: the statistical evaluation of the model results. The full pipeline (feature engineering, model training and plotting) lives in the team repository: [namrata-335/CSE575_Brain_Network_Analysis](https://github.com/namrata-335/CSE575_Brain_Network_Analysis).

## Repository layout

```
.
├── data/
│   ├── normalized/                    114 normalized 70x70 connectivity matrices (.mat, one per subject)
│   ├── Subject_Data.xlsx              subject IDs and sex labels
│   ├── organized_brain_features.xlsx  extracted graph features
│   └── full_features.csv              final feature table used for modelling
├── results/
│   ├── perm100/                       model results with a 100-permutation test
│   ├── perm1000/                      same models, 1,000-permutation test
│   └── perm10000/                     same models, 10,000-permutation test
├── figures/                           plots created by src/stats.py
├── src/
│   └── stats.py                       statistical evaluation
└── requirements.txt
```

Each results folder holds `metrics.csv` (summary per feature set and model), `fold_scores.csv` (score for every outer fold), `predictions.csv`, `selected_features.csv` and `permutation.csv` (null distribution from shuffled labels). The model scores are the same in all three folders; only the permutation test differs.

## Statistical evaluation

`src/stats.py` evaluates the main model (all features, SVM with SelectKBest) using its 25 outer-fold scores (5 repeats of 5-fold cross-validation). Because the folds share training data, standard errors use the Nadeau and Bengio corrected resampled t-test instead of the plain standard error.

It runs four checks:

1. **Balanced accuracy vs chance (0.50):** corrected 95% confidence interval and one-sided t-test.
2. **Permutation test:** compares the observed score with 10,000 models trained on shuffled labels, with a Monte Carlo interval for the p-value.
3. **Plain accuracy vs the paper:** compares our accuracy with the 93% reported by Duarte-Carvajalino et al. and with the majority-class baseline (64/114).
4. **SVM with feature selection vs SVM without:** paired corrected t-test on the per-fold differences.

## Results

Numbers below come from the files in `results/` and the output of `src/stats.py`.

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
| 100 | 0.079 | `results/perm100/` |
| 1,000 | 0.042 | `results/perm1000/` |
| 10,000 | 0.036 | `results/perm10000/` |

Mean balanced accuracy for every feature set and model (from `metrics.csv`):

| Feature set | SVM + SelectKBest | L1 logistic regression | SVM, no selection | Dummy |
|---|---:|---:|---:|---:|
| All features (4,970) | 0.577 | 0.609 | 0.623 | 0.500 |
| No edge betweenness (2,555) | 0.579 | 0.573 | 0.623 | 0.500 |
| Edge betweenness only (2,415) | 0.614 | 0.560 | 0.634 | 0.500 |
| Node-level only (140) | 0.559 | 0.560 | 0.559 | 0.500 |

### Figures

![Confidence interval vs corrected confidence interval](<figures/Part 1 - CI vs Corrected CI.png>)

![Permutation test histogram](figures/permutation_histogram.png)

![Plain accuracy interval](<figures/Part 3 - Interval.png>)

## How to run

The team tested the project with Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/stats.py
```

The script prints the four reports and saves the three plots to `figures/`. It can be run from any folder.

To retrain the models or rebuild the features, use the scripts in the [team repository](https://github.com/namrata-335/CSE575_Brain_Network_Analysis).

## Team

| Team member | GitHub | Contribution |
|---|---|---|
| Kael Williams | [@KaelWilliams](https://github.com/KaelWilliams) | Data preparation (symmetrizing and normalizing the matrices, subject data) |
| Namrata Dhebar | [@namrata-335](https://github.com/namrata-335) | Feature engineering (graph feature extraction) |
| Ian Mello | [@imello17](https://github.com/imello17) | Feature table, model training and evaluation, permutation testing |
| Fauzan Mohammed | [@fauzanamaan](https://github.com/fauzanamaan) | Statistical analysis (`src/stats.py`) |
| Felix Wu | [@ASU-FW](https://github.com/ASU-FW) | Plotting scripts and report figures |

## Reference

Duarte-Carvajalino et al. (2012), NeuroImage.
