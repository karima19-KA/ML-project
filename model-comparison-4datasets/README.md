# Does One Algorithm Consistently Outperform the Others?

*A comparison of four classifiers on four datasets with nested repeated cross-validation, corrected significance tests and a held-out study.*

Author: Karima ATIK. Machine Learning project: model comparison across healthcare, banking, credit and cybersecurity data.

## Summary

The question: **does one classification algorithm consistently outperform the others across different types of problems?**
Four model families (logistic regression, k-NN, random forest, histogram gradient boosting) are compared on four public binary-classification datasets, using nested repeated cross-validation (10 paired ROC-AUC scores per model and dataset), a corrected resampled t-test, a Friedman / Nemenyi test across datasets and a held-out 80 / 20 study.

- The winner changes with the dataset: logistic regression on Blood Transfusion and Credit-G, random forest on Banknote (a tie at 1.000), histogram gradient boosting on Spambase.
- Across the four datasets **no pair of models differs significantly** (Friedman χ² = 3.60, p = 0.308).
- The plain paired t-test flags **14 of 24** pairs as significant; the corrected test only **5**.

## Contents of this folder

| Item | Description |
|---|---|
| `README.md` | This file: all results |
| `model_comparison2.ipynb` | Commented notebook with the full code (loading, nested CV, held-out split, statistical tests) and figures: box plots and histograms of the fold AUCs, held-out ROC curves, critical-difference plot. Saved with the outputs of the full run |
| `data/*.csv` | The four datasets (one CSV each) |

## 1. Introduction

"Model B beats model A by 0.8 AUC points" is one of the most common claims in data science and one of the least often justified. A single train/test split, or a plain t-test on cross-validation scores, can easily turn noise into a ranking. This project asks two things of the data: which model wins on each dataset, and whether any model wins consistently across datasets.

The protocol is designed so that tuning never sees the test data, all models are scored on identical splits, and differences are called significant only after correcting for the overlap between cross-validation folds.

## 2. The four datasets

The datasets differ in size (748 to 4,601 rows), dimensionality (4 to 61 features) and class balance (positive rate from 24 % to 45 %).

| Dataset | Domain | Rows | Features | Positive rate | Target (positive class) |
|---|---|---|---|---|---|
| Blood Transfusion | Healthcare | 748 | 4 | 0.238 | Donor donates again (class 2) |
| Banknote Authentication | Banking / security | 1,372 | 4 | 0.445 | Forged banknote (class 2) |
| Credit-G | Financial risk | 1,000 | 61 (after one-hot) | 0.300 | Bad credit risk (`bad`) |
| Spambase | Cybersecurity | 4,601 | 57 | 0.394 | Spam (1) |

Text columns are one-hot encoded and missing values are filled with the column median.

## 3. Methodology

- **Models** (4 families, each tuned by a small grid with a 3-fold inner cross-validation, scoring = ROC AUC):

  | Model | Tuned hyper-parameter (grid) |
  |---|---|
  | Logistic regression (standardised features) | inverse regularisation `C` in {0.1, 1, 10} |
  | k-NN (standardised features) | neighbours `k` in {15, 31} |
  | Random forest (100 trees) | `min_samples_leaf` in {1, 5} |
  | Histogram gradient boosting | `learning_rate` in {0.05, 0.1}; `max_leaf_nodes` in {15, 31} |

- **Nested, repeated cross-validation**: outer loop = 2 × repeated stratified 5-fold (**10 paired scores per model and dataset**); inner loop = 3-fold grid search run on the outer training part only, so tuning never sees the outer test fold. All models use the same outer splits, so scores are paired. In total 4 datasets × 4 models × 10 folds = 160 nested fits, run in parallel (about 2 minutes).
- **Within one dataset**: the plain paired t-test (naive) is compared with the Nadeau & Bengio (2003) corrected resampled t-test. Folds share training data, so the plain test understates the variance; the correction adds the test/train size ratio (1 / (k − 1) = 0.25 for 5-fold CV):

  `t = mean(d) / sqrt( (1/n + n_test/n_train) · var(d) )`

- **Across datasets**: Friedman test on the model ranks, then the Nemenyi critical difference (Demšar, 2006).
- **Held-out study**: stratified 80 / 20 split; each model is tuned (3-fold grid search) on the 80 % and scored once on the 20 %; ROC curves are drawn for all four models.
- **Metrics and reproducibility**: ROC AUC is the main metric; log loss and Brier score are recorded for every fold. Seed 0 drives every split, and everything comes from one notebook. A `QUICK_RUN` switch (3 folds × 1 repeat) gives a fast check.

## 4. Results

### 4.1 Model performance

ROC AUC, mean ± sd over the 10 outer folds (bold = best mean):

| Dataset | Logistic reg. | k-NN | Random forest | Hist. grad. boosting |
|---|---|---|---|---|
| Blood Transfusion | **0.752 ± 0.033** | 0.742 ± 0.040 | 0.730 ± 0.047 | 0.715 ± 0.049 |
| Banknote | 1.000 ± 0.000 | 0.999 ± 0.001 | **1.000 ± 0.000** | 1.000 ± 0.000 |
| Credit-G | **0.789 ± 0.039** | 0.756 ± 0.037 | 0.789 ± 0.039 | 0.778 ± 0.032 |
| Spambase | 0.972 ± 0.004 | 0.960 ± 0.006 | 0.987 ± 0.005 | **0.989 ± 0.003** |

Banknote is saturated: logistic regression, random forest and histogram gradient boosting tie at 1.000 to three decimals, and the bold marks the highest unrounded mean. On Credit-G logistic regression and random forest are tied to three decimals.

Mean AUC over the four datasets (from the rounded values): logistic regression ≈ 0.878, random forest ≈ 0.877, histogram gradient boosting ≈ 0.871, k-NN ≈ 0.864.

The fold-to-fold spread is as large as the gaps between models on the small datasets: on Blood Transfusion the standard deviation of each model (0.033 to 0.049) exceeds the 0.037 gap between the best and the worst mean.

### 4.2 Held-out study (80 / 20 split) — test AUC

| Dataset | Logistic reg. | k-NN | Random forest | Hist. grad. boosting |
|---|---|---|---|---|
| Blood Transfusion | 0.731 | 0.729 | 0.671 | 0.683 |
| Banknote | 1.000 | 1.000 | 1.000 | 1.000 |
| Credit-G | 0.786 | 0.711 | 0.778 | 0.744 |
| Spambase | 0.969 | 0.968 | 0.987 | 0.990 |

A single split gives a different picture from the cross-validation on some cells (for example Credit-G k-NN 0.711 vs 0.756 in CV, Blood Transfusion random forest 0.671 vs 0.730), which illustrates why one small split cannot rank models. On Blood Transfusion (150 test rows) and Credit-G (200 test rows) the test sets are small and the scores noisy.

### 4.3 Other metrics (cross-validation means; lower is better, bold = best)

**Log loss**

| Dataset | Logistic reg. | k-NN | Random forest | Hist. grad. boosting |
|---|---|---|---|---|
| Blood Transfusion | **0.4775** | 0.5147 | 0.5028 | 0.5233 |
| Banknote | 0.0278 | 0.0283 | 0.0292 | **0.0165** |
| Credit-G | **0.5012** | 0.5395 | 0.5045 | 0.5149 |
| Spambase | 0.2291 | 0.2894 | 0.1568 | **0.1279** |

**Brier score**

| Dataset | Logistic reg. | k-NN | Random forest | Hist. grad. boosting |
|---|---|---|---|---|
| Blood Transfusion | 0.1549 | **0.1542** | 0.1567 | 0.1630 |
| Banknote | 0.0078 | 0.0054 | 0.0059 | **0.0032** |
| Credit-G | **0.1649** | 0.1782 | 0.1671 | 0.1687 |
| Spambase | 0.0592 | 0.0746 | 0.0400 | **0.0351** |

Log loss and Brier score give the same winners as AUC except on Banknote, where histogram gradient boosting leads (the AUC is saturated there), and on Blood Transfusion, where k-NN edges out logistic regression on the Brier score.

### 4.4 Which models are tied with the best?

A model is tied with the best when the corrected t-test (α = 0.05) cannot separate them.

| Dataset | Best (mean AUC) | Not significantly worse (corrected t-test) |
|---|---|---|
| Blood Transfusion | Logistic reg. | k-NN, Random forest, Hist. grad. boosting |
| Banknote | Random forest | Logistic reg., k-NN, Hist. grad. boosting |
| Credit-G | Logistic reg. | k-NN, Random forest, Hist. grad. boosting |
| Spambase | Hist. grad. boosting | Random forest |

On three datasets all three rivals are tied with the winner. Only on Spambase, the largest dataset, do models separate: random forest stays tied, while logistic regression and k-NN are clearly behind.

### 4.5 Plain versus corrected t-test

For each dataset the six model pairs are compared on their 10 paired fold AUCs (α = 0.05).

| Dataset | Pairs | Plain test significant | Corrected test significant |
|---|---|---|---|
| Blood Transfusion | 6 | 5 | 0 |
| Banknote | 6 | 0 | 0 |
| Credit-G | 6 | 3 | 0 |
| Spambase | 6 | 6 | 5 |
| **Total** | 24 | 14 | 5 |

The plain test calls **14 of 24** differences significant; the corrected test only **5**. On Blood Transfusion and Credit-G, every difference the plain test flagged disappears once the overlap between training sets is accounted for. Only Spambase (4,601 rows) keeps most of its significant pairs (5 of 6).

### 4.6 Ranking across the four datasets (Friedman + Nemenyi)

Rank of each model on each dataset (1 = best, by mean AUC):

| Dataset | Logistic reg. | k-NN | Random forest | Hist. grad. boosting |
|---|---|---|---|---|
| Blood Transfusion | 1 | 2 | 3 | 4 |
| Banknote | 3 | 4 | 1 | 2 |
| Credit-G | 1 | 4 | 2 | 3 |
| Spambase | 3 | 4 | 2 | 1 |

Average ranks:

| Model | Average rank |
|---|---|
| Logistic reg. | 2.00 |
| Random forest | 2.00 |
| Hist. grad. boosting | 2.50 |
| k-NN | 3.50 |

The Friedman test does not reject the hypothesis that all four models are equivalent (χ² = 3.60, p = 0.308). The Nemenyi critical difference (α = 0.05) is 2.35 rank units. The widest gap, logistic regression or random forest against k-NN, is 1.50 ranks, so **no pair of models differs significantly across the four datasets**.

## 5. Discussion and conclusion

**No algorithm consistently outperforms the others.** The winner changes from dataset to dataset, and across the four datasets the Friedman test finds no significant difference between the four families (p = 0.308).

- **Size decides how clear the winner is.** On the three smaller datasets (748 to 1,372 rows) every rival is statistically tied with the best. Only on Spambase (4,601 rows) do models separate: histogram gradient boosting and random forest lead, and logistic regression and k-NN fall behind.
- **Simple baselines are hard to beat.** Logistic regression is best on Blood Transfusion and Credit-G and shares the best average rank (2.00) with random forest.
- **k-NN is never best** and has the worst average rank (3.50), although it is statistically tied with the best on the three smaller datasets.
- **The plain t-test misleads.** It flags 14 of 24 pairs as significant against 5 for the corrected test; comparisons built on repeated cross-validation should use the corrected test.
- **One small split cannot rank models**: held-out and cross-validated AUCs disagree on several cells (Section 4.2).

**In practice:** start from a regularised linear model and a random forest, use a tree ensemble when the data is large or non-linear, and claim a ranking only when a corrected test supports it.

## 6. Limitations and next steps

- **Four datasets only.** The Nemenyi critical difference is large (2.35 ranks for four models), so the cross-dataset test has little power; more datasets are needed to separate the middle of the ranking.
- **Small grids, 10 folds and one seed.** Grids have 2 to 4 points per model and only 2 × 5 outer folds are used; larger searches, more repeats and a second seed would show how stable the rankings are.
- **The held-out study uses a single split.** Its AUCs are noisy on the small datasets and should be read together with the cross-validation, not instead of it.
- **Next steps:** add datasets, more repeats and a Bayesian comparison of models.

## Reproducibility

`model_comparison2.ipynb` reruns everything from `data/*.csv` (seed 0, full run about 2 minutes on 8 workers). Tiny library-version differences can change the last digit of a score.

## References

- Nadeau, C. & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52, 239–281.
- Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research*, 7, 1–30.
- Data: OpenML (ids 1464, 1462, 31, 44); original sources UCI Machine Learning Repository.
