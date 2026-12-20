# AI-Based Phishing URL Detection System for Banks

Binary classification of URLs (Benign vs. Phishing) on the ISCX-URL2016 dataset,
built around a data-leakage audit: Phase 1 scored 96–99%, Phase 2 proved most of
that was leakage, fixed the evaluation, and benchmarked 7 models honestly on
domains the models had never seen.

## The leakage problem (Phase 1 → Phase 2)

Phase 1 trained a Logistic Regression baseline with a random row split and
scored 96.29% test accuracy; tree models exceeded 99%. That was too good.
Auditing the 14,823 cleaned binary records found two leaks:

1. **Repeated domain signatures (primary).** 13,174 rows (88.9%) belong to 987
   repeated domain signatures (13 domain-level features; 2,636 groups in total,
   largest group 1,039 rows, 890/987 groups 100% single-class). A random split
   put the same domain in Train, Validation, and Test, so models memorised
   domains instead of learning phishing.
2. **Missingness indicators.** NaN rates differ sharply by class (e.g.
   `NumberRate_Extension` missing in 56.4% of Benign vs. 40.1% of Phishing), so
   `SimpleImputer(add_indicator=True)` handed the model a label shortcut.

## The fix

- Group rows by their 13 domain-level features and split with
  **StratifiedGroupKFold** for both the outer Train/Test split
  (12,472 / 2,351 rows) and the 5-fold inner cross-validation —
  **0.00% domain-signature overlap** and 0 exact-row matches between Train and Test.
- `add_indicator=False` in the imputer.
- Deduplication/conflict checks repeated after numeric and Inf→NaN coercion.
- Median imputation + StandardScaler live inside each model pipeline, fitted
  only on training folds. Hyperparameters are tuned with GridSearchCV inside
  the training data only (group-aware folds).
- Sanity checks: shuffled-label XGBoost collapses from 95.11% to 49.17%
  accuracy; no single feature exceeds 0.8646 ROC-AUC (`domainlength`).

## Results (Phase 2, 0% domain overlap, ranked by 5-fold group CV F1)

| Model | CV F1 | Test Acc | Precision | Recall | Test F1 | ROC-AUC | FP | FN |
|---|---|---|---|---|---|---|---|---|
| Soft Voting Hybrid | 0.9498 | 0.9481 | 0.9330 | 0.9761 | 0.9541 | 0.9882 | 91 | 31 |
| XGBoost | 0.9468 | 0.9511 | 0.9334 | 0.9815 | 0.9568 | 0.9909 | 91 | 24 |
| Random Forest | 0.9409 | 0.9494 | 0.9300 | 0.9823 | 0.9554 | 0.9878 | 96 | 23 |
| KNN | 0.9383 | 0.9290 | 0.9205 | 0.9538 | 0.9369 | 0.9678 | 107 | 60 |
| Logistic Regression | 0.9361 | 0.9302 | 0.9139 | 0.9646 | 0.9386 | 0.9710 | 118 | 46 |
| Decision Tree | 0.9196 | 0.9319 | 0.9142 | 0.9677 | 0.9402 | 0.9267 | 118 | 42 |
| Stacking Hybrid | 0.9168 | 0.9137 | 0.8713 | 0.9900 | 0.9268 | 0.9880 | 190 | 13 |

Soft Voting (XGBoost + Random Forest + KNN) ranks first on CV F1; XGBoost is
the best single model on the held-out test set, with the fewest missed phishing
URLs among the top models (FN = 24). The same Logistic Regression baseline
dropped from 96.29% (Phase 1, random split) to 93.02% (Phase 2, group split) —
about 3.3 points of the Phase 1 score was leakage.

## Repository layout

```
Phase_2/selected_final_fixed.ipynb  Phase 2 notebook: cleaning, leakage audit, 7 models
Phase_2/data/All.csv                ISCX-URL2016 dataset (36,707 rows, 80 columns)
Phase_2/requirements.txt            Pinned dependencies (see note below)
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook selected_final_fixed.ipynb
```

Run all cells; the notebook reads `data/All.csv`, reproduces the group split,
trains all 7 models, and writes metrics, predictions, and fitted models to
`phase2_results/`.

> **Version note:** keep `scikit-learn<=1.7.x`. Newer versions changed the
> `StratifiedGroupKFold` fold assignment, so the Train/Test split (and therefore
> every number above) will differ even with the same random state.

## Limitations & future work

- Features are pre-extracted (2016); there is no live URL parsing or real-time
  scanning yet.
- One held-out group fold is the test set, and domain groups are uneven, so
  fold scores vary (Soft Voting fold F1 ranges 0.8995–0.9809); small ranking
  gaps (e.g. +0.0030 CV F1) are within that noise.
- The Stacking hybrid's internal CV is not group-aware, which is why it trails
  the other hybrids.
- Next steps: cross-dataset evaluation on newer live phishing URLs, and a
  real-time feature-extraction/API layer for banking systems.
