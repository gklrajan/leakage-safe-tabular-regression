# Leakage-Safe Tabular Regression with Nested Ensembles — experiment report

## Result

The recommended file is `submission.csv`. It is the same prediction as
`submission_superlearner.csv` and contains 1,459 unique IDs with positive finite
sale prices in the exact order required by `sample_submission.csv`.

| Candidate | Out-of-fold log-RMSE | Role |
|---|---:|---|
| Fold-median baseline | 0.400280 | Feature-free reference |
| Tuned XGBoost | 0.112206 | Nonlinear interactions and thresholds |
| ElasticNet | 0.109292 | Many small additive effects |
| Kernel Ridge | 0.111214 | Smooth curved relationships |
| Huber gradient boosting | 0.113632 | Robust sequential tree corrections |
| Nested XGBoost/ElasticNet blend | 0.107556 | Strict two-model reference |
| Nested four-candidate stack | **0.107203** | Recommended super learner |

Lower is better. The nested super learner reduces out-of-fold RMSE by about
4.46% relative to tuned XGBoost and 1.91% relative to ElasticNet, the strongest
standalone learner.

## Partition stability

Before adding the nested super learner, the XGBoost/ElasticNet pair was checked
under two additional ways of dividing the houses into five folds. These were
robustness checks, not new tuning targets. Their blend weights use the simpler
OOF procedure, so this table should not be compared digit-for-digit with the
stricter nested score above.

| Fold seed | XGBoost | ElasticNet | Blend |
|---:|---:|---:|---:|
| 42 | 0.112206 | 0.109292 | **0.107408** |
| 137 | 0.112968 | 0.111045 | **0.108530** |
| 2026 | 0.111344 | 0.107636 | **0.105891** |

The blend won under every partition and averaged `0.107276 ± 0.001081`.
Detailed fold scores and weights are in `stability.json`.

## What was searched

Fifty Optuna trials evaluated combinations of learning rate, tree depth,
minimum child weight, row sampling, three kinds of column/bin sampling, and L1,
L2, and split regularization. Each trial used five hidden groups and early
stopping. Trial 48 won with shallow depth-3 trees and small corrections; full
values and all other trials are in `metrics.json` and `optuna_trials.csv`.

## Why the second level is honest

For each outer hidden fold, the remaining houses are split into three new inner
folds. The four models create inner predictions, and only those inner
predictions and prices are used to learn weights. The weights are then applied
to the untouched outer fold. They must be non-negative and total 100%.

The final all-data weights are 21.09% XGBoost, 55.36% ElasticNet, 0% Kernel
Ridge, and 23.56% Huber boosting. Kernel Ridge received 3.34–12.57% inside the
nested folds but was redundant when weights were refit on all OOF rows, so the
optimizer correctly excluded it from the test prediction rather than forcing
every candidate into the answer.

## Feature decisions

- Aggregate square footage, bathrooms, porches, house/remodel age, amenity flags,
  and quality/area interactions give shallow trees useful concepts directly.
- Quality labels are retained for one-hot encoding and duplicated as ordered
  numeric signals (Poor through Excellent).
- Fixed `log1p` views straighten heavily skewed area features for the linear
  model without denying XGBoost the raw values.
- IDs are never used as predictors.
- Training IDs 524 and 1299 are removed by the predeclared rule
  `GrLivArea > 4000 and SalePrice < 300000`.

## Tail-risk audit

Test ID 2550 is much larger than normal training houses. XGBoost predicts about
$697k, ElasticNet extrapolates to about $1.385m, the two-model blend predicts
about $1.062m, and the super learner predicts about $1.015m. A validation
experiment that forced XGBoost for the largest
base-model disagreements worsened RMSE from 0.10741 to 0.10775. A softer gate
improved only 0.00004, too little to justify added selection complexity. The
validated stack is therefore unchanged; `submission_xgboost.csv` is retained as
the conservative alternative.

## Validation boundaries

The level-two learner is nested, but the full experiment is not presented as a
perfectly unbiased nested estimate. XGBoost and ElasticNet settings were selected
using the baseline fold partition, and each XGBoost validation fold participates
in early stopping. A maximally sealed estimate would repeat hyperparameter and
tree-count selection inside every outer training partition. The reported score
is a practical model-selection estimate supported by additional partition checks.

## Evaluation integrity

This long-running practice competition has publicly available leaked test
labels, so leaderboard rank #1 can be obtained without modeling. These files
use no leaked target data. The primary evidence is out-of-fold accuracy rather
than repeated public-leaderboard probing.
