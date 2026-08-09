# Leakage-Safe Tabular Regression with Nested Ensembles

[![Python 3.11–3.13](https://img.shields.io/badge/Python-3.11%E2%80%933.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A reproducible tabular-regression case study built on Kaggle's
[House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques).
The pipeline combines Optuna-tuned XGBoost, sparse ElasticNet, Kernel Ridge, and
robust gradient boosting through a constrained nested ensemble.

The selected model achieves **0.107203 nested out-of-fold log-RMSE**: a 4.46%
reduction relative to tuned XGBoost and a 1.91% reduction relative to the best
standalone learner. The recommended prediction file is
[`outputs/submission.csv`](outputs/submission.csv).

![Cross-validated model comparison](docs/model-comparison.svg)

## What this project demonstrates

- Fold-contained imputation and one-hot encoding rather than preprocessing the
  complete dataset before validation.
- Target-independent domain features, including total area, weighted bathroom
  count, property age, amenity flags, ordinal-quality copies, and skew-aware
  transformations.
- A seeded Optuna TPE search over a deliberately regularized XGBoost space, with
  pruning and early stopping.
- Genuine out-of-fold prediction columns for four complementary regressors.
- Non-negative stacking weights constrained to sum to one and evaluated through
  inner/outer cross-validation.
- Reproducible experiment outputs, partition-stability checks, submission-schema
  validation, unit tests, linting, and CI across Python 3.11 and 3.13.
- Explicit separation between an honest local estimate and a leaderboard affected
  by publicly circulated test labels.

## Results

Lower log-RMSE is better. Scores are calculated on `log1p(SalePrice)`.

| Candidate                       | Validation log-RMSE | Role                                  |
| ------------------------------- | ------------------: | ------------------------------------- |
| Fold-median baseline            |            0.400280 | Feature-free reference                |
| Tuned XGBoost                   |            0.112206 | Nonlinear interactions and thresholds |
| ElasticNet                      |            0.109292 | Sparse additive effects               |
| Kernel Ridge                    |            0.111214 | Smooth second-order relationships     |
| Huber gradient boosting         |            0.113632 | Robust sequential corrections         |
| Nested XGBoost/ElasticNet       |            0.107556 | Strict level-two reference            |
| **Nested four-candidate stack** |        **0.107203** | **Selected model**                    |
| Zero-shot TabFM (four views)    |            0.107133 | Raw-feature, compute-bounded benchmark |
| Exploratory 50/50 stack + TabFM |            0.105342 | Diagnostic only; not yet nested        |

The final production weights are 21.09% XGBoost, 55.36% ElasticNet, 0% Kernel
Ridge, and 23.56% Huber gradient boosting. Kernel Ridge is not forced into the
answer when its information is redundant. Full fold scores, weights, selected
parameters, tail analysis, and validation boundaries are documented in the
[`experiment report`](outputs/EXPERIMENT_REPORT.md).

The simpler XGBoost/ElasticNet blend also won across three fold partitions,
averaging `0.107276 ± 0.001081`. These additional partitions are robustness
checks rather than further tuning targets.

### TabFM benchmark

Google's pretrained TabFM regressor was evaluated on the same 1,458 rows, five
shuffled folds, outlier rule, and log target as the existing models, but directly
from the 79 raw predictors with no task-specific tuning. The four-view CPU run
scored `0.107133`, only `0.000070` (0.065%) below the nested stack. That tiny
margin is not a convincing standalone win: an IID row bootstrap puts the 95%
interval for TabFM-minus-stack RMSE at `[-0.00249, 0.00232]` and estimates only a
52.5% probability that TabFM is better.

The useful signal is error diversity. Their OOF residual correlation is 0.932,
and a fixed 50/50 diagnostic blend scores `0.105342`, a 1.74% reduction from the
selected stack. This blend was examined after seeing these OOF results, so it is
an exploratory lead—not a new selection-safe headline. It should be confirmed
on new fold partitions or by adding TabFM inside the nested cross-fitting loop.
The official 32-view setting was also checked on fold 1 (`0.106696`) but required
24 minutes for that fold on this 16 GB M3 Air, so the complete matched run uses
four views and labels that compute tradeoff explicitly.

See the [benchmark code](scripts/benchmark_tabfm.py),
[exact metrics](outputs/tabfm_benchmark.json), and
[target-free OOF predictions](outputs/tabfm_oof_predictions.csv). TabFM's source
is Apache-2.0, but its pretrained weights have a separate non-commercial,
non-production license; the checkpoint is therefore kept under ignored local
artifacts and is not part of this repository's MIT-licensed deliverables.

## Architecture

```mermaid
flowchart TD
    A[Train and test CSVs] --> B[Schema validation]
    B --> C[Target-independent feature engineering]
    C --> D[Five outer folds]
    D --> E1[XGBoost OOF predictions]
    D --> E2[ElasticNet OOF predictions]
    D --> E3[Kernel Ridge OOF predictions]
    D --> E4[Huber boosting OOF predictions]
    E1 --> F[Inner three-fold weight fitting]
    E2 --> F
    E3 --> F
    E4 --> F
    F --> G[Untouched outer-fold evaluation]
    G --> H[Refit base models on all training rows]
    H --> I[Constrained log-space ensemble]
    I --> J[Validated submission.csv]
```

Every preprocessing estimator is fitted only on its current training
partition. Every training-row model-output feature is generated out of fold.
For each outer validation fold, second-level weights are learned from new inner
OOF predictions rather than from the outer hidden prices.

## Modeling decisions

### Metric-aligned target

The competition measures RMSE between logarithmic prices. The code learns
`log1p(SalePrice)`, validates and blends in that same space, and calls `expm1`
only when producing dollar-valued submissions. This treats proportional price
errors more consistently across inexpensive and expensive houses.

### Feature engineering

The deterministic feature layer expands 79 raw predictors to 135 columns before
encoding. It adds total square footage, total finished area, weighted bathrooms,
porch area, age-at-sale measures, amenity flags, quality/area interactions,
ordered copies of quality labels, cyclical month values, and fixed `log1p`
views of skewed quantities. `Id` is never used as a predictor.

### XGBoost search and early stopping

Fifty Optuna trials search learning rate, depth, child weight, row and column
sampling, split and leaf regularization, and histogram resolution. Each model
may build at most 5,000 trees, but a fold stops after 120 rounds without
improvement. The winning folds stopped between 1,150 and 2,621 trees; the final
five-seed ensemble uses 1,317 trees per all-data model.

### Diverse base learners

ElasticNet captures many small additive effects, Kernel Ridge supplies smooth
second-order relationships, and Huber gradient boosting supplies robust tree
corrections. A weaker standalone model can still improve an ensemble when its
errors differ from the others. The constrained optimizer assigns zero weight
when a candidate adds no independent value.

## Validation boundaries

The level-two comparison is nested, but the complete experiment is not claimed
to be a perfectly unbiased nested estimate to six decimal places:

- XGBoost and ElasticNet settings were selected using the baseline five-fold
  partition, so the winning values may contain some model-selection optimism.
- XGBoost uses each fold's labels for early stopping. Those labels do not enter
  gradient fitting, but they influence the selected tree count.
- The two target-visible outliers are removed by a predeclared EDA rule:
  `GrLivArea > 4000 and SalePrice < 300000`.

A maximally sealed estimate would repeat the complete hyperparameter search and
tree-count selection inside every outer training partition. That is substantially
more expensive. This project reports the practical model-selection estimate,
additional partition checks, and these limitations rather than overstating
precision.

## Reproduce the project

Python 3.11 or newer is required. Clone the repository, then create an isolated
environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/pytest
```

Accept the Kaggle competition rules and place `train.csv`, `test.csv`, and
`sample_submission.csv` under `data/`; [`data/README.md`](data/README.md) contains
the Kaggle CLI command. Competition data, credentials, the virtual environment,
fitted models, and the Optuna database are deliberately excluded from Git.

Run the search and stability checks:

```bash
.venv/bin/house-prices-train --trials 50 --folds 5 --seed 42
.venv/bin/house-prices-stability --seeds 137 2026
```

The study is resumable: another `--trials 50` adds 50 trials. Use `--trials 0`
to regenerate downstream files from an existing local study without adding
trials. `requirements-lock.txt` records the exact environment used for the saved
experiment; `pyproject.toml` defines supported installation ranges.

Run the optional TabFM comparison in an isolated environment because its large
PyTorch dependency stack and pretrained-weight license differ from the main
project:

```bash
python3 -m venv artifacts/tabfm/.venv
artifacts/tabfm/.venv/bin/python -m pip install -r requirements-tabfm.txt
artifacts/tabfm/.venv/bin/python scripts/benchmark_tabfm.py \
  --device cpu --dtype float32 --n-estimators 4 --batch-size 1
```

The official checkpoint downloads from Hugging Face when no ignored local copy
is available. Expect roughly 6.6 GB of weights. Apple MPS produced degenerate
constant predictions in both tested dtypes, so the script defaults to the
verified CPU/float32 path and rejects constant predictions.

## Repository guide

```text
src/house_prices/
├── cli.py            end-to-end training and output orchestration
├── features.py       deterministic domain feature engineering
├── modeling.py       preprocessing, Optuna, XGBoost, and validation
├── stacking.py       ElasticNet and two-model cross-fitted blend
├── superlearner.py   additional models and nested constrained stacking
└── stability.py      alternative fold-partition checks

tests/                focused behavior and public-artifact regression tests
outputs/              metrics, trial summaries, reports, and submissions
data/README.md        data acquisition and provenance
```

Important outputs:

- [`outputs/metrics.json`](outputs/metrics.json): exact parameters, scores,
  weights, seeds, versions, row counts, and prediction range.
- [`outputs/optuna_trials.csv`](outputs/optuna_trials.csv): complete trial history.
- [`outputs/oof_predictions.csv`](outputs/oof_predictions.csv): target-free OOF
  prediction columns for residual comparison without republishing labels.
- [`outputs/stability.json`](outputs/stability.json): alternative fold partitions.
- [`outputs/tabfm_benchmark.json`](outputs/tabfm_benchmark.json): matched TabFM
  fold scores, runtime, versions, uncertainty, and blend diagnostics.
- [`outputs/tabfm_oof_predictions.csv`](outputs/tabfm_oof_predictions.csv):
  target-free TabFM OOF predictions for paired residual analysis.
- [`outputs/submission_xgboost.csv`](outputs/submission_xgboost.csv): pure XGBoost.
- [`outputs/submission_blend.csv`](outputs/submission_blend.csv): two-model stack.
- [`outputs/submission.csv`](outputs/submission.csv): selected four-candidate stack.

## Evaluation integrity

This long-running practice competition has publicly circulated test labels, so
copied-label submissions can obtain `0.00000`. A legitimate model cannot beat a
file containing the answers. This project uses no leaked test targets and treats
OOF validation—not leaderboard probing—as its primary evidence. The leaderboard
is useful only as a secondary compatibility check for the generated submission.

## License and data provenance

The project code is available under the [MIT License](LICENSE). The competition
page also identifies its dataset license as MIT; the input files remain at their
original [Kaggle source](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)
and are not duplicated here. Citation metadata is provided in
[`CITATION.cff`](CITATION.cff).
