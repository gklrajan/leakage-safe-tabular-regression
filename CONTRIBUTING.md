# Contributing

Small, evidence-backed improvements are welcome. Please keep competition data,
credentials, fitted artifacts, and target-bearing row-level outputs out of Git.

## Development setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/pytest
```

## Modeling changes

For changes that claim better predictive performance:

1. Generate every training-row model-output feature out of fold.
2. Fit preprocessing only on the corresponding training partition.
3. Compare against the existing split and at least one additional fold seed.
4. Record both improvements and regressions in the experiment report.
5. Do not use leaked House Prices test targets.

Generated submissions may be committed, but original competition data and OOF
artifacts containing actual training targets must remain local.
