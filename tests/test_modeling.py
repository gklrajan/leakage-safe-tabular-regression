import numpy as np
import pandas as pd
import pytest

from house_prices.modeling import median_baseline_oof, remove_known_outliers, validate_submission


def test_median_baseline_uses_only_each_training_partition() -> None:
    target = np.array([1.0, 2.0, 10.0, 20.0])
    folds = [
        (np.array([2, 3]), np.array([0, 1])),
        (np.array([0, 1]), np.array([2, 3])),
    ]
    prediction = median_baseline_oof(target, folds)
    assert np.array_equal(prediction, np.array([15.0, 15.0, 1.5, 1.5]))


def test_remove_only_large_low_price_outlier() -> None:
    train = pd.DataFrame(
        {
            "Id": [1, 2, 3],
            "GrLivArea": [4100, 4100, 2000],
            "SalePrice": [200_000, 500_000, 150_000],
        }
    )
    filtered, ids = remove_known_outliers(train)
    assert ids == [1]
    assert filtered["Id"].tolist() == [2, 3]


def test_submission_validation() -> None:
    sample = pd.DataFrame({"Id": [10, 11], "SalePrice": [0.0, 0.0]})
    valid = pd.DataFrame({"Id": [10, 11], "SalePrice": [100_000.0, 120_000.0]})
    validate_submission(valid, sample)

    invalid = valid.copy()
    invalid.loc[1, "SalePrice"] = np.nan
    with pytest.raises(ValueError, match="finite and positive"):
        validate_submission(invalid, sample)
