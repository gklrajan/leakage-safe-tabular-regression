import numpy as np
import pandas as pd

from house_prices.features import engineer_features


def test_engineered_aggregates_and_flags() -> None:
    raw = pd.DataFrame(
        {
            "TotalBsmtSF": [100.0],
            "1stFlrSF": [700.0],
            "2ndFlrSF": [300.0],
            "FullBath": [2],
            "HalfBath": [1],
            "BsmtFullBath": [1],
            "BsmtHalfBath": [1],
            "YrSold": [2010],
            "YearBuilt": [2000],
            "YearRemodAdd": [2005],
            "GarageYrBlt": [2000],
            "GarageArea": [400],
            "GarageCars": [2],
            "OverallQual": [8],
            "GrLivArea": [1000],
            "MoSold": [3],
            "MSSubClass": [60],
            "KitchenQual": ["Gd"],
            "LotArea": [9999],
        }
    )
    result = engineer_features(raw)
    assert result.loc[0, "TotalSF"] == 1100
    assert result.loc[0, "TotalBathrooms"] == 4.0
    assert result.loc[0, "HouseAgeAtSale"] == 10
    assert result.loc[0, "YearsSinceRemodel"] == 5
    assert result.loc[0, "HasGarage"] == 1
    assert result.loc[0, "GarageScore"] == 800
    assert np.isclose(result.loc[0, "MoSoldSin"], 1.0)
    assert str(result["MSSubClass"].dtype) == "string"
    assert result.loc[0, "KitchenQual_Ordinal"] == 4
    assert np.isclose(result.loc[0, "Log1p_LotArea"], np.log1p(9999))


def test_feature_engineering_does_not_keep_target() -> None:
    raw = pd.DataFrame({"SalePrice": [100_000], "YrSold": [2010], "YearBuilt": [2000]})
    assert "SalePrice" not in engineer_features(raw)


def test_missing_garage_year_stays_nan_instead_of_two_thousand_years() -> None:
    raw = pd.DataFrame(
        {
            "YrSold": [2010, 2008],
            "YearBuilt": [2000, 1995],
            "YearRemodAdd": [2000, 1995],
            "GarageYrBlt": [2000.0, np.nan],
            "GarageArea": [400.0, 0.0],
        }
    )
    result = engineer_features(raw)
    assert result.loc[0, "GarageAgeAtSale"] == 10.0
    assert np.isnan(result.loc[1, "GarageAgeAtSale"])
