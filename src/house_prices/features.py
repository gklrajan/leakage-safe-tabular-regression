"""Domain-informed, target-independent feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

ORDINAL_MAPPINGS: dict[str, dict[str, int]] = {
    "ExterQual": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "ExterCond": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "BsmtQual": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "BsmtCond": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "HeatingQC": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "KitchenQual": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "FireplaceQu": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "GarageQual": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "GarageCond": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "PoolQC": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "BsmtExposure": {"No": 1, "Mn": 2, "Av": 3, "Gd": 4},
    "BsmtFinType1": {"Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "BsmtFinType2": {"Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "GarageFinish": {"Unf": 1, "RFn": 2, "Fin": 3},
    "Functional": {
        "Sal": 0,
        "Sev": 1,
        "Maj2": 2,
        "Maj1": 3,
        "Mod": 4,
        "Min2": 5,
        "Min1": 6,
        "Typ": 7,
    },
    "PavedDrive": {"N": 0, "P": 1, "Y": 2},
    "LotShape": {"IR3": 0, "IR2": 1, "IR1": 2, "Reg": 3},
    "LandSlope": {"Sev": 0, "Mod": 1, "Gtl": 2},
}


# Fixed rather than data-selected: choosing columns from all rows would make
# the transform subtly dependent on the validation distribution.
LOG1P_COLUMNS = (
    "LotFrontage",
    "LotArea",
    "MasVnrArea",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "1stFlrSF",
    "2ndFlrSF",
    "LowQualFinSF",
    "GrLivArea",
    "GarageArea",
    "WoodDeckSF",
    "OpenPorchSF",
    "EnclosedPorch",
    "3SsnPorch",
    "ScreenPorch",
    "PoolArea",
    "MiscVal",
)


def _sum_existing(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Sum available numeric columns while treating structural absence as zero."""
    present = [column for column in columns if column in frame]
    if not present:
        return pd.Series(0.0, index=frame.index)
    return frame[present].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(0.0, index=frame.index)
    return pd.to_numeric(frame[column], errors="coerce").fillna(0)


def engineer_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Create robust house-level aggregates without consulting ``SalePrice``.

    The additions encode relationships that shallow trees otherwise need many
    splits to discover. All operations are deterministic and apply identically
    to train and test data.
    """
    frame = raw.copy()
    frame = frame.drop(columns=["SalePrice"], errors="ignore")

    frame["TotalSF"] = _sum_existing(frame, ["TotalBsmtSF", "1stFlrSF", "2ndFlrSF"])
    frame["TotalBathrooms"] = (
        _numeric(frame, "FullBath")
        + 0.5 * _numeric(frame, "HalfBath")
        + _numeric(frame, "BsmtFullBath")
        + 0.5 * _numeric(frame, "BsmtHalfBath")
    )
    frame["TotalPorchSF"] = _sum_existing(
        frame,
        ["OpenPorchSF", "3SsnPorch", "EnclosedPorch", "ScreenPorch", "WoodDeckSF"],
    )
    frame["TotalFinishedSF"] = _sum_existing(
        frame, ["GrLivArea", "BsmtFinSF1", "BsmtFinSF2", "GarageArea", "WoodDeckSF"]
    )

    year_sold = _numeric(frame, "YrSold")
    year_built = _numeric(frame, "YearBuilt")
    year_remodeled = _numeric(frame, "YearRemodAdd")
    garage_year = (
        pd.to_numeric(frame["GarageYrBlt"], errors="coerce")
        if "GarageYrBlt" in frame
        else pd.Series(np.nan, index=frame.index)
    )
    frame["HouseAgeAtSale"] = (year_sold - year_built).clip(lower=0)
    frame["YearsSinceRemodel"] = (year_sold - year_remodeled).clip(lower=0)
    # Preserve NaN when GarageYrBlt is missing so fold-contained imputation
    # handles garage-less houses instead of creating ~2000-year ages.
    frame["GarageAgeAtSale"] = (year_sold - garage_year).clip(lower=0)
    frame["IsRemodeled"] = (year_remodeled != year_built).astype(np.int8)

    frame["HasBasement"] = (_numeric(frame, "TotalBsmtSF") > 0).astype(np.int8)
    frame["HasGarage"] = (_numeric(frame, "GarageArea") > 0).astype(np.int8)
    frame["HasFireplace"] = (_numeric(frame, "Fireplaces") > 0).astype(np.int8)
    frame["HasPool"] = (_numeric(frame, "PoolArea") > 0).astype(np.int8)
    frame["HasSecondFloor"] = (_numeric(frame, "2ndFlrSF") > 0).astype(np.int8)
    frame["HasMasVnr"] = (_numeric(frame, "MasVnrArea") > 0).astype(np.int8)

    quality = _numeric(frame, "OverallQual")
    frame["OverallQual_GrLivArea"] = quality * _numeric(frame, "GrLivArea")
    frame["OverallQual_TotalSF"] = quality * frame["TotalSF"]
    frame["GarageScore"] = _numeric(frame, "GarageCars") * _numeric(frame, "GarageArea")

    month = _numeric(frame, "MoSold")
    frame["MoSoldSin"] = np.sin(2 * np.pi * month / 12)
    frame["MoSoldCos"] = np.cos(2 * np.pi * month / 12)

    # Preserve one-hot versions while also exposing the domain ordering. This
    # is useful to both shallow trees and the sparse linear diversity model.
    for column, mapping in ORDINAL_MAPPINGS.items():
        if column in frame:
            frame[f"{column}_Ordinal"] = frame[column].map(mapping).fillna(0).astype(np.int8)

    # Linear models benefit greatly from straightening long right tails; trees
    # can simply ignore these duplicate views when they are not useful.
    for column in LOG1P_COLUMNS:
        if column in frame:
            values = pd.to_numeric(frame[column], errors="coerce").clip(lower=0)
            frame[f"Log1p_{column}"] = np.log1p(values)

    # These integer codes are labels, not continuous quantities. One-hot
    # encoding prevents the model from inventing an ordinal relationship.
    for column in ("MSSubClass", "MoSold"):
        if column in frame:
            frame[column] = frame[column].astype("Int64").astype("string")

    return frame
