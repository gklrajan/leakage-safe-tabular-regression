"""Leakage-safe preprocessing, XGBoost tuning, and submission generation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "SalePrice"
ID_COLUMN = "Id"


@dataclass
class FoldData:
    X_train: sparse.spmatrix | np.ndarray
    X_valid: sparse.spmatrix | np.ndarray
    y_train: np.ndarray
    y_valid: np.ndarray


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y_true - y_pred))))


def median_baseline_oof(
    target_log: np.ndarray,
    fold_indices: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Predict each validation fold with the corresponding training-fold median."""
    prediction = np.empty_like(target_log, dtype=float)
    for train_idx, valid_idx in fold_indices:
        prediction[valid_idx] = float(np.median(target_log[train_idx]))
    return prediction


def load_competition_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    required = ["train.csv", "test.csv", "sample_submission.csv"]
    missing = [name for name in required if not (data_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing competition files in {data_dir}: {', '.join(missing)}")

    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    sample = pd.read_csv(data_dir / "sample_submission.csv")

    if TARGET not in train or TARGET in test:
        raise ValueError("Expected SalePrice in train.csv and not in test.csv")
    expected_test_columns = train.columns.drop(TARGET).tolist()
    if test.columns.tolist() != expected_test_columns:
        raise ValueError("Train/test feature columns or their order do not match")
    if sample.columns.tolist() != [ID_COLUMN, TARGET]:
        raise ValueError("sample_submission.csv must have exactly Id,SalePrice columns")
    if len(test) != len(sample) or not np.array_equal(test[ID_COLUMN], sample[ID_COLUMN]):
        raise ValueError("Test and sample-submission Id rows do not match")
    return train, test, sample


def remove_known_outliers(train: pd.DataFrame) -> tuple[pd.DataFrame, list[int]]:
    """Remove two extreme low-price/very-large homes commonly visible in EDA."""
    mask = (train["GrLivArea"] > 4000) & (train[TARGET] < 300_000)
    removed_ids = train.loc[mask, ID_COLUMN].astype(int).tolist()
    return train.loc[~mask].reset_index(drop=True), removed_ids


def make_preprocessor(frame: pd.DataFrame, *, scale_numeric: bool = False) -> ColumnTransformer:
    categorical = frame.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    numerical = [column for column in frame.columns if column not in categorical]

    numeric_steps: list[tuple[str, Any]] = [
        ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))
    ]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    numeric_pipeline = Pipeline(numeric_steps)
    categorical_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            (
                "one_hot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numerical),
            ("categorical", categorical_pipeline, categorical),
        ],
        sparse_threshold=0.2,
    )


def prepare_folds(
    features: pd.DataFrame,
    target_log: np.ndarray,
    folds: int,
    seed: int,
) -> tuple[list[FoldData], list[tuple[np.ndarray, np.ndarray]]]:
    """Fit preprocessing inside each fold so validation rows never influence it."""
    splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
    fold_data: list[FoldData] = []
    indices: list[tuple[np.ndarray, np.ndarray]] = []
    for train_idx, valid_idx in splitter.split(features):
        preprocessor = make_preprocessor(features.iloc[train_idx])
        X_train = preprocessor.fit_transform(features.iloc[train_idx])
        X_valid = preprocessor.transform(features.iloc[valid_idx])
        fold_data.append(FoldData(X_train, X_valid, target_log[train_idx], target_log[valid_idx]))
        indices.append((train_idx, valid_idx))
    return fold_data, indices


def fixed_xgb_params(seed: int, threads: int) -> dict[str, Any]:
    return {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "n_estimators": 5000,
        "early_stopping_rounds": 120,
        "random_state": seed,
        "n_jobs": threads,
        "verbosity": 0,
    }


def suggested_xgb_params(trial: optuna.Trial) -> dict[str, Any]:
    """A deliberately regularized search space suitable for 1,458 rows."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.008, 0.08, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 6),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 30.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.60, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.45, 1.0),
        "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.55, 1.0),
        "gamma": trial.suggest_float("gamma", 1e-8, 0.5, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 3.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.3, 30.0, log=True),
        "max_bin": trial.suggest_categorical("max_bin", [128, 256, 512]),
    }


def tune_xgboost(
    fold_data: list[FoldData],
    trials: int,
    seed: int,
    threads: int,
    storage_path: Path,
    study_name: str,
) -> optuna.Study:
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{storage_path.resolve()}"
    sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=2)
    study = optuna.create_study(
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        storage=storage,
        study_name=study_name,
        load_if_exists=True,
    )

    def objective(trial: optuna.Trial) -> float:
        params = suggested_xgb_params(trial)
        scores: list[float] = []
        best_rounds: list[int] = []
        for fold_number, fold in enumerate(fold_data):
            model = xgb.XGBRegressor(
                **fixed_xgb_params(seed + fold_number, threads),
                **params,
            )
            model.fit(
                fold.X_train,
                fold.y_train,
                eval_set=[(fold.X_valid, fold.y_valid)],
                verbose=False,
            )
            prediction = model.predict(fold.X_valid)
            scores.append(rmse(fold.y_valid, prediction))
            best_rounds.append(int(model.best_iteration) + 1)
            trial.report(float(np.mean(scores)), step=fold_number)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("fold_scores", scores)
        trial.set_user_attr("best_rounds", best_rounds)
        return float(np.mean(scores))

    study.optimize(objective, n_trials=trials, gc_after_trial=True, show_progress_bar=False)
    return study


def cross_validate_best(
    fold_data: list[FoldData],
    fold_indices: list[tuple[np.ndarray, np.ndarray]],
    best_params: dict[str, Any],
    row_count: int,
    seed: int,
    threads: int,
) -> tuple[np.ndarray, list[float], list[int]]:
    oof = np.empty(row_count, dtype=float)
    scores: list[float] = []
    best_rounds: list[int] = []
    for fold_number, (fold, (_, valid_idx)) in enumerate(zip(fold_data, fold_indices, strict=True)):
        model = xgb.XGBRegressor(
            **fixed_xgb_params(seed + 10_000 + fold_number, threads),
            **best_params,
        )
        model.fit(
            fold.X_train,
            fold.y_train,
            eval_set=[(fold.X_valid, fold.y_valid)],
            verbose=False,
        )
        prediction = model.predict(fold.X_valid)
        oof[valid_idx] = prediction
        scores.append(rmse(fold.y_valid, prediction))
        best_rounds.append(int(model.best_iteration) + 1)
    return oof, scores, best_rounds


def train_full_ensemble(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    target_log: np.ndarray,
    best_params: dict[str, Any],
    best_rounds: list[int],
    seed: int,
    threads: int,
    artifact_dir: Path,
) -> tuple[np.ndarray, int]:
    """Average several XGBoost seeds in log space to reduce prediction variance."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    preprocessor = make_preprocessor(train_features)
    X_train = preprocessor.fit_transform(train_features)
    X_test = preprocessor.transform(test_features)
    joblib.dump(preprocessor, artifact_dir / "preprocessor.joblib")

    base_rounds = max(50, int(round(float(np.median(best_rounds)) * 1.03)))
    predictions: list[np.ndarray] = []
    for model_number in range(len(best_rounds)):
        params = fixed_xgb_params(seed + 20_000 + model_number, threads)
        params.pop("early_stopping_rounds")
        params["n_estimators"] = base_rounds
        model = xgb.XGBRegressor(**params, **best_params)
        model.fit(X_train, target_log, verbose=False)
        predictions.append(model.predict(X_test))
        model.save_model(artifact_dir / f"xgboost_{model_number + 1}.json")
    return np.mean(predictions, axis=0), base_rounds


def validate_submission(submission: pd.DataFrame, sample: pd.DataFrame) -> None:
    if submission.columns.tolist() != [ID_COLUMN, TARGET]:
        raise ValueError("Submission columns must be exactly Id,SalePrice")
    if len(submission) != len(sample):
        raise ValueError("Submission row count differs from sample_submission.csv")
    if not np.array_equal(submission[ID_COLUMN].to_numpy(), sample[ID_COLUMN].to_numpy()):
        raise ValueError("Submission Id order differs from sample_submission.csv")
    prices = submission[TARGET].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Every SalePrice prediction must be finite and positive")


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value
