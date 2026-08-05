"""Nested stacking with diverse base regressors and constrained weights."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import sparse
from scipy.optimize import minimize
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import KFold

from .modeling import fixed_xgb_params, make_preprocessor
from .stacking import make_elastic_net

MODEL_NAMES = ["xgboost", "elastic_net", "kernel_ridge", "huber_gradient_boosting"]


def make_kernel_ridge() -> KernelRidge:
    # A smooth second-degree surface complements tree thresholds and sparse
    # additive coefficients without becoming a high-capacity meta-model.
    return KernelRidge(alpha=0.6, kernel="polynomial", degree=2, coef0=2.5)


def make_huber_boost(seed: int) -> GradientBoostingRegressor:
    return GradientBoostingRegressor(
        loss="huber",
        alpha=0.9,
        learning_rate=0.03,
        n_estimators=2_000,
        max_depth=4,
        min_samples_leaf=15,
        min_samples_split=10,
        max_features="sqrt",
        random_state=seed,
    )


def _dense(matrix: sparse.spmatrix | np.ndarray) -> np.ndarray:
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def simplex_weights(target: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    """Fit non-negative weights that add to one."""
    model_count = predictions.shape[1]
    initial = np.full(model_count, 1.0 / model_count)

    def objective(weights: np.ndarray) -> float:
        residual = target - predictions @ weights
        return float(np.mean(np.square(residual)))

    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * model_count,
        constraints=[{"type": "eq", "fun": lambda weights: float(np.sum(weights) - 1.0)}],
        options={"ftol": 1e-14, "maxiter": 1_000},
    )
    if not result.success:
        raise RuntimeError(f"Could not fit stacking weights: {result.message}")
    weights = np.clip(result.x, 0.0, 1.0)
    return weights / weights.sum()


def cross_validate_extra_models(
    features: pd.DataFrame,
    target_log: np.ndarray,
    fold_indices: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Create OOF predictions for Kernel Ridge and robust gradient boosting."""
    oof = np.empty((len(features), 2), dtype=float)
    scores: list[dict[str, float]] = []
    for fold_number, (train_idx, valid_idx) in enumerate(fold_indices):
        preprocessor = make_preprocessor(features.iloc[train_idx], scale_numeric=True)
        X_train = preprocessor.fit_transform(features.iloc[train_idx])
        X_valid = preprocessor.transform(features.iloc[valid_idx])

        kernel = make_kernel_ridge()
        kernel.fit(X_train, target_log[train_idx])
        kernel_prediction = kernel.predict(X_valid)

        boost = make_huber_boost(seed + fold_number)
        boost.fit(_dense(X_train), target_log[train_idx])
        boost_prediction = boost.predict(_dense(X_valid))

        oof[valid_idx, 0] = kernel_prediction
        oof[valid_idx, 1] = boost_prediction
        scores.append(
            {
                "kernel_ridge": float(
                    np.sqrt(np.mean(np.square(target_log[valid_idx] - kernel_prediction)))
                ),
                "huber_gradient_boosting": float(
                    np.sqrt(np.mean(np.square(target_log[valid_idx] - boost_prediction)))
                ),
            }
        )
    return oof, scores


def train_extra_models_full(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    target_log: np.ndarray,
    seed: int,
    artifact_dir: Path,
) -> np.ndarray:
    preprocessor = make_preprocessor(train_features, scale_numeric=True)
    X_train = preprocessor.fit_transform(train_features)
    X_test = preprocessor.transform(test_features)

    kernel = make_kernel_ridge()
    kernel.fit(X_train, target_log)
    boost = make_huber_boost(seed + 30_000)
    boost.fit(_dense(X_train), target_log)

    joblib.dump(preprocessor, artifact_dir / "superlearner_preprocessor.joblib")
    joblib.dump(kernel, artifact_dir / "kernel_ridge.joblib")
    joblib.dump(boost, artifact_dir / "huber_gradient_boosting.joblib")
    return np.column_stack([kernel.predict(X_test), boost.predict(_dense(X_test))])


def nested_stack_validation(
    features: pd.DataFrame,
    target_log: np.ndarray,
    fold_indices: list[tuple[np.ndarray, np.ndarray]],
    outer_predictions: np.ndarray,
    xgb_params: dict[str, Any],
    linear_params: dict[str, float],
    seed: int,
    threads: int,
    inner_folds: int = 3,
) -> tuple[np.ndarray, np.ndarray, list[list[float]], list[list[float]]]:
    """Score 2- and 4-model stacks with weights learned inside each outer fold."""
    two_model_prediction = np.empty(len(features), dtype=float)
    four_model_prediction = np.empty(len(features), dtype=float)
    two_weights_by_fold: list[list[float]] = []
    four_weights_by_fold: list[list[float]] = []

    for outer_fold, (outer_train_idx, outer_valid_idx) in enumerate(fold_indices):
        outer_train_features = features.iloc[outer_train_idx].reset_index(drop=True)
        outer_train_target = target_log[outer_train_idx]
        inner_oof = np.empty((len(outer_train_idx), 4), dtype=float)
        splitter = KFold(
            n_splits=inner_folds,
            shuffle=True,
            random_state=seed + 50_000 + outer_fold,
        )

        for inner_fold, (inner_train_idx, inner_valid_idx) in enumerate(
            splitter.split(outer_train_features)
        ):
            preprocessor = make_preprocessor(
                outer_train_features.iloc[inner_train_idx], scale_numeric=True
            )
            X_train = preprocessor.fit_transform(outer_train_features.iloc[inner_train_idx])
            X_valid = preprocessor.transform(outer_train_features.iloc[inner_valid_idx])
            y_train = outer_train_target[inner_train_idx]
            y_valid = outer_train_target[inner_valid_idx]

            fixed = fixed_xgb_params(seed + 60_000 + outer_fold * 10 + inner_fold, threads)
            model_xgb = xgb.XGBRegressor(**fixed, **xgb_params)
            model_xgb.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
            inner_oof[inner_valid_idx, 0] = model_xgb.predict(X_valid)

            model_linear = make_elastic_net(
                linear_params, seed + 70_000 + outer_fold * 10 + inner_fold
            )
            model_linear.fit(X_train, y_train)
            inner_oof[inner_valid_idx, 1] = model_linear.predict(X_valid)

            model_kernel = make_kernel_ridge()
            model_kernel.fit(X_train, y_train)
            inner_oof[inner_valid_idx, 2] = model_kernel.predict(X_valid)

            model_boost = make_huber_boost(seed + 80_000 + outer_fold * 10 + inner_fold)
            model_boost.fit(_dense(X_train), y_train)
            inner_oof[inner_valid_idx, 3] = model_boost.predict(_dense(X_valid))

        two_weights = simplex_weights(outer_train_target, inner_oof[:, :2])
        four_weights = simplex_weights(outer_train_target, inner_oof)
        two_model_prediction[outer_valid_idx] = outer_predictions[outer_valid_idx, :2] @ two_weights
        four_model_prediction[outer_valid_idx] = outer_predictions[outer_valid_idx] @ four_weights
        two_weights_by_fold.append(two_weights.tolist())
        four_weights_by_fold.append(four_weights.tolist())

    return (
        two_model_prediction,
        four_model_prediction,
        two_weights_by_fold,
        four_weights_by_fold,
    )
