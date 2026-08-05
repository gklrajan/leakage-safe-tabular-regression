"""A low-variance, leakage-aware linear/XGBoost level-one ensemble."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import ElasticNet

from .modeling import make_preprocessor, rmse


@dataclass
class LinearFold:
    X_train: sparse.spmatrix | np.ndarray
    X_valid: sparse.spmatrix | np.ndarray
    y_train: np.ndarray
    y_valid: np.ndarray
    valid_idx: np.ndarray


def _linear_candidates() -> list[dict[str, float]]:
    # Small, intentional grid: linear regularization has a smooth response and
    # does not need a large stochastic search on this tiny dataset.
    return [
        {"alpha": alpha, "l1_ratio": l1_ratio}
        for alpha in (0.0002, 0.0004, 0.0006, 0.0009, 0.0013)
        for l1_ratio in (0.70, 0.90, 1.0)
    ]


def make_elastic_net(params: dict[str, float], seed: int) -> ElasticNet:
    return ElasticNet(
        **params,
        fit_intercept=True,
        max_iter=100_000,
        tol=1e-5,
        selection="cyclic",
        random_state=seed,
    )


def tune_linear_diversity_model(
    features: pd.DataFrame,
    target_log: np.ndarray,
    fold_indices: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> tuple[np.ndarray, dict[str, float], list[dict[str, Any]]]:
    """Tune ElasticNet and return genuine out-of-fold predictions."""
    prepared: list[LinearFold] = []
    for train_idx, valid_idx in fold_indices:
        preprocessor = make_preprocessor(features.iloc[train_idx], scale_numeric=True)
        X_train = preprocessor.fit_transform(features.iloc[train_idx])
        X_valid = preprocessor.transform(features.iloc[valid_idx])
        prepared.append(
            LinearFold(X_train, X_valid, target_log[train_idx], target_log[valid_idx], valid_idx)
        )

    results: list[dict[str, Any]] = []
    best_params: dict[str, float] | None = None
    best_mean = float("inf")
    for candidate_number, params in enumerate(_linear_candidates()):
        fold_scores: list[float] = []
        for fold_number, fold in enumerate(prepared):
            model = make_elastic_net(params, seed + candidate_number * 100 + fold_number)
            model.fit(fold.X_train, fold.y_train)
            fold_scores.append(rmse(fold.y_valid, model.predict(fold.X_valid)))
        mean_score = float(np.mean(fold_scores))
        results.append({**params, "mean_log_rmse": mean_score, "fold_scores": fold_scores})
        if mean_score < best_mean:
            best_mean = mean_score
            best_params = params

    assert best_params is not None
    oof = np.empty(len(features), dtype=float)
    for fold_number, fold in enumerate(prepared):
        model = make_elastic_net(best_params, seed + 10_000 + fold_number)
        model.fit(fold.X_train, fold.y_train)
        oof[fold.valid_idx] = model.predict(fold.X_valid)
    return oof, best_params, results


def train_linear_full(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    target_log: np.ndarray,
    best_params: dict[str, float],
    seed: int,
    artifact_dir: Path,
) -> np.ndarray:
    preprocessor = make_preprocessor(train_features, scale_numeric=True)
    X_train = preprocessor.fit_transform(train_features)
    X_test = preprocessor.transform(test_features)
    model = make_elastic_net(best_params, seed + 20_000)
    model.fit(X_train, target_log)
    joblib.dump(preprocessor, artifact_dir / "linear_preprocessor.joblib")
    joblib.dump(model, artifact_dir / "elastic_net.joblib")
    return model.predict(X_test)


def optimal_xgb_weight(
    y: np.ndarray, xgb_prediction: np.ndarray, linear_prediction: np.ndarray
) -> float:
    """Closed-form least-squares weight, constrained to a convex blend."""
    difference = xgb_prediction - linear_prediction
    denominator = float(np.dot(difference, difference))
    if denominator == 0:
        return 0.5
    weight = float(np.dot(y - linear_prediction, difference) / denominator)
    return float(np.clip(weight, 0.0, 1.0))


def cross_fitted_blend(
    target_log: np.ndarray,
    xgb_oof: np.ndarray,
    linear_oof: np.ndarray,
    fold_indices: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, float, list[float]]:
    """Select each fold's blend weight using only the other folds' labels."""
    prediction = np.empty_like(target_log)
    weights: list[float] = []
    all_indices = np.arange(len(target_log))
    for _, valid_idx in fold_indices:
        fit_idx = np.setdiff1d(all_indices, valid_idx, assume_unique=True)
        weight = optimal_xgb_weight(target_log[fit_idx], xgb_oof[fit_idx], linear_oof[fit_idx])
        prediction[valid_idx] = weight * xgb_oof[valid_idx] + (1.0 - weight) * linear_oof[valid_idx]
        weights.append(weight)
    final_weight = optimal_xgb_weight(target_log, xgb_oof, linear_oof)
    return prediction, final_weight, weights
