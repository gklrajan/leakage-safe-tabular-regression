"""Command-line entry point for tuning and creating a Kaggle submission."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import sklearn
import xgboost

from .features import engineer_features
from .modeling import (
    ID_COLUMN,
    TARGET,
    cross_validate_best,
    json_ready,
    load_competition_data,
    median_baseline_oof,
    prepare_folds,
    remove_known_outliers,
    rmse,
    train_full_ensemble,
    tune_xgboost,
    validate_submission,
)
from .stacking import (
    cross_fitted_blend,
    train_linear_full,
    tune_linear_diversity_model,
)
from .superlearner import (
    MODEL_NAMES,
    cross_validate_extra_models,
    nested_stack_validation,
    simplex_weights,
    train_extra_models_full,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a leakage-aware nested ensemble with a tuned XGBoost base model "
            "and create validated House Prices submissions."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--trials",
        type=int,
        default=50,
        help="New Optuna trials to run; use 0 to reuse an existing completed study",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--study-name", default="house-prices-xgboost-v1")
    parser.add_argument(
        "--keep-outliers",
        action="store_true",
        help="Keep the two extreme GrLivArea/low-price training observations",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.trials < 0:
        raise ValueError("--trials cannot be negative")
    if args.folds < 3:
        raise ValueError("--folds must be at least 3")

    np.random.seed(args.seed)
    optuna.logging.set_verbosity(optuna.logging.INFO)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.artifact_dir.mkdir(parents=True, exist_ok=True)

    print("[1/9] Loading and validating Kaggle data", flush=True)
    train, test, sample = load_competition_data(args.data_dir)
    original_train_rows = len(train)
    removed_ids: list[int] = []
    if not args.keep_outliers:
        train, removed_ids = remove_known_outliers(train)
    print(
        f"      train={len(train):,}, test={len(test):,}, removed_outlier_ids={removed_ids}",
        flush=True,
    )

    print("[2/9] Engineering target-independent features", flush=True)
    train_features = engineer_features(train.drop(columns=[TARGET, ID_COLUMN]))
    test_features = engineer_features(test.drop(columns=[ID_COLUMN]))
    target_log = np.log1p(train[TARGET].to_numpy(dtype=float))
    print(f"      raw_features=79, engineered_features={train_features.shape[1]}", flush=True)

    print(f"[3/9] Preparing {args.folds} fold-contained preprocessing splits", flush=True)
    fold_data, fold_indices = prepare_folds(train_features, target_log, args.folds, args.seed)
    baseline_oof = median_baseline_oof(target_log, fold_indices)
    baseline_oof_score = rmse(target_log, baseline_oof)

    print(f"[4/9] Running {args.trials} Optuna trials (TPE + early stopping)", flush=True)
    study_path = args.artifact_dir / "optuna.db"
    study = tune_xgboost(
        fold_data=fold_data,
        trials=args.trials,
        seed=args.seed,
        threads=args.threads,
        storage_path=study_path,
        study_name=args.study_name,
    )
    print(f"      best_mean_log_RMSE={study.best_value:.6f}", flush=True)
    print(f"      best_params={study.best_params}", flush=True)

    print("[5/9] Rechecking the XGBoost winner and fitting its seed ensemble", flush=True)
    xgb_oof, xgb_fold_scores, best_rounds = cross_validate_best(
        fold_data=fold_data,
        fold_indices=fold_indices,
        best_params=study.best_params,
        row_count=len(train),
        seed=args.seed,
        threads=args.threads,
    )
    xgb_oof_score = rmse(target_log, xgb_oof)
    xgb_test_log, final_rounds = train_full_ensemble(
        train_features=train_features,
        test_features=test_features,
        target_log=target_log,
        best_params=study.best_params,
        best_rounds=best_rounds,
        seed=args.seed,
        threads=args.threads,
        artifact_dir=args.artifact_dir,
    )

    print("[6/9] Cross-fitting the linear diversity model", flush=True)
    linear_oof, linear_params, linear_results = tune_linear_diversity_model(
        features=train_features,
        target_log=target_log,
        fold_indices=fold_indices,
        seed=args.seed,
    )
    linear_oof_score = rmse(target_log, linear_oof)
    linear_test_log = train_linear_full(
        train_features=train_features,
        test_features=test_features,
        target_log=target_log,
        best_params=linear_params,
        seed=args.seed,
        artifact_dir=args.artifact_dir,
    )
    blend_oof, final_xgb_weight, crossfit_weights = cross_fitted_blend(
        target_log=target_log,
        xgb_oof=xgb_oof,
        linear_oof=linear_oof,
        fold_indices=fold_indices,
    )
    blend_oof_score = rmse(target_log, blend_oof)
    blend_test_log = final_xgb_weight * xgb_test_log + (1.0 - final_xgb_weight) * linear_test_log

    print("[7/9] Cross-fitting Kernel Ridge and robust gradient boosting", flush=True)
    extra_oof, extra_fold_scores = cross_validate_extra_models(
        features=train_features,
        target_log=target_log,
        fold_indices=fold_indices,
        seed=args.seed,
    )
    extra_test_log = train_extra_models_full(
        train_features=train_features,
        test_features=test_features,
        target_log=target_log,
        seed=args.seed,
        artifact_dir=args.artifact_dir,
    )
    outer_predictions = np.column_stack([xgb_oof, linear_oof, extra_oof])
    test_predictions = np.column_stack([xgb_test_log, linear_test_log, extra_test_log])

    print("[8/9] Learning second-level weights with nested validation", flush=True)
    nested_two_oof, nested_super_oof, nested_two_weights, nested_super_weights = (
        nested_stack_validation(
            features=train_features,
            target_log=target_log,
            fold_indices=fold_indices,
            outer_predictions=outer_predictions,
            xgb_params=study.best_params,
            linear_params=linear_params,
            seed=args.seed,
            threads=args.threads,
        )
    )
    nested_two_score = rmse(target_log, nested_two_oof)
    nested_super_score = rmse(target_log, nested_super_oof)
    final_super_weights = simplex_weights(target_log, outer_predictions)
    super_test_log = test_predictions @ final_super_weights

    def make_submission(prediction_log: np.ndarray) -> pd.DataFrame:
        result = pd.DataFrame(
            {ID_COLUMN: test[ID_COLUMN].to_numpy(), TARGET: np.expm1(prediction_log)}
        )
        validate_submission(result, sample)
        return result

    xgb_submission = make_submission(xgb_test_log)
    blend_submission = make_submission(blend_test_log)
    super_submission = make_submission(super_test_log)
    xgb_submission.to_csv(args.output_dir / "submission_xgboost.csv", index=False)
    blend_submission.to_csv(args.output_dir / "submission_blend.csv", index=False)
    super_submission.to_csv(args.output_dir / "submission_superlearner.csv", index=False)

    # Stacks are compared with nested CV, where the level-two weights are
    # learned entirely inside each outer training partition.
    candidates = {
        "xgboost": (xgb_oof_score, xgb_submission),
        "blend": (nested_two_score, blend_submission),
        "superlearner": (nested_super_score, super_submission),
    }
    selected_name, (selected_score, submission) = min(
        candidates.items(), key=lambda item: item[1][0]
    )
    submission_path = args.output_dir / "submission.csv"
    submission.to_csv(submission_path, index=False)

    trials_frame = study.trials_dataframe()
    trials_frame.to_csv(args.output_dir / "optuna_trials.csv", index=False)
    pd.DataFrame(linear_results).to_csv(args.output_dir / "linear_search.csv", index=False)
    fold_number_by_row = np.empty(len(train), dtype=int)
    for fold_number, (_, valid_idx) in enumerate(fold_indices, start=1):
        fold_number_by_row[valid_idx] = fold_number
    pd.DataFrame(
        {
            ID_COLUMN: train[ID_COLUMN].to_numpy(),
            "Fold": fold_number_by_row,
            "XGBoostOOFLogPrediction": xgb_oof,
            "ElasticNetOOFLogPrediction": linear_oof,
            "BlendOOFLogPrediction": blend_oof,
            "NestedBlendOOFLogPrediction": nested_two_oof,
            "KernelRidgeOOFLogPrediction": extra_oof[:, 0],
            "HuberBoostOOFLogPrediction": extra_oof[:, 1],
            "NestedSuperlearnerOOFLogPrediction": nested_super_oof,
        }
    ).to_csv(args.output_dir / "oof_predictions.csv", index=False)
    metrics = {
        "metric": "RMSE(log1p(SalePrice))",
        "selected_submission": selected_name,
        "selected_cv_oof_rmse": selected_score,
        "baseline": {
            "name": "training-fold median log-price",
            "cv_oof_rmse": baseline_oof_score,
        },
        "xgboost": {
            "cv_oof_rmse": xgb_oof_score,
            "cv_fold_rmse": xgb_fold_scores,
            "cv_mean_fold_rmse": float(np.mean(xgb_fold_scores)),
            "cv_std_fold_rmse": float(np.std(xgb_fold_scores)),
            "cv_best_rounds": best_rounds,
            "final_n_estimators": final_rounds,
            "best_study_value": study.best_value,
            "best_trial_number": study.best_trial.number,
            "best_params": study.best_params,
        },
        "elastic_net": {
            "cv_oof_rmse": linear_oof_score,
            "best_params": linear_params,
        },
        "blend": {
            "cv_nested_oof_rmse": nested_two_score,
            "cv_simple_weight_crossfit_oof_rmse": blend_oof_score,
            "final_xgboost_weight": final_xgb_weight,
            "final_elastic_net_weight": 1.0 - final_xgb_weight,
            "cross_fitted_xgboost_weights": crossfit_weights,
            "nested_fold_weights": nested_two_weights,
        },
        "superlearner": {
            "model_names": MODEL_NAMES,
            "cv_nested_oof_rmse": nested_super_score,
            "kernel_ridge_oof_rmse": rmse(target_log, extra_oof[:, 0]),
            "huber_gradient_boosting_oof_rmse": rmse(target_log, extra_oof[:, 1]),
            "extra_model_fold_scores": extra_fold_scores,
            "final_weights": final_super_weights.tolist(),
            "nested_fold_weights": nested_super_weights,
        },
        "new_trials_requested": args.trials,
        "total_study_trials": len(study.trials),
        "folds": args.folds,
        "seed": args.seed,
        "threads": args.threads,
        "original_train_rows": original_train_rows,
        "training_rows_used": len(train),
        "removed_outlier_ids": removed_ids,
        "engineered_feature_count_before_encoding": train_features.shape[1],
        "submission_rows": len(submission),
        "submission_price_min": float(submission[TARGET].min()),
        "submission_price_max": float(submission[TARGET].max()),
        "submission_price_mean": float(submission[TARGET].mean()),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "optuna": optuna.__version__,
        },
        "command": shlex.join(
            [
                "house-prices-train",
                "--trials",
                str(args.trials),
                "--folds",
                str(args.folds),
                "--seed",
                str(args.seed),
                "--study-name",
                args.study_name,
            ]
        ),
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(json_ready(metrics), indent=2) + "\n", encoding="utf-8"
    )

    print("[9/9] All submissions validated and written", flush=True)
    print(f"      Median baseline OOF:     {baseline_oof_score:.6f}", flush=True)
    print(f"      XGBoost OOF log-RMSE:    {xgb_oof_score:.6f}", flush=True)
    print(f"      ElasticNet OOF log-RMSE: {linear_oof_score:.6f}", flush=True)
    print(f"      Nested 2-model blend:    {nested_two_score:.6f}", flush=True)
    print(f"      Kernel Ridge OOF:        {rmse(target_log, extra_oof[:, 0]):.6f}", flush=True)
    print(f"      Huber Boost OOF:         {rmse(target_log, extra_oof[:, 1]):.6f}", flush=True)
    print(f"      Nested 4-model stack:    {nested_super_score:.6f}", flush=True)
    print(
        f"      Recommended: {submission_path} ({selected_name}, {len(submission):,} rows)",
        flush=True,
    )
    print(f"      Metrics: {args.output_dir / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
