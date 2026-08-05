"""Check whether the selected model remains strong under new CV partitions."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .features import engineer_features
from .modeling import (
    ID_COLUMN,
    TARGET,
    cross_validate_best,
    json_ready,
    load_competition_data,
    prepare_folds,
    remove_known_outliers,
    rmse,
)
from .stacking import cross_fitted_blend, tune_linear_diversity_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Repeat CV with new fold seeds.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--metrics", type=Path, default=Path("outputs/metrics.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/stability.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[137, 2026])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--threads", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    recorded = json.loads(args.metrics.read_text(encoding="utf-8"))
    best_params = recorded["xgboost"]["best_params"]
    train, _, _ = load_competition_data(args.data_dir)
    train, removed_ids = remove_known_outliers(train)
    features = engineer_features(train.drop(columns=[TARGET, ID_COLUMN]))
    target_log = np.log1p(train[TARGET].to_numpy(dtype=float))

    results: list[dict[str, object]] = []
    for seed in args.seeds:
        print(f"Evaluating fold seed {seed}", flush=True)
        fold_data, fold_indices = prepare_folds(features, target_log, args.folds, seed)
        xgb_oof, fold_scores, best_rounds = cross_validate_best(
            fold_data=fold_data,
            fold_indices=fold_indices,
            best_params=best_params,
            row_count=len(train),
            seed=seed,
            threads=args.threads,
        )
        linear_oof, linear_params, _ = tune_linear_diversity_model(
            features=features,
            target_log=target_log,
            fold_indices=fold_indices,
            seed=seed,
        )
        blend_oof, final_xgb_weight, crossfit_weights = cross_fitted_blend(
            target_log, xgb_oof, linear_oof, fold_indices
        )
        result = {
            "seed": seed,
            "xgboost_oof_rmse": rmse(target_log, xgb_oof),
            "elastic_net_oof_rmse": rmse(target_log, linear_oof),
            "blend_cross_fitted_oof_rmse": rmse(target_log, blend_oof),
            "xgboost_fold_rmse": fold_scores,
            "xgboost_best_rounds": best_rounds,
            "elastic_net_params": linear_params,
            "final_xgboost_weight": final_xgb_weight,
            "cross_fitted_xgboost_weights": crossfit_weights,
        }
        results.append(result)
        print(
            f"  xgb={result['xgboost_oof_rmse']:.6f}, "
            f"linear={result['elastic_net_oof_rmse']:.6f}, "
            f"blend={result['blend_cross_fitted_oof_rmse']:.6f}",
            flush=True,
        )

    baseline = {
        "seed": recorded["seed"],
        "xgboost_oof_rmse": recorded["xgboost"]["cv_oof_rmse"],
        "elastic_net_oof_rmse": recorded["elastic_net"]["cv_oof_rmse"],
        "blend_cross_fitted_oof_rmse": recorded["blend"].get(
            "cv_simple_weight_crossfit_oof_rmse",
            recorded["blend"].get("cv_cross_fitted_oof_rmse"),
        ),
    }
    blend_scores = [baseline["blend_cross_fitted_oof_rmse"]] + [
        item["blend_cross_fitted_oof_rmse"] for item in results
    ]
    report = {
        "purpose": "Partition-stability check; parameters were selected on the baseline seed.",
        "removed_outlier_ids": removed_ids,
        "baseline": baseline,
        "additional_seeds": results,
        "blend_rmse_mean_across_recorded_seeds": float(np.mean(blend_scores)),
        "blend_rmse_std_across_recorded_seeds": float(np.std(blend_scores)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(json_ready(report), indent=2) + "\n", encoding="utf-8")
    pd.DataFrame([baseline, *results]).to_csv(args.output.with_suffix(".csv"), index=False)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
