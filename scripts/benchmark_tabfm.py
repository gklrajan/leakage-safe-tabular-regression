"""Benchmark Google's zero-shot TabFM regressor on the House Prices folds.

This script intentionally runs in a separate environment because TabFM brings
its own large backend dependency stack and non-commercial pretrained weights.
It uses raw competition features, the same two-row outlier rule, the same
five-fold split, and the same log-RMSE target as the main experiment.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

# Allow unsupported MPS operations to fall back to CPU instead of aborting the
# entire multi-fold benchmark. This must be set before importing torch.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HOME", str(Path("artifacts/tabfm/huggingface").resolve()))

import jaxtyping as jt
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold

# TabFM 1.0.1 has two PyTorch-only annotations that refer to jt.Array, which is
# absent unless JAX is installed. Supplying the annotation alias avoids pulling
# the complete JAX backend into this isolated PyTorch benchmark.
USED_JAXTYPING_COMPATIBILITY_ALIAS = not hasattr(jt, "Array")
if USED_JAXTYPING_COMPATIBILITY_ALIAS:
    jt.Array = np.ndarray

import tabfm  # noqa: E402
from tabfm import TabFMRegressor, tabfm_v1_0_0_pytorch  # noqa: E402
from tabfm.src import classifier_and_regressor as tabfm_estimator_impl  # noqa: E402

TABFM_SOURCE_COMMIT = "b15593e4c1111ddb5f4f30dd2957df2edbaa04ca"
TABFM_MODEL_ID = "google/tabfm-1.0.0-pytorch"
TABFM_CHECKPOINT_SHA256 = "bd5a615b0322a8f04a895038de6df6fbd71430eca750e1d792f31048654674a9"
TARGET = "SalePrice"
ID_COLUMN = "Id"
DEFAULT_LOCAL_CHECKPOINT = Path("artifacts/tabfm/checkpoint")

# The current PyTorch helper transfers a float64 NumPy target to the selected
# device before converting it to float32. Apple MPS rejects that intermediate
# float64 tensor. Coercing the NumPy input first is numerically equivalent to
# the helper's intended conversion and also works with an unmodified checkout.
_ORIGINAL_PREDICT_STEP_PYTORCH = tabfm_estimator_impl._predict_step_pytorch


def _predict_step_pytorch_float32_target(
    model: Any,
    X_batch: np.ndarray,
    y_batch: np.ndarray,
    train_size_val: int,
    ds_batch_val: np.ndarray | None,
    cat_mask_batch: np.ndarray | None,
) -> np.ndarray:
    return _ORIGINAL_PREDICT_STEP_PYTORCH(
        model,
        X_batch,
        np.asarray(y_batch, dtype=np.float32),
        train_size_val,
        ds_batch_val,
        cat_mask_batch,
    )


tabfm_estimator_impl._predict_step_pytorch = _predict_step_pytorch_float32_target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/tabfm_benchmark.json"))
    parser.add_argument(
        "--oof-output", type=Path, default=Path("outputs/tabfm_oof_predictions.csv")
    )
    parser.add_argument("--hf-home", type=Path, default=Path("artifacts/tabfm/huggingface"))
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        help=(
            "Local checkpoint root; otherwise use the ignored local cache if present, "
            "then Hugging Face"
        ),
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-num-rows", type=int)
    parser.add_argument("--max-outer-folds", type=int)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "bfloat16", "float32"), default="auto")
    return parser.parse_args()


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y_true - y_pred))))


def choose_device(requested: str) -> str:
    if requested == "auto":
        # TabFM's current PyTorch path produces degenerate constant predictions
        # on Apple MPS in both bfloat16 and float32. Prefer the verified CPU path.
        return "cpu"
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but torch.backends.mps.is_available() is false")
    return requested


def choose_dtype(requested: str, device: str) -> torch.dtype:
    if requested == "bfloat16":
        return torch.bfloat16
    if requested == "float32":
        return torch.float32
    return torch.bfloat16 if device == "mps" else torch.float32


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def paired_bootstrap_rmse_delta(
    y_true: np.ndarray,
    first_prediction: np.ndarray,
    second_prediction: np.ndarray,
    *,
    samples: int = 50_000,
    seed: int = 20_260_809,
) -> dict[str, float]:
    """Approximate uncertainty in first-minus-second RMSE by resampling rows."""
    first_residual = y_true - first_prediction
    second_residual = y_true - second_prediction
    rng = np.random.default_rng(seed)
    deltas: list[np.ndarray] = []
    chunk_size = 1_000
    for start in range(0, samples, chunk_size):
        indices = rng.integers(
            0,
            len(y_true),
            size=(min(chunk_size, samples - start), len(y_true)),
        )
        first_rmse = np.sqrt(np.mean(np.square(first_residual[indices]), axis=1))
        second_rmse = np.sqrt(np.mean(np.square(second_residual[indices]), axis=1))
        deltas.append(first_rmse - second_rmse)
    delta = np.concatenate(deltas)
    lower, upper = np.quantile(delta, [0.025, 0.975])
    return {
        "samples": samples,
        "seed": seed,
        "tabfm_minus_stack_95_percent_lower": float(lower),
        "tabfm_minus_stack_95_percent_upper": float(upper),
        "probability_tabfm_lower_rmse": float(np.mean(delta < 0)),
        "limitation": "IID row bootstrap; it does not repeat model fitting or fold selection",
    }


def write_progress(
    *,
    args: argparse.Namespace,
    ids: np.ndarray,
    fold_number_by_row: np.ndarray,
    oof: np.ndarray,
    report: dict[str, Any],
) -> None:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.oof_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(json_ready(report), indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(
        {
            ID_COLUMN: ids,
            "Fold": fold_number_by_row,
            "TabFMOOFLogPrediction": oof,
        }
    ).to_csv(args.oof_output, index=False)


def main() -> None:
    args = parse_args()
    if args.folds < 2:
        raise ValueError("--folds must be at least 2")
    if args.n_estimators < 1 or args.batch_size < 1:
        raise ValueError("--n-estimators and --batch-size must be positive")

    os.environ["HF_HOME"] = str(args.hf_home.resolve())
    args.hf_home.mkdir(parents=True, exist_ok=True)

    train_path = args.data_dir / "train.csv"
    if not train_path.is_file():
        raise FileNotFoundError(f"Missing {train_path}")
    train = pd.read_csv(train_path)
    expected = {ID_COLUMN, TARGET, "GrLivArea"}
    if not expected.issubset(train.columns):
        raise ValueError(f"train.csv is missing required columns: {sorted(expected - set(train))}")

    outlier_mask = (train["GrLivArea"] > 4000) & (train[TARGET] < 300_000)
    removed_ids = train.loc[outlier_mask, ID_COLUMN].astype(int).tolist()
    train = train.loc[~outlier_mask].reset_index(drop=True)
    features = train.drop(columns=[TARGET, ID_COLUMN])
    target_log = np.log1p(train[TARGET].to_numpy(dtype=float))
    ids = train[ID_COLUMN].to_numpy(dtype=int)

    splitter = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_indices = list(splitter.split(features))
    folds_to_run = len(fold_indices)
    if args.max_outer_folds is not None:
        folds_to_run = min(folds_to_run, args.max_outer_folds)

    device = choose_device(args.device)
    checkpoint_path = args.checkpoint_path
    if (
        checkpoint_path is None
        and (DEFAULT_LOCAL_CHECKPOINT / "regression" / "model.safetensors").is_file()
    ):
        checkpoint_path = DEFAULT_LOCAL_CHECKPOINT
    print(
        f"Loading {TABFM_MODEL_ID} on {device}; "
        f"rows={len(train):,}, raw_features={features.shape[1]}, "
        f"estimators={args.n_estimators}",
        flush=True,
    )
    load_started = time.perf_counter()
    dtype = choose_dtype(args.dtype, device)
    model = tabfm_v1_0_0_pytorch.load(
        model_type="regression",
        checkpoint_path=str(checkpoint_path.resolve()) if checkpoint_path else None,
        device=device,
        dtype=dtype,
    )
    model_load_seconds = time.perf_counter() - load_started
    print(f"Model loaded in {model_load_seconds:.1f}s", flush=True)

    oof = np.full(len(train), np.nan, dtype=float)
    fold_number_by_row = np.zeros(len(train), dtype=int)
    fold_results: list[dict[str, Any]] = []
    benchmark_started = time.perf_counter()

    for fold_number, (train_idx, valid_idx) in enumerate(fold_indices[:folds_to_run], start=1):
        fold_started = time.perf_counter()
        regressor = TabFMRegressor(
            model=model,
            n_estimators=args.n_estimators,
            max_num_rows=args.max_num_rows,
            batch_size=args.batch_size,
            random_state=args.seed + fold_number - 1,
            verbose=False,
        )
        fit_started = time.perf_counter()
        regressor.fit(features.iloc[train_idx], target_log[train_idx])
        fit_seconds = time.perf_counter() - fit_started
        predict_started = time.perf_counter()
        prediction = np.asarray(regressor.predict(features.iloc[valid_idx]), dtype=float)
        predict_seconds = time.perf_counter() - predict_started
        if prediction.shape != (len(valid_idx),) or not np.isfinite(prediction).all():
            raise ValueError(f"Fold {fold_number} returned invalid predictions")
        prediction_std = float(np.std(prediction))
        if prediction_std <= 1e-10 and float(np.std(target_log[valid_idx])) > 0:
            raise RuntimeError(
                f"Fold {fold_number} returned constant predictions; "
                f"the {device}/{dtype} backend is not numerically valid for this run"
            )

        oof[valid_idx] = prediction
        fold_number_by_row[valid_idx] = fold_number
        fold_score = rmse(target_log[valid_idx], prediction)
        fold_result = {
            "fold": fold_number,
            "training_rows": len(train_idx),
            "validation_rows": len(valid_idx),
            "log_rmse": fold_score,
            "prediction_std": prediction_std,
            "fit_seconds": fit_seconds,
            "predict_seconds": predict_seconds,
            "total_seconds": time.perf_counter() - fold_started,
        }
        fold_results.append(fold_result)
        evaluated = np.isfinite(oof)
        report = {
            "complete": len(fold_results) == args.folds,
            "metric": "RMSE(log1p(SalePrice))",
            "protocol": "Same shuffled outer folds as the existing model; raw features; no tuning",
            "tabfm": {
                "package_version": tabfm.__version__,
                "source_commit": TABFM_SOURCE_COMMIT,
                "checkpoint": TABFM_MODEL_ID,
                "checkpoint_sha256": TABFM_CHECKPOINT_SHA256,
                "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
                "checkpoint_license": "tabfm-non-commercial-v1.0",
                "backend": "pytorch",
                "torch_version": torch.__version__,
                "device": device,
                "dtype": str(dtype),
                "n_estimators": args.n_estimators,
                "batch_size": args.batch_size,
                "max_num_rows": args.max_num_rows,
                "jaxtyping_compatibility_alias": USED_JAXTYPING_COMPATIBILITY_ALIAS,
            },
            "data": {
                "training_rows_used": len(train),
                "raw_feature_count": features.shape[1],
                "removed_outlier_ids": removed_ids,
                "folds": args.folds,
                "seed": args.seed,
            },
            "fold_results": fold_results,
            "evaluated_rows": int(evaluated.sum()),
            "evaluated_oof_log_rmse": rmse(target_log[evaluated], oof[evaluated]),
            "model_load_seconds": model_load_seconds,
            "benchmark_seconds": time.perf_counter() - benchmark_started,
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": __import__("sklearn").__version__,
            },
        }
        if report["complete"]:
            stacked_metrics = json.loads(Path("outputs/metrics.json").read_text(encoding="utf-8"))
            tabfm_score = report["evaluated_oof_log_rmse"]
            stacked_score = float(stacked_metrics["selected_cv_oof_rmse"])
            stacked_oof = pd.read_csv("outputs/oof_predictions.csv").set_index(ID_COLUMN)
            stack_column = "NestedSuperlearnerOOFLogPrediction"
            if stack_column not in stacked_oof or set(stacked_oof.index) != set(ids):
                raise ValueError("Existing stack OOF predictions do not match TabFM rows")
            stack_prediction = stacked_oof.loc[ids, stack_column].to_numpy(dtype=float)
            calculated_stack_score = rmse(target_log, stack_prediction)
            if not np.isclose(calculated_stack_score, stacked_score, atol=1e-12):
                raise ValueError("Existing stack OOF predictions do not match saved metrics")

            residual_correlation = float(
                np.corrcoef(target_log - oof, target_log - stack_prediction)[0, 1]
            )
            equal_weight_prediction = 0.5 * oof + 0.5 * stack_prediction
            equal_weight_score = rmse(target_log, equal_weight_prediction)
            prediction_difference = oof - stack_prediction
            diagnostic_weight = float(
                np.clip(
                    np.dot(prediction_difference, target_log - stack_prediction)
                    / np.dot(prediction_difference, prediction_difference),
                    0,
                    1,
                )
            )
            diagnostic_score = rmse(
                target_log,
                diagnostic_weight * oof + (1 - diagnostic_weight) * stack_prediction,
            )
            report["comparison"] = {
                "tabfm_oof_log_rmse": tabfm_score,
                "nested_stack_oof_log_rmse": stacked_score,
                "tabfm_minus_stack": tabfm_score - stacked_score,
                "tabfm_relative_rmse_change_vs_stack": tabfm_score / stacked_score - 1.0,
                "winner": "tabfm" if tabfm_score < stacked_score else "nested_stack",
                "paired_residual_correlation": residual_correlation,
                "iid_row_bootstrap": paired_bootstrap_rmse_delta(target_log, oof, stack_prediction),
                "exploratory_equal_weight_blend_log_rmse": equal_weight_score,
                "exploratory_equal_weight_relative_change_vs_stack": (
                    equal_weight_score / stacked_score - 1.0
                ),
                "diagnostic_oof_fitted_tabfm_weight": diagnostic_weight,
                "diagnostic_oof_fitted_blend_log_rmse": diagnostic_score,
                "blend_warning": (
                    "Exploratory only: blending was examined after observing these OOF results; "
                    "validate on new folds or through nested cross-fitting before model selection"
                ),
            }
        write_progress(
            args=args,
            ids=ids,
            fold_number_by_row=fold_number_by_row,
            oof=oof,
            report=report,
        )
        print(
            f"Fold {fold_number}/{args.folds}: log-RMSE={fold_score:.6f}, "
            f"fit={fit_seconds:.1f}s, predict={predict_seconds:.1f}s",
            flush=True,
        )
        if device == "mps":
            torch.mps.empty_cache()

    print(
        f"Evaluated OOF log-RMSE={report['evaluated_oof_log_rmse']:.6f}; wrote {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
