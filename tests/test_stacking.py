import numpy as np

from house_prices.stacking import cross_fitted_blend, optimal_xgb_weight


def test_optimal_weight_prefers_better_prediction() -> None:
    target = np.array([1.0, 2.0, 3.0])
    exact = target.copy()
    weak = np.array([1.5, 1.5, 1.5])
    assert optimal_xgb_weight(target, exact, weak) == 1.0
    assert optimal_xgb_weight(target, weak, exact) == 0.0


def test_cross_fitted_blend_populates_every_row() -> None:
    target = np.array([1.0, 2.0, 3.0, 4.0])
    xgb = np.array([1.1, 2.1, 2.9, 3.9])
    linear = np.array([0.9, 1.9, 3.1, 4.1])
    folds = [(np.array([2, 3]), np.array([0, 1])), (np.array([0, 1]), np.array([2, 3]))]
    prediction, final_weight, weights = cross_fitted_blend(target, xgb, linear, folds)
    assert np.isfinite(prediction).all()
    assert 0 <= final_weight <= 1
    assert len(weights) == 2
