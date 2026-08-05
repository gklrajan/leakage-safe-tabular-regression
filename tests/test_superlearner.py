import numpy as np

from house_prices.superlearner import simplex_weights


def test_simplex_weights_are_convex_and_prefer_exact_model() -> None:
    target = np.array([1.0, 2.0, 3.0, 4.0])
    exact = target.copy()
    weak = np.repeat(2.5, 4)
    predictions = np.column_stack([exact, weak])
    weights = simplex_weights(target, predictions)
    assert np.all(weights >= 0)
    assert np.isclose(weights.sum(), 1.0)
    assert weights[0] > 0.999
