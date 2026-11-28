"""Error metrics, reported in dollars, not in log space."""

import numpy as np


def mae(actual, predicted):
    """Mean absolute error."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return float(np.mean(np.abs(actual - predicted)))


def r_squared(actual, predicted):
    """R-squared. 1.0 is a perfect fit, 0.0 is as good as the mean."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    total = np.sum((actual - np.mean(actual)) ** 2)
    if total == 0.0:
        return 0.0
    residual = np.sum((actual - predicted) ** 2)
    return float(1.0 - residual / total)


def mean_rate(rates):
    """Mean of a list of rates, for context next to the MAE."""
    return float(np.mean(np.asarray(rates, dtype=float)))
