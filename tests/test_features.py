"""Tests for the feature builder."""

import numpy as np
import pytest

from boq_rate_predictor_v2.features import FeatureBuilder

ROWS = [
    {"description": "Grade 30 concrete in columns", "unit": "m3", "quantity": 100, "rate": 235.0},
    {"description": "Grade 25 concrete in slabs", "unit": "m3", "quantity": 200, "rate": 170.0},
    {"description": "T16 reinforcement steel bars in beams", "unit": "kg", "quantity": 5000, "rate": 2.87},
    {"description": "Timber formwork to columns", "unit": "m2", "quantity": 300, "rate": 83.66},
]


def test_transform_shape():
    builder = FeatureBuilder()
    matrix = builder.fit_transform(ROWS)
    assert matrix.shape[0] == 4
    assert matrix.shape[1] == builder.n_features
    assert builder.n_features > 3


def test_transform_is_deterministic():
    builder = FeatureBuilder()
    first = builder.fit_transform(ROWS)
    second = builder.transform(ROWS)
    np.testing.assert_array_equal(first, second)


def test_different_items_give_different_features():
    builder = FeatureBuilder()
    matrix = builder.fit_transform(ROWS)
    assert not np.allclose(matrix[0], matrix[2])


def test_unknown_unit_does_not_crash():
    builder = FeatureBuilder()
    builder.fit(ROWS)
    row = {"description": "Grade 30 concrete in columns", "unit": "litre", "quantity": 50, "rate": 100.0}
    matrix = builder.transform([row])
    assert matrix.shape == (1, builder.n_features)
    assert np.all(np.isfinite(matrix))


def test_features_are_finite():
    builder = FeatureBuilder()
    matrix = builder.fit_transform(ROWS)
    assert np.all(np.isfinite(matrix))
