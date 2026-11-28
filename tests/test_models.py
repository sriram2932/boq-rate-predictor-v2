"""Tests for the models, metrics and the save/load round trip."""

from pathlib import Path

import numpy as np
import pytest

from boq_rate_predictor_v2 import metrics
from boq_rate_predictor_v2.data import load_history
from boq_rate_predictor_v2.models import (
    SklearnRateModel,
    TorchRateModel,
    evaluate,
    train_random_forest,
    train_ridge,
    train_torch_model,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HISTORY = REPO_ROOT / "data" / "history.csv"

SMALL_ROWS = [
    {"description": "Grade 30 concrete in columns", "unit": "m3", "quantity": 100, "rate": 235.0},
    {"description": "Grade 30 concrete in beams", "unit": "m3", "quantity": 100, "rate": 223.0},
    {"description": "Grade 25 concrete in slabs", "unit": "m3", "quantity": 100, "rate": 180.0},
    {"description": "Grade 25 concrete in foundations", "unit": "m3", "quantity": 100, "rate": 165.0},
    {"description": "T16 reinforcement steel bars in beams", "unit": "kg", "quantity": 5000, "rate": 2.75},
    {"description": "T12 reinforcement steel bars in slabs", "unit": "kg", "quantity": 5000, "rate": 3.05},
    {"description": "Timber formwork to columns", "unit": "m2", "quantity": 300, "rate": 83.66},
    {"description": "Steel formwork to slabs", "unit": "m2", "quantity": 300, "rate": 91.99},
]


def test_ridge_predicts_sensible_rates():
    model = train_ridge(SMALL_ROWS)
    concrete = model.predict_rows(
        [{"description": "Grade 30 concrete in columns", "unit": "m3", "quantity": 100}]
    )[0]
    steel = model.predict_rows(
        [{"description": "T16 reinforcement steel bars in beams", "unit": "kg", "quantity": 5000}]
    )[0]
    assert 150.0 < concrete < 350.0
    assert 1.0 < steel < 6.0


def test_random_forest_predicts_sensible_rates():
    model = train_random_forest(SMALL_ROWS, n_estimators=50)
    rates = model.predict_rows(SMALL_ROWS)
    assert np.all(rates > 0)
    assert np.all(np.isfinite(rates))


def test_torch_model_trains_and_predicts():
    train_rows, val_rows = SMALL_ROWS[:6], SMALL_ROWS[6:]
    model, best_epoch = train_torch_model(train_rows, val_rows, epochs=50, patience=10)
    assert best_epoch >= 1
    rates = model.predict_rows(val_rows)
    assert np.all(rates > 0)
    assert np.all(np.isfinite(rates))


def test_torch_model_fixed_epochs():
    model, best_epoch = train_torch_model(SMALL_ROWS, epochs=5, early_stop=False)
    assert best_epoch == 5
    rates = model.predict_rows(SMALL_ROWS)
    assert np.all(rates > 0)


def test_torch_model_needs_validation_for_early_stopping():
    with pytest.raises(ValueError):
        train_torch_model(SMALL_ROWS)


def test_sklearn_save_load_round_trip(tmp_path):
    model = train_ridge(SMALL_ROWS)
    path = tmp_path / "model.joblib"
    model.save(str(path))
    loaded = SklearnRateModel.load(str(path))
    original = model.predict_rows(SMALL_ROWS)
    reloaded = loaded.predict_rows(SMALL_ROWS)
    np.testing.assert_allclose(original, reloaded)


def test_torch_save_load_round_trip(tmp_path):
    model, _ = train_torch_model(SMALL_ROWS[:6], SMALL_ROWS[6:], epochs=20, patience=5)
    path = tmp_path / "model.joblib"
    model.save(str(path))
    loaded = TorchRateModel.load(str(path))
    original = model.predict_rows(SMALL_ROWS)
    reloaded = loaded.predict_rows(SMALL_ROWS)
    np.testing.assert_allclose(original, reloaded, rtol=1e-5)


def test_evaluate_on_real_data():
    rows = load_history(str(HISTORY))
    model = train_ridge(rows[:90])
    scores = evaluate(model, rows[90:])
    assert scores["mae"] > 0
    assert -1.0 < scores["r_squared"] <= 1.0
    assert scores["mean_actual"] > 0


def test_metrics_known_values():
    assert metrics.mae([10.0, 20.0], [12.0, 18.0]) == pytest.approx(2.0)
    assert metrics.mae([5.0, 5.0], [5.0, 5.0]) == pytest.approx(0.0)
    assert metrics.r_squared([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert metrics.r_squared([1.0, 2.0, 3.0], [2.0, 2.0, 2.0]) == pytest.approx(0.0)
